// KV 队列隔离检查。两套独立缓存交错调用正式调度器及 CUDA Direct，进程内不做 TP 通信。
#include "fastllm.h"
#include "hicache_store.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
namespace hc = weaveinfer::hicache;
using Json = json11::Json;
using Batch = std::vector<int>;
using Trace = std::vector<Batch>;
constexpr size_t unit = 4096, slots = 144;
Json::object evidence;
Json::array paths;
size_t verified = 0, errors = 0, maximum = 0, total = 0;

void Check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

void Cuda(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

void Compare(const uint8_t *actual, const uint8_t *expected, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        size_t delta = std::abs(int(actual[i]) - int(expected[i]));
        errors += delta != 0;
        total += delta;
        maximum = std::max(maximum, delta);
    }
    verified += size;
}

/** 两张卡交错推进，一卡到达队列边界时另一卡仍保有独立的批次和完成状态。 */
void Run(const std::string &group, const std::string &name) {
    const bool read = group == "reload";
    Check(read || group == "offload", "invalid group");
    const int leading = name.back() == '1' ? 1 : 0;
    const auto scene = name.substr(0, name.size()-2);
    std::array<std::shared_ptr<uint8_t>, 2> device, host;
    std::array<Trace, 2> actual, expected;
    std::array<Batch, 2> waits;
    std::array<std::shared_ptr<hc::Cache>, 2> cache;
    auto select = [](int r) { Cuda(cudaSetDevice(r)); };

    for (int r : {0, 1}) {
        select(r);
        uint8_t *base = nullptr;
        Cuda(cudaMalloc(reinterpret_cast<void**>(&base), slots*unit));
        device[r].reset(base, [r](uint8_t *p) { cudaSetDevice(r); cudaFree(p); });
        host[r] = hc::Pinned(slots*unit);
        for (size_t i = 0; i < slots*unit; ++i)
            host[r].get()[i] = uint8_t(13*(i/unit) + 17*i + r*61);
        if (read) Cuda(cudaMemset(base, 0xa5, slots*unit));
        else Cuda(cudaMemcpy(base, host[r].get(), slots*unit, cudaMemcpyHostToDevice));
        Cuda(cudaDeviceSynchronize());

        hc::Config cfg;
        cfg.enabled = cfg.metrics = true;
        cfg.writePolicy = "write_through";
        cfg.ioBackend = "direct";
        cfg.processBytes = slots*unit;
        auto submit = [&, r](const std::vector<hc::Copy> &copies, bool h2d, const std::string &backend) {
            Check(h2d == read && backend == "direct" && !copies.empty(), "wrong direction or backend");
            Batch ids;
            for (const auto &c : copies) {
                Check(c.gpu == r && c.bytes == unit, "wrong rank or component size");
                auto offset = uintptr_t(c.device) - uintptr_t(device[r].get());
                Check(offset < slots*unit && offset % unit == 0, "wrong destination or alignment");
                ids.push_back(int(offset/unit));
            }
            std::string path;
            auto event = hc::Transfer(copies, h2d, backend, &path);
            Check(path == "direct", "unexpected fallback");
            paths.emplace_back((read ? "H2D/" : "D2H/") + path);
            actual[r].push_back(ids);
            return [&, r, event, first = ids.front()](bool wait) {
                if (wait) waits[r].push_back(first);
                return event(wait);
            };
        };
        cache[r] = std::make_shared<hc::Cache>(hc::Runtime(cfg), hc::Pinned, submit);
    }

    const int other = 1-leading;
    if (!read) {
        auto key = [](int id) { return hc::Keys(std::vector<int>(128, 1+id), 0, 128, 128).front(); };
        std::array<std::vector<std::shared_ptr<hc::Fence>>, 2> fences;
        int urgent[2] = {};
        auto save = [&](int r) {
            select(r);
            int id = int(fences[r].size());
            fences[r].push_back(cache[r]->Save(key(id), {{device[r].get()+unit*id, unit, r}}, cache[r]->Begin()));
        };
        auto retire = [&](int r, int id) {
            select(r);
            fences[r].at(id)->Retire();
            ++urgent[r];
            expected[r].push_back({id});
            Check(actual[r] == expected[r], "unexpected promotion order or batch");
        };
        if (scene == "reserve" || scene == "spill" || scene == "promote") {
            for (int i = 0; i < 127; ++i) for (int r : {0, 1}) save(r);
            Check(actual[0].empty() && actual[1].empty(), "dispatched before reserve boundary");
            if (scene == "spill") {
                save(leading);
                Batch first(32);
                std::iota(first.begin(), first.end(), 0);
                expected[leading].push_back(first);
                Check(actual[leading] == expected[leading] && actual[other].empty(), "cross-rank dispatch");
                save(leading);
            }
            if (scene != "reserve") retire(leading, 64);
            Check(actual[other].empty(), "peer was drained by promotion");
            for (int r : {0, 1}) {
                Batch pending;
                for (size_t id = (r == leading && scene == "spill" ? 32 : 0); id < fences[r].size(); ++id) {
                    if (id == 64 && urgent[r]) continue;
                    pending.push_back(int(id));
                    if (pending.size() == 32) {
                        expected[r].push_back(pending);
                        pending.clear();
                    }
                }
                if (!pending.empty()) expected[r].push_back(pending);
            }
        } else {
            Check(scene == "fair" || scene == "saturate" || scene == "before_limit", "invalid offload");
            int depth = scene == "fair" ? 4 : scene == "saturate" ? 8 : 3;
            for (int i = 0; i < depth; ++i) for (int r : {leading, other}) {
                if (r == other && i >= 2) continue;
                save(r);
                retire(r, i);
            }
            for (int r : {leading, other}) {
                int p = urgent[r];
                save(r);
                save(r);
                if (p >= 4) expected[r].push_back({p});
                retire(r, p+1);
                if (p < 4) expected[r].push_back({p});
            }
        }

        for (int r : {other, leading}) {
            select(r);
            cache[r]->Drain();
            auto stats = cache[r]->Stats();
            Check(stats["urgent_batches"] == size_t(urgent[r]) &&
                  stats["normal_batches"] + urgent[r] == expected[r].size(), "wrong priority counters");
            Check(stats["offload_objects"] == fences[r].size() && stats["offload_bytes"] == unit*fences[r].size()
                  && !stats["offload_failures"], "wrong offload totals");
            for (size_t i = 0; i < fences[r].size(); ++i) {
                auto hit = cache[r]->Lookup(key(int(i)));
                Check(hit.slot && hit.sizes == std::vector<size_t>{unit}, "missing CPU object");
                Compare(hit.slot->Data(0), host[r].get()+i*unit, unit);
            }
        }
    } else {
        std::array<std::vector<hc::Completion>, 2> tasks;
        std::array<std::vector<uint8_t>, 2> truth;
        for (auto &v : truth) v.assign(slots*unit, 0xa5);
        auto enqueue = [&](int r, int start, int count) {
            select(r);
            std::vector<hc::Copy> copies;
            size_t previous = actual[r].size();
            for (int i = start; i < start+count; ++i) {
                int src = i + (scene == "source_gap" && i >= 17 ? 1 : 0);
                int dst = i + (scene == "target_gap" && i >= 17 ? 1 : 0);
                auto ptr = host[r].get()+unit*src;
                copies.push_back({device[r].get()+unit*dst, ptr, unit, r});
                std::copy_n(ptr, unit, truth[r].data()+unit*dst);
                if ((i-start)%32 == 0) expected[r].emplace_back();
                expected[r].back().push_back(dst);
            }
            tasks[r].push_back(cache[r]->Load(std::move(copies)));
            Check(actual[r].size() > previous && actual[r] == expected[r], "reload batch or tail mapping");
        };
        if (scene == "capacity") {
            for (int i = 0; i < 128; ++i) for (int r : {0, 1}) enqueue(r, i, 1);
            Check(waits[0].empty() && waits[1].empty(), "blocked below read limit");
            for (int i = 128; i < 130; ++i) {
                enqueue(leading, i, 1);
                Check(waits[other].empty() && waits[leading].size() == size_t(i-127)
                      && waits[leading].back() == i-128, "wrong oldest wait or cross-rank wait");
            }
        } else {
            Check(scene == "source_gap" || scene == "target_gap" || scene == "contiguous", "invalid reload");
            // 两次独立调用代表两个层分量，第一层保留尾批，第二层不与其拼接。
            enqueue(leading, 0, 33);
            enqueue(other, 0, 32);
            enqueue(other, 32, 1);
            enqueue(leading, 33, 1);
        }
        for (int r : {other, leading}) {
            select(r);
            for (auto it = tasks[r].rbegin(); it != tasks[r].rend(); ++it) Check((*it)(true), "read incomplete");
            auto stats = cache[r]->Stats();
            size_t count = 0;
            for (auto &batch : expected[r]) count += batch.size();
            Check(stats["reload_batches"] == expected[r].size() && stats["reload_bytes"] == unit*count
                  && !stats["reload_retries"] && !stats["reload_failures"], "wrong read totals");
            std::vector<uint8_t> fetched(slots*unit);
            Cuda(cudaMemcpy(fetched.data(), device[r].get(), fetched.size(), cudaMemcpyDeviceToHost));
            Compare(fetched.data(), truth[r].data(), fetched.size());
        }
    }

    for (int r : {0, 1}) {
        select(r);
        evidence["gpu"+std::to_string(r)] = Json::object{{"batches", actual[r]}, {"waits", waits[r]}};
        Check(actual[r] == expected[r], "final order mismatch");
        cache[r]->Clear();
        Check(!cache[r]->Stats()["used_bytes"], "host slots not released");
    }
    Check(verified && !errors, "content mismatch");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    int code = 0;
    try { Run(argv[1], argv[2]); }
    catch (const std::exception &e) {
        evidence["error"] = e.what();
        std::cerr << argv[2] << ": " << e.what() << '\n';
        code = 1;
    }
    evidence["case"] = argv[2];
    evidence["paths"] = paths;
    evidence["verified_bytes"] = double(verified);
    evidence["max_abs_error"] = int(maximum);
    evidence["mean_abs_error"] = verified ? double(total)/verified : 0;
    evidence["failed_elements"] = int(errors);
    std::cout << Json(evidence).dump() << '\n';
    return code;
}
