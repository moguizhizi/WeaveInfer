// KV-15A、KV-16 系列专用检查。真实 GPU 页、目录、锁页预算和 D2H；只在指定场景控制完成可见性或分配失败。
#include "fastllm.h"
#include "executor.h"
#include "hicache_store.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstring>
#include <future>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace weaveinfer;
namespace hc = weaveinfer::hicache;
using Json = json11::Json;
constexpr int page = 128, slots = 3;
constexpr size_t bytes = page * 128 * sizeof(uint16_t);
Json::object evidence;
Json::array paths, submitted;
size_t verified = 0, errors = 0, maximum = 0, total = 0;

void Check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

void Cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

/**
 * 对照追加参数里的页号、旧内容保护兑现顺序及真实领页结果。
 * @param name CPU 或 CUDA 后端与空闲池、叶子、父子链或同龄页场景。
 */
void Append(const std::string &name) {
    const auto split = name.find('_');
    const auto device = name.substr(0, split), scene = name.substr(split+1);
    std::vector<int> retired, ids, expected;
    PagedCacheManager pool;
    pool.pageLen = page;
    pool.SetMaxPages(4);
    for (int i = 0; i < 4; ++i) ids.push_back(pool.GetUnusedPageIndex(true));
    if (scene == "chain") {
        pool.Record(std::vector<int>(page*3,7), {ids[0],ids[1],ids[2]});
        pool.ReleasePageIndices({ids[2],ids[1],ids[0]});
        expected = {ids[2],ids[1],ids[0]};
    } else {
        for (int i = 0; i < 3; ++i) {
            if (i || scene != "mixed") pool.Record(std::vector<int>(page,10+i), {ids[i]});
        }
        if (scene == "tie") {
            pool.ReleasePageIndices({ids[2],ids[1],ids[0]});
            expected = {ids[2],ids[1],ids[0]};
        } else {
            for (int i = 0; i < 3; ++i) pool.ReleasePageIndex(ids[i]);
            expected = {ids[0],ids[1],ids[2]};
        }
    }
    for (int id : expected) {
        pool.transfers[id] = std::make_shared<hc::Fence>([&, id]() { retired.push_back(id); });
    }

    Data partial, empty, index, position;
    partial.pageLen = empty.pageLen = page;
    partial.pageIndex = {ids[3]};
    partial.lastPageLen = 17;
    Data *inputs[] = {&empty,&partial,&empty,&empty};
    auto *executor = static_cast<Executor*>(GetExecutor());
    executor->RunOnDevice(device, "GenerateAppendPagedCacheBatchParams",
        {{"pagedCacheManager",&pool},{"pastKeys",reinterpret_cast<Data*>(inputs)},
         {"insertIndexs",&index},{"insertPositions",&position}}, {}, {{"batch",4},{"pastKeys___batch",4}});
    paths.emplace_back(device+"/append");
    int got[4], offsets[4];
    auto read = [&](Data &data, int *out) {
        if (device == "cuda") {
            Check(data.cudaData && data.dataDevice == DataDevice::CUDA, "expected device output");
            Cuda(cudaMemcpy(out,data.cudaData,4*sizeof(int),cudaMemcpyDeviceToHost));
        } else {
            Check(data.cpuData && data.dataDevice == DataDevice::CPU, "expected host output");
            std::memcpy(out,data.cpuData,4*sizeof(int));
        }
    };
    read(index,got);
    read(position,offsets);
    evidence["preview"] = std::vector<int>(got,got+4);
    evidence["offsets"] = std::vector<int>(offsets,offsets+4);
    evidence["retired"] = retired;
    Check(retired == expected && !pool.evictedPages && pool.FreePageCount()==3, "unsafe preview");
    Check(got[1]==ids[3] && offsets[1]==17 && !offsets[0] && !offsets[2] && !offsets[3], "bad offset");
    for (int k : {0,2,3}) {
        int id = pool.GetUnusedPageIndex(true);
        submitted.emplace_back(id);
        Check(got[k]==id && id==expected[k ? k-1 : 0], "append page mismatch");
    }
    Check(retired==expected && !pool.FreePageCount(), "duplicate retirement");
    pool.ReleasePageIndices(ids);
    verified = sizeof(got)+sizeof(offsets);
}

/** 同一物理槽位含独立 K、V 页。写入前持有 GPU 页号，回收保护解除后才允许覆盖。 */
void Run(const std::string &name) {
    auto split = name.find('_');
    auto scene = name.substr(0, split);
    auto policy = name.substr(split + 1);
    const bool deferred = policy == "write_back";
    const bool selective = policy == "write_through_selective";
    const bool queued = scene == "fifo" || scene == "gap2" || scene == "snapshot";
    Check(deferred || selective || policy == "write_through", "unknown policy");
    evidence["policy"] = policy;

    Data shape(DataType::FLOAT16, {1, 0, 128});
    shape.dataDevice = DataDevice::CUDA;
    shape.dataDeviceIds = {0};
    std::unique_ptr<PagedCacheManager> pools[2];
    int ids[2][slots];
    for (int i = 0; i < 2; ++i) {
        pools[i].reset(CreatePagedCacheManager(PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE,
                                              shape, page, slots));
        for (int p = 0; p < slots; ++p) ids[i][p] = pools[i]->GetUnusedPageIndex(true);
    }
    auto gpu = [&](int i, int p) {
        int id = ids[i][p];
        Check(id >= 0 && id < slots, "bad GPU page");
        return static_cast<uint8_t*>(pools[i]->cudaData) + id*bytes;
    };
    const auto fill = [&](int p, int signature) {
        for (int i = 0; i < 2; ++i) Cuda(cudaMemset(gpu(i,p), signature+i, bytes));
        Cuda(cudaDeviceSynchronize());
    };
    for (int p = 0; p < slots; ++p) fill(p, scene == "priority" || queued ? 31 + p*2 : 31);

    bool fail = scene == "allocation", hold = false;
    int waits = 0;
    hc::Config cfg;
    cfg.enabled = cfg.metrics = true;
    cfg.writePolicy = policy;
    cfg.ioBackend = "direct";
    cfg.processBytes = slots * 2 * bytes;
    auto allocate = [&](size_t size) {
        if (fail) {
            fail = false;
            throw std::bad_alloc();
        }
        return hc::Pinned(size);
    };
    std::vector<int> order;
    auto submit = [&](const std::vector<hc::Copy> &copies, bool read, const std::string &backend) {
        Check(!read && !copies.empty() && copies.size()%2 == 0 && backend == "direct", "unexpected write shape");
        for (size_t j = 0; j < copies.size(); j+=2) {
            int slot = 0;
            while (slot < slots && gpu(0,slot) != copies[j].device) ++slot;
            Check(slot < slots && copies[j+1].device == gpu(1,slot), "mixed KV source");
            Check(copies[j].bytes == bytes && copies[j+1].bytes == bytes, "wrong segment shape");
            order.push_back(slot);
            submitted.emplace_back(slot);
        }
        std::string path;
        auto event = hc::Transfer(copies, false, backend, &path);
        Check(path == "direct", "D2H fallback");
        paths.emplace_back("D2H/" + path);
        return [&, event](bool wait) {
            if (!wait && hold) return false;
            if (wait) ++waits;
            return event(wait);
        };
    };
    auto cache = std::make_shared<hc::Cache>(hc::Runtime(cfg), allocate, submit);
    auto key = [&](int n) {
        auto k = hc::Keys(std::vector<int>(page, 8+(scene=="snapshot" && n==1 ? 0 : n)), 0, page, page).front();
        k.snapshot = scene=="snapshot" && n==1;
        return k;
    };
    auto prime = [&](int n) {
        auto req = cache->Begin();
        Check(cache->Eligible(key(n), page, req) == !selective, "wrong first eligibility");
    };
    auto save = [&](int n, int p) {
        auto req = cache->Begin();
        Check(cache->Eligible(key(n), page, req), "missing write eligibility");
        return cache->Save(key(n), {{gpu(0,p), bytes, 0}, {gpu(1,p), bytes, 0}}, req);
    };
    auto verify = [&](int n, int signature) {
        auto hit = cache->Lookup(key(n));
        Check(hit.slot && hit.sizes == std::vector<size_t>{bytes,bytes}, "CPU slot missing");
        for (int i = 0; i < 2; ++i) {
            auto *data = hit.slot->Data(i);
            for (size_t j = 0; j < bytes; ++j) {
                size_t d = std::abs(int(data[j]) - signature - i);
                errors += d != 0;
                total += d;
                maximum = std::max(maximum,d);
            }
            verified += bytes;
        }
        return hit.serial;
    };

    prime(0);
    size_t expected = 1;
    if (queued) {
        prime(1);
        prime(2);
        auto a = save(0,0), b = save(1,1), c = save(2,2);
        Check(order.empty(), "early write");
        const bool gap = scene == "gap2";
        if (gap) {
            c->Retire();
            b->Retire();
            Check(order == std::vector<int>{2,1}, "urgent order");
        }
        cache->Drain();
        if (deferred) {
            Check(order.size() == (gap ? 2u : 0u), "write-back before reclaim");
            a->Retire();
            if (!gap) {
                b->Retire();
                c->Retire();
            }
        }
        const auto stats = cache->Stats();
        Check(order == (gap ? std::vector<int>{2,1,0} : std::vector<int>{0,1,2}), "FIFO or promotion");
        Check(stats.at("offload_objects") == 3 && paths.size() == (deferred || gap ? 3u : 1u), "batch count");
        for (int p = 0; p < slots; ++p) verify(p,31+p*2);
        expected = 3;
    } else if (scene == "parallel") {
        // 八个不同请求竞争同一前缀。写回策略在页回收时竞争，直写策略在登记时竞争。
        std::promise<void> release;
        auto start = release.get_future().share();
        std::vector<std::future<std::shared_ptr<hc::Fence>>> tasks;
        for (int i = 0; i < 8; ++i) {
            tasks.emplace_back(std::async(std::launch::async, [&, start, i] {
                Cuda(cudaSetDevice(0));
                start.wait();
                auto f = save(0, i%slots);
                if (deferred) f->Retire();
                return f;
            }));
        }
        release.set_value();
        std::vector<std::shared_ptr<hc::Fence>> refs;
        for (auto &t : tasks) refs.push_back(t.get());
        if (!deferred) {
            hold = true;
            cache->Flush();
            Check(!cache->Lookup(key(0)).slot, "unfinished write hit");
            auto other = save(0, 2);
            other->Retire();
            hold = false;
        }
        for (auto &f : refs) f->Retire();
        cache->Drain();
        auto serial = verify(0,31);
        save(0,1)->Retire();
        Check(verify(0,31) == serial, "duplicate valid entry");
    } else if (scene == "rebind") {
        save(0,0)->Retire();
        auto serial = verify(0,31);
        Check(ids[0][0] != ids[0][1] && ids[1][0] != ids[1][1], "aliased GPU pages");
        save(0,1)->Retire();
        Check(verify(0,31) == serial && order.size() == 1, "duplicate after remap");
        fill(0,55);
        prime(1);
        save(1,0)->Retire();
        Check(verify(1,55) != serial && verify(0,31) == serial, "overwritten page alias");
        expected = 2;
    } else if (scene == "priority") {
        prime(1);
        prime(2);
        auto a = save(0,0), b = save(1,1), c = save(2,2);
        Check(order.empty(), "early transfer");
        c->Retire();
        Check(order == std::vector<int>{2} && cache->Stats()["urgent_batches"] == 1, "wrong urgent page");
        a->Retire();
        b->Retire();
        Check(order == std::vector<int>{2,0,1}, "wrong priority order");
        for (int p = 0; p < slots; ++p) verify(p,31+p*2);
        expected = 3;
    } else if (scene == "allocation") {
        save(0,0)->Retire();
        auto m = cache->Stats();
        Check(!fail && m["offload_failures"] == 1 && !m["used_bytes"] && !m["objects"] &&
              !cache->Lookup(key(0)).slot && order.empty(), "allocation rollback failed");
        save(0,1)->Retire();
        verify(0,31);
    } else if (scene == "clear") {
        auto stale = save(0,0);
        hold = true;
        cache->Flush();
        Check(!cache->Lookup(key(0)).slot, "published unfinished slot");
        cache->Clear();
        stale->Retire();
        Check(!cache->Stats()["used_bytes"] && !cache->Lookup(key(0)).slot &&
              waits == (deferred ? 0 : 1), "stale write or undrained event");
        hold = false;
        prime(0);
        fill(0,57);
        save(0,0)->Retire();
        verify(0,57);
        expected = deferred ? 1 : 2;
    } else throw std::runtime_error("unknown scenario");

    cache->Drain();
    auto m = cache->Stats();
    evidence["offload_bytes"] = double(m["offload_bytes"]);
    evidence["urgent_batches"] = int(m["urgent_batches"]);
    evidence["failures"] = int(m["offload_failures"]);
    Check(order.size() == expected && m["offload_objects"] == expected &&
          m["offload_bytes"] == expected * 2 * bytes && m["offload_failures"] == (scene == "allocation"),
          "wrong byte or submission count");
    cache->Clear();
    Check(!cache->Stats()["used_bytes"] && !cache->Stats()["objects"], "stale slot");
    for (int i = 0; i < 2; ++i) {
        pools[i]->ReleasePageIndices(std::vector<int>(ids[i],ids[i]+slots));
        Check(pools[i]->FreePageCount() == slots, "GPU page leak");
    }
    Check(verified && !errors, "content mismatch");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3 || std::string(argv[1]) != "writes") return 2;
    int code = 0;
    try {
        std::string name = argv[2];
        if (name.rfind("cpu_",0)==0 || name.rfind("cuda_",0)==0) Append(name);
        else Run(name);
    }
    catch (const std::exception &e) {
        evidence["error"] = e.what();
        std::cerr << argv[2] << ": " << e.what() << '\n';
        code = 1;
    }
    evidence["case"] = argv[2];
    evidence["paths"] = paths;
    evidence["submitted_slots"] = submitted;
    evidence["verified_bytes"] = double(verified);
    evidence["max_abs_error"] = int(maximum);
    evidence["mean_abs_error"] = verified ? double(total)/verified : 0;
    evidence["failed_elements"] = int(errors);
    std::cout << Json(evidence).dump() << '\n';
    return code;
}
