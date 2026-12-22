// 仅验证 Qwen3.5 模型的快照接口。提供可复算的 GPU 张量及混合层布局，不加载权重或生成 Token。
#include "qwen3_5.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace hc = weaveinfer::hicache;
using Json = json11::Json;
using Transfer = hc::Completion(const std::vector<hc::Copy>&, bool, const std::string&, std::string*);
extern Transfer RealTransfer asm("__real_" TRANSFER_SYMBOL);
extern Transfer TestTransfer asm("__wrap_" TRANSFER_SYMBOL);

namespace {
using namespace weaveinfer;
constexpr int layers = 4;
constexpr size_t payload = layers * (64*3 + 2*16*16) * sizeof(float);
Json::array paths;
Json::object evidence;
std::string backend, fault;
size_t compared = 0, errors = 0;
double maximum = 0, total = 0;
int injections = 0, reads = 0, writes = 0;

void Check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

void Cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

void Init(ResponseContext &ctx, Qwen3_5Model &model) {
    ctx.Init(layers+1, DataType::FLOAT32, DataType::FLOAT32);
    ctx.inputTokens = 600;
    ctx.allTokens.assign(801, 7);
    ctx.currentTokens = ctx.allTokens;
    ctx.cacheRequest = model.HostCache()->Begin();
}

/** 构造或核对四层 FP32 卷积历史 [1,64,3] 和递归状态 [1,2,16,16]。每个边界覆盖原地址。 */
void Tensors(ResponseContext &ctx, int position, bool verify) {
    for (int i = 0; i < layers*2; ++i) {
        auto &pair = ctx.pastKeyValues[i/2];
        auto &data = i%2 ? pair.second : pair.first;
        std::vector<int> shape = i%2 ? std::vector<int>{1,2,16,16} : std::vector<int>{1,64,3};
        if (!verify && !data.cudaData) {
            data.dataDevice = DataDevice::CUDA;
            data.dataDeviceIds = {0};
            data.isLinearAttention = true;
            data.Resize(shape);
            data.Allocate();
        }
        Check(data.dims == shape && data.dataType == DataType::FLOAT32 && data.cudaData &&
              data.dataDevice == DataDevice::CUDA && data.isLinearAttention, "wrong snapshot layout");
        std::vector<float> values(data.GetBytes()/sizeof(float));
        auto expected = [&](int j) { return float(position*8192 + i*1024 + j); };
        if (!verify) {
            for (size_t j = 0; j < values.size(); ++j) values[j] = expected(int(j));
            Cuda(cudaMemcpy(data.cudaData, values.data(), data.GetBytes(), cudaMemcpyHostToDevice));
        } else {
            Cuda(cudaMemcpy(values.data(), data.cudaData, data.GetBytes(), cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < values.size(); ++j) {
                Check(std::isfinite(values[j]), "non-finite snapshot");
                double delta = std::abs(values[j]-expected(int(j)));
                errors += delta != 0;
                maximum = std::max(maximum, delta);
                total += delta;
                ++compared;
            }
        }
    }
}

bool Record(Qwen3_5Model &model, ResponseContext &ctx, int position) {
    Tensors(ctx, position, false);
    ctx.pastKeyValues[layers].first.Resize({1,position,16});
    return model.TryRecordPagedPrefixCacheExtra(&ctx);
}

void Restore(Qwen3_5Model &model, ResponseContext &ctx, int position) {
    Check(model.QueryPagedPrefixCacheExtra(&ctx, position) == position, "wrong snapshot match");
    Check(model.RestorePagedPrefixCacheExtra(&ctx, position), "snapshot unavailable");
    Tensors(ctx, position, true);
}

/** 先检查 L1 的不可变副本，强制淘汰后检查 L2 的恢复内容、写入时机及两个可写分支。 */
void Run(const std::string &name) {
    const bool legacy = name == "legacy";
    const bool policy = name.find("write_") == 0;
    const bool prompt = name.find("_prompt_") != std::string::npos;
    backend = name.substr(name.rfind('_')+1);
    if (!policy) backend = "direct";
    if (name == "submit" || name == "done") fault = name;
    const std::string write = policy ? name.substr(0, name.find(prompt ? "_prompt_" : "_all_")) : "write_through";
    Cuda(cudaSetDevice(0));
    SetPageLen(128);
    setenv("WEAVEINFER_PREFIX_CACHE", "1", 1);
    setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_INTERVAL_PAGES", "3", 1);
    setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_PER_REQUEST", "8", 1);
    setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", "8", 1);
    Qwen3_5Model model;
    model.block_cnt = layers+1;
    model.weight.weight[Qwen3_5Model::language_prefix+"layers.4.self_attn.o_proj.weight"];
    hc::Config cfg;
    cfg.enabled = cfg.metrics = true;
    cfg.snapshotTokens = legacy ? 0 : 256;
    cfg.writePolicy = write;
    cfg.writeScope = prompt ? "prompt" : "all";
    cfg.ioBackend = backend;
    cfg.processBytes = 16 << 20;
    if (name == "alignment") {
        cfg.snapshotTokens = 255;
        bool rejected = false;
        try { model.ConfigureHierarchicalCache(cfg); }
        catch (const std::invalid_argument &e) {
            rejected = std::string(e.what()).find("align") != std::string::npos;
            evidence["rejected"] = e.what();
        }
        Check(rejected, "unaligned interval accepted");
        cfg.snapshotTokens = 256;
    }
    model.ConfigureHierarchicalCache(cfg);
    auto cache = model.HostCache();
    ResponseContext source, first, second;
    Init(source, model);
    Init(first, model);
    Init(second, model);
    std::vector<int> saved;
    for (int pos : {128, 255, 256, 257, 384, 512, 600, 640, 768, 800}) {
        if (Record(model, source, pos)) saved.push_back(pos);
    }
    evidence["positions"] = saved;
    Check(saved == (legacy ? std::vector<int>{128,384,768} : std::vector<int>{256,512,768}),
          "snapshot interval or duplicate position");
    int count = prompt ? 2 : 3;
    cache->Drain();
    evidence["initial_objects"] = writes;
    Check(writes == (write == "write_through" ? count : 0), "first write timing");
    for (int pos : saved) Restore(model, first, pos);
    cache->Drain();
    evidence["revisit_objects"] = writes;
    Check(writes == (write == "write_back" ? 0 : count), "revisit write timing");
    Check(reads == 0, "L1 hit unexpectedly loaded from host");

    // 用另一条前缀占满本进程的快照名额，不为这条淘汰输入登记 CPU 备份。
    setenv("WEAVEINFER_PREFIX_CACHE_SNAPSHOT_MAX_RECORDS", "1", 1);
    ResponseContext eviction;
    Init(eviction, model);
    eviction.cacheRequest.reset();
    eviction.allTokens.assign(801, 42);
    Check(Record(model, eviction, 256), "eviction fixture failed");
    cache->Drain();
    auto stats = cache->Stats();
    Check(writes == count && stats["offload_objects"] == size_t(count) &&
          stats["offload_bytes"] == count*payload && !stats["offload_failures"], "wrong snapshot offload");

    Check(model.QueryPagedPrefixCacheExtra(&second, 768) == saved[count-1], "host prefix cutoff");
    if (prompt) Check(!model.RestorePagedPrefixCacheExtra(&second, 768), "decode snapshot leaked");
    for (int i = 0; i < count; ++i) Restore(model, second, saved[i]);
    Restore(model, first, saved[0]);
    Restore(model, second, saved[0]);
    Tensors(first, 999, false);
    Tensors(second, saved[0], true);
    Tensors(second, 991, false);
    Tensors(first, 999, true);
    Restore(model, first, saved[0]);
    stats = cache->Stats();
    Check(stats["reload_batches"] == size_t(count+3) && stats["reload_bytes"] == (count+3)*payload
          && stats["reload_retries"] == size_t(!fault.empty()) && !stats["reload_failures"]
          && injections == int(!fault.empty()) && reads == count+3+injections, "wrong snapshot retry totals");
    evidence["host_objects"] = writes;
    evidence["read_attempts"] = reads;
    evidence["retries"] = injections;
    cache->Clear();
    Check(!cache->Stats()["used_bytes"] && !errors && compared, "snapshot mismatch or host leak");
}
/** 读入独立停算留存的 24 层原始状态，改变源和目标间隙，经正式回载队列逐字节校验。 */
void Layout(const std::string &name) {
    constexpr size_t guard = 4096, count = 48, unit = 65536, bytes = 24*17*unit;
    auto file = std::getenv("WEAVEINFER_TEST_STATE");
    Check(file && *file, "missing state input");
    std::ifstream input(file, std::ios::binary);
    std::vector<uint8_t> raw(bytes);
    input.read(reinterpret_cast<char*>(raw.data()), raw.size());
    Check(input && input.peek() == std::ifstream::traits_type::eof(), "wrong input length");
    size_t hostGap = name.at(7) == '1' ? guard : 0;
    size_t deviceGap = name.at(8) == '1' ? guard : 0;
    backend = name.substr(name.rfind('_')+1);
    size_t hostSize = bytes+guard*2+(count-1)*hostGap;
    size_t deviceSize = bytes+guard*2+(count-1)*deviceGap;
    Cuda(cudaSetDevice(0));
    auto host = hc::Pinned(hostSize);
    std::memset(host.get(), 0x3c, hostSize);
    uint8_t *ptr = nullptr;
    Cuda(cudaMalloc(reinterpret_cast<void**>(&ptr), deviceSize));
    std::shared_ptr<uint8_t> device(ptr, [](uint8_t *p){ cudaFree(p); });
    std::vector<uint8_t> expected(deviceSize, 0xa5), actual(deviceSize);
    Cuda(cudaMemcpy(ptr, expected.data(), deviceSize, cudaMemcpyHostToDevice));
    Cuda(cudaDeviceSynchronize());

    std::vector<hc::Copy> copies;
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        size_t n = (i%2 ? 16 : 1)*unit;
        size_t dst = guard+offset+i*deviceGap, src = guard+offset+i*hostGap;
        std::memcpy(host.get()+src, raw.data()+offset, n);
        std::memcpy(expected.data()+dst, raw.data()+offset, n);
        copies.push_back({ptr+dst, host.get()+src, n, 0});
        offset += n;
    }
    std::vector<uint8_t> source(host.get(), host.get()+hostSize);
    hc::Config config;
    config.enabled = config.metrics = true;
    config.ioBackend = backend;
    config.processBytes = hostSize;
    auto cache = std::make_shared<hc::Cache>(hc::Runtime(config));
    Check(cache->Load(copies)(true), "incomplete reload");
    auto counters = cache->Stats();
    Check(counters["reload_batches"] == 2 && counters["reload_bytes"] == bytes &&
          !counters["reload_retries"] && !counters["reload_failures"], "unexpected reload accounting");
    Cuda(cudaMemcpy(actual.data(), ptr, deviceSize, cudaMemcpyDeviceToHost));
    auto compare = [](const uint8_t *a, const uint8_t *b, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            double delta = std::abs(int(a[i])-int(b[i]));
            errors += delta != 0;
            total += delta;
            maximum = std::max(maximum, delta);
        }
        compared += n;
    };
    compare(actual.data(), expected.data(), deviceSize);
    compare(host.get(), source.data(), hostSize);
    evidence["reload_bytes"] = double(bytes);
    evidence["host_gap"] = int(hostGap);
    evidence["device_gap"] = int(deviceGap);
    Check(paths.size() == 2 && !errors, "payload, guard or path mismatch");
}
} // namespace

hc::Completion TestTransfer(const std::vector<hc::Copy> &copies, bool read, const std::string &choice,
                            std::string *selected) {
    if (copies.size() == 32 || copies.size() == 16) {
        Check(read && choice == backend && copies.size() == (paths.empty() ? 32u : 16u), "unexpected split");
        std::string path;
        auto event = RealTransfer(copies, read, choice, &path);
        paths.emplace_back("H2D/"+path);
        if (selected) *selected = path;
        Check(path == (choice == "auto" ? "direct" : choice), "unexpected layout backend");
        return event;
    }
    Check(copies.size() == layers*2 && choice == backend, "unexpected snapshot transfer");
    for (int i = 0; i < layers*2; ++i)
        Check(copies[i].gpu == 0 && copies[i].bytes == (i%2 ? 512 : 192)*sizeof(float), "component layout");
    if (read) ++reads;
    else ++writes;
    if (read && !injections && fault == "submit") {
        ++injections;
        throw std::runtime_error("injected snapshot submission failure");
    }
    std::string path;
    auto event = RealTransfer(copies, read, choice, &path);
    paths.emplace_back((read ? "H2D/" : "D2H/")+path);
    if (selected) *selected = path;
    Check(path == (choice == "auto" ? (read ? "kernel" : "direct") : choice), "backend fallback");
    return [event, read](bool wait) {
        if (!event(wait)) return false;
        if (read && !injections && fault == "done") {
            ++injections;
            throw std::runtime_error("injected snapshot completion failure");
        }
        return true;
    };
}

int main(int argc, char **argv) {
    if (argc != 3 || std::string(argv[1]) != "snapshots") return 2;
    int code = 0;
    bool layout = std::string(argv[2]).find("layout_") == 0;
    try {
        if (layout) Layout(argv[2]);
        else Run(argv[2]);
    }
    catch (const std::exception &e) {
        evidence["error"] = e.what();
        std::cerr << argv[2] << ": " << e.what() << '\n';
        code = 1;
    }
    evidence["case"] = argv[2];
    evidence["paths"] = paths;
    evidence["verified_bytes"] = double(compared*(layout ? 1 : sizeof(float)));
    evidence["compared_elements"] = double(compared);
    evidence["max_abs_error"] = maximum;
    evidence["mean_abs_error"] = compared ? total/compared : 0;
    evidence["failed_elements"] = double(errors);
    std::cout << Json(evidence).dump() << '\n';
    return code;
}
