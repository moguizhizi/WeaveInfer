#include "fastllm.h"
#include "hicache_store.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <set>
#include <stdexcept>

using namespace weaveinfer;
namespace {

/**
 * 用五次单分量真实回载的主机跨度构造可重复的计算成本比，走正式标定和候选选择。
 * 每页有四个等大分量。整页计算时间分别设为整页传输时间的两倍或四分之一。
 * 这些输入只验证决策边界，不能用于报告模型性能。
 * @param cache 本用例的独立缓存，已完成 CPU 备份。
 * @param tokens 固定的完整输入序列。
 * @param target 已经独占且即将被覆盖的 GPU 页。
 * @param device 该目标页的设备编号。
 * @param page 每页 Token 数。
 * @param decision 目标场景，未设置强制决策开关。
 */
void Calibrate(const std::shared_ptr<hicache::Cache> &cache, const std::vector<int> &tokens,
               uint8_t *target, int device, int page, const std::string &decision) {
    auto hit = cache->Lookup(hicache::Keys(tokens, 0, page, page).at(0));
    if (!hit.slot || hit.sizes.size() != 4) throw std::runtime_error("missing calibration page");
    uint64_t previous = 0;
    for (int i = 0; i < 5; ++i) {
        auto done = cache->Load({{target, hit.slot->Data(0), hit.sizes[0], device}});
        if (!done(true)) throw std::runtime_error("calibration not complete");
        auto span = cache->Stats().at("reload_span_ns");
        if (span <= previous) throw std::runtime_error("missing interval sample");
        const double ms = (span - previous) / 1e6;
        cache->Observe(page, decision == "full" ? 8 * ms : ms);
        previous = span;
    }
    const auto cost = cache->Estimate();
    if (!(cost.bytesPerMs > 0 && cost.tokensPerMs > 0) || cost.pending)
        throw std::runtime_error("decision would use uncalibrated fallback");
}

/**
 * 在两层独立 K/V 页池中验证卸载、物理覆盖、逐层回载与完整前缀发布。
 * 普通用例覆盖一页。动态用例保留首个 GPU 页，覆盖后三页并验证未选择区域仍为覆盖值。
 * @param policy 三种正式写入策略之一。
 * @param backend 显式指定的正式搬运后端或自动选择。
 * @param decision 空值为普通往返，其他值为 full、partial 或 recompute。
 */
void Roundtrip(const std::string &policy, const std::string &backend, const std::string &decision = {}) {
    constexpr int page = 128, dim = 128, components = 4;
    constexpr size_t bytes = page * dim * sizeof(uint16_t);
    const bool dynamic = !decision.empty();
    const int pages = dynamic ? 4 : 1, base = dynamic ? 1 : 0;
    const int extra = !dynamic ? 1 : decision == "full" ? 3 : decision == "partial" ? 2 : 0;
    // 9 页计算可覆盖 2.25 页传输，部分候选向下对齐至两页。
    const int concurrent = decision == "partial" ? 9 * page : 0;
    auto check = [](cudaError_t result) {
        if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
    };
    int device = 0, version = 0;
    cudaDeviceProp props{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&props, device));
    check(cudaRuntimeGetVersion(&version));

    hicache::Config config;
    config.enabled = config.metrics = true;
    config.writePolicy = policy;
    config.ioBackend = backend;
    config.processBytes = pages * components * bytes;
    auto cache = std::make_shared<hicache::Cache>(hicache::Runtime(config));
    Data desc(DataType::FLOAT16, {1, 0, dim});
    desc.dataDevice = DataDevice::CUDA;
    desc.dataDeviceIds = {device};
    std::unique_ptr<PagedCacheManager> pools[components];
    Data layers[components];
    std::vector<Data*> views;
    std::vector<PagedCacheManager*> managers;
    std::vector<std::vector<uint8_t>> expected(components, std::vector<uint8_t>(pages * bytes));
    std::vector<int> tokens(pages * page + 1, 17);
    for (int i = 0; i < components; ++i) {
        pools[i].reset(CreatePagedCacheManager(PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE,
                                               desc, page, pages));
        auto &pool = *pools[i];
        views.push_back(&layers[i]);
        managers.push_back(&pool);
        std::vector<int> ids;
        for (int p = 0; p < pages; ++p) {
            ids.push_back(pool.GetUnusedPageIndex(true));
            auto data = expected[i].data() + p * bytes;
            for (size_t j = 0; j < bytes; ++j) data[j] = uint8_t(i * 47 + p * 31 + j * 29);
            check(cudaMemcpy(static_cast<uint8_t*>(pool.cudaData) + ids.back() * bytes, data,
                             bytes, cudaMemcpyHostToDevice));
        }
        RestorePagedCachePages(layers[i], pool, ids, pages);
        pool.ReleasePageIndices(ids);
        RecordPagedCachePrefix(layers[i], tokens);
    }

    const int visits = policy == "write_through_selective" ? 2 : 1;
    for (int n = 0; n < visits; ++n) {
        auto request = cache->Begin();
        size_t saved = 0;
        hicache::SavePages(cache, request, views, tokens, 0, tokens.size(), saved);
        cache->Drain();
        bool shouldWrite = n + 1 == visits && policy != "write_back";
        if (cache->Stats()["offload_bytes"] != (shouldWrite ? pages * components * bytes : 0))
            throw std::runtime_error("incorrect write trigger");
    }
    for (int i = 0; i < components; ++i) {
        auto &pool = *pools[i];
        RestorePagedCachePages(layers[i], pool, {}, 0);
        std::vector<int> overwritten;
        for (int p = base; p < pages; ++p) {
            int id = pool.GetUnusedPageIndex(true);
            overwritten.push_back(id);
            auto ptr = static_cast<uint8_t*>(pool.cudaData) + id * bytes;
            if (dynamic && i == 0 && p == base) Calibrate(cache, tokens, ptr, device, page, decision);
            check(cudaMemset(ptr, 0xa5, bytes));
        }
        pool.ReleasePageIndices(overwritten);
        if (base) {
            std::vector<int> keep;
            pool.Query(tokens, keep, 0);
            if (keep.size() != size_t(base)) throw std::runtime_error("GPU base page lost");
            RestorePagedCachePages(layers[i], pool, keep, base);
        }
    }
    check(cudaDeviceSynchronize());
    if (QueryPagedCachePrefix(views, tokens, 0) != base * page ||
        cache->Stats()["offload_bytes"] != pages * components * bytes)
        throw std::runtime_error("GPU eviction or CPU backup not exercised");

    auto before = cache->Stats();
    uint64_t errors = 0, total = 0;
    int maximum = 0;
    {
        auto request = cache->Begin();
        hicache::Reload reload;
        int length = reload.Plan(cache, request, managers, tokens, 0, pages * page, concurrent);
        if (length != (base + extra) * page)
            throw std::runtime_error("unexpected recovery boundary: " + std::to_string(length));
        if (extra) {
            reload.Start(length);
            reload.Bind(views);
        }
        for (int i = 0; i < components; ++i) {
            reload.Wait(i);
            std::vector<uint8_t> got(pages * bytes), want(pages * bytes, 0xa5);
            if (layers[i].pageIndex.size() != size_t(base + extra)) throw std::runtime_error("bad binding");
            std::set<int> bound;
            for (int p = 0; p < base + extra; ++p) {
                const int id = layers[i].pageIndex[p];
                if (id < 0 || id >= pages || !bound.insert(id).second)
                    throw std::runtime_error("invalid or duplicate bound page");
                std::copy_n(expected[i].data() + p * bytes, bytes, want.data() + id * bytes);
            }
            check(cudaMemcpy(got.data(), pools[i]->cudaData, got.size(), cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < got.size(); ++j) {
                int delta = std::abs(int(got[j]) - int(want[j]));
                total += delta;
                errors += delta != 0;
                maximum = std::max(maximum, delta);
            }
            if (QueryPagedCachePrefix(views, tokens, 0) != base * page) throw std::runtime_error("early publication");
        }
        reload.Publish();
    }
    auto after = cache->Stats();
    const auto loaded = after["reload_bytes"] - before["reload_bytes"];
    const auto restored = QueryPagedCachePrefix(views, tokens, 0);
    if (restored != (base + extra) * page || loaded != extra * components * bytes ||
        after["matched_tokens"] != uint64_t((pages - base) * page) ||
        after["reused_tokens"] != uint64_t(extra * page) ||
        after["calibrated_choices"] != uint64_t(dynamic) || after["fallback_choices"] != uint64_t(!dynamic) ||
        after["decisions_" + (dynamic ? decision : std::string("full"))] != 1 ||
        after["reload_samples"] - before["reload_samples"] != uint64_t(extra > 0))
        throw std::runtime_error("wrong decision, bytes, published boundary or sample count");
    for (int i = 0; i < components; ++i) {
        RestorePagedCachePages(layers[i], *pools[i], {}, 0);
        if (pools[i]->FreePageCount() != pages) throw std::runtime_error("GPU reference leak");
    }
    cache->Clear();
    if (cache->Stats()["used_bytes"]) throw std::runtime_error("CPU reference leak");
    std::cout << json11::Json(json11::Json::object{
        {"gpu", props.name}, {"cuda", version}, {"verified_bytes", double(pages * bytes * components)},
        {"decision", dynamic ? decision : std::string("full")}, {"restored_tokens", restored},
        {"calibrated_choices", double(after["calibrated_choices"])},
        {"fallback_choices", double(after["fallback_choices"])},
        {"matched_tokens", double(after["matched_tokens"])}, {"reused_tokens", double(after["reused_tokens"])},
        {"reload_bytes", double(loaded)}, {"concurrent_tokens", concurrent},
        {"failed_elements", double(errors)}, {"max_abs_error", maximum},
        {"mean_abs_error", double(total) / (pages * bytes * components)}}).dump() << '\n';
    if (errors) throw std::runtime_error("roundtrip data mismatch");
}

/** 读取固定顺序的 Prompt 页标识，在真实 GPU 页池上回放，未命中页从预制设备数据填入。 */
void Replay(const std::string &policy, const std::string &eviction, int gpuPages, int cpuPages, int heads) {
    using Clock = std::chrono::steady_clock;
    constexpr int page = 128, dim = 128;
    const size_t bytes = size_t(page) * dim * heads * 2;
    if (heads < 1 || heads > 64 || gpuPages <= 0 || cpuPages <= 0) throw std::invalid_argument("shape");
    std::vector<std::vector<int>> inputs;
    int n, id;
    while (std::cin >> n) {
        if (n <= 0 || n > gpuPages) throw std::invalid_argument("trace exceeds pool");
        inputs.emplace_back();
        for (int p = 0; p < n; ++p) {
            if (!(std::cin >> id)) throw std::invalid_argument("incomplete trace");
            inputs.back().insert(inputs.back().end(), page, id);
        }
        inputs.back().push_back(0);
    }
    if (inputs.empty()) throw std::invalid_argument("empty trace");

    auto check = [](cudaError_t e) {
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    };
    int device = 0, version = 0;
    cudaDeviceProp props{};
    check(cudaGetDevice(&device));
    check(cudaGetDeviceProperties(&props, device));
    check(cudaRuntimeGetVersion(&version));
    hicache::Config config;
    config.enabled = policy != "off";
    config.metrics = true;
    config.writePolicy = policy;
    config.ioBackend = "direct";
    config.evictionPolicy = eviction;
    config.processBytes = cpuPages * bytes * 2;
    Data desc(DataType::FLOAT16, {heads, 0, dim});
    desc.dataDevice = DataDevice::CUDA;
    desc.dataDeviceIds = {device};
    json11::Json::array samples, metrics;

    for (int repeat = -1; repeat < 5; ++repeat) {
        auto cache = std::make_shared<hicache::Cache>(hicache::Runtime(config));
        std::unique_ptr<PagedCacheManager> pools[2];
        Data layers[2];
        std::vector<Data*> views;
        std::vector<PagedCacheManager*> managers;
        for (int i = 0; i < 2; ++i) {
            pools[i].reset(CreatePagedCacheManager(PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE,
                                                   desc, page, gpuPages));
            check(cudaMemset(pools[i]->cudaData, 0x35 + i, gpuPages * bytes));
            RestorePagedCachePages(layers[i], *pools[i], {}, 0);
            views.push_back(&layers[i]);
            managers.push_back(pools[i].get());
        }
        check(cudaDeviceSynchronize());
        uint64_t computed = 0, gpu = 0;
        auto begin = Clock::now();
        for (auto &tokens : inputs) {
            auto request = config.enabled ? cache->Begin() : nullptr;
            int local = QueryPagedCachePrefix(views, tokens, 0);
            gpu += local;
            int restored = local;
            hicache::Reload load;
            if (request) {
                restored = std::max(local, load.Plan(cache, request, managers, tokens, 0, int(tokens.size()-1)));
                if (restored > local) {
                    load.Start(restored);
                    load.Publish();
                }
            }
            computed += tokens.size() - 1 - restored;
            for (int i = 0; i < 2; ++i) {
                std::vector<int> ids;
                pools[i]->Query(tokens, ids);
                if (int(ids.size()) < restored / page) throw std::runtime_error("missing restored prefix");
                RestorePagedCachePages(layers[i], *pools[i], ids, restored / page);
                while (layers[i].pageIndex.size() < tokens.size() / page)
                    layers[i].pageIndex.push_back(pools[i]->GetUnusedPageIndex(true));
                layers[i].lastPageLen = page;
                layers[i].Resize({heads, int(tokens.size() - 1), dim});
                RecordPagedCachePrefix(layers[i], tokens);
            }
            size_t recorded = 0;
            if (request) hicache::SavePages(cache, request, views, tokens, 0, tokens.size(), recorded);
            for (int i = 0; i < 2; ++i) RestorePagedCachePages(layers[i], *pools[i], {}, 0);
        }
        cache->Drain();
        check(cudaDeviceSynchronize());
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
        if (repeat < 0) continue;

        json11::Json::object stats;
        for (auto &item : cache->Stats()) stats[item.first] = double(item.second);
        stats["computed_tokens"] = double(computed);
        stats["gpu_tokens"] = double(gpu);
        stats["gpu_evictions"] = double(pools[0]->evictedPages);
        metrics.emplace_back(stats);
        samples.emplace_back(ms);
    }
    std::cout << json11::Json(json11::Json::object{
        {"gpu", props.name}, {"cuda", version}, {"architecture", props.major * 10 + props.minor},
        {"metrics", metrics}, {"samples", samples}}).dump() << '\n';
}
} // namespace

int main(int argc, char **argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "decision") {
            const std::string choice = argv[2];
            if (choice != "full" && choice != "partial" && choice != "recompute") return 2;
            Roundtrip("write_through", "direct", choice);
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "roundtrip") {
            Roundtrip(argv[2], argv[3]);
            return 0;
        }
        if (argc != 6) return 2;
        Replay(argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]));
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
