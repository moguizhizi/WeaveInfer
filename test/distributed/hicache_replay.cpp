#include "fastllm.h"
#include "hicache_store.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace weaveinfer;
namespace {

/**
 * 在两层独立 K/V 页池中验证卸载、物理覆盖、逐层回载与完整前缀发布。
 * 每个池只有一页，先用不同的字节序列写满，再强制回收并覆盖所有原地址。
 * @param policy 三种正式写入策略之一。
 * @param backend 显式指定的正式搬运后端或自动选择。
 */
void Roundtrip(const std::string &policy, const std::string &backend) {
    constexpr int page = 128, dim = 128, components = 4;
    constexpr size_t bytes = page * dim * sizeof(uint16_t);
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
    config.processBytes = components * bytes;
    auto cache = std::make_shared<hicache::Cache>(hicache::Runtime(config));
    Data desc(DataType::FLOAT16, {1, 0, dim});
    desc.dataDevice = DataDevice::CUDA;
    desc.dataDeviceIds = {device};
    std::unique_ptr<PagedCacheManager> pools[components];
    Data layers[components];
    std::vector<Data*> views;
    std::vector<PagedCacheManager*> managers;
    std::vector<std::vector<uint8_t>> expected(components, std::vector<uint8_t>(bytes));
    std::vector<int> tokens(page+1, 17);
    for (int i = 0; i < components; ++i) {
        pools[i].reset(CreatePagedCacheManager(PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE,
                                               desc, page, 1));
        auto &pool = *pools[i];
        views.push_back(&layers[i]);
        managers.push_back(&pool);
        for (size_t j = 0; j < bytes; ++j) expected[i][j] = uint8_t(i * 47 + j * 29);
        int id = pool.GetUnusedPageIndex(true);
        RestorePagedCachePages(layers[i], pool, {id}, 1);
        pool.ReleasePageIndex(id);
        check(cudaMemcpy(pool.cudaData, expected[i].data(), bytes, cudaMemcpyHostToDevice));
        RecordPagedCachePrefix(layers[i], tokens);
    }

    const int visits = policy == "write_through_selective" ? 2 : 1;
    for (int n = 0; n < visits; ++n) {
        auto request = cache->Begin();
        size_t saved = 0;
        hicache::SavePages(cache, request, views, tokens, 0, tokens.size(), saved);
        cache->Drain();
        bool shouldWrite = n + 1 == visits && policy != "write_back";
        if (cache->Stats()["offload_bytes"] != (shouldWrite ? components * bytes : 0))
            throw std::runtime_error("incorrect write trigger");
    }
    for (int i = 0; i < components; ++i) {
        auto &pool = *pools[i];
        RestorePagedCachePages(layers[i], pool, {}, 0);
        int id = pool.GetUnusedPageIndex(true);
        check(cudaMemset(pool.cudaData, 0xa5, bytes));
        pool.ReleasePageIndex(id);
    }
    check(cudaDeviceSynchronize());
    if (QueryPagedCachePrefix(views, tokens, 0) || cache->Stats()["offload_bytes"] != components * bytes)
        throw std::runtime_error("GPU eviction or CPU backup not exercised");

    uint64_t errors = 0, total = 0;
    int maximum = 0;
    {
        auto request = cache->Begin();
        hicache::Reload reload;
        int length = reload.Plan(cache, request, managers, tokens, 0, page);
        if (length != page) throw std::runtime_error("CPU prefix missing after eviction");
        reload.Start(length);
        reload.Bind(views);
        for (int i = 0; i < components; ++i) {
            reload.Wait(i);
            std::vector<uint8_t> got(bytes);
            check(cudaMemcpy(got.data(), pools[i]->cudaData, bytes, cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < bytes; ++j) {
                int delta = std::abs(int(got[j]) - int(expected[i][j]));
                total += delta;
                errors += delta != 0;
                maximum = std::max(maximum, delta);
            }
            if (QueryPagedCachePrefix(views, tokens, 0)) throw std::runtime_error("early publication");
        }
        reload.Publish();
    }
    if (QueryPagedCachePrefix(views, tokens, 0) != page || cache->Stats()["reload_bytes"] != components * bytes)
        throw std::runtime_error("incomplete reload");
    for (int i = 0; i < components; ++i) {
        RestorePagedCachePages(layers[i], *pools[i], {}, 0);
        if (pools[i]->FreePageCount() != 1) throw std::runtime_error("GPU reference leak");
    }
    cache->Clear();
    if (cache->Stats()["used_bytes"]) throw std::runtime_error("CPU reference leak");
    std::cout << json11::Json(json11::Json::object{
        {"gpu", props.name}, {"cuda", version}, {"verified_bytes", double(bytes * components)},
        {"failed_elements", double(errors)}, {"max_abs_error", maximum},
        {"mean_abs_error", double(total) / (bytes * components)}}).dump() << '\n';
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
