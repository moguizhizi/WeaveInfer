#include "fastllm.h"
#include "hicache_store.h"
#include "models/qwen3.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>

using namespace weaveinfer;
namespace {
constexpr int page = 128, dim = 128, components = 4;
constexpr size_t bytes = page * dim * sizeof(uint16_t);

void Ensure(bool ok, const std::string &why) {
    if (!ok) throw std::runtime_error(why);
}

void Cuda(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

/** 借用两层 K/V 页池运行线程模型的正式前缀准入逻辑。用例持有页池，模型先析构。 */
class ThreadProbe final : public Qwen3Model {
public:
    using basellm::ReloadHostPrefix;

    ThreadProbe(const std::vector<PagedCacheManager*> &pools, const std::shared_ptr<hicache::Cache> &cache)
        : managers(pools) {
        block_cnt = components / 2;
        hostCache = cache;
    }

    std::vector<std::pair<int, PagedCacheManager*>> GetPagedKVCacheManagers(int layer, bool key) const override {
        return {{0, managers.at(layer * 2 + !key)}};
    }
private:
    const std::vector<PagedCacheManager*> &managers; // 按 K0、V0、K1、V1 排列，所有权归本次运行。
};

/** 每次同时核对主机槽位与独立预期数据，避免卸载和回载产生的相反错位相互抵消。 */
struct Errors {
    uint64_t count = 0; // 已检查的字节数，包含本次验证的所有访问。
    uint64_t total = 0; // 字节绝对误差之和，用于平均误差。
    uint64_t bad = 0; // 不相等的字节数，内容完整性要求逐字节相等。
    int maximum = 0; // 最大单字节绝对误差。

    void Add(const uint8_t *actual, const uint8_t *expected) {
        for (size_t i = 0; i < bytes; ++i) {
            int d = std::abs(int(actual[i]) - int(expected[i]));
            total += d;
            bad += d != 0;
            maximum = std::max(maximum, d);
        }
        count += bytes;
    }
};

/** 在生产传输流等待的源事件前放置有限时长的门，确保取消前确有未就绪的设备事件。 */
struct Gate {
    std::atomic<bool> release{false}; // 主线程已观测到未完成事件并发出取消时置位。
    std::atomic<bool> expired{false}; // 超时自动解锁，禁止将超时视作取消成功。

    static void CUDART_CB Pause(void *arg) {
        auto &gate = *static_cast<Gate*>(arg);
        auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!gate.release.load()) {
            if (std::chrono::steady_clock::now() > end) {
                gate.expired.store(true);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    ~Gate() {
        release.store(true);
        cudaStreamSynchronize(cudaStreamPerThread);
    }
};

void Run(const std::string &name) {
    const std::set<std::string> plans{"kernel_one", "kernel_scatter", "auto8", "direct_repeat",
        "prompt", "reserve", "cancel", "stale", "retry", "abort", "prefetch", "hole"};
    Ensure(plans.count(name), "unknown page case");
    const int pages = name == "kernel_one" ? 1 : name == "kernel_scatter" ? 9 : name == "auto8" ? 8 : 3;
    const int written = name == "prompt" ? 1 : pages;
    const int expected = name == "hole" ? 1 : written;
    const int rounds = name == "direct_repeat" ? 2 : 1;
    hicache::Config config;
    config.enabled = config.metrics = true;
    config.ioBackend = name == "auto8" ? "auto" : name.find("kernel") == 0 ? "kernel" : "direct";
    config.writeScope = name == "prompt" ? "prompt" : "all";
    config.processBytes = pages * components * bytes;
    int reads = 0, injected = 0;
    bool unready = false;
    Gate gate;
    std::vector<std::string> paths;
    auto submit = [&](const std::vector<hicache::Copy> &copies, bool read,
                      const std::string &backend) -> hicache::Completion {
        if (read) ++reads;
        if (name == "cancel" && read && reads == 1)
            Cuda(cudaLaunchHostFunc(cudaStreamPerThread, Gate::Pause, &gate));
        std::string path;
        auto done = hicache::Transfer(copies, read, backend, &path);
        paths.push_back((read ? "H2D/" : "D2H/") + path + "/" + std::to_string(copies.size()));
        std::string want = backend == "auto" ? (read ? "kernel" : "direct") : backend;
        Ensure(path == want && backend == config.ioBackend, "unexpected transfer " + paths.back());
        if (read && name == "cancel" && reads == 1) unready = !done(false);
        if (read && ((name == "retry" && reads == 2) || (name == "abort" && (reads == 2 || reads == 3)))) {
            ++injected;
            throw std::runtime_error("injected after H2D submission");
        }
        return done;
    };
    auto cache = std::make_shared<hicache::Cache>(hicache::Runtime(config),
                                                  hicache::HostPool::Allocator{}, submit);
    Data desc(DataType::FLOAT16, {1, 0, dim});
    desc.dataDevice = DataDevice::CUDA;
    desc.dataDeviceIds = {0};
    std::unique_ptr<PagedCacheManager> pools[components];
    Data layers[components];
    std::vector<Data*> views;
    std::vector<PagedCacheManager*> managers;
    std::vector<int> tokens(pages * page + 1);
    std::iota(tokens.begin(), tokens.end(), 17);
    const auto keys = hicache::Keys(tokens, 0, tokens.size(), page);
    std::vector<std::vector<uint8_t>> original(components, std::vector<uint8_t>(pages * bytes));
    auto source = [&](int i, int p) { return original[i].data() + p * bytes; };
    auto device = [&](int i, int id) {
        Ensure(id >= 0 && id < pages, "physical page out of bounds");
        return static_cast<uint8_t*>(pools[i]->cudaData) + id * bytes;
    };

    for (int i = 0; i < components; ++i) {
        pools[i].reset(CreatePagedCacheManager(PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, page, pages));
        auto &pool = *pools[i];
        managers.push_back(&pool);
        views.push_back(&layers[i]);
        std::vector<int> ids;
        for (int p = 0; p < pages; ++p) ids.push_back(pool.GetUnusedPageIndex(true));
        if (name == "kernel_scatter") {
            std::sort(ids.begin(), ids.end());
            for (int p = 0; p < pages; ++p) ids[p] = (p * 4 + i) % pages;
        }
        for (int p = 0; p < pages; ++p) {
            auto ptr = source(i, p);
            for (size_t j = 0; j < bytes; ++j) ptr[j] = uint8_t(53 * i + 13 * p + 37 * j);
            Cuda(cudaMemcpy(device(i, ids[p]), ptr, bytes, cudaMemcpyHostToDevice));
        }
        RestorePagedCachePages(layers[i], pool, ids, pages);
        pool.ReleasePageIndices(ids);
        RecordPagedCachePrefix(layers[i], tokens);
    }
    size_t recorded = 0;
    auto writer = cache->Begin();
    hicache::SavePages(cache, writer, views, tokens, 0, page + 7, recorded);
    cache->Drain();
    writer.reset();
    Errors errors;
    std::vector<uint64_t> serials;
    for (int p = 0; p < pages; ++p) {
        auto hit = cache->Lookup(keys[p]);
        Ensure(bool(hit.slot) == (p < written), "wrong write scope");
        if (p >= written) continue;
        serials.push_back(hit.serial);
        Ensure(hit.sizes == std::vector<size_t>(components, bytes), "layout mismatch");
        for (int i = 0; i < components; ++i) errors.Add(hit.slot->Data(i), source(i, p));
    }
    const auto saved = cache->Stats().at("offload_bytes");
    Ensure(saved == written * bytes * components && recorded == size_t(written), "wrong backup size");
    if (name == "hole") {
        // 保留第 1、3 页的引用，让目录只能淘汰第 2 页。
        auto a = cache->Lookup(keys[0]), b = cache->Lookup(keys[2]);
        std::vector<hicache::Part> parts;
        for (int i = 0; i < components; ++i) parts.push_back({device(i, layers[i].pageIndex[1]), bytes, 0});
        cache->Save(hicache::Keys({999}, 0, 1, 1)[0], parts, cache->Begin());
        cache->Drain();
        Ensure(!cache->Lookup(keys[1]).slot && cache->Lookup(keys[2]).slot, "hole not constructed");
    }

    ThreadProbe model(managers, cache);
    auto unbind = [&] {
        for (int i = 0; i < components; ++i) {
            RestorePagedCachePages(layers[i], *pools[i], {}, 0);
            Ensure(pools[i]->FreePageCount() == pages, "GPU page reference leak");
        }
    };
    for (int n = 0; n < rounds; ++n) {
        unbind();
        for (int i = 0; i < components; ++i) {
            std::vector<int> held;
            for (int p = 0; p < pages; ++p) {
                held.push_back(pools[i]->GetUnusedPageIndex(true));
                Cuda(cudaMemset(device(i, held.back()), 0xa5, bytes));
            }
            pools[i]->ReleasePageIndices(held);
        }
        Cuda(cudaDeviceSynchronize());
        Ensure(QueryPagedCachePrefix(views, tokens) == 0, "not fully evicted");
        ResponseContext ctx;
        ctx.currentTokens = tokens;
        ctx.cacheRequest = cache->Begin();
        if (name == "reserve") {
            Ensure(!model.ReloadHostPrefix(&ctx, 64, 1) && cache->Stats()["reload_deferred"] == 1 &&
                   !reads, "reserve did not defer admission");
            for (auto *pool : managers) Ensure(pool->FreePageCount() == pages, "deferred pages leaked");
        }
        if (name == "abort") {
            Ensure(!model.ReloadHostPrefix(&ctx) && injected == 2 && cache->Stats()["reload_aborted"] == 1 &&
                   cache->Stats()["reload_failures"] == 1 && !QueryPagedCachePrefix(views, tokens),
                   "thread did not discard failed target");
            for (auto *pool : managers) Ensure(pool->FreePageCount() == pages, "aborted pages leaked");
        }

        if (name == "cancel" || name == "stale") {
            hicache::Reload abandoned;
            int limit = abandoned.Plan(cache, ctx.cacheRequest, managers, tokens, 0, pages * page);
            Ensure(limit == pages * page, "missing candidate");
            if (name == "cancel") {
                auto stop = [&] {
                    if (!reads) return false;
                    gate.release.store(true);
                    return true;
                };
                Ensure(!abandoned.Start(limit, {}, 0, stop) && unready && !gate.expired.load(), "no pending event");
                abandoned.Cancel();
            } else {
                Ensure(abandoned.Start(limit), "stale start failed");
                cache->Clear();
                Ensure(cache->Stats()["used_bytes"] == saved, "read source released before drain");
            }
            bool rejected = false;
            try { abandoned.Publish(); }
            catch (const std::logic_error &) { rejected = true; }
            Ensure(rejected && !QueryPagedCachePrefix(views, tokens) && !cache->Stats()["reused_tokens"],
                   "abandoned target published");
        }
        if (name == "stale") {
            for (auto *pool : managers) Ensure(pool->FreePageCount() == pages, "stale pages leaked");
            Ensure(!cache->Stats()["used_bytes"], "old CPU page retained");
            break;
        }
        if (name == "cancel") {
            Ensure(reads == 1 && cache->Stats()["reload_bytes"] == bytes * pages, "extra reads after cancel");
            for (auto *pool : managers) Ensure(pool->FreePageCount() == pages, "cancelled pages leaked");
        }

        if (name == "prefetch") {
            auto ahead = model.ReloadHostPrefix(&ctx, 256);
            Ensure(ahead && reads == components && !QueryPagedCachePrefix(views, tokens),
                   "speculative read was published");
            ahead.reset();
            Ensure(!QueryPagedCachePrefix(views, tokens) && !cache->Stats()["reused_tokens"] &&
                   cache->Stats()["reload_batches"] == components, "discarded prefetch became a hit");
            for (auto *pool : managers) Ensure(pool->FreePageCount() == pages, "prefetch pages leaked");
        }
        auto before = cache->Stats();
        const int previous = reads;
        auto active = model.ReloadHostPrefix(&ctx, 128);
        Ensure(active && !QueryPagedCachePrefix(views, tokens), "prefetch was published or missed");
        active->Bind(views);
        std::vector<uint8_t> got(bytes);
        for (int i = 0; i < components; ++i) {
            active->Wait(i);
            Ensure(cache->Stats()["reload_batches"] == before["reload_batches"] + i + 1, "wrong layer progress");
            Ensure(layers[i].pageIndex.size() == size_t(expected), "wrong prefix length");
            for (int p = 0; p < expected; ++p) {
                Cuda(cudaMemcpy(got.data(), device(i, layers[i].pageIndex[p]), bytes, cudaMemcpyDeviceToHost));
                errors.Add(got.data(), source(i, p));
            }
            Ensure(QueryPagedCachePrefix(views, tokens) == 0, "published before completion");
        }
        active->Publish();
        active.reset();
        Ensure(QueryPagedCachePrefix(views, tokens) == expected * page, "published prefix length");
        auto after = cache->Stats();
        Ensure(after["reload_bytes"] - before["reload_bytes"] == expected * bytes * components &&
               after["reused_tokens"] - before["reused_tokens"] == uint64_t(expected * page) &&
               after["offload_bytes"] == before["offload_bytes"], "incorrect physical byte or reuse count");
        Ensure(reads - previous == components + (name == "retry") &&
               (name != "retry" || (injected == 1 && after["reload_retries"] == 1)), "unexpected retries");
        for (int p = 0; p < expected; ++p)
            Ensure(cache->Lookup(keys[p]).serial == serials[p], "CPU source replaced");
    }

    unbind();
    auto stats = cache->Stats();
    cache->Clear();
    Ensure(!cache->Stats()["used_bytes"], "CPU slot leak");
    std::cout << json11::Json(json11::Json::object{
        {"case", name}, {"paths", json11::Json::array(paths.begin(), paths.end())},
        {"verified_bytes", double(errors.count)}, {"max_abs_error", errors.maximum},
        {"mean_abs_error", double(errors.total) / errors.count}, {"failed_elements", double(errors.bad)},
        {"offload_bytes", double(stats["offload_bytes"])}, {"reload_bytes", double(stats["reload_bytes"])},
        {"reused_tokens", double(stats["reused_tokens"])}, {"pending_at_cancel", unready},
        {"injected", injected}, {"pages", pages}, {"components", components}}).dump() << '\n';
    Ensure(!errors.bad, "KV data corruption");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try { Run(argv[1]); }
    catch (const std::exception &e) {
        std::cerr << argv[1] << " " << e.what() << '\n';
        return 1;
    }
    return 0;
}
