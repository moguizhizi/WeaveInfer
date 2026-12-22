#include "fastllm.h"
#include "hicache_store.h"
#include "models/qwen3.h"
#include "json11.hpp"
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace {
using namespace weaveinfer;
namespace hc = weaveinfer::hicache;
using Json = json11::Json;
using Bytes = std::vector<uint8_t>;
constexpr int page = 128, width = 128, parts = 8, pages = 4;
constexpr size_t bytes = page * width * sizeof(uint16_t);
Json::object report;
Json::array paths;

void Check(bool condition, const std::string &reason) {
    if (!condition) throw std::runtime_error(reason);
}

void Cuda(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}

/** 累加每个用例的真实访问字节和内容差异，退出前统一发布。 */
struct ByteChecks {
    uint64_t count = 0; // 对照字节数，包含哨兵。
    uint64_t sum = 0; // 绝对差之和，供平均误差使用。
    uint64_t bad = 0; // 非零差异字节数。
    int maximum = 0; // 最大字节差。

    void Compare(const uint8_t *got, const uint8_t *expected, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            int d = std::abs(int(got[i]) - int(expected[i]));
            bad += d != 0;
            sum += d;
            maximum = std::max(maximum, d);
        }
        count += n;
    }
} checks;

void ConfigCase() {
    std::string text;
    std::getline(std::cin, text);
    const auto cfg = hc::ParseConfig(text, 2);
    report["config"] = Json::object{{"enabled", cfg.enabled}, {"mode", cfg.hostMode},
        {"layout", cfg.layout}, {"backend", cfg.ioBackend}, {"policy", cfg.evictionPolicy},
        {"scope", cfg.writeScope}, {"capacity", double(cfg.processBytes)}};
}

/** 使用独立的锁页缓冲及显存，前后各保留整页，验证内核分块、尾部和 Auto 分界。 */
void Transport(const std::string &name) {
    if (name == "kernel_refuse_host") {
        uint8_t src = 31, dst = 0;
        try { hc::Transfer({{&src, &dst, 1, -1}}, false, "kernel"); }
        catch (const std::runtime_error &e) {
            report["observed_error"] = e.what();
            Check(std::string(e.what()).find("requires GPU") != std::string::npos, "wrong kernel rejection");
            const uint8_t zero = 0;
            checks.Compare(&dst, &zero, 1);
            return;
        }
        throw std::runtime_error("kernel silently accepted a host copy");
    }
    const bool kernel = name == "kernel_contiguous" || name == "kernel_tile65";
    const int count = name == "kernel_tile65" ? 65 : name == "auto7" ? 7 : 8;
    const size_t stride = name == "auto_large" ? 65552 : name == "auto_limit" ? 65536 :
                          name == "kernel_tile65" ? 4099 : bytes;
    const size_t offset = stride + (name == "auto_unaligned");
    const size_t size = (count+2) * stride;
    const std::string backend = kernel ? "kernel" : "auto";
    const std::string expected = kernel || name == "auto_limit" ? "kernel" : "direct";
    report["sections"] = count;
    report["stride"] = double(stride);
    Bytes src(size), cpu(size, 0x52), gpu(size, 0xb7), got(size);
    for (size_t i = 0; i < size; ++i) src[i] = uint8_t(i*73 + i/stride*17 + 23);
    auto host = hc::Pinned(size);
    std::memcpy(host.get(), cpu.data(), size);
    void *raw = nullptr;
    Cuda(cudaMalloc(&raw, size));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> dev(static_cast<uint8_t*>(raw), cudaFree);
    Cuda(cudaMemcpy(raw, src.data(), size, cudaMemcpyHostToDevice));
    std::vector<hc::Copy> copies;
    for (int i = 0; i < count; ++i) {
        size_t pos = offset + i*stride;
        copies.push_back({dev.get()+pos, host.get()+pos, stride, 0});
    }

    std::string path;
    Check(hc::Transfer(copies, false, backend, &path)(true), "D2H not complete");
    paths.push_back("D2H/" + path);
    Check(path == (kernel ? "kernel" : "direct"), "D2H fallback");
    std::copy_n(src.data()+offset, count*stride, cpu.data()+offset);
    checks.Compare(host.get(), cpu.data(), size);
    Cuda(cudaMemcpy(raw, gpu.data(), size, cudaMemcpyHostToDevice));
    Check(hc::Transfer(copies, true, backend, &path)(true), "H2D not complete");
    paths.push_back("H2D/" + path);
    Check(path == expected, "H2D fallback");
    std::copy_n(src.data()+offset, count*stride, gpu.data()+offset);
    Cuda(cudaMemcpy(got.data(), raw, size, cudaMemcpyDeviceToHost));
    checks.Compare(got.data(), gpu.data(), size);
}

/** 由测试线程控制的 CUDA 源事件。等待超时必须判失败，析构前唤醒并等待回调退出。 */
struct Gate {
    std::atomic<bool> open{false}; // 测试线程完成未就绪状态核对后置位。
    std::atomic<bool> expired{false}; // 回调在五秒内未收到释放信号时置位。
    static void CUDART_CB Pause(void *ptr) {
        auto &g = *static_cast<Gate*>(ptr);
        auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!g.open.load()) {
            if (std::chrono::steady_clock::now() > end) {
                g.expired.store(true);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    ~Gate() {
        open.store(true);
        cudaStreamSynchronize(cudaStreamPerThread);
    }
};

/** 两个只读访问者共享一个真实传输。最后一个引用释放时必须等待未就绪事件。 */
void LastReader() {
    hc::Config cfg;
    cfg.enabled = cfg.metrics = true;
    cfg.processBytes = bytes;
    auto submit = [](const std::vector<hc::Copy> &copies, bool read, const std::string &backend) {
        std::string path;
        auto result = hc::Transfer(copies, read, backend, &path);
        paths.push_back("H2D/" + path + "/" + std::to_string(copies.size()));
        Check(read && path == "direct" && copies.size() == 1, "unexpected shared transfer");
        return result;
    };
    auto cache = std::make_shared<hc::Cache>(hc::Runtime(cfg), hc::HostPool::Allocator{}, submit);
    auto src = hc::Pinned(bytes);
    for (size_t j = 0; j < bytes; ++j) src.get()[j] = uint8_t(j*17);
    void *raw = nullptr;
    Cuda(cudaMalloc(&raw, bytes));
    std::unique_ptr<uint8_t, decltype(&cudaFree)> dst(static_cast<uint8_t*>(raw), cudaFree);
    Gate gate;
    Cuda(cudaLaunchHostFunc(cudaStreamPerThread, Gate::Pause, &gate));
    const std::vector<hc::Copy> chunk{{dst.get(), src.get(), bytes, 0}};
    auto a = cache->Load(chunk, true), b = cache->Load(chunk, true);
    a = {};
    Check(!b(false) && !gate.expired && cache->Stats()["shared_reloads"] == 1, "first reader drained shared transfer");
    std::atomic<bool> released{false};
    std::thread unlock([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        released.store(true);
        gate.open.store(true);
    });
    b = {};
    bool waited = released.load();
    unlock.join();
    auto m = cache->Stats();
    Check(waited && !gate.expired && m["reload_batches"] == 1 && m["reload_bytes"] == bytes, "last reader released early");
    Bytes got(bytes);
    Cuda(cudaMemcpy(got.data(), raw, bytes, cudaMemcpyDeviceToHost));
    checks.Compare(got.data(), src.get(), bytes);
    report["shared_reloads"] = int(m["shared_reloads"]);
    report["reload_bytes"] = double(m["reload_bytes"]);
}

/** 复用正式线程模型的准入与异常回退。页池由本例持有并在模型退出后销毁。 */
class Probe final : public Qwen3Model {
    const std::vector<PagedCacheManager*> &pools; // 四层 K/V 交错排列，借用本例的八个物理池。
public:
    using basellm::ReloadHostPrefix;
    Probe(const std::vector<PagedCacheManager*> &storage, const std::shared_ptr<hc::Cache> &cache)
        : pools(storage) {
        hostCache = cache;
        block_cnt = parts/2;
    }
    std::vector<std::pair<int, PagedCacheManager*>> GetPagedKVCacheManagers(int layer, bool key) const override {
        return {{0, pools.at(2*layer + !key)}};
    }
};

/** 实际覆盖 GPU 后缀，重新匹配与绑定，逐分量核对新页和保留的旧前缀。
 * @param name 唯一的场景名，故障只注入指定传输，其余均使用正常的 CUDA 事件。
 */
void Revisit(const std::string &name) {
    const bool back = name == "reclaim_writeback";
    const bool delay = name == "prefetch_pending" || name == "delay_v3";
    int reads = 0;
    Gate gate;
    hc::Completion delayed;
    hc::Config cfg;
    cfg.enabled = cfg.metrics = true;
    cfg.processBytes = pages * parts * bytes;
    cfg.writeScope = "all";
    cfg.ioBackend = "direct";
    if (back) cfg.writePolicy = "write_back";
    auto submit = [&](const std::vector<hc::Copy> &copies, bool read, const std::string &backend) {
        if (read) ++reads;
        const bool block = read && delay && reads == (name == "delay_v3" ? 6 : 2);
        if (block) Cuda(cudaLaunchHostFunc(cudaStreamPerThread, Gate::Pause, &gate));
        std::string path;
        auto event = hc::Transfer(copies, read, backend, &path);
        paths.push_back((read ? "H2D/" : "D2H/") + path + "/" + std::to_string(copies.size()));
        Check(path == "direct", "unexpected fallback");
        if (block) delayed = event;
        if (read && name == "failure_suffix" && (reads == 2 || reads == 3))
            throw std::runtime_error("injected failure on suffix V0");
        return event;
    };
    auto cache = std::make_shared<hc::Cache>(hc::Runtime(cfg), hc::HostPool::Allocator{}, submit);
    Data shape(DataType::FLOAT16, {1, 0, width});
    shape.dataDevice = DataDevice::CUDA;
    shape.dataDeviceIds = {0};
    std::vector<int> tokens(pages*page+1);
    std::iota(tokens.begin(), tokens.end(), 500);
    const auto keys = hc::Keys(tokens, 0, tokens.size(), page);
    std::unique_ptr<PagedCacheManager> owners[parts];
    Data layers[parts];
    std::vector<Data*> views;
    std::vector<PagedCacheManager*> pools;
    Bytes reference(pages*parts*bytes);
    auto src = [&](int i, int p) { return reference.data() + (i*pages+p)*bytes; };
    auto gpu = [&](int i, int id) {
        Check(id >= 0 && id < pages, "bad physical page");
        return static_cast<uint8_t*>(pools[i]->cudaData) + id*bytes;
    };
    for (int i = 0; i < parts; ++i) {
        owners[i].reset(CreatePagedCacheManager(PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE,
                                                shape, page, pages));
        pools.push_back(owners[i].get());
        views.push_back(&layers[i]);
        std::vector<int> ids;
        for (int p = 0; p < pages; ++p) {
            ids.push_back(pools[i]->GetUnusedPageIndex(true));
            for (size_t j = 0; j < bytes; ++j) src(i,p)[j] = uint8_t(i*37 + p*23 + j*11);
            Cuda(cudaMemcpy(gpu(i, ids.back()), src(i,p), bytes, cudaMemcpyHostToDevice));
        }
        RestorePagedCachePages(layers[i], *pools[i], ids, pages);
        pools[i]->ReleasePageIndices(ids);
        RecordPagedCachePrefix(layers[i], tokens);
    }
    size_t recorded = 0;
    auto writer = cache->Begin();
    hc::SavePages(cache, writer, views, tokens, 0, tokens.size(), recorded);
    writer.reset();
    cache->Drain();
    Check(cache->Stats()["offload_objects"] == (back ? 0 : pages), "wrong initial backup count");
    auto unbind = [&] {
        for (int i = 0; i < parts; ++i) {
            RestorePagedCachePages(layers[i], *pools[i], {}, 0);
            Check(pools[i]->FreePageCount() == pages, "leaked page after release");
        }
    };
    unbind();
    int base = 2;
    auto displace = [&](int n) {
        for (int i = 0; i < parts; ++i) {
            std::vector<int> ids;
            for (int j = 0; j < n; ++j) {
                ids.push_back(pools[i]->GetUnusedPageIndex(true));
                Cuda(cudaMemset(gpu(i, ids.back()), 0xa7, bytes));
            }
            pools[i]->ReleasePageIndices(ids);
        }
        Cuda(cudaDeviceSynchronize());
        Check(QueryPagedCachePrefix(views, tokens) == (pages-n)*page, "wrong resident length");
    };
    displace(pages-base);
    if (back) {
        cache->Drain();
        Check(cache->Stats()["urgent_batches"] == 2 && cache->Stats()["offload_objects"] == 2,
              "eviction failed to force writeback");
    }
    for (int p = base; p < pages; ++p) {
        auto h = cache->Lookup(keys[p]);
        Check(bool(h.slot), "CPU suffix missing");
        for (int i = 0; i < parts; ++i) checks.Compare(h.slot->Data(i), src(i,p), bytes);
    }

    Probe model(pools, cache);
    ResponseContext ctx;
    ctx.currentTokens = tokens;
    ctx.cacheRequest = cache->Begin();
    if (name == "preempt_gpu") {
        hc::Reload old;
        Check(old.Plan(cache, ctx.cacheRequest, pools, tokens, 0, pages*page) == pages*page, "missing plan");
        displace(3);
        base = 1;
        bool rejected = false;
        try { old.Start(pages*page); }
        catch (const std::length_error &) { rejected = true; }
        Check(rejected && !reads, "accepted changed GPU prefix");
    } else if (name == "evict_while_deferred") {
        Check(!model.ReloadHostPrefix(&ctx, 256, 1) && cache->Stats()["reload_deferred"] == 1 && !reads,
              "reserve failed");
        for (auto *pool : pools) Check(pool->FreePageCount() == pages, "reserve leaked pages");
        {
            auto a = cache->Lookup(keys[0]), b = cache->Lookup(keys[1]), c = cache->Lookup(keys[3]);
            std::vector<hc::Part> data;
            for (int i = 0; i < parts; ++i) data.push_back({gpu(i, 0), bytes, 0});
            cache->Save(hc::Keys({1},0,1,1).front(), data, cache->Begin());
            cache->Drain();
        }
        Check(!cache->Lookup(keys[2]).slot && cache->Lookup(keys[3]).slot, "candidate not evicted");
        hc::Reload fresh;
        int n = fresh.Plan(cache, ctx.cacheRequest, pools, tokens, 0, pages*page);
        Check(n == base*page && fresh.Start(n) && !reads, "reused stale candidate");
        report["restored_tokens"] = n;
        for (auto *pool : pools) Check(pool->FreePageCount() == pages, "stale plan leaked pages");
        return;
    } else if (name == "cancel_with_prefix") {
        hc::Reload load;
        int n = load.Plan(cache, ctx.cacheRequest, pools, tokens, 0, pages*page);
        Check(n == pages*page && !load.Start(n, {}, 0, [&] { return reads == 1; }), "missed cancellation");
        for (auto *pool : pools) Check(!pool->FreePageCount(), "unprotected target or prefix");
        load.Cancel();
        Check(reads == 1 && !cache->Stats()["reused_tokens"], "cancelled reuse");
    } else if (name == "failure_suffix") {
        Check(!model.ReloadHostPrefix(&ctx) && reads == 3 && cache->Stats()["reload_aborted"] == 1 &&
              cache->Stats()["reload_failures"] == 1, "suffix retry not exhausted");
    }
    for (auto *pool : pools) Check(pool->FreePageCount() == pages, "stale reservation");
    Check(QueryPagedCachePrefix(views, tokens) == base*page, "GPU prefix lost");

    // 先入队当前批的一段实际回载，再阻塞下一批预取的源事件。两者共用模型的回载队列。
    std::shared_ptr<uint8_t> input;
    std::unique_ptr<uint8_t, decltype(&cudaFree)> target(nullptr, cudaFree);
    hc::Completion current;
    if (name == "prefetch_pending") {
        input = hc::Pinned(bytes);
        std::memcpy(input.get(), src(0, 0), bytes);
        void *raw = nullptr;
        Cuda(cudaMalloc(&raw, bytes));
        target.reset(static_cast<uint8_t*>(raw));
        current = cache->Load({{target.get(), input.get(), bytes, 0}}, true);
    }

    auto before = cache->Stats();
    auto previous = reads;
    auto load = model.ReloadHostPrefix(&ctx, 256);
    Check(load && reads-previous == parts, "prefetch failed");
    if (name == "prefetch_ready") Cuda(cudaDeviceSynchronize());
    if (delay) Check(delayed && !delayed(false), "missing incomplete event");
    if (current) {
        Check(current(true) && !gate.expired && !delayed(false), "current read blocked by next prefetch");
        auto done = cache->Stats();
        Check(done["reload_bytes"] == before["reload_bytes"] + bytes &&
              done["reload_batches"] == before["reload_batches"] + 1, "wrong current batch accounting");
        report["current_ready_before_prefetch"] = true;
        before = done;
    }
    load->Bind(views);
    if (name == "prefetch_pending") gate.open.store(true);
    Bytes got(bytes);
    for (int i = 0; i < parts; ++i) {
        if (name == "delay_v3" && i == 5) {
            Check(!delayed(false) && !gate.expired, "earlier layers did not advance");
            gate.open.store(true);
        }
        load->Wait(i);
        Check(cache->Stats()["reload_batches"] == before["reload_batches"]+i+1, "incorrect completion boundary");
        Check(QueryPagedCachePrefix(views, tokens) == base*page, "partial publication");
    }
    Check(!gate.expired && reads == previous+parts, "unnecessary resubmission or timeout");
    if (current) {
        Cuda(cudaMemcpy(got.data(), target.get(), bytes, cudaMemcpyDeviceToHost));
        checks.Compare(got.data(), input.get(), bytes);
    }
    for (int i = 0; i < parts; ++i) {
        Check(layers[i].pageIndex.size() == pages, "bound page count");
        for (int p = 0; p < pages; ++p) {
            Cuda(cudaMemcpy(got.data(), gpu(i, layers[i].pageIndex[p]), bytes, cudaMemcpyDeviceToHost));
            checks.Compare(got.data(), src(i,p), bytes);
        }
    }
    load->Publish();
    load.reset();
    auto after = cache->Stats();
    uint64_t moved = after["reload_bytes"] - before["reload_bytes"];
    Check(QueryPagedCachePrefix(views,tokens) == pages*page && moved == (pages-base)*bytes*parts &&
          after["reused_tokens"] - before["reused_tokens"] == uint64_t((pages-base)*page), "wrong reload range");
    report["reload_bytes"] = double(moved);
    report["restored_tokens"] = pages*page;
    report["reused_tokens"] = (pages-base)*page;
    unbind();
    cache->Clear();
    Check(!cache->Stats()["used_bytes"], "CPU page leak");
}

/** 通过正式写入、查询、复用和请求析构改变 ARC。只读取诊断副本输出的容量和队列计数。 */
void Arc(const std::string &name) {
    hc::Config cfg;
    cfg.enabled = cfg.metrics = true;
    cfg.processBytes = 4;
    cfg.evictionPolicy = "arc";
    cfg.ioBackend = "direct";
    bool hold = false, fail = false;
    uint8_t data[32];
    std::iota(data, data+32, 20);
    auto submit = [&](const std::vector<hc::Copy> &jobs, bool read, const std::string &path) -> hc::Completion {
        auto completed = hc::Transfer(jobs, read, path);
        return [&, completed](bool wait) {
            if (!wait && hold) return false;
            if (fail) throw std::runtime_error("injected ARC completion failure");
            return completed(wait);
        };
    };
    auto c = std::make_shared<hc::Cache>(hc::Runtime(cfg), hc::HostPool::Allocator{}, submit);
    auto key = [](int id) { return hc::Keys({id}, 0, 1, 1).front(); };
    auto trace = [&](const std::string &stage) {
        auto m = c->Stats();
        auto bits = m.at("probe_target");
        double target = 0;
        static_assert(sizeof(bits) == sizeof(target));
        std::memcpy(&target, &bits, sizeof(bits));
        paths.emplace_back(Json::object{{"stage",stage}, {"p",target}, {"t1",int(m["probe_t1"])},
            {"t2",int(m["probe_t2"])}, {"b1",int(m["arc_b1"])}, {"b2",int(m["arc_b2"])},
            {"readers",int(m["probe_readers"])}, {"evicted",int(m["evictions"])}});
        return target;
    };
    auto add = [&](const hc::Key &k, int id, const std::shared_ptr<hc::Request> &owner) {
        c->Save(k, {{data+id,1,-1}}, owner);
        c->Drain();
        auto h = c->Lookup(k);
        Check(bool(h.slot), "missing ARC write");
        checks.Compare(h.slot->Data(0), data+id, 1);
    };
    auto put = [&](int id) { add(key(id), id, c->Begin()); return trace("write"+std::to_string(id)); };
    auto has = [&](int id) { return bool(c->Lookup(key(id)).slot); };
    auto use = [&](int id) {
        auto hit = c->Lookup(key(id));
        Check(bool(hit.slot), "ARC miss before promotion");
        c->Used(hit, c->Begin());
    };

    if (name == "arc_reverse") {
        auto keys = hc::Keys({0,1,2,3},0,4,1);
        for (int i = 0; i < 4; ++i) add(keys[i],i,c->Begin());
        auto request = c->Begin();
        for (int i : {2,0,3,1}) c->Used(c->Lookup(keys[i]),request);
        Check(c->Stats()["probe_t2"] == 0 && c->Stats()["probe_readers"] == 4, "early settlement");
        request.reset();
        Check(c->Stats()["probe_t2"] == 4 && !c->Stats()["probe_readers"], "reader leak");
        for (int step = 0; step < 4; ++step) {
            put(4 + step);
            for (int i = 0; i < 4; ++i) {
                Check(bool(c->Lookup(keys[i]).slot) == (i < 3 - step), "reverse order");
            }
            use(4 + step);
        }
    } else if (name == "arc_shared" || name == "arc_end" || name == "arc_reset") {
        auto a = c->Begin(), b = c->Begin();
        auto x = hc::Keys({0,1,2},0,3,1), y = hc::Keys({0,1,3},0,3,1);
        for (int i = 0; i < 3; ++i) add(x[i],i,a);
        for (int i = 0; i < 3; ++i) add(y[i],i == 2 ? 3 : i,b);
        trace("shared");
        Check(c->Stats()["probe_readers"] == 2 && c->Stats()["offload_objects"] == 4, "wrong shared prefix");
        if (name == "arc_shared") {
            auto pinned = c->Lookup(x[2]);
            put(4);
            Check(c->Lookup(x[0]).slot && c->Lookup(x[1]).slot && c->Lookup(x[2]).slot &&
                  !c->Lookup(y[2]).slot, "wrong active suffix");
        } else if (name == "arc_end") {
            a.reset();
            b.reset();
            Check(!c->Stats()["probe_readers"] && c->Stats()["probe_t2"] == 2, "missing shared promotion");
            put(4);
            Check(!c->Lookup(x[2]).slot && c->Lookup(y[2]).slot && c->Lookup(x[0]).slot, "old branch still active");
        } else {
            c->Clear();
            for (int i = 0; i < 3; ++i) add(x[i],i,c->Begin());
            a.reset();
            b.reset();
            trace("reset");
            Check(!c->Stats()["probe_readers"] && !c->Stats()["probe_t2"] && c->Stats()["objects"] == 3,
                  "expired request settled new entries");
        }
    } else if (name == "arc_pending") {
        auto owner = c->Begin();
        hold = true;
        c->Save(key(0), {{data,1,-1}}, owner);
        c->Flush();
        Check(!has(0), "pending hit");
        c->Save(key(0), {{data,1,-1}}, c->Begin());
        hold = false;
        c->Drain();
        add(key(0),0,owner);
        owner.reset();
        Check(has(0) && c->Stats()["probe_t2"] == 0, "query or same writer promoted entry");
        add(key(0),0,c->Begin());
        trace("duplicate");
        Check(c->Stats()["probe_t2"] == 1 && c->Stats()["offload_objects"] == 1, "missed cross-request reuse");
    } else if (name == "arc_failure") {
        put(0);
        hold = fail = true;
        bool rejected = false;
        try { put(1); }
        catch (const std::runtime_error &e) { rejected = std::string(e.what()) == "injected ARC completion failure"; }
        hold = fail = false;
        Check(rejected && !has(1) && has(0) && !c->Stats()["arc_b1"] && !c->Stats()["arc_b2"],
              "failed entry in history");
        put(1);
    } else {
        for (int i = 0; i < 4; ++i) put(i);
        if (name == "arc_upper") {
            put(4);
            for (int i = 0; i < 5; ++i) Check(put(i) == std::min(4,i+1), "upper clamp");
        } else if (name == "arc_lower") {
            for (int i = 0; i < 4; ++i) use(i);
            put(4);
            Check(c->Stats()["arc_b2"] == 1 && put(0) == 0 && !has(4), "lower clamp");
        } else if (name == "arc_fraction") {
            put(4);
            put(5);
            for (int i = 2; i <= 5; ++i) use(i);
            put(6); use(6);
            put(7); use(7);
            put(8);
            Check(c->Stats()["arc_b1"] == 2 && c->Stats()["arc_b2"] == 3, "wrong ghost ratio");
            Check(put(0) == 1.5 && !has(8) && has(5), "fractional target floor");
            Check(put(1) == 3 && !has(5) && has(0), "fractional increment or below-target eviction");
            put(9);
            Check(!has(6) && has(7), "below target");
            put(10);
            Check(!has(0) && has(7), "equal target");
        } else throw std::runtime_error("unknown ARC case");
    }
    c->Clear();
    Check(trace("clear") == 0 && !c->Stats()["objects"] && !c->Stats()["used_bytes"] &&
          !c->Stats()["arc_b1"] && !c->Stats()["arc_b2"], "ARC reset incomplete");
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    const std::string group = argv[1], name = argv[2];
    int rc = 0;
    try {
        if (group == "config") ConfigCase();
        else if (group == "io") Transport(name);
        else if (group == "arc") Arc(name);
        else if (group == "pages" && name == "last_reader") LastReader();
        else if (group == "pages") Revisit(name);
        else throw std::invalid_argument("unknown group");
        if (group != "config") Check(checks.count && !checks.bad, "missing bytes or content mismatch");
    } catch (const std::exception &e) {
        report["error"] = e.what();
        std::cerr << name << ": " << e.what() << '\n';
        rc = 1;
    }
    report["case"] = name;
    report["paths"] = paths;
    if (checks.count) {
        report["verified_bytes"] = double(checks.count);
        report["max_abs_error"] = checks.maximum;
        report["mean_abs_error"] = double(checks.sum)/checks.count;
        report["failed_elements"] = double(checks.bad);
    }
    std::cout << Json(report).dump() << '\n';
    return rc;
}
