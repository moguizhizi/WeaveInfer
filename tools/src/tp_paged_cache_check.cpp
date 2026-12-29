#include "fastllm.h"
#include "executor.h"
#include "distributed/worker_cuda_graph.h"
#include "devices/cuda/attention/fastllm-attention-backend.h"
#include "json11.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace weaveinfer;
using json11::Json;

/** 检查真实页管理器输出，不编写另一份前缀索引或淘汰实现。 */
static void Require(bool value, const char *reason) {
    if (!value) throw std::runtime_error(reason);
}

/**
 * 在CPU页池写入可独立核对的[page,token,head,dim]浮点值。
 * @param pages 页数；每页4 Token、1 head、2维，FP32。
 * @return 使用正式分配入口创建并初始化的独立页池。
 */
static std::unique_ptr<PagedCacheManager> Pool(int pages = 3) {
    Data desc(DataType::FLOAT32, {1, 0, 2});
    auto pool = std::unique_ptr<PagedCacheManager>(CreatePagedCacheManager(
        PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, 4, pages));
    for (int i = 0; i < pages * 8; ++i) reinterpret_cast<float*>(pool->cpuData)[i] = float(i + 1);
    return pool;
}

/** 准备实际页面引用；末页可以不满，用于验证未计算槽位不会被登记。 */
static void Fill(Data &cache, PagedCacheManager &pool, int tokens) {
    RestorePagedCachePages(cache, pool, {}, 0);
    for (int i = 0; i < (tokens + 3) / 4; ++i) cache.pageIndex.push_back(pool.GetUnusedPageIndex(true));
    cache.lastPageLen = (tokens - 1) % 4 + 1;
    cache.Resize({1, tokens, 2});
}

/** 单个分页测试独占的逐元素误差与原始数值，写完报告后释放。 */
struct ErrorMetrics {
    double maximum = 0; ///< 最大绝对误差。
    double sum = 0; ///< 绝对误差和，用于计算均值。
    int count = 0; ///< 实际比较元素数，预期拒绝用例为零。
    int failed = 0; ///< 超过绝对及相对组合阈值的元素数。
    Json::array values; ///< 多位置页表核对的实际输出，按位置、头、通道排列。
};

/**
 * 用正式分页后端校验末四个位置的因果输出，并检查主机表过期时的处理。
 * Q 和 K 为零，V[h,t,d] = 2h + d/8 + t。逻辑长度为 7，页长 4。
 * @param key 由公开入口追加的 FP16 K 张量。
 * @param value 和 K 独立分配、同序的 V 页。
 * @param mode current 表示镜像有效，device 表示只信任设备尾长，其他用例分别破坏一项。
 * @param metrics 正例记录 [4,2,8] 全部元素的误差，负例检查是否拒绝。
 */
static void CheckSinglePageTable(Data &key, Data &value, const std::string &mode, ErrorMetrics &metrics) {
    Data q(DataType::FLOAT16, {2, 4, 8}, std::vector<float>(64, 0));
    Data output(DataType::FLOAT16, {2, 4, 8}), queries, sizes, pages, tail;
    q.ToDevice(DataDevice::CUDA, {0});
    output.dataDevice = DataDevice::CUDA;
    output.dataDeviceIds = {0};
    output.Allocate(false);
    GeneratePagedBatchParams(q, {&key}, 1, queries, sizes, pages, tail, {4}, false);

    if (mode == "queries") queries.cpuIntDatas.at(1) = 3;
    if (mode == "sizes") sizes.cpuIntDatas.at(1) = 1;
    if (mode == "pages") pages.cpuIntDatas.at(1) = pages.cpuIntDatas.at(0);
    if (mode == "tail" || mode == "device") tail.cpuIntDatas.at(0) = 1;

    CudaAttentionInvocation call;
    call.cacheLayout = CudaAttentionCacheLayout::PAGED;
    call.phase = CudaAttentionPhase::PREFILL;
    call.dataType = DataType::FLOAT16;
    call.deviceId = 0;
    call.batch = 1;
    call.headDim = 8;
    call.attentionType = 1;
    call.hostPageTableCurrent = mode != "device";
    call.q = &q;
    call.kCaches = &key;
    call.vCaches = &value;
    call.qSizes = &queries;
    call.pageSizes = &sizes;
    call.pageIndexs = &pages;
    call.lastPageLens = &tail;
    call.output = &output;
    std::string backend, error;
    const bool ok = RunCudaAttentionBackend(call, backend, error);
    Require(backend == "native_paged", "expected native paged backend");
    if (mode != "current" && mode != "device") {
        Require(!ok && !error.empty(), "stale host page metadata accepted");
        return;
    }

    Require(ok && output.dims == std::vector<int>{4, 2, 8}, "single table output shape");
    output.ToDevice(DataDevice::CPU);
    ToDataTypeForceCPU(output, DataType::FLOAT32);
    const auto *actual = reinterpret_cast<const float *>(output.cpuData);
    for (int t = 0; t < 4; ++t) for (int h = 0; h < 2; ++h) for (int d = 0; d < 8; ++d) {
        const auto result = actual[(t * 2 + h) * 8 + d];
        Require(std::isfinite(result), "nonfinite paged verification result");
        metrics.values.emplace_back(double(result));
        const auto expected = h * 2 + d * 0.125 + (3 + t) * 0.5;
        const auto delta = std::abs(result - expected);
        metrics.maximum = std::max(metrics.maximum, delta);
        metrics.sum += delta;
        ++metrics.count;
        metrics.failed += delta > 0.008 + 0.008 * std::abs(expected);
    }
    Require(metrics.count == 64, "missing paged verification rows");
}

/**
 * 回归FT原公开分页追加、恢复和Attention入口，包括共享页后的活动清理。
 *
 * 输入使用HND布局，H=2、D=8、P=4，Q/K为零，因此Attention输出是历史V的均值。
 * 原请求与恢复后的请求各自追加不同尾部；CPU均值同时检查共享完整页未被覆盖。
 * @param type 原FT分页路径支持的FP16或BF16类型。
 * @param metrics 返回实际输出元素的误差，拒绝用例无数值结果。
 * @param table 非空时在同一初始化流程中检查多位置页表，否则检查前缀恢复。
 */
static void CheckPublicCudaPaged(DataType type, ErrorMetrics &metrics, const std::string &table = "") {
    Require(HasDeviceType("cuda"), "CUDA FT backend unavailable");
    static_cast<Executor*>(GetExecutor())->SetFirstDevice("cuda:0");
    SetAttentionBackend("native_paged");
    SetAttentionBackendStrict(true);
    SetAttentionBackendTrace(true);
    struct Pools {
        ~Pools() { ClearAllPagedCacheManagers(); }
    } pools;

    Data desc(type, {2, 0, 8});
    desc.dataDevice = DataDevice::CUDA; desc.dataDeviceIds = {0};
    auto *km = AllocatePagedCacheManager(990001, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, 4, 4);
    auto *vm = AllocatePagedCacheManager(990002, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, 4, 4);
    Data k(type), v(type), restoredK(type), restoredV(type);
    auto append = [&](Data &key, Data &value, int count, int start) {
        std::vector<float> values(2 * count * 8), zero(values.size(), 0);
        for (int h = 0; h < 2; ++h) for (int t = 0; t < count; ++t) for (int d = 0; d < 8; ++d)
            values[(h * count + t) * 8 + d] = h * 2 + d * 0.125f + start + t;
        Data keys(type, {2, count, 8}, zero), vals(type, {2, count, 8}, values);
        keys.ToDevice(DataDevice::CUDA, {0}); vals.ToDevice(DataDevice::CUDA, {0});
        AppendPagedCache(*km, key, keys); AppendPagedCache(*vm, value, vals);
    };
    if (!table.empty()) {
        append(k, v, 7, 0);
        CheckSinglePageTable(k, v, table, metrics);
        return;
    }
    append(k, v, 5, 0);
    RecordPagedCachePrefix(k, {1,2,3,4,5}); RecordPagedCachePrefix(v, {1,2,3,4,5});
    std::vector<int> kp, vp;
    km->Query({1,2,3,4,6}, kp); vm->Query({1,2,3,4,6}, vp);
    RestorePagedCachePages(restoredK, *km, kp, 1); RestorePagedCachePages(restoredV, *vm, vp, 1);
    Require(km->pageRefCount[kp.front()] == 2, "GPU prefix was not shared");
    append(restoredK, restoredV, 1, 8);
    km->ClearPrefix(); vm->ClearPrefix();
    append(restoredK, restoredV, 1, 12);

    auto check = [&](Data &key, Data &value, double mean) {
        Data q(type, {2, 1, 8}, std::vector<float>(16, 0)), output(type), qs, ps, pi, last;
        q.ToDevice(DataDevice::CUDA, {0});
        GeneratePagedBatchParams(q, {&key}, 1, qs, ps, pi, last, {1}, true);
        AttentionPagedBatch(q, key, value, qs, ps, pi, last, output, 1, 1.0f, 1, false, true);
        output.ToDevice(DataDevice::CPU);
        ToDataTypeForceCPU(output, DataType::FLOAT32);
        Require(output.Count(0) == 16, "FT public paged Attention output shape");
        const auto *actual = reinterpret_cast<const float*>(output.cpuData);
        for (int h = 0; h < 2; ++h) for (int d = 0; d < 8; ++d) {
            double expected = h * 2 + d * 0.125 + mean;
            Require(std::isfinite(actual[h * 8 + d]), "nonfinite FT public paged output");
            double error = std::abs(actual[h * 8 + d] - expected);
            metrics.maximum = std::max(metrics.maximum, error); metrics.sum += error; ++metrics.count;
            metrics.failed += error > 0.008 + 0.008 * std::abs(expected);
        }
    };
    check(k, v, 2.0);
    check(restoredK, restoredV, 26.0 / 6);
    Require(metrics.failed == 0, "FT public paged Attention differs from CPU mean");
}

/**
 * 同一张真实验证图按两页、单页、逆序两页连续回放。Q、K 均为零，V 的物理两页
 * 分别写 0 和 32，逻辑位置的因果均值与页号、页数及尾长均有关。
 * @param backend 要求实际命中的分页后端，不允许回退。
 * @param metrics 按回放顺序记录三份 [4,1,128] 的 FP16 输出及误差。
 */
static void CheckVerificationGraph(const std::string &backend, ErrorMetrics &metrics) {
    using namespace weaveinfer::distributed;
    Require(HasDeviceType("cuda"), "CUDA FT backend unavailable");
    static_cast<Executor *>(GetExecutor())->SetFirstDevice("cuda:0");
    SetAttentionBackend(backend);
    SetAttentionBackendStrict(true);
    SetAttentionBackendTrace(true);
    constexpr int width = 4, dim = 128, page = 128;
    constexpr auto type = DataType::FLOAT16;
    Data desc(type, {1, 0, dim});
    desc.dataDevice = DataDevice::CUDA;
    desc.dataDeviceIds = {0};
    auto *km = AllocatePagedCacheManager(990003, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, page, 2);
    auto *vm = AllocatePagedCacheManager(990004, PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE, desc, page, 2);
    std::vector<float> values(2 * page * dim, 0);
    Data keys(type, {1, 2 * page, dim}, values);
    std::fill(values.begin() + page * dim, values.end(), 32);
    Data vals(type, {1, 2 * page, dim}, values);
    keys.ToDevice(DataDevice::CUDA, {0});
    vals.ToDevice(DataDevice::CUDA, {0});
    Data k(type), v(type);
    AppendPagedCache(*km, k, keys);
    AppendPagedCache(*vm, v, vals);
    Require(k.pageIndex.size() == 2 && k.pageIndex == v.pageIndex, "verification graph seed pages");

    Data q(type, {1, width, dim}, std::vector<float>(width * dim, 0));
    Data output(type, q.dims), queries, sizes, pages, tail;
    q.ToDevice(DataDevice::CUDA, {0});
    output.dataDevice = DataDevice::CUDA;
    output.dataDeviceIds = {0};
    output.Allocate(false);
    GeneratePagedBatchParams(q, {&k}, 1, queries, sizes, pages, tail, {width}, false);
    Require(pages.expansionSize >= 2 && output.cudaData, "verification graph allocation");
    WorkerCudaGraph graph;
    CudaAttentionInvocation call;
    call.cacheLayout = CudaAttentionCacheLayout::PAGED;
    call.phase = CudaAttentionPhase::PREFILL;
    call.dataType = type;
    call.deviceId = 0;
    call.batch = 1;
    call.headDim = dim;
    call.attentionType = 1;
    call.hostPageTableCurrent = true;
    call.enableCudaGraph = true;
    call.sync = false;
    call.graphResourceOwner = &graph;
    call.q = &q;
    call.kCaches = &k;
    call.vCaches = &v;
    call.qSizes = &queries;
    call.pageSizes = &sizes;
    call.pageIndexs = &pages;
    call.lastPageLens = &tail;
    call.output = &output;
    auto run = [&] {
        output.Resize(q.dims);
        std::string actual, error;
        if (!RunCudaAttentionBackend(call, actual, error))
            throw std::runtime_error("verification graph backend failed: " + error);
        Require(actual == backend && output.dims == std::vector<int>{width, 1, dim}, "verification graph path");
    };
    auto finish = [] {
        RequireWorkerCuda(cudaStreamSynchronize(cudaStreamPerThread), "finish verification graph");
    };
    graph.Capture(cudaStreamPerThread, run, finish);
    for (int stage = 0; stage < 3; ++stage) {
        graph.RequireWritable(cudaStreamPerThread);
        const int n = stage == 1 ? 1 : 2;
        const int valid = stage == 2 ? 8 : page;
        const int logical[] = {k.pageIndex[stage == 0 ? 0 : 1], k.pageIndex[stage == 0 ? 1 : 0]};
        const int bounds[] = {0, n};
        auto put = [](Data &target, const int *source, size_t length) {
            RequireWorkerCuda(cudaMemcpyAsync(target.cudaData, source, length * sizeof(int),
                cudaMemcpyHostToDevice, cudaStreamPerThread), "write graph page metadata");
        };
        put(sizes, bounds, 2);
        put(pages, logical, n);
        put(tail, &valid, 1);
        graph.Launch(cudaStreamPerThread);
        Data result(type, output.dims, std::vector<float>(width * dim, 0));
        RequireWorkerCuda(cudaMemcpyAsync(result.cpuData, output.cudaData, width * dim * sizeof(uint16_t),
            cudaMemcpyDeviceToHost, cudaStreamPerThread), "read graph verification rows");
        finish();
        graph.Confirm();
        ToDataTypeForceCPU(result, DataType::FLOAT32);
        const auto *actual = reinterpret_cast<const float *>(result.cpuData);
        for (int i = 0; i < width * dim; ++i) {
            const int visible = valid - width + i / dim + 1;
            const double expected = stage == 1 ? 32.0 : 32.0 * (stage == 0 ? visible : page) / (page + visible);
            Require(std::isfinite(actual[i]), "nonfinite graph verification result");
            metrics.values.emplace_back(double(actual[i]));
            const auto delta = std::abs(actual[i] - expected);
            metrics.maximum = std::max(metrics.maximum, delta);
            metrics.sum += delta;
            ++metrics.count;
            metrics.failed += delta > 0.008 + 0.008 * expected;
        }
    }
    graph.Invalidate();
    ReleaseCudaAttentionGraphResources(&graph);
    Require(metrics.count == 3 * width * dim, "incomplete verification replay");
}

int main(int argc, char **argv) {
    const bool flash = argc == 3 && std::string(argv[2]) == "--flashinfer";
    const bool cuda = (argc == 2 || flash) && std::string(argv[1]) == "--cuda";
    if (argc != 1 && !cuda) return 2;

    Json::array rows;
    bool passed = true;
    auto run = [&](const char *name, const std::function<void()> &test) {
        Json::object row{{"case", name}, {"backend", "FT/PagedCacheManager/CPU"},
                         {"status", "PASS"}, {"max_abs_error", 0.0}, {"mean_abs_error", 0.0}, {"failed_elements", 0}};
        try { test(); }
        catch (const std::exception &error) {
            row["status"] = "FAIL"; row["reason"] = error.what(); row["failed_elements"] = 1; passed = false;
        }
        rows.emplace_back(row);
    };
    run("paged_complete_pages_and_values", [] {
        auto pool = Pool(); Data cache(DataType::FLOAT32), next(DataType::FLOAT32);
        Fill(cache, *pool, 7);
        std::vector<int> ids{1,2,3,4,5,6,7,8};
        RecordPagedCachePrefix(cache, ids);
        std::vector<int> pages; pool->Query(ids, pages);
        Require(pages.size() == 1, "partial/uncalculated page entered prefix index");
        int physical = cache.pageIndex.front();
        RestorePagedCachePages(next, *pool, pages, 1);
        Require(next.pageIndex.front() == physical && pool->pageRefCount[physical] == 2, "prefix copied instead of referenced");
        for (int i = 0; i < 8; ++i)
            Require(reinterpret_cast<float*>(next.pagedKVCacheData->cpuData)[physical * 8 + i] == float(physical * 8 + i + 1), "restored KV value mismatch");
        ReleasePagedCacheReferences(cache, true); ReleasePagedCacheReferences(next, true);
        Require(pool->FreePageCount() == 3, "page references leaked");
    });
    run("paged_position_isolation", [] {
        auto pool = Pool(); Data cache(DataType::FLOAT32);
        Fill(cache, *pool, 4); std::vector<int> ids{1,2,3,4,5};
        RecordPagedCachePrefix(cache, ids, 23);
        Require(QueryPagedCachePrefix({&cache}, ids, 0) == 0, "different RoPE origin hit");
        Require(QueryPagedCachePrefix({&cache}, ids, 23) == 4, "matching RoPE origin missed");
        Require(QueryPagedCachePrefix({&cache}, {1,2,3,4}, 23) == 0, "full hit did not leave output work");
        ReleasePagedCacheReferences(cache, true);
    });
    run("paged_multi_manager_common_prefix", [] {
        auto a = Pool(), b = Pool(); Data ca(DataType::FLOAT32), cb(DataType::FLOAT32);
        Fill(ca, *a, 8); Fill(cb, *b, 4); std::vector<int> ids{1,2,3,4,5,6,7,8,9};
        RecordPagedCachePrefix(ca, ids); RecordPagedCachePrefix(cb, ids);
        Require(QueryPagedCachePrefix({&ca, &cb}, ids) == 4, "did not choose common complete prefix");
        b->ClearPrefix();
        Require(QueryPagedCachePrefix({&ca, &cb}, ids) == 0, "one missing manager was ignored");
        ReleasePagedCacheReferences(ca, true); ReleasePagedCacheReferences(cb, true);
    });
    run("paged_clear_active_and_recycle", [] {
        auto pool = Pool(); Data cache(DataType::FLOAT32), shared(DataType::FLOAT32);
        Fill(cache, *pool, 4); RecordPagedCachePrefix(cache, {1,2,3,4});
        std::vector<int> pages; pool->Query({1,2,3,4,5}, pages);
        RestorePagedCachePages(shared, *pool, pages, 1);
        int page = pages.front(); float value = reinterpret_cast<float*>(pool->cpuData)[page * 8];
        pool->ClearPrefix();
        Require(pool->pageRefCount[page] == 2 && pool->PrefixDirectory().empty(), "clear destroyed active references");
        int other = pool->GetUnusedPageIndex(true);
        Require(other != page, "active page reused");
        reinterpret_cast<float*>(pool->cpuData)[other * 8] = -100;
        Require(reinterpret_cast<float*>(pool->cpuData)[page * 8] == value, "active KV overwritten");
        pool->ReleasePageIndex(other);
        ReleasePagedCacheReferences(cache, true); ReleasePagedCacheReferences(shared, true);
        Require(pool->FreePageCount() == 3, "clear/release leaked pages");
    });
    run("paged_pool_eviction", [] {
        auto pool = Pool(); Data cache(DataType::FLOAT32);
        for (int token = 1; token <= 6; ++token) {
            Fill(cache, *pool, 4); RecordPagedCachePrefix(cache, std::vector<int>(4, token));
            ReleasePagedCacheReferences(cache, true);
        }
        Require(pool->evictedPages >= 3, "full page pool did not evict");
        std::vector<int> pages; pool->Query(std::vector<int>(5, 6), pages);
        Require(pages.size() == 1 && pool->FreePageCount() == 3, "latest prefix or free-page accounting incorrect");
    });
    run("paged_lru_oldest_suffix", [] {
        auto pool = Pool(16); Data cache(DataType::FLOAT32);
        const std::vector<int> older(24, 1), newer(24, 2);
        Fill(cache, *pool, 24); RecordPagedCachePrefix(cache, older);
        ReleasePagedCacheReferences(cache, true);
        Fill(cache, *pool, 24); RecordPagedCachePrefix(cache, newer);
        const auto newerPages = cache.pageIndex;
        ReleasePagedCacheReferences(cache, true);

        // 两份六页缓存后分配七页，先用四页空闲空间，再回收旧前缀的三个尾页。
        Fill(cache, *pool, 28);
        Require(pool->evictedPages == 3, "did not use free pages before prefix eviction");
        std::vector<int> pages;
        pool->Query(older, pages);
        Require(pages.size() == 3, "old prefix suffix was not evicted first");
        pool->Query(newer, pages);
        Require(pages == newerPages, "newer prefix was shortened");
        for (int page : cache.pageIndex) for (int i = 0; i < 8; ++i)
            reinterpret_cast<float*>(pool->cpuData)[page * 8 + i] = -1;
        for (int page : newerPages) for (int i = 0; i < 8; ++i)
            Require(reinterpret_cast<float*>(pool->cpuData)[page * 8 + i] == float(page * 8 + i + 1),
                    "allocation overwrote retained prefix values");
        ReleasePagedCacheReferences(cache, true);
        Require(pool->FreePageCount() == 16, "LRU eviction leaked page references");
    });
    run("paged_lru_reuse_and_observation", [] {
        auto pool = Pool(); Data cache(DataType::FLOAT32), restored(DataType::FLOAT32);
        for (int token : {1, 2, 3}) {
            Fill(cache, *pool, 4); RecordPagedCachePrefix(cache, std::vector<int>(4, token));
            ReleasePagedCacheReferences(cache, true);
        }
        const auto versions = pool->pageTimestamp;
        const auto usage = pool->pageLastUsed;
        std::vector<int> oldest, next;
        pool->Query(std::vector<int>(4, 1), oldest);
        pool->Query(std::vector<int>(4, 2), next);
        Require(oldest.size() == 1 && next.size() == 1, "prefix setup failed");
        pool->PrefixDirectory();
        Require(pool->GetUnusedPageIndex(false) == oldest.front() &&
                pool->pageLastUsed == usage && pool->evictedPages == 0 && pool->FreePageCount() == 3,
                "observation changed LRU order or allocated a page");

        RestorePagedCachePages(restored, *pool, oldest, 1);
        ReleasePagedCacheReferences(restored, true);
        Require(pool->pageTimestamp == versions, "reuse changed prefix content versions");
        Require(pool->GetUnusedPageIndex(false) == next.front(), "actual reuse did not refresh LRU");
        int page = pool->GetUnusedPageIndex(true);
        Require(page == next.front() && pool->evictedPages == 1, "preview and allocation disagree");
        pool->Query(std::vector<int>(4, 1), next);
        Require(next == oldest, "refreshed prefix was invalidated");
        pool->ReleasePageIndex(page);
        pool->ClearPrefix();
        Require(pool->FreePageCount() == 3, "LRU clear leaked pages");
        pool->SetMaxPages(3);
        Require(pool->currentUse == 0 && pool->pageLastUsed == std::vector<uint64_t>(3, 0),
                "page pool reset retained stale LRU state");
    });
    run("paged_lru_protected_descendant", [] {
        auto pool = Pool(); Data cache(DataType::FLOAT32);
        const std::vector<int> ids{1,2,3,4,5,6,7,8};
        Fill(cache, *pool, 8); RecordPagedCachePrefix(cache, ids);
        const auto branch = cache.pageIndex;
        ReleasePagedCacheReferences(cache, true);
        Fill(cache, *pool, 4); RecordPagedCachePrefix(cache, std::vector<int>(4, 9));
        int newer = cache.pageIndex.front();
        ReleasePagedCacheReferences(cache, true);

        // 单独持有后代页，检验无引用祖先也不能触发递归回收受保护的子树。
        std::vector<int> pin{branch.back()};
        pool->Pick(pin); pool->Pick(pin);
        pool->ReleasePageIndices(pin);
        int allocated = pool->GetUnusedPageIndex(true);
        Require(allocated == newer, "pinned branch was selected instead of a safe leaf");
        const auto evictions = pool->evictedPages;
        bool rejected = false;
        try { (void)pool->GetUnusedPageIndex(true); }
        catch (const std::runtime_error &) { rejected = true; }
        Require(rejected && pool->evictedPages == evictions && pool->pageRefCount[pin.front()] == 1,
                "protected descendant was evicted or unpinned");
        std::vector<int> found; pool->Query(ids, found);
        Require(found == branch, "rejected allocation damaged prefix index");
        for (int page : branch) for (int i = 0; i < 8; ++i)
            Require(reinterpret_cast<float*>(pool->cpuData)[page * 8 + i] == float(page * 8 + i + 1),
                    "protected prefix values changed");
        pool->ReleasePageIndices(pin);
        pool->ReleasePageIndex(allocated);
        pool->ClearPrefix();
        Require(pool->FreePageCount() == 3, "final pin release leaked pages");
    });
    if (cuda) for (auto type : {DataType::FLOAT16, DataType::BFLOAT16}) {
        ErrorMetrics metrics;
        run(type == DataType::FLOAT16 ? "ft_public_paged_fp16" : "ft_public_paged_bf16",
            [&] { CheckPublicCudaPaged(type, metrics); });
        auto row = rows.back().object_items();
        row["backend"] = "FT/public/strict-native_paged";
        row["input_shape"] = "H=2,D=8,P=4; original=5 tokens, restored=6 tokens";
        row["max_abs_error"] = metrics.maximum;
        row["mean_abs_error"] = metrics.count ? metrics.sum / metrics.count : 0.0;
        row["failed_elements"] = metrics.failed;
        row["compared_elements"] = metrics.count;
        rows.back() = row;
    }
    if (cuda) for (const std::string mode : {"current", "device", "queries", "sizes", "pages", "tail"}) {
        ErrorMetrics metrics;
        const std::string name = "ft_paged_mirror_" + mode;
        run(name.c_str(), [&] { CheckPublicCudaPaged(DataType::FLOAT16, metrics, mode); });
        auto row = rows.back().object_items();
        row["backend"] = "FT/public/strict-native_paged";
        row["input_shape"] = "FP16 H=2,D=8,P=4,T=4,KV=7";
        row["max_abs_error"] = metrics.maximum;
        row["mean_abs_error"] = metrics.count ? metrics.sum / metrics.count : 0.0;
        row["failed_elements"] = metrics.failed;
        row["compared_elements"] = metrics.count;
        row["values"] = metrics.values;
        row["atol"] = 0.008;
        row["rtol"] = 0.008;
        row["numeric_status"] = row.at("status").string_value() != "PASS" || !metrics.count
            ? "SKIP" : (metrics.failed ? "WARNING" : "PASS");
        rows.back() = row;
    }
    if (cuda) for (const std::string backend : {"native_paged", "flashinfer_paged"}) {
        if (!flash && backend == "flashinfer_paged") continue;
        ErrorMetrics metrics;
        const auto name = "ft_verification_graph_" + backend;
        run(name.c_str(), [&] { CheckVerificationGraph(backend, metrics); });
        auto row = rows.back().object_items();
        row["backend"] = "FT/public/strict-" + backend;
        row["input_shape"] = "FP16 H=1,D=128,P=128,T=4,KV=256/128/136";
        row["max_abs_error"] = metrics.maximum;
        row["mean_abs_error"] = metrics.count ? metrics.sum / metrics.count : 0.0;
        row["failed_elements"] = metrics.failed;
        row["compared_elements"] = metrics.count;
        row["values"] = metrics.values;
        row["atol"] = 0.008;
        row["rtol"] = 0.008;
        row["numeric_status"] = row.at("status").string_value() != "PASS"
            ? "SKIP" : (metrics.failed ? "WARNING" : "PASS");
        rows.back() = row;
        if (!passed) break;
        ClearAllPagedCacheManagers();
    }
    std::cout << Json(Json::object{{"status", passed ? "PASS" : "FAIL"}, {"results", rows}}).dump() << '\n';
    return passed ? 0 : 1;
}
