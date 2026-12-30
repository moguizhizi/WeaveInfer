#include "qwen35_moe_executor.h"
#include "qwen35_moe_forward.h"
#include "distributed/startup_schedule.h"
#include "distributed/executor_command.h"
#include "distributed/kv_page_demand.h"
#include "startup_cache.h"
#include "hicache.h"
#include "worker_cuda.h"
#include "worker_cuda_graph.h"
#include "worker_collective.h"
#include "release_history.h"
#include "worker_memory.h"
#include "weight_transfer.h"
#include <algorithm>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string_view>
#include <limits>
#include <new>
#include <map>

namespace weaveinfer::distributed::qwen35_moe {
namespace {
using Code = ExecutorCode;
using Scope = ErrorScope;
constexpr uint32_t pageSize = 128;
constexpr const char *contextPool = "qwen35_moe.context";
constexpr const char *pagePool = "qwen35_moe.page";

/** 本卡活动请求。输入只读，进度仅在本轮的全部设备操作成功之后发布。 */
struct Request {
    RequestKey key;          ///< 引擎内部 UUID 和本次资源代次。
    ContextRef context;      ///< 由本次模型加载的槽表签发。
    TokenBufferRef prompt;   ///< 含抢占前已接受的历史，重算期仍按 Prefill 输入。
    uint32_t capacity;       ///< 当前代次允许写入的位置数上限。
    uint64_t step;           ///< 下一次应交给采样器的生成步，从一开始。
    uint32_t restored{};     ///< 本代实际恢复的主模型位置数。非零时缺少预测 KV，保持普通解码至本代结束。
    std::optional<uint32_t> draftLength{}; ///< 本代预测 KV 有效长度，空表示未维护，零表示仅保留首个隐藏行。
    uint32_t tail{};         ///< 槽内最后一个已保留的主模型隐藏行，下一轮与真实输入配对。
};

/** 仅在显式生成进度诊断下，对指定卡的第二个并存请求模拟一次主机登记失败。 */
enum class RegistrationProbe {
    None,   ///< 默认禁用，触发后立即恢复此值。
    Before, ///< 已取得缓存槽，尚未登记活动表。
    After   ///< 已登记活动表，尚未生成可见的成功回执。
};

/**
 * 加载时解析登记异常诊断，常规生成不读取环境变量。
 * @param group 只在指定归属卡启用，其他卡仍校验配置。
 * @return 本次加载的故障点。未开启跟踪、编号越界或模式错误时拒绝加载。
 */
RegistrationProbe RegistrationDiagnostic(const ParallelConfig &group) {
    const auto *text = std::getenv("WEAVEINFER_QWEN35_MOE_TEST_REGISTER");
    if (!text) return RegistrationProbe::None;
    const auto *trace = std::getenv("WEAVEINFER_GENERATION_PROGRESS_TRACE");
    const std::string_view setting(text);
    const auto colon = setting.find(':');
    uint32_t rank = 0;
    if (!trace || std::string_view(trace) != "1" || !colon || colon == setting.npos)
        throw std::invalid_argument("invalid MoE registration diagnostic");
    const auto parsed = std::from_chars(text, text + colon, rank);
    const auto stage = setting.substr(colon + 1);
    if (parsed.ec != std::errc{} || parsed.ptr != text + colon || rank >= group.world ||
        (stage != "before" && stage != "after"))
        throw std::invalid_argument("invalid MoE registration target");
    if (rank != group.rank) return RegistrationProbe::None;
    return stage == "before" ? RegistrationProbe::Before : RegistrationProbe::After;
}

/** 本卡一个固定规格的主模型前向。图只借用本次加载的设备表、工作区和模型。 */
struct ForwardGraph {
    WorkerCudaGraph graph; ///< 预热时捕获，提交后等待同流完成，卸载时先于固定缓冲区销毁。
    uint64_t replays = 0;  ///< 设备返回成功、缓存写入完成后才计数，不含捕获或失败批次。
    bool padding = false;  ///< 仅预热确认的普通解码规格可置真，允许在映射尾部填入无状态行。
};

/** 一次加载的本卡资源。待完成对象和分数视图均保留实例，不能提前销毁其显存。 */
struct Runtime {
    const uint32_t positions; ///< 本次加载的逻辑上下文上限，也是预测 KV 的行数。
    const uint32_t minimumPages; ///< 单个最长请求需要的物理页数，包含尾页。
    CudaMemoryDriver driver;                ///< 只操作本 Worker 已绑定设备。
    ncclComm_t experts;                     ///< 借用 Worker 的 EP 组至最后一次设备完成，单卡为空。
    Model model;                            ///< 本次加载的所有权重和逐层执行参数。
    ModelInfo info;                         ///< 已发布能力及容量，加载完成后不变。
    CacheStorage storage{};                 ///< 当前实际的三个常驻池字节数。
    std::unique_ptr<Cache> cache;           ///< 归属卡请求槽和物理页。
    std::unique_ptr<BatchIndex> index;      ///< 唯一在途批次的行及状态映射。
    std::map<std::pair<uint32_t, uint32_t>, ForwardGraph> graphs; ///< 按物理行数和每行宽度索引，普通解码宽度为一。
    ForwardGraph *launched = nullptr;      ///< 借用在途回放的稳定节点，完成确认后清空，推理期间不增删节点。
    std::map<RequestId, Request> active;    ///< 按 UUID 找本卡上下文，操作前另查代次。
    cudaStream_t stream = cudaStreamPerThread; ///< 绑定 Worker 执行线程，采样后由同一线程续算。
    cublasHandle_t blas = nullptr;          ///< 仅在本流使用的投影句柄。
    cudaEvent_t done = nullptr;             ///< 本轮全部写入和错误标记回读的结束事件。
    uint32_t *status = nullptr;             ///< 锁页主机错误标记，事件完成后才能读取。
    uint8_t *workspace = nullptr;           ///< 前向工作区、分数和错误标记的唯一底层分配。
    size_t scratch = 0;                     ///< 预检通过的前向最大字节数，向上对齐至 256。
    size_t scores = 0;                      ///< 本卡分数缓冲区可容纳的 FP32 元素总数。
    uint32_t chunk = 0;                     ///< 单请求每次追加的最大输入长度。
    std::function<uint32_t(const float *, uint32_t)> selectDraft; ///< 借用 Worker 公共采样入口，只在模型发布后调用。
    uint8_t *draft = nullptr;               ///< 本卡独立的预测 KV、尾部隐藏行和本批主模型隐藏行。
    size_t kvBytes = 0;                     ///< 每槽单个预测 K 或 V 连续区的字节数。
    size_t slotBytes = 0;                   ///< 每槽预测 KV 与各验证位置隐藏行的合计字节数。
    bool prefix = false;                   ///< 启动时固定，启用本卡完整页和混合状态快照，分层备份按配置选择。
    bool pending = false;                   ///< 从进入设备写入期到完成回执消费期间禁止复用。
    bool isolated = false;                  ///< 未能确认设备访问或运算失败时隔离本实例。
    RegistrationProbe registration = RegistrationProbe::None; ///< 本次加载独有，仅在指定的首次登记失败时消费。

    /**
     * 逐项核对保留请求的代次和句柄，避免只凭计数相等发布零占用。
     * @param uuid 本次尚未对外可见的请求标识。
     * @return 槽表和所有保留请求相符时为真，无法确认时交给调用者隔离本卡。
     */
    bool RegistrationCleared(const RequestId &uuid) const {
        if (active.count(uuid) || !cache->RegistrationCleared(uuid, active.size())) return false;
        try {
            for (const auto &[id, req] : active) {
                if (id != req.key.uuid) return false;
                cache->Query(req.key, req.context);
            }
        } catch (...) {
            return false;
        }
        return true;
    }

    Runtime(const LoadParams &p, const Qwen35MoeShardLoader &loader, ncclComm_t group)
        : positions(p.options.contextLimit), minimumPages(ContextPages(positions)),
          driver(p.parallel.device), experts(group),
          model(loader, p.parallel.device, group, checkpoint::WorkerReaderCount(), SIZE_MAX,
                p.options.modelStorageLimit) {}

    ~Runtime() {
        if (pending || isolated) cudaStreamSynchronize(stream);
        // 加载中断时回收已经成功实例化的规格。正常卸载由调用者先显式确认图销毁。
        for (auto &entry : graphs) {
            auto &graph = entry.second.graph;
            if (graph.Active()) {
                try { graph.Invalidate(); } catch (...) { /* 异常退出时由 Worker 隔离本实例。 */ }
            }
        }
        if (done) cudaEventDestroy(done);
        if (blas) cublasDestroy(blas);
        if (draft) cudaFree(draft);
        if (workspace) cudaFree(workspace);
        if (status) cudaFreeHost(status);
    }

    float *Logits() const { return reinterpret_cast<float *>(workspace + scratch); }
    uint32_t *Failure() const { return reinterpret_cast<uint32_t *>(Logits() + scores); }

    /** 设备预测区按固定槽号归属，主模型临时输出按本轮有效行紧凑排列。 */
    uint8_t *Targets() const { return draft ? draft + slotBytes * info.capacity.slots : nullptr; }

    /**
     * 以本槽已保留的末行及下一位置真实输入补齐历史，再按预算链式预测。
     * @param item 已领页的合法输入。跨块 Prefill 和普通 Decode 只追加一个真实输入。
     * @param tokens 本批待验证输入，候选写到 X 之后，真实 X 保持设备引用。
     */
    void Predict(const BatchItem &item, std::vector<uint32_t> &tokens) {
        if (!item.prepareDraft || !item.start) return;
        const auto &c = model.Config();
        const auto &req = active.at(item.key.uuid);
        auto *base = draft + slotBytes * cache->Query(item.key, item.context).slot;
        auto *last = base + 2 * kvBytes + 2ull * req.tail * c.hidden;
        Position token{0, 0, tokens.at(item.offset), UINT32_MAX, item.decodeToken};
        for (uint32_t i = 0; i < std::max(1u, item.draftCount); ++i) {
            DraftInput input{{base, base + kvBytes}, positions, item.start - 1 + i, 1, last, nullptr, token};
            DraftForward(model, input, blas, stream, workspace, scratch, item.draftCount ? Logits() : nullptr,
                         i + 1 < item.draftCount ? last : nullptr, Failure());
            if (!item.draftCount) return;

            const auto &choose = item.sampleDraft ? item.sampleDraft : selectDraft;
            const auto id = choose(Logits(), c.vocab);
            if (id >= c.vocab) throw std::runtime_error("invalid MoE prediction token");
            tokens.at(item.offset + 1 + i) = id;
            token = {0, 0, id, UINT32_MAX, nullptr};
        }
    }

    /**
     * 用主网络实际输出覆盖推测的 KV。后续只读取已接受边界之前的连续前缀。
     * @param item 主模型刚验证的输入 X 和候选，或当前 Prefill 块。
     * @param warmup 预热时执行预测网络全路径，不访问尚未发布的公共采样器。
     */
    void Align(const BatchItem &item, bool warmup) {
        if (!item.prepareDraft && !warmup) return;
        const size_t width = 2ull * model.Config().hidden;
        auto *base = draft + slotBytes * cache->Query(item.key, item.context).slot;
        auto *target = Targets() + width * item.offset;
        const Page kv{base, base + kvBytes};
        if (warmup) {
            DraftForward(model, {kv, positions, 0, 1, target, nullptr, {}}, blas, stream,
                         workspace, scratch, Logits(), nullptr, Failure());
            return;
        }
        if (item.count > 1) {
            const auto *shifted = index->Positions() + item.offset + 1;
            DraftForward(model, {kv, positions, item.start, item.count - 1, target, shifted, {}},
                         blas, stream, workspace, scratch, nullptr, nullptr, Failure());
        }

        // 先保留所有可能的尾行。采样确认后只切换索引，无设备回拷或额外跨卡等待。
        const auto keep = item.draftCount + 1;
        RequireWorkerCuda(cudaMemcpyAsync(base + 2 * kvBytes, target + width * (item.count - keep),
                                         width * keep, cudaMemcpyDeviceToDevice, stream), "save MoE target tails");
    }

    /**
     * 在公共采样器确定最终输出后，按同一边界提交主网络、预测网络和生成步。
     * @param item 本次验证的原始身份和位置。
     * @param ids 主模型已验证的实际候选，用于核对宽度和按需回报提交证据。
     * @param end 采样确认后的下一个输入位置，包含已验证的 X。
     * @return 该请求实际仍占用的页和槽。失效回执或回退异常须隔离模型。
     */
    ResourceUsage Retain(const BatchItem &item, const std::vector<uint32_t> &ids, uint32_t end) {
        try {
            auto &req = active.at(item.key.uuid);
            if (isolated || pending || !item.sampleStep || *item.sampleStep != req.step ||
                req.context != item.context || !(req.key == item.key) || !req.draftLength ||
                *req.draftLength + 1 != item.start || ids.size() != item.draftCount)
                throw std::logic_error("stale MoE verification");
            const auto pages = cache->Retain(item, end);
            if (prefix) cache->Publish(item, *req.prompt, stream, ids);
            req.tail = end - item.start - 1;
            req.draftLength = end - 1;
            if (std::getenv("WEAVEINFER_QWEN35_MTP_TRACE") && item.decodeId) {
                std::ostringstream line;
                line << "QWEN35_MTP " << req.context << ' ' << req.key.generation << ' ' << req.step
                     << ' ' << item.start << ' ' << end << ' ' << pages << ' ' << *req.draftLength
                     << ' ' << *item.decodeId;
                for (auto id : ids) line << ' ' << id;
                std::fprintf(stderr, "%s\n", line.str().c_str());
            }
            req.step += end - item.start;
            return {pages, 1, 0};
        } catch (...) {
            isolated = true;
            throw;
        }
    }

    /**
     * 本卡各层均通过独占页检查后才进入设备访问阶段。
     * @param items 本卡需要计算的有效行。
     * @param tokens 按有效行排列的输入位置，Decode 由设备取值。
     * @param expertRows 专家通信使用的统一行数，零表示本卡独立执行。
     * @param warmup 只在启动时置真，不能对外发布模拟输入生成的分数。
     * @param graphRows 零为普通执行，非零要求对应规格已捕获。预热时只执行捕获，不回放。
     * @return 缺页时返回假且未写入请求状态。设备提交异常仍由外层隔离。
     */
    bool Start(const std::vector<BatchItem> &items, std::vector<uint32_t> &tokens, uint32_t expertRows,
               bool warmup = false, uint32_t graphRows = 0) {
        driver.CheckDevice();
        ForwardGraph *selected = nullptr;
        if (graphRows) {
            if (items.empty() || graphRows < items.size() || expertRows || launched)
                throw std::logic_error("invalid MoE graph submission");
            selected = &graphs.at({graphRows, items.front().count});
            if (graphRows != items.size() && !selected->padding)
                throw std::logic_error("unsupported MoE graph padding");
            if (selected->graph.Active() == warmup) throw std::logic_error("invalid MoE graph state");
            selected->graph.RequireWritable(stream);
        }
        if (!cache->TryReserve(items)) return false;
        pending = true;
        for (const auto &item : items) cache->Start(item, stream);
        if (draft) {
            RequireWorkerCuda(cudaMemsetAsync(Failure(), 0, sizeof(uint32_t), stream), "reset MoE prediction status");
            for (const auto &item : items) Predict(item, tokens);
        }
        // 每轮更新输入和物理页指针，图内只借用固定地址的设备表。采样和预测仍在图外。
        index->Prepare(items, stream, &tokens, graphRows);
        auto forward = [&] {
            Forward(model, *index, expertRows ? expertRows : index->Rows(), blas, workspace, scratch,
                    Logits(), scores, Failure(), Targets());
        };
        if (!selected) {
            forward();
        } else if (index->Rows() != graphRows * items.front().count || index->Samples() != index->Rows()) {
            throw std::logic_error("invalid MoE graph shape");
        } else if (warmup) {
            selected->graph.Capture(stream, forward, [&] {
                RequireWorkerCuda(cudaStreamSynchronize(stream), "finish MoE graph warmup");
            });
        } else {
            selected->graph.Launch(stream);
            launched = selected;
        }
        if (draft && !(warmup && graphRows)) for (const auto &item : items) Align(item, warmup);
        RequireWorkerCuda(cudaMemcpyAsync(status, Failure(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                          "read MoE batch status");
        for (const auto &item : items) cache->Record(item);
        RequireWorkerCuda(cudaEventRecord(done, stream), "record MoE batch completion");
        return true;
    }

    /** 由 Worker 轮询一次。未完成不阻塞，设备异常或标记异常均禁止推进请求。 */
    bool Poll(const std::vector<BatchItem> &items) {
        const auto rc = cudaEventQuery(done);
        if (experts) ConfirmWorkerCollective(experts);
        if (rc == cudaErrorNotReady) return false;
        RequireWorkerCuda(rc, "check MoE batch completion");
        for (const auto &item : items)
            if (!cache->Complete(item, !*status)) throw std::logic_error("missing MoE slot event");
        if (*status) throw std::runtime_error("invalid MoE input or nonfinite output");
        if (launched) {
            launched->graph.Confirm();
            ++launched->replays;
            launched = nullptr;
        }
        pending = false;
        return true;
    }

    /**
     * 在本段设备访问完成后推进非验证输入，保证同轮分段和跨轮分块的预测历史一致。
     * @param item 已完成的 Prefill 段或普通解码项。候选验证必须经采样器确认后单独提交。
     */
    void CommitInput(const BatchItem &item) {
        auto &req = active.at(item.key.uuid);
        if (prefix) cache->Publish(item, *req.prompt, stream);
        if (item.prepareDraft) req.draftLength = item.start + item.count - 1;
        req.tail = 0;
        if (item.sampleStep) ++req.step;
    }

    /**
     * 在真实快照边界分段前向。先确保整批页数足够，合并同轮各请求的中间段，
     * 只在最后一批保留原采样顺序和 Decode 行。对外仍返回原计划的进度与新增页数。
     * @param items 预检过的有效项，返回时仅保留各自的末段，供异步完成路径确认。
     * @param tokens 紧凑输入。分段只拆 Prefill，Decode 保留设备输入引用和完整验证区间。
     * @param expertRows 专家通信行数，专家组的计划已经在协调端切至快照边界。
     * @return 首次提交前容量不足返回假。已写入后失败抛出异常，由调用方隔离本卡。
     */
    bool StartRanges(std::vector<BatchItem> &items, std::vector<uint32_t> &tokens, uint32_t expertRows) {
        if (!prefix || std::none_of(items.begin(), items.end(), [&](const BatchItem &item) {
                return cache->SegmentCount(item) < item.count;
            })) return Start(items, tokens, expertRows);
        if (expertRows) throw std::logic_error("expert Prefill crosses snapshot boundary");
        if (!cache->PrepareBatch(items)) return false;

        std::vector<BatchItem> parts;
        std::vector<uint32_t> inputs;
        for (;;) {
            parts.clear();
            inputs.clear();
            for (auto &item : items) {
                const auto n = cache->SegmentCount(item);
                if (n == item.count) continue;
                auto &part = parts.emplace_back(item);
                part.count = n;
                part.offset = uint32_t(inputs.size());
                part.sampleStep.reset();
                const auto begin = tokens.begin() + item.offset;
                inputs.insert(inputs.end(), begin, begin + n);
                item.offset += n;
                item.start += n;
                item.count -= n;
            }
            if (parts.empty()) break;
            if (!Start(parts, inputs, 0)) throw std::logic_error("lost MoE prefix capacity");
            RequireWorkerCuda(cudaEventSynchronize(done), "confirm MoE snapshot boundary");
            if (!Poll(parts)) throw std::logic_error("unconfirmed MoE snapshot boundary");
            for (const auto &part : parts) CommitInput(part);
        }

        for (auto &item : items) {
            const auto begin = tokens.begin() + item.offset;
            item.offset = uint32_t(inputs.size());
            inputs.insert(inputs.end(), begin, begin + item.count);
        }
        tokens.swap(inputs);
        if (!Start(items, tokens, 0)) throw std::logic_error("lost MoE tail capacity");
        return true;
    }

    /** 在恢复、批次完成和资源归还的确认点随回执上报两类容量。 */
    template<class Report>
    void ReportRoom(Report &report) const {
        if (!prefix) return;
        const auto room = cache->PageRoom();
        report.readyPages = room.first;
        report.safePages = room.second;
    }

    /**
     * 用临时槽捕获本卡普通解码或等长验证。仅捕获主模型前向，真实候选由图外预测。
     * 预热从位置零开始，直接提供占位输入。每次回放重新上传位置、页表和状态映射。
     * @param count 预热时的真实请求数，等于回放时的物理批次大小。
     * @param width 每请求输入位置数，普通解码为一，验证为真实输入加候选数。
     * @param padding 仅普通解码可在成功捕获后声明安全补齐能力。
     */
    void CaptureDecode(uint32_t count, uint32_t width, bool padding = false) {
        if (padding && width != 1) throw std::logic_error("invalid MoE verification padding");
        if (!graphs.try_emplace(std::make_pair(count, width)).second)
            throw std::logic_error("duplicate MoE graph shape");
        std::vector<BatchItem> items(count);
        std::vector<uint32_t> tokens(count * width, 0);
        for (uint32_t i = 0; i < count; ++i) {
            auto &item = items[i];
            item.key.uuid[0] = uint8_t(i + 1);
            item.key.generation = 1;
            item.context = cache->Acquire(item.key, positions);
            item.offset = i * width;
            item.count = width;
            item.phase = Phase::Decode;
            item.draftCount = width - 1;
            item.prepareDraft = width > 1;
            item.sampleStep = 1;
        }
        if (!Start(items, tokens, 0, true, count)) throw std::length_error("no MoE graph warmup pages");
        RequireWorkerCuda(cudaEventSynchronize(done), "confirm MoE graph capture");
        if (!Poll(items)) throw std::logic_error("unfinished MoE graph warmup");
        for (const auto &item : items) {
            if (item.draftCount) cache->Retain(item, item.start + item.count);
            cache->Release(item.key, item.context);
        }
        if (width == 1) {
            info.enabled.emplace_back("decode_graph_" + std::to_string(count));
            if (padding) {
                graphs.at({count, width}).padding = true;
                info.enabled.emplace_back("decode_graph_pad_" + std::to_string(count));
            }
            std::fprintf(stderr, "QWEN35_MOE_GRAPH ready rows=%u\n", count);
        } else {
            info.enabled.emplace_back("mtp_graph_" + std::to_string(count) + "_" + std::to_string(width));
            std::fprintf(stderr, "QWEN35_MOE_VERIFY_GRAPH ready rows=%u width=%u\n", count, width);
        }
    }

    /** 输出消费者、流和请求均已结束时才允许释放图，卸载回报不含预热和失败次数。 */
    void ReleaseGraphs() {
        for (auto &[shape, entry] : graphs) {
            if (!entry.graph.Active()) continue;
            entry.graph.Invalidate();
            const auto [count, width] = shape;
            const auto calls = static_cast<unsigned long long>(entry.replays);
            if (width == 1)
                std::fprintf(stderr, "QWEN35_MOE_GRAPH unloaded rows=%u replays=%llu\n", count, calls);
            else
                std::fprintf(stderr, "QWEN35_MOE_VERIFY_GRAPH unloaded rows=%u width=%u replays=%llu\n",
                             count, width, calls);
        }
    }

    /** 启动与扩池后均为新缓存绑定快照，活动状态和快照分别计入常驻量。 */
    void EnablePrefixes(const LoadParams &p) {
        if (!prefix) return;
        cache->EnablePrefixes(p.options.snapshotTokens, p.options.snapshotPages);
        storage.convolution += info.convolution.snapshots;
        storage.recurrent += info.recurrent.snapshots;
    }

    /**
     * 只准备本卡权重报告、缓存、索引与前向工作区，不提交专家通信。
     * @param p 当前加载参数，预算不足按固定槽位或可变工作区分类。
     * @param loader 本卡已绑定的权重计划。
     * @return 本卡扣除常驻分配后的剩余额度（字节）。设备或权重错误不能按容量不足降档。
     */
    uint64_t PrepareWarmup(const LoadParams &p, const Qwen35MoeShardLoader &loader) {
        const auto &c = model.Config();
        // 当前执行器应答帧的词表上限，拒绝无法编码的加载结果。
        if (c.positions < positions || c.vocab > 250000)
            throw std::invalid_argument("unsupported MoE positions or vocabulary");
        chunk = p.options.prefillLimit ? p.options.prefillLimit : positions;
        const auto slots = uint32_t(p.limits.slots);
        const auto rows = slots * std::max(chunk, 1u + c.draftLimit);
        info.modelType = p.modelType;
        info.vocabSize = info.vocabCount = c.vocab;
        info.capacity = p.limits;
        info.enabled = {"text", "greedy", "chunked_prefill", "preempt_release"};
        if (experts) info.enabled.push_back("expert_parallel");
        if (c.draftLimit) {
            selectDraft = p.options.selectDraft;
            info.enabled.push_back("mtp");
            info.enabled.push_back("mtp_max_" + std::to_string(c.draftLimit));
        }
        info.weightBytes = model.WeightBytes();
        info.layerPlanId = "qwen3_5_moe:";
        for (const auto &layer : c.layers) {
            info.layerPlanId += layer.full ? 'F' : 'L';
            info.layerPlanId += layer.denseWidth ? 'D' : 'S';
        }
        info.weights = loader.WeightReport();

        const auto per = Cache::Storage(c, pageSize, 1, 1);
        info.convolution.perSlot = per.convolution;
        info.recurrent.perSlot = per.recurrent;
        storage = Cache::Storage(c, pageSize, minimumPages, slots);
        const auto budget = p.options.modelStorageLimit;
        auto room = budget;
        auto charge = [&](uint64_t bytes, bool fixed) {
            if (bytes > room) throw WarmupCapacityError("insufficient MoE startup capacity", fixed && slots > 1);
            room -= bytes;
        };
        if (model.WeightBytes() <= budget && storage.kvPool > budget - model.WeightBytes())
            throw WarmupCapacityError("insufficient MoE context capacity", false, true);
        charge(model.WeightBytes(), true);
        charge(storage.convolution, true);
        charge(storage.recurrent, true);
        charge(storage.kvPool, true);
        prefix = p.options.prefixCache;
        if (prefix) {
            info.enabled.push_back("prefix_cache");
            // 活动槽需要多个候选状态，前缀快照只复制已保留的一份主模型状态。
            const auto banks = 1ull + c.draftLimit;
            info.convolution.snapshots = CacheBytes(per.convolution / banks, Cache::snapshotLimit);
            info.recurrent.snapshots = CacheBytes(per.recurrent / banks, Cache::snapshotLimit);
            charge(info.convolution.snapshots, true);
            charge(info.recurrent.snapshots, true);
        }
        auto need = ForwardBytes(model, rows);
        uint64_t draftBytes = 0;
        if (c.draftLimit) {
            need = std::max(need, DraftBytes(model, std::max(chunk, 1u + c.draftLimit)));
            kvBytes = CacheBytes(2ull * positions * c.kv, c.headDim);
            slotBytes = 2 * kvBytes + CacheBytes(2ull * c.hidden, 1u + c.draftLimit);
            const auto history = CacheBytes(slotBytes, slots);
            const auto targets = CacheBytes(2ull * c.hidden, rows);
            charge(history, true);
            charge(targets, false);
            draftBytes = history + targets;
        }
        if (need > SIZE_MAX - 255) throw std::overflow_error("MoE scratch alignment");
        scratch = (need + 255) & ~size_t(255);
        scores = size_t(slots) * c.vocab * (1u + c.draftLimit);
        const auto io = scores * sizeof(float) + sizeof(uint32_t);
        charge(io, true);
        charge(scratch, false);

        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, stream) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("MoE BLAS initialization failed");
        RequireWorkerCuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "MoE batch event");
        RequireWorkerCuda(cudaMallocHost(reinterpret_cast<void **>(&status), sizeof(uint32_t)), "MoE status");
        if (draftBytes) draft = static_cast<uint8_t *>(driver.Allocate(draftBytes));
        workspace = static_cast<uint8_t *>(driver.Allocate(scratch + io));
        cache = std::make_unique<Cache>(c, p.parallel.device, pageSize, minimumPages, slots, budget);
        EnablePrefixes(p);
        index = std::make_unique<BatchIndex>(*cache, rows, p.options.graph);
        charge(index->DeviceBytes(), false);
        info.residentScratch = draftBytes + scratch + io;
        return room;
    }

    /**
     * 在首轮专家通信前统一判定是否能预热。任一卡槽位不足时缩小分块也无效，
     * 优先反馈槽位限制。同类取最小失败 Rank，确保协调器先读哪张卡都得到同一原因。
     * @param p 当前加载配置，组大小已限制在 INT_MAX 以内。
     * @param loader 仅在本地准备期间借用。组通信和设备错误交由加载失败路径处置。
     */
    void Warmup(const LoadParams &p, const Qwen35MoeShardLoader &loader) {
        const auto world = p.parallel.world;
        const auto ready = world * 3u;
        auto localStatus = ready;
        uint64_t room = 0;
        try {
            room = PrepareWarmup(p, loader);
        } catch (const WarmupCapacityError &error) {
            if (!experts) throw;
            localStatus = p.parallel.rank + (error.contextOnly ? 0u : error.slotsOnly ? world : 2u * world);
        }
        if (experts) {
            const auto status = WorkerWarmupMin(experts, localStatus);
            if (status < ready) {
                const bool contextOnly = status < world;
                const bool slotsOnly = !contextOnly && status < 2u * world;
                throw WarmupCapacityError("MoE preflight capacity on expert rank " +
                    std::to_string(status % world) + (contextOnly ? ": context" : slotsOnly ? ": slots" : ": workspace"),
                    slotsOnly, contextOnly);
            }
        }

        const auto &c = model.Config();
        const auto slots = uint32_t(p.limits.slots);
        WarmupMemory sample{};
        sample.weights = model.WeightBytes();
        sample.activeState = sample.states = storage.convolution + storage.recurrent;
        // 预测 KV 和所有尾行在预热前已经实际分配。与驱动观测取最大值，禁止二次预留。
        sample.residentScratch = info.residentScratch;
        sample.kv = storage.kvPool;
        sample.vocab = c.vocab;
        sample.draftLimit = c.draftLimit;
        auto observe = [&] {
            const auto d = driver.Info();
            sample.total = d.total;
            sample.minFree = sample.samples ? std::min<uint64_t>(d.free, sample.minFree) : d.free;
            ++sample.samples;
        };

        BatchItem item{};
        item.key.uuid[0] = 1;
        item.key.generation = 1;
        item.context = cache->Acquire(item.key, positions);
        item.count = 1;
        item.sampleStep = 1;
        observe();
        std::vector<uint32_t> warmup{0};
        if (!Start({item}, warmup, experts ? 1 : 0, true)) throw std::length_error("no MoE warmup pages");
        observe();
        RequireWorkerCuda(cudaEventSynchronize(done), "warm up MoE forward");
        if (!Poll({item})) throw std::logic_error("missing MoE warmup");
        cache->Release(item.key, item.context);
        observe();
        if (p.options.graph) {
            for (uint32_t count = 1; count <= std::min(slots, 4u); ++count) {
                CaptureDecode(count, 1);
                observe();
                if (!c.draftLimit) continue;
                // 最大验证长度始终捕获，多请求另保留两候选规格。其他长度由公共计划在提交前选 Eager。
                if (count > 1 && c.draftLimit >= 4) {
                    CaptureDecode(count, 3);
                    observe();
                }
                CaptureDecode(count, c.draftLimit + 1);
                observe();
            }
            // 保留 1 至 4 行精确规格。增加一档单步图，不扩大 MTP 验证或分配请求槽。
            if (slots > 4) {
                const auto count = std::min(slots, 8u);
                CaptureDecode(count, 1, p.options.graphPadding && count > 5);
                observe();
            }
        }
        if (p.options.recordWarmup) p.options.recordWarmup(sample);
        if (!p.options.kvBudget || slots == 1) return;

        // 基础索引和两个状态池已经常驻。只从预热占用中扣回现有 KV 数据。
        const auto available = p.options.kvBudget(model.WeightBytes(), 0, storage.kvPool);
        const auto local = std::min<uint64_t>(available, room + storage.kvPool);
        if (local < storage.kvPool) throw WarmupCapacityError("insufficient MoE base KV capacity");
        // 前缀和图均已按槽上限预留映射。扩池时只更新映射内容，保留图借用的地址。
        const bool fixed = prefix || p.options.graph;
        const auto per = Cache::Storage(c, pageSize, 1, 1);
        const auto more = (local - storage.kvPool) / (per.kvPool + (fixed ? 0 : c.fullLayers * sizeof(Page)));
        if (!more) return;

        // 仅实例尚未发布且预热流完成时允许扩池，不能让新旧两套同时驻留。
        const auto maximum = p.options.cacheTokens ? ContextPages(p.options.cacheTokens) : minimumPages * slots;
        const auto pages = uint32_t(std::min<uint64_t>(std::min<uint64_t>(minimumPages * slots, maximum),
                                                       minimumPages + more));
        if (pages <= minimumPages) return;
        if (!fixed) index.reset();
        storage = Cache::Storage(c, pageSize, pages, slots);
        cache->Expand(c, p.parallel.device, pages, p.options.modelStorageLimit);
        EnablePrefixes(p);
        if (!fixed) {
            const auto rows = slots * std::max(chunk, 1u + c.draftLimit);
            index = std::make_unique<BatchIndex>(*cache, rows);
        }
        info.capacity.pages = pages;
    }
};

/** 本卡文本模型执行器。异步前向只有一个写入批次，各请求独立维护位置和代次。 */
class Executor final : public IModelExecutor {
    ncclComm_t experts;                  ///< 本地注册时借用的专用 EP 组。空值禁止多卡加载。
    const hicache::Runtime *host;       ///< 归属卡 Worker 的独立预算，借用至卸载，不持有主机页。
    std::shared_ptr<Prepared> prepared;  ///< 同一 Worker 预读的可选索引，首次匹配后消费。
    std::shared_ptr<Runtime> runtime;    ///< 已发布的运行环境，卸载前确认无使用者。
    ReleaseHistory released;            ///< 本实例的历史回执，仅保存主机元数据。

    /** 核对已确认的上一次采样步。按实际持有的本卡页返回回执，历史重放不再次操作缓存。 */
    Result<ReleaseInfo> Retire(RequestKey key, std::optional<ReleasePoint> point) {
        if (auto receipt = released.Find(key)) {
            if (point && !(point == receipt->preempt))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "conflicting MoE release", key};
            return receipt->info;
        }
        if (!runtime || runtime->isolated)
            return ExecutorError{Code::NOT_READY, Scope::Worker, "MoE model unavailable", key};
        auto &r = *runtime;
        const auto it = r.active.find(key.uuid);
        if (it == r.active.end())
            return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Request, "unknown MoE request", key};
        const auto &req = it->second;
        if (!(req.key == key))
            return ExecutorError{Code::GENERATION_MISMATCH, Scope::Request, "stale MoE release", key};
        try {
            const auto held = r.cache->Query(key, req.context);
            if (held.busy) return ExecutorError{Code::BUSY, Scope::Request, "MoE request in flight", key};
            if (point && (point->computed != held.completed || point->accepted != req.step - 1))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "wrong MoE release boundary", key};

            ReleaseInfo info{key, {{contextPool, req.context}}, {}};
            r.cache->DescribeRelease(info, req.context, pagePool);
            r.cache->Release(key, req.context);
            r.ReportRoom(info);
            r.active.erase(it);
            if (!released.Remember(info, point)) throw std::runtime_error("duplicate MoE receipt");
            return info;
        } catch (const std::exception &error) {
            r.isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, error.what(), key};
        }
    }

    /**
     * 校验整个计划后再预留。仅单卡普通批次可在预检阶段逐项拒绝非法 Prefill 和容量耗尽的普通 Decode。
     * @param input Worker 提交的本卡计划副本。紧凑排列只作用于前向和完成事件，回执保留原序。
     * @return 全部被拒绝时直接完成。身份、位置或代次异常仍拒绝整批，提交后失败隔离整卡。
     */
    Result<BatchSubmission> Submit(BatchInput input) {
        auto &r = *runtime;
        const auto slots = r.info.capacity.slots;
        if ((input.items.empty() && !experts) || input.items.size() > slots || r.pending || runtime.use_count() != 1)
            return ExecutorError{Code::BUSY, Scope::Batch, "invalid or busy MoE batch"};
        std::set<ContextRef> owners;
        std::vector<uint32_t> tokens;
        LogitsView scores;
        scores.stride = scores.vocabCount = r.info.vocabSize;
        BatchReport report;
        const ResidentKVLimit limit{r.info.capacity.pages, pageSize};
        // 已恢复的完整前缀页只读。先核对整批身份和原有占用，后续仅让有效行进入分段与快照发布。
        const bool isolateInput = input.allowInputRejection && !input.graphRows && !input.expertRows &&
                                  !experts && input.items.size() > 1 &&
                                  std::none_of(input.items.begin(), input.items.end(), [](const auto &item) {
                                      return item.draftCount != 0;
                                  });
        uint32_t offset = 0;
        size_t valid = 0;
        for (auto &item : input.items) {
            const auto it = r.active.find(item.key.uuid);
            if (it == r.active.end())
                return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Request, "unknown MoE batch request", item.key};
            const auto &req = it->second;
            if (!(req.key == item.key))
                return ExecutorError{Code::GENERATION_MISMATCH, Scope::Request, "stale MoE batch request", item.key};
            const uint64_t end = uint64_t(item.start) + item.count;
            const auto length = req.prompt->size();
            const bool resume = item.start == req.restored &&
                                CanResumeDecode(req.key, req.step - 1, length, req.restored);
            const bool prefill = !resume && item.start < length;
            // 公共 Worker 仅声明采样条件允许预测。本卡命中快照时不具备预测层历史，
            // 本代不回报下一轮预测额度，已下发的非法候选仍由下方检查拒绝。
            if (req.restored) item.prepareDraft = false;
            if (req.context != item.context || !owners.insert(item.context).second ||
                item.offset != offset || !item.count || item.count > UINT32_MAX - offset || !item.pageMap.empty() ||
                (item.prepareDraft && !r.draft) || (item.start && item.prepareDraft != bool(req.draftLength)) ||
                (req.draftLength && *req.draftLength + 1 != item.start) ||
                item.draftCount > r.model.Config().draftLimit || (item.draftCount && !item.prepareDraft) ||
                item.phase != (prefill ? Phase::Prefill : Phase::Decode) ||
                (resume && item.decodeId != req.prompt->back()) ||
                (prefill && (item.decodeToken || item.decodeId || item.draftCount)) ||
                (!prefill && (item.count != 1u + item.draftCount || !item.decodeToken || (r.prefix && !item.decodeId) ||
                              (item.decodeId && *item.decodeId >= r.info.vocabSize))) ||
                (!prefill && !item.sampleStep) ||
                (item.sampleStep && *item.sampleStep != req.step))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "invalid MoE append", item.key};

            const auto held = r.cache->Query(req.key, req.context);
            const char *message = prefill ? item.PrefillInputError(length, r.chunk) :
                                  item.start == req.capacity ? "decode exceeds request capacity" : nullptr;
            if (held.busy || held.completed != item.start || (message ? (!isolateInput || (!prefill && item.prepareDraft)) : end > req.capacity))
                return ExecutorError{Code::INVALID_STATE, Scope::Request, "invalid MoE append", item.key};

            // 校验原始偏移时计入被拒绝的项。拒绝项保留此前确认的占用，不申请页或分数行。
            offset += item.count;
            if (message) {
                ExecutorError error{Code::INVALID_ARGUMENT, Scope::Request, message, item.key};
                error.usage = ResourceUsage{held.pages, 1, 0};
                error.inputRejected = true;
                report.items.emplace_back(item.key, std::move(error));
                continue;
            }

            item.offset = uint32_t(tokens.size());
            if (prefill) tokens.insert(tokens.end(), req.prompt->begin() + item.start, req.prompt->begin() + end);
            else tokens.insert(tokens.end(), item.count, UINT32_MAX);
            ItemProgress progress{};
            progress.start = item.start;
            progress.count = item.count;
            progress.allocated.pages = limit.Additional(item.start, item.count);
            if (item.sampleStep) {
                progress.logitsRow = uint32_t(scores.rows.size());
                if (item.prepareDraft) progress.nextDraftLimit = r.model.Config().draftLimit;
                for (uint32_t n = 0; n <= item.draftCount; ++n)
                    scores.rows.push_back({item.key, *item.sampleStep + n});
            }
            report.items.emplace_back(item.key, std::move(progress));
            if (&input.items[valid] != &item) input.items[valid] = std::move(item);
            ++valid;
        }
        input.items.resize(valid);
        if (!valid && !experts) {
            // 整批没有设备提交，也要按批末协议报告原有页容量，不能把共享页提前算回可用空间。
            r.ReportRoom(report);
            return BatchSubmission{std::nullopt, Completion<BatchReport>(std::move(report))};
        }
        if (experts && (tokens.size() > input.expertRows || input.expertRows > slots * r.chunk))
            return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "invalid MoE communication rows"};

        std::optional<LogitsView> output;
        if (!scores.rows.empty()) {
            scores.buffer.data = std::shared_ptr<const void>(runtime, r.Logits());
            scores.buffer.bytes = scores.rows.size() * scores.stride * sizeof(float);
            output.emplace(std::move(scores));
        }
        if (!(input.graphRows ? r.Start(input.items, tokens, 0, false, input.graphRows)
                              : r.StartRanges(input.items, tokens, input.expertRows)))
            return ExecutorError{Code::RESOURCE_EXHAUSTED, Scope::Batch, "insufficient MoE pages"};
        size_t row = 0;
        for (auto &entry : report.items) {
            auto *progress = std::get_if<ItemProgress>(&entry.second);
            if (!progress) continue;
            const auto &item = input.items.at(row++);
            if (!item.draftCount) continue;
            const auto first = tokens.begin() + item.offset + 1;
            const std::vector<uint32_t> ids(first, first + item.draftCount);
            progress->verification.emplace(MtpVerification{ids,
                [held = runtime, item, ids](uint32_t end) { return held->Retain(item, ids, end); }});
        }
        Completion<BatchReport> complete([held = runtime, items = std::move(input.items), report = std::move(report)]()
            mutable -> std::optional<Result<BatchReport>> {
            try {
                if (!held->Poll(items)) return std::nullopt;
                bool verifying = false;
                for (const auto &item : items) {
                    if (item.draftCount) verifying = true;
                    else held->CommitInput(item);
                }
                // 空闲卡只执行专家通信，回执没有可附加本卡容量的请求行。
                if (!items.empty()) held->ReportRoom(report);
                if (verifying && held->prefix) {
                    // 所有请求的采样都完成后再读一遍。回退候选可能释放页，发布快照也可能改变引用。
                    report.retainedRoom = [held] {
                        if (held->isolated || held->pending) throw std::logic_error("unconfirmed MoE verification");
                        return held->cache->PageRoom();
                    };
                }
                return std::move(report);
            } catch (const ExecutorFailure &e) {
                held->isolated = true;
                return e.detail;
            } catch (const std::exception &e) {
                held->isolated = true;
                return ExecutorError{Code::COMPUTE_FAILED, Scope::Worker, e.what()};
            }
        });
        return BatchSubmission{std::move(output), std::move(complete)};
    }

public:
    Executor(std::shared_ptr<Prepared> startup, ncclComm_t group, const hicache::Runtime *tiers)
        : experts(group), host(tiers), prepared(std::move(startup)) {}

    Result<ModelInfo> LoadModel(const LoadParams &p) override {
        if (runtime) return ExecutorError{Code::BUSY, Scope::Worker, "MoE model already loaded"};
        const auto &group = p.parallel;
        if (host) {
            const auto &config = host->config;
            if (!p.options.prefixCache || !config.enabled || config.metrics ||
                !config.reloadExperiment.empty() || config.writePolicy == "write_back" ||
                (config.snapshotTokens && uint32_t(config.snapshotTokens) != p.options.snapshotTokens))
                return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "invalid MoE host cache options"};
        }
        if (p.modelType != "qwen3_5_moe" || group.rank >= group.world || group.world > uint32_t(INT_MAX) ||
            bool(experts) != (group.world > 1) || group.device < 0 ||
            p.modelDir.empty() || !p.options.contextLimit || p.options.contextLimit > kMaxProcessPositions ||
            p.limits.pages != ContextPages(p.options.contextLimit) || !p.limits.slots || p.limits.slots > kMaxLocalRequests ||
            p.limits.bytes || (p.options.graph && experts) || p.options.precision != "float16" ||
            (!p.options.prefixCache && (p.options.snapshotPages || p.options.snapshotTokens)) ||
            p.options.pageSize != pageSize ||
            (p.options.mtp && (experts || !p.options.selectDraft)) ||
            p.options.prefillLimit > p.options.contextLimit || (p.options.kvBudget && !p.options.recordWarmup))
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "requires Qwen3.5 MoE FP16 with a compatible execution mode and expert group"};
        for (const auto &feature : p.required)
            if (feature != "text" && feature != "greedy" && feature != "chunked_prefill" &&
                feature != "preempt_release" && !(experts && feature == "expert_parallel") &&
                !(p.options.prefixCache && feature == "prefix_cache") && !(p.options.mtp && feature == "mtp"))
                return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "unsupported MoE feature " + feature};
        try {
            const auto diagnostic = RegistrationDiagnostic(group);
            std::unique_ptr<Qwen35MoeShardLoader> loader;
            if (prepared && prepared->loader && prepared->directory == p.modelDir &&
                prepared->loader->Plan().rank == int(group.rank) && prepared->loader->Plan().world == int(group.world)) {
                // 启动预读只包含主网络。开启预测时须校验额外源，不能复用缺少预测层的计划。
                loader = std::move(prepared->loader);
                if (p.options.mtp) loader.reset();
            }
            if (!loader) loader = std::make_unique<Qwen35MoeShardLoader>(p.modelDir, group.rank, group.world, p.options.mtp);
            auto next = std::make_shared<Runtime>(p, *loader, experts);
            next->Warmup(p, *loader);
            if (host) {
                next->cache->EnableHost(*host);
                next->info.enabled.push_back("host_prefix");
                if (host->config.diskBytes) next->info.enabled.push_back("disk_prefix");
            }
            next->registration = diagnostic;
            // 扩池可能更换整个缓存实例，只公布预热结束时仍在所有者手中的物理页池。
            next->info.kvPools = next->cache->PoolReport(loader->Plan());
            ModelInfo response = next->info;
            runtime = std::move(next);
            return response;
        } catch (const ExecutorFailure &e) {
            return e.detail;
        } catch (const WarmupCapacityError &e) {
            return ExecutorError{e.contextOnly ? Code::CONTEXT_CAPACITY :
                                 e.slotsOnly ? Code::SLOT_CAPACITY : Code::WARMUP_CAPACITY, Scope::Worker, e.what()};
        } catch (const std::exception &e) {
            return ExecutorError{Code::LOAD_FAILED, Scope::Worker, e.what()};
        }
    }

    Completion<BeginInfo> BeginRequest(BeginParams p) override {
        const auto reject = [&](Code code, const char *reason) {
            return Completion<BeginInfo>(ExecutorError{code, Scope::Request, reason, p.key});
        };
        if (!runtime || runtime->isolated) return reject(Code::NOT_READY, "MoE model unavailable");
        auto &r = *runtime;
        if (p.positionBegin || p.retryPrefix || (p.restore && !r.prefix) || p.cancelled)
            return reject(Code::UNSUPPORTED, "MoE requires original input or recomputed history");
        if (!p.key.generation || p.key.uuid == RequestId{} || !p.input || p.input->empty() ||
            p.input->size() > p.capacityTokens || p.capacityTokens > r.positions || p.accepted >= p.input->size() ||
            (p.restore && (!p.restore->tokens || p.restore->tokens % pageSize || !p.restore->sources.empty() ||
                           p.restore->tokens >= p.input->size())) ||
            (p.accepted && p.key.generation == 1) ||
            std::any_of(p.input->begin(), p.input->end(), [&](uint32_t id) { return id >= r.info.vocabSize; }))
            return reject(Code::INVALID_ARGUMENT, "invalid MoE request");
        if (const auto it = r.active.find(p.key.uuid); it != r.active.end())
            return reject(BeginConflict(it->second.key, p.key), "active MoE request");
        if (released.AlreadyReleased(p.key))
            return reject(Code::GENERATION_MISMATCH, "already released MoE generation");
        if (r.active.size() >= r.info.capacity.slots) return reject(Code::BUSY, "no free MoE slot");

        // 分配槽只登记本卡身份，不提交设备访问。保存原始句柄，避免完成句柄构造失败后读取已移动的回执。
        ContextRef acquired = 0;
        bool restoring = false;
        try {
            BeginInfo info{p.key, 0, 0, {0, 1, 0}, false, contextPool};
            acquired = r.cache->Acquire(p.key, p.capacityTokens, uint32_t(p.input->size() - p.accepted));
            info.context = acquired;
            bool inserted = false;
            auto probe = RegistrationProbe::None;
            if (r.registration != RegistrationProbe::None && p.key.generation == 1 && r.active.size() == 1) {
                probe = r.registration;
                r.registration = RegistrationProbe::None;
            }
            try {
                if (probe == RegistrationProbe::Before) throw std::bad_alloc();
                inserted = r.active.emplace(p.key.uuid, Request{p.key, acquired, std::move(p.input),
                                                               p.capacityTokens, p.accepted + 1}).second;
                if (!inserted) throw std::logic_error("duplicate MoE request registration");
                if (probe == RegistrationProbe::After) throw std::bad_alloc();
                if (p.restore) {
                    auto &req = r.active.at(p.key.uuid);
                    // 恢复可能已经修改了缓存引用或提交了设备访问，不能再按纯登记失败处理。
                    restoring = true;
                    r.cache->Restore(info, *p.restore, *req.prompt, r.stream);
                    req.restored = info.restoredTokens;
                }
                return Completion<BeginInfo>(std::move(info));
            } catch (...) {
                if (inserted) r.active.erase(p.key.uuid);
                r.cache->Release(p.key, acquired);
                acquired = 0;
                throw;
            }
        } catch (const std::bad_alloc &) {
            if (!restoring && !acquired && r.RegistrationCleared(p.key.uuid))
                return Completion<BeginInfo>(ExecutorError{Code::RESOURCE_EXHAUSTED, Scope::Request,
                    "MoE request registration failed", p.key, std::nullopt, ResourceUsage{}});
            r.isolated = true;
            return Completion<BeginInfo>(ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker,
                                                       "unconfirmed MoE slot cleanup", p.key});
        } catch (const std::exception &e) {
            r.isolated = true;
            return Completion<BeginInfo>(ExecutorError{acquired ? Code::RESOURCE_UNKNOWN : Code::INTERNAL_ERROR,
                                                       Scope::Worker, e.what(), p.key});
        }
    }

    Result<BatchSubmission> ExecuteBatch(BatchInput input) override {
        if (!runtime || runtime->isolated) return ExecutorError{Code::NOT_READY, Scope::Worker, "MoE model unavailable"};
        if ((input.release && input.expertRows) || (!input.release && bool(input.expertRows) != bool(experts)) ||
            (experts && input.allowInputRejection))
            return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "inconsistent MoE expert participation"};
        if (input.localTokens || input.tokens.data || input.tokens.bytes || input.tokens.wait ||
            input.positions.data || input.positions.bytes || input.positions.wait || input.uncachedPosition)
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "unsupported MoE input"};
        if (input.graphRows) {
            if (experts || input.release || input.allowInputRejection || input.items.empty() ||
                input.graphRows < input.items.size())
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "invalid MoE graph batch"};
            const auto width = input.items.front().count;
            const auto spec = runtime->graphs.find({input.graphRows, width});
            if (spec == runtime->graphs.end() || !spec->second.graph.Active() ||
                (input.graphRows != input.items.size() && (width != 1 || !spec->second.padding)) ||
                std::any_of(input.items.begin(), input.items.end(), [width](const BatchItem &item) {
                    return item.phase != Phase::Decode || item.count != width || !item.sampleStep ||
                           item.draftCount != width - 1;
                }))
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "unavailable MoE graph shape"};
        }
        if (input.release) {
            if (!input.items.empty()) return ExecutorError{Code::INVALID_ARGUMENT, Scope::Batch, "mixed MoE release"};
            auto result = Retire(input.release->key, input.release->point);
            if (auto *error = std::get_if<ExecutorError>(&result)) return *error;
            BatchReport report;
            report.release = std::get<ReleaseInfo>(std::move(result));
            return BatchSubmission{std::nullopt, Completion<BatchReport>(std::move(report))};
        }
        try {
            return Submit(std::move(input));
        } catch (const ExecutorFailure &e) {
            runtime->isolated = true;
            return e.detail;
        } catch (const std::exception &e) {
            runtime->isolated = true;
            return ExecutorError{Code::COMPUTE_FAILED, Scope::Worker, e.what()};
        }
    }

    Completion<ReleaseInfo> EndRequest(EndParams p) override {
        if (p.reason == FinishReason::NONE)
            return Completion<ReleaseInfo>(ExecutorError{Code::INVALID_ARGUMENT, Scope::Request, "missing reason", p.key});
        return Completion<ReleaseInfo>(Retire(p.key, std::nullopt));
    }

    Result<StateSnapshot> QueryState(const StateQuery &p) const override {
        StateSnapshot state{};
        state.loaded = bool(runtime);
        if (!runtime || runtime->isolated) {
            if (!runtime && p.scope == QueryScope::Model && !p.uuid && !p.generation && !p.cacheStorage) return state;
            return ExecutorError{Code::NOT_READY, Scope::Worker, "MoE model unavailable"};
        }
        auto &r = *runtime;
        if (p.scope == QueryScope::Release) return released.QueryRelease(p);
        if (p.scope == QueryScope::Request) {
            if (!p.uuid || *p.uuid == RequestId{} || (p.generation && !*p.generation) || p.cacheStorage)
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "invalid MoE request query"};
            const auto it = r.active.find(*p.uuid);
            const RequestKey asked{*p.uuid, p.generation.value_or(0)};
            if (it == r.active.end())
                return ExecutorError{Code::REQUEST_NOT_FOUND, Scope::Operation, "unknown MoE request", asked};
            const auto key = it->second.key;
            if (p.generation && !(key == asked))
                return ExecutorError{Code::GENERATION_MISMATCH, Scope::Operation, "stale MoE query", asked};
            const auto held = r.cache->Query(key, it->second.context);
            state.request = RequestProgress{key, held.completed};
            state.usage = ResourceUsage{held.pages, 1, 0};
        } else {
            if (p.uuid || p.generation || (p.cacheStorage && p.scope != QueryScope::Resources))
                return ExecutorError{Code::INVALID_ARGUMENT, Scope::Operation, "unexpected MoE query key"};
            if (p.scope == QueryScope::Resources)
                state.usage = ResourceUsage{r.info.capacity.pages - r.cache->ReadyPages(), r.active.size(), 0};
            if (p.cacheStorage) state.storage = r.storage;
        }
        return state;
    }

    Result<ClearInfo> ClearCache(const ClearParams &p) override {
        if (!runtime || runtime->isolated)
            return ExecutorError{Code::NOT_READY, Scope::Worker, "MoE model unavailable"};
        if (!runtime->prefix || !std::holds_alternative<AllPrefixes>(p.scope))
            return ExecutorError{Code::UNSUPPORTED, Scope::Operation, "MoE prefix selection disabled"};
        if (runtime->pending || runtime.use_count() != 1)
            return ExecutorError{Code::BUSY, Scope::Operation, "MoE batch in flight"};
        try {
            auto &cache = *runtime->cache;
            const auto count = cache.ClearPrefixes();
            return ClearInfo{count, 0, runtime->info.capacity.pages - cache.ReadyPages()};
        } catch (const std::exception &e) {
            runtime->isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, e.what()};
        }
    }

    Result<Done> UnloadModel() override {
        if (runtime && runtime->isolated)
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, "MoE resources isolated"};
        if (runtime && (runtime->pending || !runtime->active.empty() || runtime.use_count() != 1))
            return ExecutorError{Code::BUSY, Scope::Worker, "MoE model in use"};
        try {
            if (runtime) runtime->ReleaseGraphs();
        } catch (const std::exception &e) {
            runtime->isolated = true;
            return ExecutorError{Code::RESOURCE_UNKNOWN, Scope::Worker, e.what()};
        }
        released.Clear();
        runtime.reset();
        return Done{};
    }
};

} // namespace

std::shared_ptr<Prepared> Prepare(const LoadParams &hint) {
    if (hint.modelType != "qwen3_5_moe" || hint.parallel.rank >= hint.parallel.world ||
        hint.parallel.world > uint32_t(INT_MAX))
        throw std::invalid_argument("unsupported MoE startup");
    auto prepared = std::make_shared<Prepared>();
    prepared->directory = hint.modelDir;
    prepared->loader = std::make_unique<Qwen35MoeShardLoader>(hint.modelDir, hint.parallel.rank, hint.parallel.world);
    return prepared;
}

void Register(ExecutorRegistry &registry, std::shared_ptr<Prepared> prepared, ncclComm_t experts,
              const hicache::Runtime *host) {
    registry.Register("qwen3_5_moe", [prepared = std::move(prepared), experts, host] {
        return std::make_unique<Executor>(prepared, experts, host);
    });
}

} // namespace weaveinfer::distributed::qwen35_moe
