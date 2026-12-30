#include "distributed/mtp.h"
#include "executor_worker.h"
#include "continuation_trace.h"
#include "expert_batch.h"
#include "distributed/process_sampling.h"
#include "compat_batch_executor.h"
#include "qwen35_executor.h"
#include "qwen35_moe_executor.h"
#include "worker_collective.h"
#include "worker_cuda.h"
#include <cuda_runtime_api.h>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <string_view>
#include <unistd.h>

namespace weaveinfer::distributed {
using sync_worker::Require;

/**
 * 将单卡诊断记录在栈上拼好后一次写入共享标准错误，避免多进程分段输出交错。
 * 只用于本文件中长度有界的数值记录。诊断失败不改变推理结果，不输出截断的格式串。
 * @param format 包含末尾换行的固定格式字符串。
 * @param ... 当前 Worker 的记录字段。
 */
__attribute__((format(printf, 1, 2)))
static void WriteWorkerRecord(const char *format, ...) {
    char line[1024];
    std::va_list args;
    va_start(args, format);
    const int size = std::vsnprintf(line, sizeof(line), format, args);
    va_end(args);
    if (size <= 0 || size_t(size) >= sizeof(line)) return;

    while (::write(STDERR_FILENO, line, size_t(size)) < 0 && errno == EINTR) {}
}

/** 仅本卡 Worker 持有的执行器预读任务，通信层不解读模型布局。 */
struct ExecutorWorker::Startup {
    std::optional<BatchSource> full; ///< 由相应模型适配器核对的本卡全注意力 TP 资源，注册后移交。
    std::shared_ptr<qwen35_moe::Prepared> moe; ///< MoE 独立读取索引，仅交给同目录和相同并行身份的加载。
    qwen35::DenseReader dense; ///< Qwen3.5 稠密文本的单次读取器，其他架构不得借用。
};

std::shared_ptr<ExecutorWorker::Startup> ExecutorWorker::Prepare(const LoadParams &hint) {
    auto startup = std::make_shared<Startup>();
    if (hint.modelType == "qwen3") startup->full = PrepareQwen3Batch(hint);
    else if (hint.modelType == "qwen2_moe") startup->full = PrepareQwen2MoeBatch(hint);
    else if (hint.modelType == "qwen3_5") startup->dense = qwen35::PrepareDense(hint);
    else if (hint.modelType == "qwen3_5_moe") startup->moe = qwen35_moe::Prepare(hint);
    else throw std::invalid_argument("unsupported startup model type");
    return startup;
}

ExecutorWorker::ExecutorWorker(ParallelConfig parallel, ncclComm_t comm, const hicache::Runtime *host,
                               std::shared_ptr<Startup> startup, bool graph, bool padding, bool expertParallel,
                               bool auditSampling, ProcessAllReduce *reduce, SamplingBenchmark benchmark)
    : parallel(parallel), comm(comm), expertParallel(expertParallel),
      vocabularyGroup(expertParallel ? ParallelConfig{parallel.device, 0, 1} : parallel),
      graphRequested(graph), graphPadding(padding), auditSampling(auditSampling),
      benchmark(benchmark),
      group(vocabularyGroup, expertParallel ? nullptr : comm,
            auditSampling || benchmark == SamplingBenchmark::Independent, benchmark == SamplingBenchmark::Cpu),
      memory(CudaMemoryDriver(parallel.device)) {
    if (benchmark != SamplingBenchmark::Disabled &&
        (auditSampling || (parallel.world != 2 && parallel.world != 4) || graph || expertParallel || host))
        throw std::invalid_argument("invalid sampling comparison");
    if (auditSampling && (parallel.world < 2 || graph || expertParallel))
        throw std::invalid_argument("invalid independent sampling audit");
    if (expertParallel) {
        if (graph || parallel.world < 2 || !startup || !startup->moe ||
            !WorkerCollective(parallel.device, parallel.rank, parallel.world, comm))
            throw std::invalid_argument("invalid expert worker configuration");
        // 本卡独立保存和回载 Attention 状态，专家通信组不接管主机页和临时磁盘文件。
        qwen35_moe::Register(registry, std::move(startup->moe), comm, host);
    } else if (startup && startup->full) {
        if (!reduce || host || graph || auditSampling || benchmark != SamplingBenchmark::Disabled)
            throw std::invalid_argument("unsupported scheduled TP features");
        RegisterFullAttentionBatch(registry, comm, *reduce, std::move(*startup->full));
    } else {
        RegisterQwen35Dense(registry, comm, host, startup ? std::move(startup->dense) : qwen35::DenseReader{});
        if (parallel.world == 1)
            qwen35_moe::Register(registry, startup ? std::move(startup->moe) : nullptr, nullptr, host);
    }
    if (const auto *trace = std::getenv("WEAVEINFER_EXECUTOR_LIFETIME_TRACE"))
        traceLifetime = std::string_view(trace) == "1";
    if (const auto *test = std::getenv("WEAVEINFER_TEST_GREEDY_FIRST_LOAD")) {
        if (!traceLifetime || parallel.world != 2 || std::string_view(test) != "1")
            throw std::invalid_argument("greedy admission check needs traced two-rank workers");
        greedyFirstLoad = parallel.rank == 0;
    }
    if (const auto *slots = std::getenv("WEAVEINFER_TRACE_DECODE_SLOTS"))
        traceDecodeSlots = slots[0] == '1' && !slots[1];
    if (const auto *dir = std::getenv("WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR"); dir && *dir) {
        // 独立采样核对时每卡都有真实采样输入。本卡上下文编号可能重合，按 Rank 隔离诊断证据。
        if (auditSampling) sampleTraceDir = std::string(dir) + "/rank" + std::to_string(parallel.rank);
        else if (!vocabularyGroup.rank) sampleTraceDir = dir;
        const auto *trace = std::getenv("WEAVEINFER_TRACE_VOCAB_SHARDS");
        if (trace && trace[0] == '1' && !trace[1]) vocabularyTraceDir = dir;
    }
}

/**
 * 逐卡保存本次实际参与词表汇总的本地 FP32 有效列，供诊断分片边界与全局 Token 的映射。
 * 仅在同步采样已确认而模型输出仍由当前批次持有时读取，不从汇总结果反向切片。
 * @param dir 当前会话独占的采样目录，文件名包含 Rank、上下文、代次和生成步。
 * @param rank 本 Worker 在副本内的编号。
 * @param item 输入行所属的请求，UUID 与代次由协调器下发。
 * @param view 当前批次的本卡分数矩阵，行宽为 stride，尾部填充不写出。
 * @param shard 传给本轮集合通信的本卡原始地址，采样结束后仍由 view 保持有效。
 * @param step 已核对行归属后的实际生成步。
 * @param token 本卡确认的广播结果。
 */
static void TraceVocabulary(const std::string &dir, uint32_t rank, const BatchItem &item,
                            const LogitsView &view, const float *shard, uint64_t step, uint32_t token) {
    std::vector<float> local(view.vocabCount);
    RequireWorkerCuda(cudaMemcpy(local.data(), shard, local.size() * sizeof(float), cudaMemcpyDeviceToHost),
                      "cannot read local vocabulary row");

    std::vector<uint8_t> header;
    protocol::PutKey(header, item.key);
    protocol::Put64(header, item.context);
    protocol::Put64(header, step);
    for (auto field : {rank, view.vocabBegin, view.vocabCount, view.stride, token}) protocol::Put32(header, field);
    const auto path = dir + "/vocab_" + std::to_string(rank) + "_" + std::to_string(item.context) + "_" +
                      std::to_string(item.key.generation) + "_" + std::to_string(step) + ".bin";
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wbx"), std::fclose);
    if (!file || std::fwrite(header.data(), 1, header.size(), file.get()) != header.size() ||
        std::fwrite(local.data(), sizeof(float), local.size(), file.get()) != local.size() ||
        std::fclose(file.release()) != 0)
        throw std::runtime_error("cannot record local vocabulary row");
}

/**
 * 显式采样诊断时，使用同一行有效分数和同一个随机数在 CPU 复核 GPU 结果。
 * 原始分数、请求参数、设备 ID 和参考 ID 均留在本卡进程的诊断目录。分歧时保留证据并报错。
 * @param dir 单次诊断独占的目录，已有同名证据时拒绝覆盖。
 * @param item 所属的提交项，含本卡上下文、UUID、代次和非空生成步。
 * @param token 本行实际采样结果。
 * @param scores 本行连续 FP32 有效词表，与采样共用一次设备完成确认。
 * @param sampling 当前请求初始化时保存的固定采样参数。
 * @param history 本行实际采样前的已接受输出，包含同轮已匹配候选。
 * @param uniform 本步已使用的随机数，贪心时为零。复核不能再次推进随机流。
 * @param source 本次 Decode 借用的设备位置，Prefill 记为 -1。
 * @param slot 本步实际写入的设备位置，不记录设备地址。
 * @param expertRank 专家组的物理 Rank。各卡独立签发上下文，文件须按卡隔离。普通 TP 留空。
 */
static void TraceSample(const std::string &dir, const BatchItem &item, uint32_t token,
                        const std::vector<float> &scores, const SamplingParameters &sampling,
                        const RepeatHistory &history, double uniform, int source, uint32_t slot, std::optional<uint32_t> expertRank) {
    const auto prefix = expertRank ? "rank" + std::to_string(*expertRank) + "_" : std::string{};
    const auto stem = prefix + std::to_string(item.context) + "_" + std::to_string(item.key.generation) + "_" +
                      std::to_string(*item.sampleStep);
    const auto path = dir + "/sample_" + stem + ".bin";
    std::unique_ptr<std::FILE, decltype(&std::fclose)> file(std::fopen(path.c_str(), "wbx"), std::fclose);
    if (!file || std::fwrite(item.key.uuid.data(), 1, item.key.uuid.size(), file.get()) != item.key.uuid.size() ||
        std::fwrite(&token, sizeof(token), 1, file.get()) != 1 ||
        std::fwrite(scores.data(), sizeof(float), scores.size(), file.get()) != scores.size() ||
        std::fclose(file.release()) != 0)
        throw std::runtime_error("cannot record worker sample");

    const auto mapping = dir + "/mapping_" + stem + ".txt";
    file.reset(std::fopen(mapping.c_str(), "wx"));
    if (!file || std::fprintf(file.get(), "%d %u\n", source, unsigned(slot)) < 0 ||
        std::fclose(file.release()) != 0)
        throw std::runtime_error("cannot record worker sample mapping");

    // 参数取自当前活动请求。即使沿用默认值，也记录完整身份和参数供逐步比对。
    std::vector<uint8_t> record;
    protocol::PutKey(record, item.key);
    protocol::Put64(record, item.context);
    protocol::Put64(record, *item.sampleStep);
    protocol::PutSamplingValues(record, sampling);
    if (sampling.repeatPenalty != 1) protocol::PutSamplingDouble(record, sampling.repeatPenalty);
    const auto params = dir + "/sampling_" + stem + ".bin";
    file.reset(std::fopen(params.c_str(), "wbx"));
    if (!file || std::fwrite(record.data(), 1, record.size(), file.get()) != record.size() ||
        std::fclose(file.release()) != 0)
        throw std::runtime_error("cannot record worker sampling parameters");

    if (sampling.temperature > 0) {
        // 精确还原本次使用的 53 位抽样整数，便于跨批次和重入核对。
        record.clear();
        protocol::PutKey(record, item.key);
        protocol::Put64(record, item.context);
        protocol::Put64(record, *item.sampleStep);
        protocol::Put64(record, uint64_t(uniform * 9007199254740992.0));
        const auto draw = dir + "/draw_" + stem + ".bin";
        file.reset(std::fopen(draw.c_str(), "wbx"));
        if (!file || std::fwrite(record.data(), 1, record.size(), file.get()) != record.size() ||
            std::fclose(file.release()) != 0)
            throw std::runtime_error("cannot record worker sampling draw");
    }

    const auto reference = SampleCpuRow(scores, sampling, uniform, history);
    const auto cpu = dir + "/reference_" + stem + ".bin";
    file.reset(std::fopen(cpu.c_str(), "wbx"));
    if (!file || std::fwrite(item.key.uuid.data(), 1, item.key.uuid.size(), file.get()) != item.key.uuid.size() ||
        std::fwrite(&reference, sizeof(reference), 1, file.get()) != 1 || std::fclose(file.release()) != 0)
        throw std::runtime_error("cannot record CPU reference sample");
    if (token != reference) throw std::runtime_error("GPU sample differs from CPU reference");
}

/**
 * 仅在验证会话中核对全组已经独立计算出的结果，不用任一卡的结果覆盖其他卡。
 * @param comm 本次验证专用的普通 TP 进程组通信句柄。
 * @param parallel 组内固定身份及参与卡数。
 * @param workspace 当前采样行已消费完毕的词表汇总区，临时存放 uint64[world, 6]。
 * @param bytes 该区可用字节数，下一行分数汇总前必须结束访问。
 * @param key 经过批次映射校验的本代请求身份。
 * @param step 正在核对的生成步。
 * @param draw 本步抽样整数，贪心时为 UINT64_MAX。
 * @param token 本卡真实采样结果。全组回读确认后才允许继续推进。
 */
static void CheckSamplingAgreement(ncclComm_t comm, ParallelConfig parallel, void *workspace, size_t bytes,
                                   const RequestKey &key, uint64_t step, uint64_t draw, uint32_t token) {
    if (!comm || !workspace || parallel.rank >= parallel.world || parallel.world < 2 ||
        bytes / sizeof(SamplingProof) < parallel.world)
        throw std::logic_error("invalid sampling audit workspace");

    const auto proof = MakeSamplingProof(key, step, draw, token);
    std::vector<SamplingProof> observed(parallel.world);
    const auto stream = cudaStreamPerThread;
    auto *send = static_cast<uint64_t *>(workspace) + size_t(parallel.rank) * proof.size();
    const auto copy = cudaMemcpyAsync(send, proof.data(), sizeof(proof), cudaMemcpyHostToDevice, stream);
    const auto gather = copy == cudaSuccess
        ? ncclAllGather(send, workspace, proof.size(), ncclUint64, comm, stream) : ncclSuccess;
    const auto read = copy == cudaSuccess && gather == ncclSuccess
        ? cudaMemcpyAsync(observed.data(), workspace, sizeof(proof) * parallel.world, cudaMemcpyDeviceToHost, stream)
        : cudaSuccess;
    // 即使提交中途失败，也必须等已借用的主机记录结束访问后才能离开当前作用域。
    const auto done = cudaStreamSynchronize(stream);
    RequireWorkerCuda(copy, "sampling audit upload");
    RequireNccl(gather, "sampling audit allgather");
    RequireWorkerCuda(read, "sampling audit readback");
    RequireWorkerCuda(done, "sampling audit completion");
    ConfirmWorkerCollective(comm);
    if (!MatchingSamples(proof, observed, parallel.world))
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Group, "independent sampling mismatch", key});

    const auto id = RequestIdText(key.uuid);
    WriteWorkerRecord("WEAVEINFER_SAMPLE_AGREEMENT %s %llu %llu %u %u %llu %u %zu\n", id.data(),
                 static_cast<unsigned long long>(key.generation), static_cast<unsigned long long>(step),
                 parallel.rank, parallel.world, static_cast<unsigned long long>(draw), token, sizeof(proof));
}

/**
 * 记录常规单行采样的设备路径和编码后回执大小。诊断只消费已回读的结果，不读取设备或增加通信。
 * @param parallel 本副本内的本卡编号和组大小。
 * @param group 在启动时固定的本卡计算和广播角色。
 * @param vocabulary 当前模型的一行 FP32 分片及实际 AllGather 宽度。
 * @param active 借用活动表标明本卡是否持有请求级随机流，不消耗随机数。
 * @param plan 该行的原始请求身份、资源代次和生成步。
 * @param reply 本卡完成采样后的结果，非根卡的 ID 仅用于本地一致性取证。
 * @param ahead 是否为一轮提前提交的单行计划。
 * @param body 完整编码后的回执消息体字节数，外层控制头单独计量。
 */
static void TraceSamplingTraffic(ParallelConfig parallel, const SamplingGroup &group,
                                 const VocabularyLogits &vocabulary, const sync_worker::ActiveRequests &active,
                                 const ExecutorCommand &plan, const ExecutorReply &reply, bool ahead, size_t body) {
    static const bool enabled = [] {
        const char *value = std::getenv("WEAVEINFER_SAMPLING_TRAFFIC");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    if (!enabled || !plan.step || plan.draftCount || reply.failedSample || !reply.rejectedInput.empty()) return;

    const auto id = RequestIdText(plan.key.uuid);
    const auto &part = vocabulary.Local();
    WriteWorkerRecord("WEAVEINFER_SAMPLING_TRAFFIC %s %llu %llu %u %u %u %u %u %u %u %u %u %u %zu %zu %zu %u %u %u\n",
                 id.data(), static_cast<unsigned long long>(plan.key.generation),
                 static_cast<unsigned long long>(plan.step), parallel.rank, parallel.world, part.total, part.begin,
                 part.count, vocabulary.GatherCount(), unsigned(group.Samples()), unsigned(group.Broadcasts()),
                 reply.token, unsigned(ahead), reply.logits.size(), protocol::kHeaderBytes, body,
                 unsigned(active.at(plan.key.uuid).random.has_value()), unsigned(reply.readyPages.has_value()),
                 unsigned(reply.safePages.has_value()));
}

/**
 * 汇总临时候选的词表分片。贪心和随机选择均须先核对本卡真实宽度与广播职责。
 * @param shard 执行器借出的连续设备 FP32 行。
 * @param columns 本卡有效列数。
 * @return 借用的完整分数，下一次汇总前必须消费完毕。
 */
const float *ExecutorWorker::DraftScores(const float *shard, uint32_t columns) {
    if (!vocabulary || !output || !mtpLimit || model.vocabSize != vocabulary->Local().total ||
        columns != vocabulary->Local().count || (parallel.world > 1 && !group.Broadcasts()))
        throw std::logic_error("invalid prediction sampling workspace");
    return vocabulary->Gather(shard, columns, gathered ? memory.Address(gathered) : nullptr, vocabulary->Bytes());
}

/**
 * 按请求绑定本轮随机预测入口。执行器可复制输入，所有副本按同一活动记录推进候选次序。
 * @param item 已通过本卡身份、容量和步号检查的验证行，贪心请求沿用加载回调。
 */
void ExecutorWorker::BindRandomDraft(BatchItem &item) {
    auto &request = active.at(item.key.uuid);
    if (!request.sampling.temperature) return;
    if (!item.sampleStep || !request.proposals.empty() || group.NeedsDraw(request.sampling) != request.random.has_value())
        throw std::logic_error("invalid random prediction binding");

    std::vector<double> draws;
    if (group.Samples()) {
        if (!sampling.draftRows || !scratch || request.accepted > UINT32_MAX)
            throw std::logic_error("missing random prediction workspace");
        if (!request.mtpStreams) request.mtpStreams.emplace(request.sampling.seed, uint32_t(request.accepted));
        draws = request.mtpStreams->Preview(*item.sampleStep, item.draftCount);
    }
    request.proposals.reserve(item.draftCount);
    item.sampleDraft = [this, key = item.key, step = *item.sampleStep, slot = request.resultSlot,
                        count = item.draftCount, draws = std::move(draws)](const float *shard, uint32_t columns) {
        auto &req = active.at(key.uuid);
        const auto offset = req.proposals.size();
        if (!(req.begin.key == key) || req.resultSlot != slot || step != req.accepted + 1 || offset >= count)
            throw std::logic_error("stale random prediction");
        auto history = req.history;
        if (req.sampling.Penalizes())
            for (auto id : req.proposals) history.Push(id);

        const auto *scores = DraftScores(shard, columns);
        auto *temporary = static_cast<float *>(memory.Address(output)) + model.capacity.slots;
        const auto id = SampleDraftToken(group, scores, temporary, req.sampling,
                                         group.Samples() ? draws.at(offset) : 0.0, sampling,
                                         scratch ? memory.Address(scratch) : nullptr, history,
                                         size_t(slot) * mtpLimit + offset);
        req.proposals.push_back(id);
        return id;
    };
}

/**
 * 保存解码后的请求顺序及本卡提交映射，异步完成时禁止借用下一轮批次位置。
 * @param plans 实际执行的有序请求，普通批次保留原顺序，提前批次已移除执行前失效项。
 * @param prefetch 仅普通批次有资格接收一个后继计划，不执行后继计算。
 * @param original 提前批次的完整原始消息，普通批次为空。
 * @param skipped 提前批次中已跳过的位置掩码。
 * @param graphRows 协调器已选定的本卡图规格，提前续算尾批固定为零。
 * @param expertRows EP 组内的固定通信行数，普通 TP 批次为零。
 * @return 已完成的逐请求应答，仍在进行时返回空并由本卡事件循环继续检查。
 */
std::vector<uint8_t> ExecutorWorker::Execute(std::vector<ExecutorCommand> plans,
                                              const std::function<void()> &prefetch,
                                              std::vector<ExecutorCommand> original, uint32_t skipped,
                                              uint32_t graphRows, uint32_t expertRows) {
    const bool verify = protocol::CheckMtpPlans(plans, mtpLimit);
    if (graphRows && (verify ? graphRows != plans.size() || !graphs.SelectVerification(plans)
                             : !graphs.Supports(plans.size(), graphRows)))
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker,
                               verify ? "unavailable mtp verification graph" : "unavailable decode graph"});

    auto *results = static_cast<float *>(memory.Address(output));
    sync_worker::SampleBindings bindings;
    auto submitted = sync_worker::PrepareBatch(plans, active, results, model.capacity.slots, mtpLimit, &bindings);
    if (verify)
        for (auto &item : submitted.items)
            if (item.draftCount) BindRandomDraft(item);
    const bool eligible = !mtpLimit && !verify && prefetch && std::all_of(plans.begin(), plans.end(), [&](const auto &cmd) {
        return cmd.step && !cmd.trace && active.at(cmd.key.uuid).guard.has_value();
    });
    // 图行数已经固定。提前计划也可能引用本批次的结果槽。两者都不能在本卡单独删行。
    // 跨卡路径不得单方面跳过集合通信。
    submitted.graphRows = graphRows;
    submitted.expertRows = expertRows;
    submitted.allowInputRejection = !verify && !graphRows && parallel.world == 1 && plans.size() > 1 && !eligible &&
                                    original.empty() && !releasing;
    if (traceLifetime)
        WriteWorkerRecord("WORKER_EXECUTOR %u %d batch %zu\n", unsigned(parallel.rank), int(getpid()), plans.size());
    auto submission = Require(executor->ExecuteBatch(submitted));
    return pending.Start(std::move(submission.completion),
        [this, plans = std::move(plans), original = std::move(original), skipped, bindings, allocation = output,
         submitted = std::move(submitted), logits = std::move(submission.logits)](BatchReport report) {
            // 分配编号优先于地址，即使新缓冲区复用了旧地址也不能接收旧完成。
            if (output != allocation) throw std::runtime_error("changed worker sample allocation");
            if (submitted.expertRows) {
                const protocol::ExpertLayout layout{parallel.rank, parallel.world, submitted.expertRows};
                if (plans.empty()) {
                    if (logits || !report.items.empty() || report.release || report.readyPages ||
                        report.safePages || report.retainedRoom)
                        throw std::runtime_error("idle expert worker returned local progress");
                    return protocol::EncodeExpertReplies(layout, plans, {});
                }
                return protocol::EncodeExpertReplies(layout, plans, Finish(plans, submitted, bindings, std::move(report), logits));
            }
            auto replies = Finish(plans, submitted, bindings, std::move(report), logits);
            const bool ahead = !original.empty();
            auto body = ahead ? protocol::EncodeAheadReplies(original, skipped, replies, parallel.rank)
                              : protocol::EncodePlanReplies(plans, replies, parallel.rank);
            if (plans.size() == 1 && !skipped)
                TraceSamplingTraffic(parallel, group, *vocabulary, active, plans.front(), replies.front(),
                                     ahead, body.size());
            return body;
        }, eligible ? prefetch : nullptr);
}

/**
 * 前向完成后核对原始上下文并按行采样。仅整批校验及采样成功才提交新 Token。
 * @param plans 提交时的实际任务列表。
 * @param submitted 本轮原始映射，设备采样槽由本卡持续持有。
 * @param bindings 提交时的读写位置，先检查全部目标再允许首个采样。
 * @param report 已消费一次的逐请求完成结果。
 * @param logits 仅需采样时存在的本卡 FP32 分数分片及有效行映射。
 * @return 按原提交顺序排列的行回执。
 */
std::vector<ExecutorReply> ExecutorWorker::Finish(const std::vector<ExecutorCommand> &plans,
                                                   const BatchInput &submitted,
                                                   const sync_worker::SampleBindings &bindings, BatchReport report,
                                                   const std::optional<LogitsView> &logits) {
    auto *results = static_cast<float *>(memory.Address(output));
    bindings.Check(submitted, active, results, model.capacity.slots);
    // 共享前缀可能已经发布，提前计划也可能已引用设备槽。两种情况均不能单独隔离当前批次。
    const bool isolateSampling = plans.size() > 1 && !releasing && (parallel.world == 1 || group.Broadcasts()) &&
        std::find(model.enabled.begin(), model.enabled.end(), "prefix_cache") == model.enabled.end();
    auto replies = sync_worker::FinishBatch(active, submitted, std::move(report), logits, vocabulary->Local(),
        [&](size_t index, size_t row, ExecutorReply &reply) {
            // 整批前向已完成，所有旧 ID 均已读完。未参批请求的结果槽保持不变。
            const auto &item = submitted.items[index];
            auto &request = active.at(item.key.uuid);
            const auto slot = request.resultSlot;
            if (slot >= model.capacity.slots || (item.decodeToken && item.decodeToken != results + slot))
                throw std::runtime_error("changed sample slot before write");
            // 所有进度和采样行已核对。被跳过的请求和中间 Prefill 块不会进入此回调。
            if (request.random.has_value() != group.NeedsDraw(request.sampling))
                throw std::logic_error("unexpected request sampling stream");

            // 借用已确认的连续单行，直至同步采样完成。诊断记录不改变协议的返回内容。
            const auto &view = *logits;
            const auto *shard = static_cast<const float *>(view.buffer.data.get()) + row * view.stride;
            const auto *scores = vocabulary->Gather(shard, view.stride, gathered ? memory.Address(gathered) : nullptr,
                                                    vocabulary->Bytes());
            // 单卡别名引用原分数，多卡借用 Worker 托管的汇总区。同步采样完成后才处理下一行。
            DeviceBuffer buffer{std::shared_ptr<const void>(view.buffer.data, scores), sizeof(float) * model.vocabSize, {}};
            LogitsView single{std::move(buffer), model.vocabSize, 0, model.vocabSize, {view.rows[row]}};
            std::vector<float> local;
            auto *trace = !vocabularyGroup.rank && plans[index].trace ? &reply.logits :
                          (sampleTraceDir.empty() ? nullptr : &local);
            const auto step = view.rows[row].step;
            const double uniform = request.random ? request.random->Draw(step) : 0.0;
            const double acceptance = request.mtpStreams ? request.mtpStreams->Advance(step) : 0.0;
            // 验证行只借用本轮已匹配的前缀。任何一行失败都不能将暂存的历史写回其他请求。
            auto history = request.history;
            if (request.sampling.Penalizes() && reply.verified)
                for (auto accepted : reply.verified->prefix) history.Push(accepted);
            const bool needsScratch = group.Samples() && (request.random || history.count);
            auto *workspace = needsScratch ? memory.Address(scratch) : nullptr;
            MtpSamplingRow verification{};
            if (request.random && item.draftCount && step - *item.sampleStep < item.draftCount) {
                const size_t offset = step - *item.sampleStep;
                if (!request.mtpStreams) throw std::logic_error("missing acceptance random stream");
                verification = {sampling.Draft(workspace, size_t(slot) * mtpLimit + offset),
                                request.proposals.at(offset), acceptance};
            }
            const auto token = SampleDeviceRow(group, single, results + slot, request.sampling, uniform,
                                               sampling, workspace, trace, history, verification);

            auto verifyRow = [&] {
                // 采样已同步读取本行所有分数。仅诊断组可在下一行汇总前短时复用该工作区。
                const uint64_t draw = request.random ? uint64_t(uniform * 9007199254740992.0) : UINT64_MAX;
                CheckSamplingAgreement(comm, parallel, memory.Address(gathered), vocabulary->Bytes(),
                                       item.key, step, draw, token);
            };
            if (auditSampling) verifyRow();
            if (benchmark == SamplingBenchmark::Independent &&
                !warmup.Check(item.key, step, token, verifyRow))
                throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Group,
                                       "sampling comparison differs from verified warmup", item.key});

            if (traceDecodeSlots && !item.draftCount) {
                // 前向实际消费的 ID 由执行器在覆盖设备槽前另行取证。这里记录已校验的源槽和预期 ID。
                const auto id = RequestIdText(item.key.uuid);
                WriteWorkerRecord("WORKER_DECODE_SLOT %u %u %s %llu %llu %llu %zu %zu %u %u %u %d %u %d %u %llu\n",
                             parallel.rank, parallel.world, id.data(),
                             static_cast<unsigned long long>(item.key.generation),
                             static_cast<unsigned long long>(item.context),
                             static_cast<unsigned long long>(view.rows[row].step), index, submitted.items.size(),
                             item.start, item.count, item.offset, item.decodeToken ? int(item.decodeToken - results) : -1,
                             slot, item.decodeId ? int(*item.decodeId) : -1, token,
                             static_cast<unsigned long long>(request.random ? uint64_t(uniform * 9007199254740992.0)
                                                                            : UINT64_MAX));
            }
            if (!vocabularyTraceDir.empty())
                TraceVocabulary(vocabularyTraceDir, parallel.rank, item, view, shard, view.rows[row].step, token);
            if (!sampleTraceDir.empty()) {
                const int source = item.decodeToken ? int(item.decodeToken - results) : -1;
                auto sampled = item;
                sampled.sampleStep = view.rows[row].step;
                TraceSample(sampleTraceDir, sampled, token, *trace, request.sampling, history, uniform, source, slot,
                            expertParallel ? std::optional<uint32_t>{parallel.rank} : std::nullopt);
            }
            return token;
        }, isolateSampling, [this] {
            if (parallel.world > 1) ConfirmWorkerCollective(comm);
        }, mtpLimit);

    // 采样卡无法保留分布或运行普通 CPU 对照时，借用现有的逐请求最小额度让全组回退。
    if (mtpLimit && group.Samples() && !sampling.draftRows) {
        for (size_t i = 0; i < replies.size(); ++i) {
            auto &req = active.at(plans[i].key.uuid);
            if (req.random) replies[i].nextDraftLimit = req.nextDraftLimit = 0;
        }
    }
    return replies;
}

/**
 * 非阻塞检查当前归还。同一操作只在设备访问结束且使用权核销完成后编码一次最终回执。
 * @return 仍在进行时为空，归属不明或模型错误时抛异常并终止该 Worker。
 */
std::optional<std::vector<uint8_t>> ExecutorWorker::PollRelease() {
    if (!releasing) throw std::logic_error("missing pending release");
    auto result = releasing->Poll(active, model.vocabSize);
    if (!result) return std::nullopt;
    auto bytes = protocol::EncodeReply(releasing->Command(), *result);
    releasing.reset();
    return bytes;
}

/**
 * 读取普通归还的独立证据。活动记录仍在、代次不符或模型无法确认时不返回成功。
 * @param original 本连接首发且已经过通信层匹配的归还命令。
 * @return 依据本代历史生成的回执，调用者还要逐字节核对首发结果。失败交给进程组隔离。
 */
std::vector<uint8_t> ExecutorWorker::QueryRelease(const ExecutorCommand &original) const {
    const auto &key = original.key;
    if (!executor || original.op != ExecutorOp::EndRequest || releasing || active.count(key.uuid))
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker, "release still active", key});

    const auto state = Require(executor->QueryState({QueryScope::Release, key.uuid, key.generation}));
    if (!state.loaded || state.request || !state.usage || state.usage->slots || state.usage->pages || state.usage->bytes ||
        !state.released || !(state.released->key == key) || state.released->returned.empty() ||
        !state.released->DistinctResources())
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker, "unverified release", key});

    ExecutorReply reply{model.vocabSize};
    reply.sharedPages = state.released->sharedPages;
    reply.readyPages = state.released->readyPages;
    reply.safePages = state.released->safePages;
    return protocol::EncodeReply(original, reply);
}

/**
 * 在本卡通信区对候选位置原地求交。采样结果与候选协商按指令顺序独占此区。
 * @param flags 主机端连续的 0/1 候选标记，返回时为全组交集。
 * @param count 固定标记数，单位字节。
 */
void ExecutorWorker::IntersectPrefix(uint8_t *flags, size_t count) {
    if (!gathered || !vocabulary) throw std::logic_error("missing TP prefix workspace");
    IntersectWorkerFlags(comm, flags, count, memory.Address(gathered), vocabulary->Bytes());
}

/**
 * 处理一次本卡上下文初始化，成功时核对本次协商已结束。
 * @param cmd 含完整输入或同一代的恢复重试，输入所有权随执行记录保存。
 * @return 编码后的回执，空表示等待后续设备完成。明确拒绝交给外层完成必要的前缀协商。
 */
std::vector<uint8_t> ExecutorWorker::Begin(ExecutorCommand cmd) {
    if (benchmark == SamplingBenchmark::Independent) {
        if (!active.empty() || cmd.step || cmd.retryPrefix || cmd.restoreLimit)
            throw std::invalid_argument("sampling comparison requires isolated fresh requests");
        warmup.Begin(cmd.key, cmd.prompt, cmd.sampling);
    }
    const auto current = active.find(cmd.key.uuid);
    uint32_t slot = 0;
    if (cmd.retryPrefix) {
        if (current == active.end())
            throw ExecutorFailure({ExecutorCode::REQUEST_NOT_FOUND, ErrorScope::Request,
                                   "stale worker prefix retry", cmd.key});
        if (current->second.outputInvalid)
            throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Request,
                                   "cannot retry with invalid request state", cmd.key});
        if (!(current->second.begin.key == cmd.key))
            throw ExecutorFailure({ExecutorCode::GENERATION_MISMATCH, ErrorScope::Request,
                                   "stale worker prefix retry", cmd.key});
        if (current->second.computed != current->second.begin.restoredTokens || current->second.sample)
            throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Request,
                                   "stale worker prefix retry", cmd.key});
        const auto &last = current->second.begin;
        if (cmd.retryPrefix != (last.declinedPrefix ? last.declinedPrefix : last.restoredTokens))
            throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Request,
                                   "worker prefix position mismatch", cmd.key});
        slot = current->second.resultSlot;
    } else {
        if (current != active.end()) {
            const auto code = BeginConflict(current->second.begin.key, cmd.key);
            if (cmd.key.generation == 1) throw BeginRejected(cmd.key, code, "busy worker request slot");
            throw ExecutorFailure({code, ErrorScope::Request, "busy worker request slot", cmd.key});
        }
        // 未发出模型初始化，输入错误和身份冲突都不会影响既有上下文。
        const auto outside = [&](uint32_t id) { return id >= model.vocabSize; };
        if (cmd.key.generation == 1 && std::any_of(cmd.prompt.begin(), cmd.prompt.end(), outside))
            throw BeginRejected(cmd.key, ExecutorCode::INVALID_ARGUMENT, "input token outside vocabulary");
        if (cmd.guard && std::any_of(cmd.guard->eos.begin(), cmd.guard->eos.end(), outside)) {
            if (cmd.key.generation == 1)
                throw BeginRejected(cmd.key, ExecutorCode::INVALID_ARGUMENT, "invalid continuation EOS");
            throw ExecutorFailure({ExecutorCode::INVALID_ARGUMENT, ErrorScope::Request,
                                   "invalid continuation EOS", cmd.key});
        }

        slot = sync_worker::FirstFreeSlot(active, model.capacity.slots);
        if (slot == model.capacity.slots) {
            if (cmd.key.generation == 1)
                throw BeginRejected(cmd.key, ExecutorCode::BUSY, "no free worker request slot");
            throw ExecutorFailure({ExecutorCode::RESOURCE_EXHAUSTED, ErrorScope::Request,
                                   "busy worker request slot", cmd.key});
        }
    }

    const auto key = cmd.key;
    const bool newAllocation = !cmd.retryPrefix && key.generation;
    // 重新准入时 prompt 末尾的 step 项才是已接受输出。只取窗口内的部分，与恢复页数无关。
    RepeatHistory history;
    if (!cmd.retryPrefix && cmd.sampling.Penalizes() && cmd.step) {
        if (cmd.step >= cmd.prompt.size()) throw std::runtime_error("invalid replay history size");
        const auto count = std::min<uint64_t>(cmd.step, RepeatHistory::window);
        for (size_t i = cmd.prompt.size() - count; i < cmd.prompt.size(); ++i) {
            if (cmd.prompt[i] >= model.vocabSize) throw std::runtime_error("replay history outside vocabulary");
            history.Push(cmd.prompt[i]);
        }
    }
    BeginParams params{key, {}, 0, cmd.capacity, std::nullopt};
    if (!cmd.retryPrefix) {
        try {
            params.input = std::make_shared<const std::vector<uint32_t>>(std::move(cmd.prompt));
        } catch (const std::bad_alloc &) {
            if (!newAllocation) throw;
            throw BeginRejected(key, ExecutorCode::RESOURCE_EXHAUSTED, "request input allocation failed",
                                0, ResourceUsage{});
        }
    }
    params.retryPrefix = cmd.retryPrefix;
    params.accepted = cmd.step;
    if (cmd.restoreLimit) params.restore = RestorePlan{cmd.restoreLimit, {}, cmd.restorePages};
    const auto replay = cmd.step && cmd.restoreLimit ? params.input : TokenBufferRef{};
    if (traceLifetime)
        WriteWorkerRecord("WORKER_EXECUTOR %u %d begin %zu\n", unsigned(parallel.rank), int(getpid()), active.size());
    auto begin = executor->BeginRequest(std::move(params));
    return pending.Start(std::move(begin), [this, cmd = std::move(cmd), slot, history, replay](BeginInfo info) mutable {
        prefixVote.Confirm();
        auto response = sync_worker::FinishBegin(active, model, cmd, slot, std::move(info),
                                                  group.NeedsDraw(cmd.sampling), history, replay);
        if (const auto token = active.at(cmd.key.uuid).restoredToken) {
            // 只为完整恢复写入新代次的独占槽。先确认本卡拷贝完成，再允许任意模型流读取。
            auto *results = static_cast<float *>(memory.Address(output));
            if (!results) throw std::runtime_error("missing restored sample storage");
            const float value = static_cast<float>(*token);
            const auto stream = cudaStreamPerThread;
            RequireWorkerCuda(cudaMemcpyAsync(results + slot, &value, sizeof(value), cudaMemcpyHostToDevice, stream),
                              "restore accepted decode input");
            RequireWorkerCuda(cudaStreamSynchronize(stream), "confirm restored decode input");
        }
        return protocol::EncodeReply(cmd, response);
    }, nullptr, newAllocation ? &key : nullptr);
}

/**
 * 检查原始提交，不重发初始化指令。尚未完成前缀协商的延迟申请沿用提交时的失败处理。
 * @return 未完成返回空值，完成返回编码结果。异常保留原作用域，由调用方隔离。
 */
std::optional<std::vector<uint8_t>> ExecutorWorker::PollExecution() {
    return prefixVote.Guard([this] { return pending.Poll(); },
                            [this](uint8_t *flags, size_t count) { IntersectPrefix(flags, count); });
}

std::vector<uint8_t> ExecutorWorker::Dispatch(
        const std::vector<uint8_t> &payload, const std::function<void()> &prefetch,
        const std::function<uint32_t()> &revoked) {
    if (pending.Pending()) throw std::logic_error("command during pending execution");
    if (protocol::Get32(payload, 0) == uint32_t(ExecutorOp::ExecuteBatch) && protocol::Get32(payload, 4)) {
        if (!executor) throw ExecutorFailure({ExecutorCode::NOT_READY, ErrorScope::Operation, "no model loaded"});
        if (expertParallel) {
            auto batch = protocol::DecodeExpertBatch(payload);
            if (batch.layout.rank != parallel.rank || batch.layout.world != parallel.world || releasing)
                throw ExecutorFailure({ExecutorCode::INVALID_STATE, ErrorScope::Group, "expert batch mismatch"});
            return Execute(std::move(batch.plans), {}, {}, 0, 0, batch.layout.rows);
        }
        const bool ahead = protocol::IsAhead(payload);
        uint32_t graphRows = 0;
        auto plans = protocol::DecodePlans(payload, ahead, &graphRows);
        ContinuationTrace::MarkBatch(plans, ahead);
        if (releasing && (ahead || std::any_of(plans.begin(), plans.end(), [&](const ExecutorCommand &plan) {
            return releasing->Owns(plan.key);
        }))) throw ExecutorFailure({ExecutorCode::BUSY, ErrorScope::Batch, "batch conflicts with pending release"});
        if (!ahead) return Execute(std::move(plans), prefetch, {}, 0, graphRows);
        if (mtpLimit)
            throw ExecutorFailure({ExecutorCode::UNSUPPORTED, ErrorScope::Batch,
                                   "cannot submit ahead of unconfirmed verification"});

        // 即使整批均已取消，错代、位置或设备结果映射错误也不能隐藏。
        sync_worker::PrepareBatch(plans, active, static_cast<float *>(memory.Address(output)), model.capacity.slots);
        auto skipped = protocol::Get32(payload, 12);
        if (revoked) skipped |= revoked();
        const auto now = protocol::Clock::now().time_since_epoch();
        skipped |= sync_worker::StoppedRows(plans, active,
                                            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
        if (parallel.world > 1) {
            // 确认首轮采样后才借用词表汇总区。开始协商即固定本次提交，迟到的撤销在交付前处理。
            if (!gathered || !vocabulary) throw std::logic_error("missing TP continuation workspace");
            skipped = sync_worker::AgreeContinuation(plans.size(), skipped, [&](uint8_t *flags, size_t count) {
                IntersectWorkerFlags(comm, flags, count, memory.Address(gathered), vocabulary->Bytes());
            });
        }

        std::vector<ExecutorCommand> ready;
        for (size_t i = 0; i < plans.size(); ++i)
            if (!(skipped & (1u << i))) ready.push_back(plans[i]);
        if (ready.empty()) return protocol::EncodeAheadReplies(plans, skipped, {}, parallel.rank);
        return Execute(std::move(ready), {}, std::move(plans), skipped, 0);
    }
    auto cmd = protocol::DecodeCommand(payload);
    if (!executor && cmd.op != ExecutorOp::LoadModel)
        throw ExecutorFailure({ExecutorCode::NOT_READY, ErrorScope::Operation, "no model loaded"});
    // 只有在调用模型或改变资源所有权之前，才能明确反馈原实例仍可用。
    if (cmd.op == ExecutorOp::LoadModel && executor) throw ModelBusy("model already loaded");
    if (cmd.op == ExecutorOp::UnloadModel && (releasing || !active.empty()))
        throw ModelBusy("worker requests still in use");
    if (releasing && cmd.op != ExecutorOp::QueryState)
        throw ExecutorFailure({ExecutorCode::BUSY, ErrorScope::Operation, "control conflicts with pending release"});
    ExecutorReply reply;
    reply.vocab = model.vocabSize;
    switch (cmd.op) {
        case ExecutorOp::LoadModel: {
            if (!active.empty())
                throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker, "orphaned worker requests"});
            if (expertParallel && cmd.mtp)
                throw ExecutorFailure({ExecutorCode::UNSUPPORTED, ErrorScope::Group, "unsupported expert features"});
            if ((auditSampling || benchmark != SamplingBenchmark::Disabled) &&
                (cmd.modelType != "qwen3_5" || cmd.mtp || cmd.prefix))
                throw ExecutorFailure({ExecutorCode::UNSUPPORTED, ErrorScope::Group, "unsupported sampling audit"});
            auto candidate = Require(registry.Create(cmd.modelType));
            if (traceLifetime)
                WriteWorkerRecord("WORKER_EXECUTOR %u %d create %s\n", unsigned(parallel.rank), int(getpid()), cmd.modelType.c_str());
            const auto device = parallel.device;
            LoadParams params{cmd.modelDir, cmd.modelType, parallel, {ContextPages(cmd.contextLimit), cmd.requestSlots, 0}, {}, {"text", "greedy"}};
            if (expertParallel) params.required.push_back("expert_parallel");
            // 预测链逐候选串行消费，整卡共享一个临时槽，不能覆盖仍待主模型读取的上轮输出。
            const size_t resultBytes = sizeof(float) * (size_t(cmd.requestSlots) + (cmd.mtp ? 1 : 0));
            auto startup = memory.BeginLoad(resultBytes, cmd.gpuMemoryUtilization);
            params.options.modelStorageLimit = startup.modelStorageLimit;
            params.options.prefillLimit = cmd.prefillLimit;
            params.options.contextLimit = cmd.contextLimit;
            params.options.cacheTokens = cmd.cacheTokens;
            params.options.mtp = cmd.mtp;
            if (cmd.mtp) {
                params.required.push_back("mtp");
                params.options.selectDraft = [this, slot = cmd.requestSlots](const float *shard, uint32_t columns) {
                    if (model.capacity.slots != slot) throw std::logic_error("changed prediction slot count");
                    const auto *scores = DraftScores(shard, columns);
                    auto *temporary = static_cast<float *>(memory.Address(output)) + slot;
                    return SelectDraftToken(group, scores, model.vocabSize, temporary);
                };
            }
            params.options.graph = graphRequested;
            params.options.graphPadding = graphPadding;
            if (cmd.prefix) {
                params.options.prefixCache = true;
                params.options.snapshotTokens = cmd.prefix->tokens;
                params.options.snapshotPages = cmd.prefix->pages;
                params.required.push_back("prefix_cache");
                if (vocabularyGroup.world > 1) {
                    // 只捕获长寿命的 Worker。初始化与逐行采样串行，采样返回前已完成通信区消费。
                    params.options.intersectPrefixes = [this](uint8_t *flags, size_t count) {
                        prefixVote.Submit(flags, count, [this](uint8_t *bits, size_t size) {
                            IntersectPrefix(bits, size);
                        });
                    };
                }
            }
            if (greedyFirstLoad && (cmd.mtp || graphRequested || auditSampling ||
                                    benchmark != SamplingBenchmark::Disabled))
                throw std::invalid_argument("greedy admission check requires ordinary eager execution");
            params.options.recordWarmup = [&](const WarmupMemory &sample) {
                const auto rows = sampleTraceDir.empty() ? size_t(cmd.requestSlots) * sample.draftLimit : 0;
                // 首次加载实际省去排序工作区。能力仍由分配结果决定，准入与设备检查不变。
                sampling = group.Samples() && !greedyFirstLoad ? PlanSampling(sample.vocab, rows)
                                                               : SamplingWorkspace{sample.vocab};
                vocabulary.emplace(sample.vocab, device, vocabularyGroup.rank, vocabularyGroup.world,
                                   expertParallel ? nullptr : comm);
                if (sampling.Bytes() > SIZE_MAX - vocabulary->Bytes())
                    throw std::overflow_error("sampling and vocabulary workspace overflow");
                try {
                    startup.RecordWarmup(sample, sampling.Bytes() + vocabulary->Bytes());
                } catch (const WarmupCapacityError &) {
                    // RecordWarmup 在所有容量检查通过后才记账。可选分布行不足时保留基础解码能力。
                    if (!sampling.draftRows) throw;
                    sampling.draftRows = 0;
                    startup.RecordWarmup(sample, sampling.Bytes() + vocabulary->Bytes());
                }
                WriteWorkerRecord("WORKER_SAMPLING_MEMORY vocab=%u stride=%zu temporary=%zu bytes=%zu\n",
                             sampling.vocab, sampling.stride, sampling.temporary, sampling.Bytes());
                if (vocabulary->Bytes())
                    WriteWorkerRecord("WORKER_LOGITS_MEMORY gpu=%d local=%u bytes=%zu\n",
                                 device, vocabulary->Local().count, vocabulary->Bytes());
                WriteWorkerRecord("WORKER_WARMUP_MEMORY gpu=%d samples=%zu total=%zu min_free=%zu "
                             "base_kv=%zu active_state=%zu states=%zu kv_limit=%zu\n",
                             device, size_t(sample.samples), size_t(sample.total), size_t(sample.minFree),
                             size_t(sample.kv), size_t(sample.activeState), size_t(sample.states),
                             *startup.warmupKVLimit);
            };
            params.options.kvBudget = [&](uint64_t weights, uint64_t states, uint64_t existing) {
                if (!startup.warmupKVLimit) throw std::runtime_error("missing worker warmup measurement");
                return memory.KVBytes(startup, weights, states, existing);
            };
            auto loaded = candidate->LoadModel(params);
            const auto *error = std::get_if<ExecutorError>(&loaded);
            if (error && error->scope == ErrorScope::Worker && cmd.prefillLimit &&
                (error->code == ExecutorCode::WARMUP_CAPACITY || error->code == ExecutorCode::SLOT_CAPACITY ||
                 error->code == ExecutorCode::CONTEXT_CAPACITY))
                return protocol::EncodeWarmupCapacity(cmd, error->message, error->code == ExecutorCode::SLOT_CAPACITY,
                                                       error->code == ExecutorCode::CONTEXT_CAPACITY);
            auto next = Require(std::move(loaded));
            try {
                if (next.modelType != cmd.modelType || !vocabulary || !next.prefill.Valid() ||
                    next.vocabBegin != vocabulary->Local().begin || next.vocabCount != vocabulary->Local().count ||
                    !next.vocabSize || next.vocabSize != sampling.vocab || next.layerPlanId.empty() || next.weights.empty() ||
                    (!next.kvPools.empty() && !ValidKVPoolReport(next.kvPools, next.capacity.pages)) ||
                    next.capacity.slots != params.limits.slots || next.capacity.pages < params.limits.pages)
                    throw std::runtime_error("inconsistent worker model plan");

                mtpLimit = std::min(cmd.mtp, LocalMtpLimit(next.enabled, cmd.mtp));
                if (sampling.draftRows && sampling.draftRows != size_t(cmd.requestSlots) * mtpLimit)
                    throw std::runtime_error("inconsistent prediction sampling capacity");
                graphs = DecodeGraphs::Read(next.enabled, cmd.requestSlots, graphPadding, mtpLimit);
                if (graphRequested == graphs.Empty()) throw std::runtime_error("unexpected model graph capabilities");
                StateQuery query{QueryScope::Resources};
                query.cacheStorage = true;
                const auto state = Require(candidate->QueryState(query));
                if (!state.loaded || !state.storage) throw std::runtime_error("missing startup cache storage");
                const auto pools = StatePoolPlan::Plan(next);
                const auto warmupScratch = startup.residentScratch;
                const auto reservedScratch = startup.batchScratch;
                startup.ConfirmScratch(next.residentScratch);
                const auto after = memory.PlanRemaining(startup, next.weightBytes, *state.storage, pools);
                if (startup.residentScratch)
                    WriteWorkerRecord("WORKER_BATCH_WORKSPACE rank=%u warmup=%zu reserved=%zu resident=%zu pending=%zu\n",
                                 parallel.rank, warmupScratch, reservedScratch, startup.residentScratch, startup.batchScratch);

                const auto missing = pools.Additional(*state.storage);
                output = memory.AllocateForLoad(startup, missing, resultBytes);
                if (sampling.Bytes()) scratch = memory.AllocateForLoad(startup, missing, sampling.Bytes());
                if (vocabulary->Bytes()) gathered = memory.AllocateForLoad(startup, missing, vocabulary->Bytes());
                const bool collectivePrefix = cmd.prefix && vocabularyGroup.world > 1;
                if (collectivePrefix != bool(next.prefixPositions) || next.prefixPositions > vocabulary->Bytes())
                    throw std::runtime_error("invalid TP prefix width");
                prefixVote = PrefixParticipation(next.prefixPositions);
                const auto ready = memory.ConfirmLoad(startup, missing);
                if (benchmark != SamplingBenchmark::Disabled)
                    WriteWorkerRecord("WORKER_SAMPLING_BENCHMARK %u %u %u %u\n", parallel.rank,
                                 unsigned(benchmark), unsigned(group.CpuReference()), unsigned(group.Broadcasts()));
                // 显式性能对照只在加载时输出本卡实际采样角色，不在生成计时区内写逐步日志。
                if (const auto *profile = std::getenv("WEAVEINFER_SAMPLING_PROFILE");
                    profile && profile[0] == '1' && !profile[1]) {
                    WriteWorkerRecord("WORKER_SAMPLING_ROLE %u %u %u %u %u %u %u %u\n",
                                 parallel.rank, parallel.world, next.vocabSize, unsigned(group.Samples()),
                                 unsigned(group.Broadcasts()), unsigned(auditSampling),
                                 unsigned(!sampleTraceDir.empty()), unsigned(!vocabularyTraceDir.empty()));
                }
                WriteWorkerRecord("WORKER_MANAGED_READY rank=%u gpu=%d free=%zu result=%zu sampling=%zu "
                             "logits=%zu scratch=%zu reserved=%zu\n",
                             parallel.rank, device, ready.free, resultBytes, sampling.Bytes(),
                             vocabulary->Bytes(), startup.batchScratch, size_t(missing));
                WriteWorkerRecord("WORKER_MEMORY gpu=%d total=%zu before=%zu after=%zu engine=%zu "
                             "weights=%zu kv=%zu conv=%zu recurrent=%zu managed=%zu remaining=%zu "
                             "slots=%zu conv_slot=%zu recurrent_slot=%zu conv_temp=%zu recurrent_temp=%zu "
                             "reserved=%zu\n",
                             device, after.total, startup.before.free, after.free, startup.engineLimit,
                             size_t(next.weightBytes), size_t(state.storage->kvPool), size_t(state.storage->convolution),
                             size_t(state.storage->recurrent), memory.AllocatedBytes(), memory.RemainingBytes(),
                             size_t(next.capacity.slots), size_t(next.convolution.perSlot), size_t(next.recurrent.perSlot),
                             size_t(next.convolution.temporary), size_t(next.recurrent.temporary),
                             size_t(missing));
            } catch (const std::exception &error) {
                std::string reason = "LOAD_FAILED scope=Worker gpu=" + std::to_string(device) +
                                     " rank=" + std::to_string(parallel.rank) + " " + error.what();
                try {
                    Require(candidate->UnloadModel());
                } catch (const std::exception &cleanup) {
                    reason += std::string("; unload unconfirmed: ") + cleanup.what();
                    // 上层收到失败后立即退出本 Worker，避免提前析构仍可能被设备访问的权重。
                    candidate.release();
                }
                if (const auto *failure = dynamic_cast<const ExecutorFailure *>(&error)) {
                    auto detail = failure->detail;
                    detail.message = std::move(reason);
                    throw ExecutorFailure(std::move(detail));
                }
                throw ExecutorFailure({ExecutorCode::LOAD_FAILED, ErrorScope::Worker, std::move(reason)});
            }

            model = std::move(next);
            executor = std::move(candidate);
            reply.vocab = model.vocabSize;
            reply.kvPages = model.capacity.pages;
            if (!model.kvPools.empty()) reply.rankKVPools.push_back(std::move(model.kvPools));
            reply.prefill = model.prefill;
            reply.enabled = model.enabled;
            // 该能力描述本卡在采样组中承担的职责，非根卡只需准备好接收结果。
            reply.enabled.push_back("gpu_sampling");
            if (!group.Samples() || scratch) reply.enabled.push_back("random_sampling");
            reply.weights = std::move(model.weights);
            break;
        }
        case ExecutorOp::BeginRequest: {
            // EP 的 Attention 组只有本卡，其他专家卡不会收到此请求的初始化。
            const bool participating = cmd.restoreLimit && vocabularyGroup.world > 1;
            prefixVote.Begin(participating);
            return prefixVote.Guard([&] { return Begin(std::move(cmd)); },
                                    [this](uint8_t *flags, size_t count) { IntersectPrefix(flags, count); });
        }
        case ExecutorOp::ExecuteBatch: {
            if (!cmd.release || std::find(model.enabled.begin(), model.enabled.end(),
                                          "preempt_release") == model.enabled.end())
                throw ExecutorFailure({ExecutorCode::UNSUPPORTED, ErrorScope::Operation,
                                       "unsupported allocation release", cmd.key});
            auto submission = sync_worker::SubmitPreempted(active, *executor, {cmd.key, *cmd.release});
            return pending.Start(std::move(submission.completion),
                [this, cmd = std::move(cmd), logits = std::move(submission.logits)](BatchReport report) {
                    ExecutorReply receipt{model.vocabSize};
                    sync_worker::FinishPreempted(active, cmd.key, report, logits, receipt);
                    return protocol::EncodeReply(cmd, receipt);
                });
        }
        case ExecutorOp::EndRequest: {
            // 仅测试指定 UUID 的在途通知。将首轮取结果延迟至事件循环，仍由执行器判定归还成败。
            const auto *defer = std::getenv("WEAVEINFER_TEST_DEFER_RELEASE_UUID");
            const bool deferOnce = defer && std::string_view(defer) == RequestIdText(cmd.key.uuid).data();
            if (traceLifetime)
                WriteWorkerRecord("WORKER_EXECUTOR %u %d end %zu\n", unsigned(parallel.rank), int(getpid()), active.size());
            auto end = executor->EndRequest({cmd.key, cmd.reason});
            releasing.emplace(std::move(cmd), std::move(end));
            if (deferOnce) return {};
            auto bytes = PollRelease();
            if (!bytes) return {};
            return std::move(*bytes);
        }
        case ExecutorOp::ClearCache: {
            auto result = executor->ClearCache({CacheKind::Prefix, AllPrefixes{}});
            // 仅操作级的明确不支持可保留原组。清理中失败、资源状态不明仍沿原路径隔离。
            if (const auto *error = std::get_if<ExecutorError>(&result);
                error && error->scope == ErrorScope::Operation && error->code == ExecutorCode::UNSUPPORTED &&
                !error->key && !error->usage && !error->nativeCode && !error->message.empty())
                throw CacheClearRejected(error->message);
            const auto cleared = Require(std::move(result));
            if (active.size() == 1) reply.computed = active.begin()->second.computed;
            reply.usage.pages = cleared.protectedPages;
            reply.usage.slots = active.size();
            break;
        }
        case ExecutorOp::QueryState: {
            StateQuery query{QueryScope::Resources};
            query.cacheStorage = cmd.memoryStats;
            if (cmd.key.uuid != RequestId{}) {
                query = StateQuery{QueryScope::Request, cmd.key.uuid};
                if (cmd.key.generation) query.generation = cmd.key.generation;
            } else if (cmd.key.generation) throw std::runtime_error("missing query UUID");
            auto result = executor->QueryState(query);
            if (query.scope == QueryScope::Request) {
                const auto error = sync_worker::CheckRequestQuery(active, cmd.key, result);
                if (error) return protocol::EncodeQueryError(cmd, *error);
            }
            auto state = Require(std::move(result));
            if (!state.loaded || !state.usage)
                throw ExecutorFailure({ExecutorCode::NOT_READY, ErrorScope::Worker, "executor state unavailable"});
            reply.usage = *state.usage;
            if (cmd.memoryStats) {
                if (!state.storage)
                    throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker,
                                           "missing executor storage statistics"});
                reply.memory = memory.Snapshot(*state.storage);
            }
            if (state.request) reply.computed = state.request->tokens;
            else if (active.size() == 1) reply.computed = active.begin()->second.computed;
            return protocol::EncodeReply(cmd, reply);
        }
        case ExecutorOp::UnloadModel: {
            Unload();
            break;
        }
    }
    return protocol::EncodeReply(cmd, reply);
}

void ExecutorWorker::Unload() {
    if (pending.Pending() || releasing || !active.empty())
        throw ExecutorFailure({ExecutorCode::BUSY, ErrorScope::Operation, "worker requests still in use"});
    if (!executor) return;

    Require(executor->UnloadModel());
    try {
        if (gathered) memory.Release(gathered);
        gathered = 0;
        vocabulary.reset();
        if (scratch) memory.Release(scratch);
        scratch = 0;
        sampling = {};
        memory.Release(output);
        output = 0;
    } catch (const std::exception &error) {
        // 模型已卸载，托管区仍可能有残留。不得按操作忙碌保留此实例或自动再次释放。
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker, error.what()});
    }

    if (memory.AllocatedBytes())
        throw ExecutorFailure({ExecutorCode::RESOURCE_UNKNOWN, ErrorScope::Worker, "outstanding worker memory"});
    executor.reset();
    greedyFirstLoad = false;
    if (traceLifetime)
        WriteWorkerRecord("WORKER_EXECUTOR %u %d unload %s\n", unsigned(parallel.rank), int(getpid()), model.modelType.c_str());
    warmup = {};
    model = {};
    prefixVote = PrefixParticipation();
    graphs = {};
    mtpLimit = 0;
}
}
