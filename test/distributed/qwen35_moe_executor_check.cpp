#include "distributed/qwen35_moe_executor.h"
#include "distributed/decode_graph_plan.h"
#include "qwen35_moe_group.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <thread>

using namespace weaveinfer::distributed;

namespace {
void Check(bool valid, const char *why) {
    if (!valid) throw std::runtime_error(why);
}

template<class T> T Take(Result<T> result) {
    if (auto *error = std::get_if<ExecutorError>(&result)) throw std::runtime_error(error->message);
    return std::get<T>(std::move(result));
}

template<class T> void Rejected(const Result<T> &result, ExecutorCode expected) {
    const auto *error = std::get_if<ExecutorError>(&result);
    Check(error && error->code == expected, "missing or incorrect MoE rejection");
}

/** 仅检查器等待完成。超时中止该独立进程用例，不再次提交。 */
template<class T> Result<T> Await(Completion<T> &op) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < until) {
        if (auto result = op.TryTake()) return std::move(*result);
        std::this_thread::yield();
    }
    throw std::runtime_error("MoE completion timed out");
}

template<class T> T Finish(Completion<T> op) { return Take(Await(op)); }

/** 用真实提交接口获取全词表紧凑行。设备完成前禁止释放，借用分数时禁止覆盖工作区。 */
void Execute(IModelExecutor &executor, const BatchInput &batch, std::ofstream &output) {
    auto task = Take(executor.ExecuteBatch(batch));
    auto ending = executor.EndRequest({batch.items.front().key, FinishReason::CANCELLED});
    Rejected(Await(ending), ExecutorCode::BUSY);
    auto report = Take(Await(task.completion));
    Check(report.items.size() == batch.items.size() && task.logits && !report.release, "bad MoE report");
    const auto &scores = *task.logits;
    uint32_t row = 0;
    for (size_t i = 0; i < batch.items.size(); ++i) {
        const auto &item = batch.items[i];
        const auto progress = Take(report.items[i].second);
        Check(report.items[i].first == item.key && progress.start == item.start && progress.count == item.count &&
              progress.allocated.pages == (item.start ? 0u : 1u) &&
              bool(progress.logitsRow) == bool(item.sampleStep), "bad per-request progress");
        const auto state = Take(executor.QueryState({QueryScope::Request, item.key.uuid}));
        Check(state.request && state.request->key == item.key && state.usage && state.usage->pages == 1 &&
              state.request->tokens == item.start + item.count, "incorrect queried position");
        if (item.sampleStep) {
            Check(*progress.logitsRow == row && scores.rows.at(row).key == item.key &&
                  scores.rows[row].step == *item.sampleStep, "wrong MoE sampling row");
            ++row;
        }
    }

    Check(row && scores.rows.size() == row && !scores.vocabBegin && scores.vocabCount == 16 &&
          scores.stride == 16 && scores.buffer.bytes == row * 16 * sizeof(float) && !scores.buffer.wait,
          "bad MoE scores");
    Rejected(executor.ExecuteBatch(batch), ExecutorCode::BUSY);
    std::vector<float> values(row * 16);
    Check(cudaMemcpy(values.data(), scores.buffer.data.get(), scores.buffer.bytes, cudaMemcpyDeviceToHost)
          == cudaSuccess, "cannot copy MoE scores");
    output.write(reinterpret_cast<const char *>(values.data()), std::streamsize(scores.buffer.bytes));
}

/** 粗粒度检查一次分配的归还回执，返回已释放的上下文编号。 */
uint64_t Receipt(const ReleaseInfo &receipt, RequestKey key) {
    Check(receipt.key == key && receipt.DistinctResources() && receipt.returned.size() == 2 &&
          receipt.detached.empty() && receipt.returned[0].pool == "qwen35_moe.context" &&
          receipt.returned[1].pool == "qwen35_moe.page", "invalid MoE receipt");
    return receipt.returned[0].id;
}

/**
 * 通过公共选图和真实执行器验证 8 → 5 → 6 → 7 → 8 行解码，逐轮换序并检查暂停请求的进度。
 * @param directory 用例模型及全词表 FP32 输出的独立目录。
 * @param padding 关闭时中间三轮必须在提交前选用 Eager，直接指定补齐规格应被拒绝。
 */
void RunWide(const std::string &directory, bool padding) {
    Check(cudaSetDevice(0) == cudaSuccess, "GPU unavailable");
    std::ofstream output(directory + "/executor.logits", std::ios::binary);
    ExecutorRegistry registry;
    LoadParams params{directory + "/model", "qwen3_5_moe", {0, 0, 1}, {16, 8, 0}, {},
                      {"text", "greedy", "chunked_prefill", "preempt_release"}};
    params.options.prefillLimit = 4;
    params.options.graph = true;
    params.options.graphPadding = padding;
    WarmupMemory memory{};
    params.options.recordWarmup = [&](const WarmupMemory &sample) { memory = sample; };
    params.options.kvBudget = [](uint64_t, uint64_t, uint64_t existing) { return 2 * existing; };
    qwen35_moe::Register(registry, qwen35_moe::Prepare(params), nullptr);
    auto model = Take(registry.Create(params.modelType));
    const auto info = Take(model->LoadModel(params));
    Check(info.capacity.slots == 8 && info.capacity.pages == 32, "bad graph budget");
    const auto graphs = DecodeGraphs::Read(info.enabled, info.capacity.slots);
    Check(graphs.Supports(8, 8) && graphs.Supports(5, 8) == padding && !graphs.Supports(9, 8),
          "bad MoE graph padding capability");

    BatchInput initial;
    std::vector<uint32_t> lengths(8, 1);
    for (uint32_t i = 0; i < 8; ++i) {
        const RequestKey key{{uint8_t(1 + i)}, 1};
        auto tokens = std::make_shared<const std::vector<uint32_t>>(1, i + 1);
        const auto req = Finish(model->BeginRequest({key, tokens, 0, 16, {}}));
        initial.items.push_back({key, req.context, Phase::Prefill, i, 1, 0, 1});
    }
    Execute(*model, initial, output);
    float *device = nullptr;
    float ids[8]{};
    Check(cudaMalloc(reinterpret_cast<void **>(&device), sizeof(ids)) == cudaSuccess, "no graph inputs");
    uint32_t round = 0;
    for (const uint32_t count : {8u, 5u, 6u, 7u, 8u}) {
        BatchInput decode;
        std::vector<ExecutorCommand> plans(count);
        for (uint32_t i = 0; i < count; ++i) {
            const auto index = (i + round) % 8;
            const auto &req = initial.items[index];
            const auto start = lengths[index]++;
            ids[i] = float((index + round + 3) % 16);
            decode.items.push_back({req.key, req.context, Phase::Decode, i, 1, start, start + 1});
            decode.items.back().decodeToken = device + i;
            auto &cmd = plans[i];
            cmd.op = ExecutorOp::ExecuteBatch;
            cmd.key = req.key;
            cmd.phase = Phase::Decode;
            cmd.count = 1;
            cmd.start = start;
            cmd.step = start + 1;
        }
        Check(cudaMemcpy(device, ids, sizeof(ids), cudaMemcpyHostToDevice) == cudaSuccess, "graph inputs");
        decode.graphRows = graphs.Select(plans);
        Check(decode.graphRows == ((padding || count == 8) ? 8u : 0u), "incorrect MoE graph choice");
        if (count == 5) {
            auto invalid = decode;
            invalid.graphRows = 8;
            if (!padding) Rejected(model->ExecuteBatch(invalid), ExecutorCode::INVALID_ARGUMENT);
            invalid.items.front().phase = Phase::Prefill;
            Rejected(model->ExecuteBatch(invalid), ExecutorCode::INVALID_ARGUMENT);
        }
        Execute(*model, decode, output);
        for (size_t i = 0; i < lengths.size(); ++i) {
            const auto state = Take(model->QueryState({QueryScope::Request, initial.items[i].key.uuid}));
            Check(state.usage && state.usage->pages == 1 && state.request && state.request->tokens == lengths[i],
                  "padding changed an inactive request");
        }
        ++round;
    }

    Check(cudaFree(device) == cudaSuccess, "free graph inputs");
    for (const auto &req : initial.items)
        Check(Receipt(Finish(model->EndRequest({req.key, FinishReason::LENGTH})), req.key) == req.context,
              "wrong graph retirement");
    const auto final = Take(model->QueryState({QueryScope::Resources}));
    Check(final.usage && !final.usage->pages && !final.usage->slots, "graph padding leaked resources");
    Take(model->UnloadModel());
    output.close();
    Check(bool(output), "truncated graph scores");
    std::cout << "MOE_EXECUTOR_OK " << memory.samples << " " << info.capacity.pages << " "
              << final.usage->pages << " " << final.usage->slots << "\n";
}

/**
 * 验证本卡执行器的加载、混排、空闲、抢占恢复和卸载，保存原始 FP32 分数。
 * @param directory 独立用例的目录，各卡只写自己对应的输出文件。
 * @param rank 当前逻辑卡编号，也是测试进程可见的设备号。
 * @param world 测试进程数，单卡只执行三轮。
 * @param comm 多卡时借用的专家组，单卡传空。
 * @param graph 仅在单卡扩池后额外检查换序回放、单行回放与失配拒绝。
 */
void Run(const std::string &directory, int rank, int world, ncclComm_t comm, bool graph = false) {
    Check(cudaSetDevice(rank) == cudaSuccess, "GPU unavailable");
    const auto file = comm ? std::to_string(rank) : std::string("executor");
    std::ofstream output(directory + "/" + file + ".logits", std::ios::binary);
    ExecutorRegistry registry;
    LoadParams params{directory + "/model", "qwen3_5_moe", {rank, uint32_t(rank), uint32_t(world)}, {16, 2, 0}, {},
                      {"text", "greedy", "chunked_prefill", "preempt_release"}};
    if (comm) params.required.push_back("expert_parallel");
    params.options.prefillLimit = 4;
    params.options.graph = graph;
    WarmupMemory memory{};
    params.options.recordWarmup = [&](const WarmupMemory &sample) {
        Check(!memory.samples && sample.samples >= 3 && sample.states && sample.activeState == sample.states &&
              sample.weights && sample.kv && sample.vocab == 16, "wrong MoE warmup");
        memory = sample;
    };
    params.options.kvBudget = [&](uint64_t weights, uint64_t states, uint64_t existing) {
        Check(memory.samples && memory.weights == weights && !states && memory.kv == existing,
              "incorrect MoE page planning");
        return 4 * existing;
    };
    qwen35_moe::Register(registry, qwen35_moe::Prepare(params), comm);
    Rejected(registry.Create("qwen3_5"), ExecutorCode::MODEL_NOT_REGISTERED);
    auto model = Take(registry.Create(params.modelType));
    auto unsupported = params;
    if (comm) unsupported.options.graph = true;
    else unsupported.options.precision = "int8";
    Rejected(model->LoadModel(unsupported), ExecutorCode::UNSUPPORTED);

    const auto info = Take(model->LoadModel(params));
    auto expected = params.required;
    if (graph) {
        expected.push_back("decode_graph_1");
        expected.push_back("decode_graph_2");
    }
    Check(info.kvPools.size() == 1 && info.kvPools.front().layer == 1 && info.kvPools.front().keys == 32 &&
          info.kvPools.front().values == 32, "MoE pool report predates KV expansion");
    Check(info.capacity.pages == 32 && info.weightBytes == memory.weights && !info.weights.empty() &&
          info.vocabCount == 16 && info.enabled == expected, "bad MoE load receipt");
    const RequestKey first{{1}, 1}, second{{2}, 1}, next{{1}, 2};
    auto prompt = [](std::initializer_list<uint32_t> tokens) {
        return std::make_shared<const std::vector<uint32_t>>(tokens);
    };
    BeginParams a{first, prompt({2, 5, 7}), 0, 16, {}};
    auto one = Finish(model->BeginRequest(a));
    auto duplicate = model->BeginRequest(a);
    Rejected(Await(duplicate), ExecutorCode::REQUEST_EXISTS);
    auto two = Finish(model->BeginRequest({second, prompt({4u + uint32_t(rank)}), 0, 16, {}}));
    Check(one.context && two.context && one.context != two.context, "MoE context alias");
    Rejected(model->UnloadModel(), ExecutorCode::BUSY);

    BatchInput initial;
    initial.items = {{first, one.context, Phase::Prefill, 0, 2, 0, {}},
                     {second, two.context, Phase::Prefill, 2, 1, 0, 1}};
    for (auto width : {2u, 9u, 0u}) {
        if (!comm && !width) continue;
        initial.expertRows = width;
        Rejected(model->ExecuteBatch(initial), ExecutorCode::INVALID_ARGUMENT);
    }
    initial.expertRows = comm ? 3 : 0;
    auto invalid = initial;
    invalid.items[1].context = one.context;
    Rejected(model->ExecuteBatch(invalid), ExecutorCode::INVALID_STATE);
    Execute(*model, initial, output);

    float *device = nullptr;
    const float token = 9.f + rank;
    Check(cudaMalloc(reinterpret_cast<void **>(&device), sizeof(float)) == cudaSuccess &&
          cudaMemcpy(device, &token, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "decode input");
    BatchInput mixed;
    mixed.items = {{second, two.context, Phase::Decode, 0, 1, 1, 2},
                   {first, one.context, Phase::Prefill, 1, 1, 2, 1}};
    mixed.items.front().decodeToken = device;
    mixed.expertRows = comm ? 2 : 0;
    Execute(*model, mixed, output);

    if (comm) {
        BatchInput uneven;
        uneven.expertRows = 1;
        if (!rank) {
            uneven.items = {{second, two.context, Phase::Decode, 0, 1, 2, 3}};
            uneven.items.front().decodeToken = device;
            Execute(*model, uneven, output);
        } else {
            auto task = Take(model->ExecuteBatch(uneven));
            auto report = Take(Await(task.completion));
            Check(!task.logits && !report.release && report.items.empty(), "idle rank reported local work");
            for (const auto &req : {one, two}) {
                const auto state = Take(model->QueryState({QueryScope::Request, req.key.uuid}));
                Check(state.request && state.request->key == req.key && state.usage && state.usage->pages == 1 &&
                      state.request->tokens == (req.key == first ? 3u : 2u), "idle rank changed local state");
            }
        }

        // 空闲卡重新参加 Decode，实测前两步留下的 KV、卷积历史和递归状态。
        const uint32_t start = rank ? 2 : 3;
        BatchInput resumed;
        resumed.expertRows = 1;
        resumed.items = {{second, two.context, Phase::Decode, 0, 1, start, start + 1}};
        resumed.items.front().decodeToken = device;
        Execute(*model, resumed, output);
    }
    if (!graph) Check(cudaFree(device) == cudaSuccess, "free decode input");

    BatchInput release;
    release.release = AllocationRelease{first, {3, 0}};
    Rejected(model->ExecuteBatch(release), ExecutorCode::INVALID_STATE);
    release.release->point.accepted = 1;
    release.expertRows = 1;
    Rejected(model->ExecuteBatch(release), ExecutorCode::INVALID_ARGUMENT);
    release.expertRows = 0;
    auto replay = [&] {
        auto task = Take(model->ExecuteBatch(release));
        auto report = Take(Await(task.completion));
        Check(!task.logits && report.items.empty() && report.release &&
              Receipt(*report.release, first) == one.context, "wrong preemption receipt");
    };
    replay();
    auto retired = model->BeginRequest(a);
    Rejected(Await(retired), ExecutorCode::GENERATION_MISMATCH);
    BeginParams again{next, prompt({2, 5, 7, 3}), 0, 16, {}};
    again.accepted = 1;
    auto three = Finish(model->BeginRequest(again));
    replay();
    Rejected(model->QueryState({QueryScope::Request, first.uuid, first.generation}),
             ExecutorCode::GENERATION_MISMATCH);
    BatchInput restored;
    restored.items = {{next, three.context, Phase::Prefill, 0, 4, 0, 2}};
    restored.expertRows = comm ? 4 : 0;
    auto stale = restored;
    stale.items.front().key = first;
    const auto refused = model->ExecuteBatch(stale);
    Rejected(refused, ExecutorCode::GENERATION_MISMATCH);
    const auto &failure = std::get<ExecutorError>(refused);
    Check(failure.scope == ErrorScope::Request && failure.key && *failure.key == first && !failure.usage,
          "stale MoE batch attributed to current allocation");
    auto late = model->BeginRequest(a);
    Rejected(Await(late), ExecutorCode::GENERATION_MISMATCH);
    const auto live = Take(model->QueryState({QueryScope::Request, next.uuid, next.generation}));
    Check(live.request && live.request->key == next && !live.request->tokens &&
          live.usage && live.usage->slots == 1 && !live.usage->pages, "stale command changed new MoE state");
    Execute(*model, restored, output);

    if (graph) {
        // 混排和重算都走普通前向。图只运行已经填好本代映射的 Decode。
        BatchInput decode;
        decode.items = {{second, two.context, Phase::Decode, 0, 1, 2, 3},
                        {next, three.context, Phase::Decode, 1, 1, 4, 3}};
        for (auto &item : decode.items) item.decodeToken = device;
        decode.graphRows = 1;
        Rejected(model->ExecuteBatch(decode), ExecutorCode::INVALID_ARGUMENT);
        decode.graphRows = 2;
        Execute(*model, decode, output);
        std::swap(decode.items[0], decode.items[1]);
        for (uint32_t i = 0; i < 2; ++i) {
            decode.items[i].offset = i;
            ++decode.items[i].start;
            ++*decode.items[i].sampleStep;
        }
        const float updated = 6.f;
        Check(cudaMemcpy(device, &updated, sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "graph input");
        Execute(*model, decode, output);
        decode.graphRows = 1;
        decode.items.resize(1);
        ++decode.items[0].start;
        ++*decode.items[0].sampleStep;
        Execute(*model, decode, output);
        Check(cudaFree(device) == cudaSuccess, "free graph input");
    }

    for (const auto &req : {two, three, two}) {
        auto info = Finish(model->EndRequest({req.key, FinishReason::LENGTH}));
        Check(Receipt(info, req.key) == req.context, "wrong end receipt");
    }
    auto final = Take(model->QueryState({QueryScope::Resources, {}, {}, true}));
    Check(final.storage && final.storage->kvPool == 2 * memory.kv && final.usage &&
          !final.usage->pages && !final.usage->slots, "MoE resource leak");
    Take(model->UnloadModel());
    Check(!Take(model->QueryState({QueryScope::Model})).loaded, "still loaded");
    if (comm) {
        // 先用成功预热的实际字节数收紧末卡上限，其他卡仍能完成准备。
        // 每轮都必须在首次前向之前拒绝，不能留下半加载模型或混入下一轮集合通信。
        for (int scenario = 0; scenario < 3; ++scenario) {
            auto limited = params;
            const auto base = memory.weights + memory.states + memory.kv;
            const auto workspace = base + params.limits.slots * info.vocabCount * sizeof(float) + sizeof(uint32_t);
            if (rank == world - 1) limited.options.modelStorageLimit = scenario == 1 ? workspace : base - 1;
            if (scenario == 2 && rank == 0) limited.options.modelStorageLimit = workspace;
            const auto result = model->LoadModel(limited);
            Rejected(result, scenario == 1 ? ExecutorCode::WARMUP_CAPACITY : ExecutorCode::SLOT_CAPACITY);
            const auto &error = std::get<ExecutorError>(result);
            Check(error.scope == ErrorScope::Worker &&
                  error.message.find("expert rank " + std::to_string(world - 1) + ":") != std::string::npos,
                  "wrong MoE preflight rank");
            Check(!Take(model->QueryState({QueryScope::Model})).loaded, "partial EP model published");
        }
        const auto previous = memory;
        memory = {};
        const auto retry = Take(model->LoadModel(params));
        Check(retry.capacity.pages == info.capacity.pages && memory.samples && previous.kv == memory.kv,
              "EP warmup did not recover with sufficient capacity");
        Take(model->UnloadModel());
        std::cout << "MOE_PREFLIGHT " << rank << " " << world - 1 << " slots workspace slots ready\n";
    }
    output.close();
    Check(bool(output), "MoE output truncated");
    std::cout << "MOE_EXECUTOR_OK " << memory.samples << " " << info.capacity.pages << " "
              << final.usage->pages << " " << final.usage->slots << "\n";
}
} // namespace

int main(int argc, char **argv) {
    ncclComm_t comm = nullptr;
    try {
        if (argc == 3 && (std::string(argv[2]) == "--padded" || std::string(argv[2]) == "--exact")) {
            RunWide(argv[1], std::string(argv[2]) == "--padded");
            return 0;
        }
        if (argc == 2 || (argc == 3 && std::string(argv[2]) == "--graph")) {
            Run(argv[1], 0, 1, nullptr, argc == 3);
            return 0;
        }
        Check(argc == 4, "expect case directory or rank, world, rounds");
        const int rank = std::stoi(argv[1]), world = std::stoi(argv[2]);
        Check((world == 2 || world == 4) && rank >= 0 && rank < world && std::stoi(argv[3]) == 5,
              "invalid MoE group");
        moe_test::Connect(rank, world, comm);
        Run(".", rank, world, comm);
        RequireNccl(ncclCommDestroy(comm), "finish executor test group");
        comm = nullptr;
        std::cout << "complete " << rank << " " << world << " 5 executor\n";
        return 0;
    } catch (const std::exception &e) {
        if (comm) ncclCommAbort(comm);
        std::cerr << "MoE executor: " << e.what() << "\n";
        return 1;
    }
}
