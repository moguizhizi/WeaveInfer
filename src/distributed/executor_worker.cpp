#include "executor_worker.h"
#include "executor_result.h"
#include "executor_protocol.h"
#include "qwen35_executor.h"
#include <cuda_runtime_api.h>

namespace weaveinfer::distributed {
using sync_worker::Completed;
using sync_worker::Require;

ExecutorWorker::ExecutorWorker(int device) : device(device), memory(device) {
    RegisterQwen35Dense(registry);
}

/**
 * 将命令里的请求身份解析为本卡上下文，按本轮顺序组织输入并回填独立的进度和采样 ID。
 * @param plans 协议已校验的非重复请求列表，允许纯 Prefill、纯 Decode 或两者混排。
 * @return 逐项应答。键、上下文或结果行不一致时抛出异常，由进程组隔离该 Worker。
 */
std::vector<ExecutorReply> ExecutorWorker::Execute(const std::vector<ExecutorCommand> &plans) {
    BatchInput batch;
    std::vector<uint32_t> tokens;
    uint32_t offset = 0;
    for (const auto &cmd : plans) {
        const auto found = active.find(cmd.key.uuid);
        if (found == active.end() || !(found->second.begin.key == cmd.key) || cmd.start != found->second.computed)
            throw std::runtime_error("invalid worker execution key or position");

        const auto &req = found->second;
        BatchItem item{cmd.key, req.begin.context, cmd.phase, offset, cmd.count, cmd.start, std::nullopt};
        if (cmd.step) item.sampleStep = cmd.step;
        if (cmd.phase == Phase::Decode) {
            if (!req.sample) throw std::runtime_error("missing per-request decode token");
            tokens.push_back(*req.sample);
        }
        batch.items.push_back(std::move(item));
        offset += cmd.count;
    }
    if (!tokens.empty()) batch.localTokens = std::make_shared<const std::vector<uint32_t>>(std::move(tokens));

    auto submission = Require(executor->ExecuteBatch(std::move(batch)));
    auto report = Completed(submission.completion);
    const auto rows = size_t(std::count_if(plans.begin(), plans.end(), [](const auto &cmd) { return cmd.step; }));
    if (report.items.size() != plans.size() || bool(submission.logits) != bool(rows))
        throw std::runtime_error("unexpected completed batch");
    if (rows) {
        const auto &view = *submission.logits;
        if (view.rows.size() != rows || view.vocabBegin || view.vocabCount != model.vocabSize ||
            view.stride < view.vocabCount || !view.buffer.data || view.buffer.bytes < rows * view.stride * sizeof(float))
            throw std::runtime_error("invalid batch logits");
        if (view.buffer.wait) view.buffer.wait();
    }

    std::vector<ExecutorReply> replies(plans.size());
    size_t row = 0;
    for (size_t i = 0; i < plans.size(); ++i) {
        const auto &cmd = plans[i];
        auto &req = active.at(cmd.key.uuid);
        auto &reply = replies[i];
        const auto progress = Require(std::move(report.items[i].second));
        if (!(report.items[i].first == cmd.key) || progress.count != cmd.count || progress.start != cmd.start ||
            progress.logitsRow.has_value() != bool(cmd.step))
            throw std::runtime_error("unexpected executor progress");

        if (cmd.step) {
            const auto &view = *submission.logits;
            if (*progress.logitsRow != row || !(view.rows[row].key == cmd.key) || view.rows[row].step != cmd.step)
                throw std::runtime_error("sample row mismatch");
            // 借用原矩阵的连续单行，直至同步采样完成。批次换序不改变采样归属。
            const auto *scores = static_cast<const float *>(view.buffer.data.get()) + row * view.stride;
            DeviceBuffer buffer{std::shared_ptr<const void>(view.buffer.data, scores), sizeof(float) * view.stride, {}};
            LogitsView single{std::move(buffer), view.stride, 0, view.vocabCount, {view.rows[row]}};
            reply.token = SampleGreedy(single, static_cast<uint32_t*>(memory.Address(output)),
                                       cmd.trace ? &reply.logits : nullptr);
            req.sample = reply.token;
            ++row;
        }
        req.computed += progress.count;
        req.begin.usage.pages += progress.allocated.pages;
        reply.computed = req.computed;
        reply.usage = req.begin.usage;
        reply.vocab = model.vocabSize;
    }
    return replies;
}

std::vector<uint8_t> ExecutorWorker::Dispatch(const std::vector<uint8_t> &payload) {
    if (protocol::Get32(payload, 0) == uint32_t(ExecutorOp::ExecuteBatch)) {
        if (!executor) throw std::runtime_error("no model loaded");
        const auto plans = protocol::DecodePlans(payload);
        return protocol::EncodePlanReplies(plans, Execute(plans));
    }
    auto cmd = protocol::DecodeCommand(payload);
    if (!executor && cmd.op != ExecutorOp::LoadModel) throw std::runtime_error("no model loaded");
    ExecutorReply reply;
    reply.vocab = model.vocabSize;
    switch (cmd.op) {
        case ExecutorOp::LoadModel: {
            if (executor || !active.empty()) throw std::runtime_error("model already loaded");
            auto candidate = Require(registry.Create(cmd.modelType));
            LoadParams params{cmd.modelDir, cmd.modelType, {device, 0, 1}, {16, cmd.requestSlots, 0}, {}, {"text", "greedy"}};
            auto next = Require(candidate->LoadModel(params));
            try {
                if (next.modelType != cmd.modelType || next.vocabBegin || next.vocabCount != next.vocabSize ||
                    !next.vocabSize || next.layerPlanId.empty() || next.weights.empty() ||
                    next.capacity.slots != params.limits.slots || next.capacity.pages != params.limits.pages)
                    throw std::runtime_error("inconsistent TP1 model plan");
                memory.PlanRemaining();
                output = memory.Allocate(sizeof(uint32_t));
            } catch (const std::exception &error) {
                std::string reason = "LOAD_FAILED scope=Worker gpu=" + std::to_string(device) +
                                     " rank=0 " + error.what();
                try {
                    Require(candidate->UnloadModel());
                } catch (const std::exception &cleanup) {
                    reason += std::string("; unload unconfirmed: ") + cleanup.what();
                    // 上层收到失败后立即退出本 Worker，避免提前析构仍可能被设备访问的权重。
                    candidate.release();
                }
                throw std::runtime_error(reason);
            }

            model = std::move(next);
            executor = std::move(candidate);
            reply.vocab = model.vocabSize;
            reply.weights = std::move(model.weights);
            break;
        }
        case ExecutorOp::BeginRequest: {
            if (active.count(cmd.key.uuid) || active.size() >= model.capacity.slots)
                throw std::runtime_error("busy TP1 request slot");
            auto prompt = std::make_shared<const std::vector<uint32_t>>(std::move(cmd.prompt));
            auto begin = executor->BeginRequest({cmd.key, std::move(prompt), 0, cmd.capacity, std::nullopt});
            auto info = Completed(begin);
            if (!(info.key == cmd.key) || !info.context || info.restoredTokens || info.cancelled)
                throw std::runtime_error("unexpected initialized context");
            reply.usage = info.usage;
            active.emplace(cmd.key.uuid, Active{info, 0, std::nullopt});
            break;
        }
        case ExecutorOp::ExecuteBatch:
            throw std::logic_error("unexpected batch dispatch");
        case ExecutorOp::EndRequest: {
            auto end = executor->EndRequest({cmd.key, cmd.reason});
            auto result = Completed(end);
            if (!(result.key == cmd.key)) throw std::runtime_error("release key mismatch");
            const auto found = active.find(cmd.key.uuid);
            if (found != active.end() && found->second.begin.key == cmd.key) active.erase(found);
            break;
        }
        case ExecutorOp::ClearCache:
            Require(executor->ClearCache({CacheKind::Prefix, AllPrefixes{}}));
            if (active.size() == 1) reply.computed = active.begin()->second.computed;
            for (const auto &entry : active) {
                reply.usage.pages += entry.second.begin.usage.pages;
                reply.usage.slots += entry.second.begin.usage.slots;
            }
            break;
        case ExecutorOp::QueryState: {
            StateQuery query{QueryScope::Resources};
            if (cmd.key.uuid != RequestId{}) {
                query = StateQuery{QueryScope::Request, cmd.key.uuid};
                if (cmd.key.generation) query.generation = cmd.key.generation;
            } else if (cmd.key.generation) throw std::runtime_error("missing query UUID");
            auto state = Require(executor->QueryState(query));
            if (!state.loaded || !state.usage) throw std::runtime_error("executor state unavailable");
            reply.usage = *state.usage;
            if (state.request) reply.computed = state.request->tokens;
            else if (active.size() == 1) reply.computed = active.begin()->second.computed;
            return protocol::EncodeReply(cmd, reply);
        }
        case ExecutorOp::UnloadModel: {
            Require(executor->UnloadModel());
            memory.Release(output);
            output = 0;
            if (memory.AllocatedBytes()) throw std::runtime_error("outstanding worker memory");
            executor.reset();
            model = {};
            break;
        }
    }
    return protocol::EncodeReply(cmd, reply);
}
}
