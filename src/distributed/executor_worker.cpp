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

std::vector<uint8_t> ExecutorWorker::Dispatch(const std::vector<uint8_t> &payload) {
    auto cmd = protocol::DecodeCommand(payload);
    if (!executor && cmd.op != ExecutorOp::LoadModel) throw std::runtime_error("no model loaded");
    ExecutorReply reply;
    reply.vocab = model.vocabSize;
    switch (cmd.op) {
        case ExecutorOp::LoadModel: {
            if (executor || active) throw std::runtime_error("model already loaded");
            auto candidate = Require(registry.Create(cmd.modelType));
            LoadParams params{cmd.modelDir, cmd.modelType, {device, 0, 1}, {16, 1, 0}, {}, {"text", "greedy"}};
            auto next = Require(candidate->LoadModel(params));
            try {
                if (next.modelType != cmd.modelType || next.vocabBegin || next.vocabCount != next.vocabSize ||
                    !next.vocabSize || next.layerPlanId.empty() || next.weights.empty())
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
            if (active) throw std::runtime_error("busy TP1 request slot");
            auto prompt = std::make_shared<const std::vector<uint32_t>>(std::move(cmd.prompt));
            auto begin = executor->BeginRequest({cmd.key, std::move(prompt), 0, cmd.capacity, std::nullopt});
            active = Completed(begin);
            if (!(active->key == cmd.key) || !active->context || active->restoredTokens || active->cancelled)
                throw std::runtime_error("unexpected initialized context");
            computed = 0;
            sample.reset();
            break;
        }
        case ExecutorOp::ExecuteBatch: {
            if (!active || !(cmd.key == active->key) || cmd.start != computed)
                throw std::runtime_error("invalid worker execution key or position");
            BatchItem item{cmd.key, active->context, cmd.phase, 0, cmd.count, cmd.start, std::nullopt};
            if (cmd.step) item.sampleStep = cmd.step;
            BatchInput batch{{item}, sample};
            auto submission = Require(executor->ExecuteBatch(std::move(batch)));
            auto report = Completed(submission.completion);
            if (report.items.size() != 1 || !(report.items[0].first == cmd.key))
                throw std::runtime_error("unexpected completed batch");
            const auto progress = Require(std::move(report.items[0].second));
            if (progress.count != cmd.count || progress.start != cmd.start ||
                progress.logitsRow.has_value() != bool(cmd.step) || bool(submission.logits) != bool(cmd.step))
                throw std::runtime_error("unexpected executor progress");
            computed += progress.count;
            active->usage.pages += progress.allocated.pages;
            if (cmd.step) {
                const auto &view = *submission.logits;
                if (*progress.logitsRow || view.rows.size() != 1 || !(view.rows[0].key == cmd.key) ||
                    view.rows[0].step != cmd.step || view.vocabCount != model.vocabSize)
                    throw std::runtime_error("sample row mismatch");
                reply.token = SampleGreedy(view, static_cast<uint32_t*>(memory.Address(output)),
                                           cmd.trace ? &reply.logits : nullptr);
                sample = std::make_shared<const std::vector<uint32_t>>(1, reply.token);
            }
            break;
        }
        case ExecutorOp::EndRequest: {
            auto end = executor->EndRequest({cmd.key, cmd.reason});
            auto result = Completed(end);
            if (!(result.key == cmd.key)) throw std::runtime_error("release key mismatch");
            if (active && active->key == cmd.key) {
                active.reset();
                sample.reset();
                computed = 0;
            }
            break;
        }
        case ExecutorOp::ClearCache:
            Require(executor->ClearCache({CacheKind::Prefix, AllPrefixes{}}));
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
            reply.computed = state.request ? state.request->tokens : computed;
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
    reply.computed = computed;
    if (active) reply.usage = active->usage;
    return protocol::EncodeReply(cmd, reply);
}
}
