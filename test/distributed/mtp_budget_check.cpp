#include "distributed/process_generation.h"
#include "distributed/executor_protocol.h"
#include <iostream>
#include <map>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

void Check(bool value) {
    if (!value) throw std::logic_error("invalid verification budget or progress");
}

/**
 * 直接调用协调器使用的账本。位置 128 开始新页，最小预填充块和预测上限互不约束。
 * @param name 独立用例名。
 * @return 额外扣账的候选数、剩余 Token 和可准入页数。
 */
std::string Allocation(const std::string &name) {
    const bool protect = name == "protect";
    const bool cross = name == "cross" || name == "withdraw" || name == "unready" || protect;
    const bool tight = name == "growth" || name == "last_page";
    const uint32_t pages = protect ? 3 : tight ? 1 : 2;
    const uint32_t start = cross ? 127 : 125;
    const uint32_t capacity = name == "last_page" ? 128 : 160;
    const uint32_t ready = name == "unready" ? 0 : 1;
    GenerationBudget room({pages, 128}, 2, 6, 2, 1, 0, ready);
    room.Hold(start);
    if (protect) {
        room.Hold(127);
        room.Debit(127, 1, 160, false);
    }
    room.Debit(start, 1, capacity, false);
    auto k = room.ExtendDecode(start, capacity, name == "disabled" ? 0 : UINT32_MAX);
    if (name == "withdraw") room.Withdraw(start, k + 1, capacity, 0, k);
    const auto balance = room.Available();
    return std::to_string(k) + " " + std::to_string(balance.tokens) + " " + std::to_string(balance.pages);
}

/** 真实帧合并，验证未上报的参与卡会阻止下一步预测。 */
std::string Peers(const std::string &name) {
    ExecutorCommand cmd{ExecutorOp::ExecuteBatch, RequestKey{{1}, 1}};
    cmd.count = cmd.step = 1;
    ExecutorReply reply{64};
    reply.usage = {1, 1, 0};
    reply.computed = 1;
    reply.token = 5;
    reply.nextDraftLimit = 4;
    auto root = EncodePlanReplies({cmd}, {reply});
    reply.nextDraftLimit = name == "peer_none" ? 0 : 2;
    auto peer = EncodePlanReplies({cmd}, {reply}, 1);
    if (name == "peer_zero") peer.back() = peer[peer.size()-4] = 0;
    std::vector<Message> frames{{Kind::ExecutorReply, 1, 1, root}, {Kind::ExecutorReply, 1, 1, peer}};
    try {
        return std::to_string(DecodeGroupPlanReplies({cmd}, frames, 2).front().nextDraftLimit);
    } catch (const std::runtime_error &error) {
        if (name != "peer_zero" || std::string(error.what()) != "invalid next mtp limit") throw;
        return "rejected";
    }
}

/**
 * 核对加载确认与协调器采用容量之间的失败清理，所有回执均在主机端构造。
 * @param name 每个用例只选一处失败边界，检查发出的指令、归还确认和可重试异常类型。
 * @return 指令与错误原因均符合预期时返回 rejected，其他情况抛出检查错误。
 */
std::string Rollback(const std::string &name) {
    const bool expert = name == "rollback_expert";
    const bool lost = name == "rollback_missing_ack";
    const bool timeout = name == "rollback_timeout";
    const size_t world = expert || lost || name == "rollback_rank" ? 2 : 1;
    const std::string budget = PrefillBudgetError(2).what();
    const std::map<std::string, std::string> errors{
        {"rollback_load", "load unconfirmed"},
        {"rollback_kv", "unconfirmed batch KV capacity"},
        {"rollback_rank", "unconfirmed per-rank KV capacity"},
        {"rollback_expert", "incomplete expert capacity"},
        {"rollback_mtp", "incomplete mtp rank reports"},
        {"rollback_missing_ack", budget + "; unload unconfirmed: missing worker resource receipts"},
        {"rollback_timeout", budget + "; unload unconfirmed: cleanup timeout"},
    };
    const auto &expected = errors.at(name);
    size_t loads = 0, unloads = 0;
    GenerationBackend backend;
    backend.ranks = expert ? 1 : world;
    backend.expertWorld = expert ? world : 0;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.batch = [](const auto &) -> std::vector<ExecutorReply> {
        throw std::logic_error("executed batch before model ready");
    };
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{64};
        if (cmd.op == ExecutorOp::LoadModel) {
            Check(++loads == 1 && !unloads && cmd.requestSlots == 2);
            if (name == "rollback_load") throw std::runtime_error("load unconfirmed");
            if (name != "rollback_kv") reply.kvPages = 16;
            if (name == "rollback_rank" || expert) reply.rankKVPages = {16};
            if (expert) reply.rankFeatures.resize(world);
            if (lost || timeout) reply.prefill = PrefillLimits{2, 1, 1};
        } else {
            Check(cmd.op == ExecutorOp::UnloadModel && loads == 1 && ++unloads == 1);
            if (timeout) throw WarmupCapacityError("cleanup timeout");
            if (world > 1) reply.rankUsage.resize(lost ? 1 : world);
        }
        return reply;
    };

    try {
        ProcessGeneration invalid(std::move(backend), "host", "budget", 2, 0.9, {2, 2}, {}, {},
                                  name == "rollback_mtp" ? 4 : 0);
    } catch (const PrefillBudgetError &) {
        throw std::logic_error("retried budget without confirmed cleanup");
    } catch (const WarmupCapacityError &) {
        throw std::logic_error("retried warmup after cleanup timeout");
    } catch (const std::runtime_error &error) {
        Check(error.what() == expected && loads == 1 && unloads == (name == "rollback_load" ? 0u : 1u));
        return "rejected";
    }
    throw std::logic_error("accepted invalid load");
}

/**
 * 用确定的执行回执驱动正式单请求和连续批处理入口。
 * @param name 测试场景。每个请求输出为从一开始递增的 ID，可核对重排及回退后的连续性。
 * @return 每轮实际验证位置数。另检查真实交付、每步进度以及释放顺序。
 */
std::string Generate(const std::string &name) {
    const bool pair = name == "startup_fail" || name == "basic" || name == "share" || name == "switch";
    const bool repeatedEos = name == "single_repeat_eos";
    const bool single = repeatedEos || name == "single" || name == "single_stop" ||
                        name == "single_switch" || name == "single_user_stop" || name == "single_random";
    const bool userStop = name == "single_user_stop" || name == "user_stop";
    const bool stop = repeatedEos || userStop || name == "single_stop" || name == "stop";
    const bool resume = name == "switch" || name == "single_switch" || name == "resume";
    const bool random = name == "random" || name == "random_ready" || name == "single_random";
    const bool trace = name == "trace";
    const uint32_t tokens = name == "basic" || name == "startup_fail" ? 2 : name == "share" ? 4 : pair ? 6 : 5;
    const uint32_t slots = pair ? 2 : 1;
    const uint32_t output = resume ? 11 : name == "short" ? 3 : 6;
    std::map<uint32_t, uint32_t> held;
    std::map<uint32_t, std::vector<uint32_t>> delivered;
    std::string widths;
    bool unloaded = false;
    auto run = [&](const ExecutorCommand &cmd) {
        ExecutorReply reply{64};
        const auto id = uint32_t(cmd.key.uuid.front() >> 4);
        if (cmd.op == ExecutorOp::LoadModel) {
            Check(cmd.mtp == 4 && cmd.prefillLimit == (name == "startup_fail" ? 2u : 1u));
            if (name == "startup_fail") reply.prefill = PrefillLimits{2, 1, 1};
            reply.kvPages = 16;
            reply.enabled = {"mtp", "mtp_max_4", "random_sampling"};
            reply.rankFeatures = {reply.enabled};
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            Check(cmd.guard && held.emplace(id, 0).second);
            if (userStop) Check(cmd.guard->eos == std::vector<uint32_t>({3, 9}));
            if (repeatedEos) {
                const auto decoded = DecodeCommand(EncodeCommand(cmd));
                Check(decoded.guard && decoded.guard->eos == std::vector<uint32_t>({3, 9}));
            }
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(held.erase(id) == 1);
        } else if (cmd.op == ExecutorOp::UnloadModel) {
            Check(held.empty() && !unloaded);
            unloaded = true;
        } else {
            Check(cmd.op == ExecutorOp::ExecuteBatch && cmd.start == held.at(id) && cmd.step == cmd.start + 1 &&
                  cmd.count == cmd.draftCount + 1 && cmd.count <= 5 && cmd.step + cmd.draftCount <= output);
            const bool decode = cmd.phase == Phase::Decode;
            Check(decode == (cmd.start != 0));
            if (decode) widths += std::to_string(cmd.count);
            uint32_t count = cmd.count;
            if (cmd.draftCount) {
                auto &result = reply.verified.emplace();
                if (resume && cmd.step == 2) count = 1;
                if (stop) count = 2;
                result.accepted = stop ? count : count - 1;
                for (uint32_t j = 0; j + 1 < count; ++j) result.prefix.push_back(cmd.step + j);
            }
            reply.computed = held.at(id) += count;
            reply.token = reply.computed;
            reply.usage = {1, 1, 0};
            if (trace) {
                Check(cmd.trace && !cmd.draftCount);
                reply.logits.resize(64);
            }
            if (name != "random" && name != "not_ready") reply.nextDraftLimit = 4;
            if (resume && reply.computed == 2) reply.nextDraftLimit = 2;
            if (resume && reply.computed == 5) reply.nextDraftLimit = 0;
            if (name == "bad_limit") reply.nextDraftLimit = 5;
        }
        return reply;
    };
    std::map<uint32_t, uint32_t> extra;
    uint32_t remaining = tokens;
    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        Check(!cmd.draftCount);
        return run(cmd);
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        uint32_t total = 0;
        std::vector<ExecutorReply> replies;
        for (const auto &cmd : plans) {
            total += cmd.count;
            if (!single) {
                const auto id = uint32_t(cmd.key.uuid.front() >> 4);
                Check(extra[id] == cmd.draftCount);
                extra.erase(id);
            }
            replies.push_back(run(cmd));
        }
        Check(total <= tokens && extra.empty());
        if (!single) Check(remaining == tokens - total);
        if (pair && held.size() == 2) Check(plans.size() == 2);
        if (pair) widths += '/';
        return replies;
    };
    if (name == "startup_fail") {
        try {
            ProcessGeneration invalid(std::move(backend), "host", "budget", 2, 0.9, {slots, tokens}, {}, {}, 4);
        } catch (const PrefillBudgetError &error) {
            Check(error.minimum == 2 && unloaded);
            return "rejected";
        }
        throw std::logic_error("accepted insufficient startup budget");
    }
    ProcessGeneration generation(std::move(backend), "host", "budget", 1, 0.9, {slots, tokens}, {}, {}, 4);
    GenerationOptions options;
    options.maxNewTokens = output;
    if (random) options.temperature = 0.7;
    if (repeatedEos) {
        options.eosTokenIds = {9, 3, 9, 3};
    } else if (userStop) {
        options.eosTokenIds = {9};
        options.stopTokenIds = {3, 3, 9};
    } else if (stop) {
        options.eosTokenIds = {3};
        options.stopTokenIds = {3};
    }
    const auto uuid = [](uint32_t id) { return std::to_string(id) + "0112233445546778899aabbccddeeff"; };
    auto confirm = [&](uint32_t id, const GenerationResult &result) {
        Check(held.count(id) == 0 && result.tokenIds == delivered.at(id));
        Check(result.tokenIds.size() == (stop ? 3 : output));
        Check(result.finishReason == (userStop ? "stop" : stop ? "eos" : "length"));
        for (uint32_t j = 0; j < result.tokenIds.size(); ++j) Check(result.tokenIds[j] == j + 1);
    };
    if (single) {
        auto response = generation.Generate({1}, options, uuid(1), false,
            [&](uint32_t token, const auto &) { delivered[1].push_back(token); }, {});
        confirm(1, response);
    } else {
        GenerationEvents events;
        uint32_t done = 0;
        bool planned = false;
        events.budget = [&](BudgetPoint point, uint32_t id, AdmissionRoom balance) {
            if (point == BudgetPoint::Planned) planned = true;
            if (point == BudgetPoint::Prediction) {
                Check(id && remaining > balance.tokens);
                Check(extra.emplace(id, remaining - balance.tokens).second);
            }
            if (point == BudgetPoint::Submit) {
                Check(!planned || remaining == balance.tokens);
                planned = false;
            }
            remaining = balance.tokens;
        };
        events.trace = [&](uint32_t) { return trace; };
        events.token = [&](uint32_t id, uint32_t token, const auto &) { delivered[id].push_back(token); };
        events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
            Check(error.empty());
            confirm(id, result);
            ++done;
        };
        for (uint32_t i = 1; i <= slots; ++i) generation.Enqueue(i, uuid(i), {i}, options);
        try {
            for (size_t n = 0; n < 20 && done < slots; ++n) generation.Advance(events);
        } catch (const std::runtime_error &error) {
            if (name != "bad_limit" || !delivered.empty() ||
                std::string(error.what()) != "invalid prediction capability or result") throw;
            return "rejected";
        }
        Check(done == slots);
    }
    Check(generation.MtpLimit() == 4);
    generation.Unload();
    Check(unloaded && generation.MtpLimit() == 0);
    return widths;
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const std::string name = argv[1];
        std::string result;
        if (name.substr(0, 5) == "peer_") result = Peers(name);
        else if (name.substr(0, 3) == "kv_") result = Allocation(name.substr(3));
        else if (name.rfind("rollback_", 0) == 0) result = Rollback(name);
        else result = Generate(name);
        std::cout << "BUDGET " << name << ' ' << result << '\n';
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}
