#include "distributed/executor_batch.h"
#include "distributed/executor_protocol.h"
#include <iostream>
#include <map>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;
using namespace weaveinfer::distributed::sync_worker;
using Plans = std::vector<ExecutorCommand>;

/** 生成计划。非零候选数才占用额外验证位置，设备结果槽独立于排序。 */
ExecutorCommand Row(uint8_t id, uint32_t drafts) {
    ExecutorCommand cmd{ExecutorOp::ExecuteBatch, RequestKey{{id}, 7}};
    cmd.phase = Phase::Decode;
    cmd.start = 120 + id;
    cmd.count = 1 + drafts;
    cmd.draftCount = drafts;
    cmd.step = 3;
    return cmd;
}

/**
 * 验证混排后本卡的真实输入映射，一轮只编码一次计划。
 * @param name 单项测试名。
 * @return 该批次实际的主模型位置数，负一表示按预期拒绝。
 */
int Verify(const std::string &name) {
    if (name == "random_stream") {
        MtpStreams streams(7, 1);
        const auto first = streams.Preview(2, 4);
        if (first != streams.Preview(2, 4)) throw std::logic_error("preview advanced proposal");
        streams.Advance(2);
        streams.Advance(3);
        MtpStreams resumed(7, 3);
        if (streams.Preview(4, 2) != std::vector<double>{first[2], first[3]} ||
            streams.Preview(4, 2) != resumed.Preview(4, 2) || streams.Advance(4) != resumed.Advance(4))
            throw std::logic_error("discarded suffix changed sampling stream");
        return 2;
    }

    const std::map<std::string, std::string> errors{
        {"zero", "empty mtp verification"}, {"negative_size", "invalid mtp verification plan"},
        {"prefill", "invalid mtp verification plan"}, {"trace", "invalid mtp verification plan"},
        {"no_step", "invalid mtp verification plan"}, {"first", "invalid mtp verification plan"},
        {"no_position", "invalid mtp verification plan"}, {"ahead", "invalid ahead decode"},
        {"single_control", "requires batch submission"}, {"repeat", "unexpected executor message suffix"},
        {"truncated", "truncated process TP integer"}, {"swapped", "inconsistent decode verification count"},
        {"strip", "inconsistent decode verification count"}, {"graph", "unexpected executor message suffix"},
        {"over_limit", "mtp prediction limit exceeded"}, {"disabled", "mtp prediction limit exceeded"}
    };
    const std::map<std::string, ExecutorCode> preflight{
        {"worker_limit", ExecutorCode::UNSUPPORTED}, {"no_guard", ExecutorCode::UNSUPPORTED},
        {"lost_sample", ExecutorCode::INVALID_STATE}, {"generation", ExecutorCode::GENERATION_MISMATCH},
        {"wrong_step", ExecutorCode::INVALID_STATE}
    };
    const auto error = errors.find(name);
    try {
        Plans plans{Row(3, 4), Row(1, 2), Row(2, 0)};
        if (name == "single" || name == "ahead") plans.resize(1);
        if (name == "equal_verify") plans = {Row(3, 2), Row(2, 2), Row(1, 2)};
        if (name == "different_verify") plans = {Row(3, 3), Row(2, 2), Row(1, 1)};
        if (name == "plain_graph") plans = {Row(3, 0), Row(2, 0), Row(1, 0)};
        if (name == "off" || name == "zero") plans = {Row(2, 0)};
        if (name == "mixed") {
            auto &last = plans.back();
            last.phase = Phase::Prefill;
            last.count = 7;
            last.step = 0;
            last.start = 0;
        }
        if (name == "reverse") std::reverse(plans.begin(), plans.end());
        if (name == "prefill") plans.front().phase = Phase::Prefill;
        if (name == "negative_size") plans.front().draftCount = UINT32_MAX;
        if (name == "no_step") plans.front().step = 0;
        if (name == "first") plans.front().step = 1;
        if (name == "no_position") plans.front().start = 0;
        if (name == "trace") plans.front().trace = true;
        if (name == "single_control") EncodeCommand(plans.front());
        if (name == "ahead") EncodePlans(plans, true);

        auto body = EncodeScheduledPlans(plans, DecodeGraphs::Read({"decode_graph_3"}, 3));
        if (name == "off" && body != EncodeCommand(plans.front()))
            throw std::logic_error("ordinary decode frame changed");
        if (name == "zero" || name == "repeat" || name == "graph") {
            Put32(body, name == "graph" ? kDecodeGraphRows : kMtpVerification);
            Put32(body, name == "graph" ? 3 : 0);
        }
        if (name == "truncated") body.pop_back();
        if (name == "strip") body.resize(body.size() - 16);
        if (name == "swapped") std::swap(body.at(body.size() - 12), body.at(body.size() - 8));

        uint32_t graphRows = 42;
        const auto decoded = DecodePlans(body, false, &graphRows);
        const auto verify = CheckMtpPlans(decoded, name == "over_limit" ? 3 : name == "disabled" ? 0 : 4);
        const uint32_t expectedGraph = name == "plain_graph" ? 3 : 0;
        if (graphRows != expectedGraph || verify != (name != "off" && !expectedGraph) || decoded.size() != plans.size())
            throw std::logic_error("unexpected verification plan");

        ActiveRequests active;
        float results[] = {0, 1, 2};
        for (const auto &cmd : plans) {
            const auto id = uint32_t(cmd.key.uuid.front());
            const BeginInfo begin{cmd.key, id, 0, {0, 1, 0}, false, "test"};
            ActiveRequest entry{begin, cmd.start, id - 1, 2, id - 1};
            entry.guard.emplace();
            if (name == "no_guard") entry.guard.reset();
            entry.nextDraftLimit = 4;
            if (name == "lost_sample") entry.sample.reset();
            if (name == "generation") ++entry.begin.key.generation;
            if (name == "wrong_step") ++entry.accepted;
            if (name == "random") entry.sampling.temperature = 1;
            active.emplace(cmd.key.uuid, std::move(entry));
        }

        auto batch = PrepareBatch(decoded, active, results, 3, name == "worker_limit" ? 2 : 4);
        if (error != errors.end() || preflight.count(name) || batch.items.size() != plans.size())
            throw std::logic_error("expected rejection or missing batch row");
        uint32_t offset = 0;
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto &item = batch.items[i];
            const auto &plan = plans[i];
            const auto slot = plan.key.uuid.front() - 1u;
            const bool decode = plan.phase == Phase::Decode;
            if (!item.prepareDraft || !(item.key == plan.key) || item.offset != offset || item.start != plan.start ||
                item.draftCount != plan.draftCount || item.count != plan.count || item.phase != plan.phase ||
                item.sampleStep.value_or(0) != plan.step || item.decodeToken != (decode ? results + slot : nullptr) ||
                (decode ? item.decodeId != slot : item.decodeId.has_value()))
                throw std::logic_error("wrong verification input mapping");
            offset += item.count;
        }
        return int(offset);
    } catch (const ExecutorFailure &e) {
        const auto expected = preflight.find(name);
        const auto &detail = e.detail;
        if (expected == preflight.end() || detail.code != expected->second || detail.scope != ErrorScope::Request ||
            !detail.key || !(*detail.key == Row(3, 4).key) || detail.usage || detail.nativeCode) throw;
        return -1;
    } catch (const std::exception &e) {
        if (error == errors.end() || std::string(e.what()).find(error->second) == std::string::npos) throw;
        return -1;
    }
}
} // namespace

/** 主机验证只使用本地计划和模拟槽地址，禁止从模拟槽执行设备计算。 */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const int value = Verify(argv[1]);
        std::cout << "PLAN " << argv[1] << ' ' << value << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}
