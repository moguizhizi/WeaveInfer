#include "distributed/executor_protocol.h"
#include "distributed/process_generation.h"

#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using namespace weaveinfer::distributed;

/** 输出正式调度器的剩余额度，供独立的报告端按顺序校验。 */
void Snapshot(BudgetPoint point, AdmissionRoom left) {
    std::cout << "ROOM " << int(point) << ' ' << left.slots << ' ' << left.tokens << ' '
              << left.pages << ' ' << left.stateSlots << '\n';
}

/** 复现设计示例。32 个 Decode、复用 1024 个位置的 A 和完整计算的 B 共用一轮。 */
void Mixed() {
    GenerationBudget room({128, 128}, 34, 4096, 34, 2048);
    for (unsigned i = 0; i < 32; ++i) {
        room.Hold(1);
        room.Debit(1, 1, 2, false, 1);
    }
    auto available = room.Available();
    Snapshot(BudgetPoint::Candidate, available);
    room.Restore(1024, 0, available);
    const auto afterRestore = room.Available();
    std::cout << "RESTORED " << afterRestore.tokens << ' ' << afterRestore.pages << '\n';
    room.Debit(1024, 2048, 3072, true, 3072);
    Snapshot(BudgetPoint::Planned, room.Available());
    room.Debit(0, 2016, 2016, true, 2016);
    Snapshot(BudgetPoint::Submit, room.Available());
}

/**
 * 用逐卡正式协议帧提供可控的恢复位置。全组收到同一份执行区间。
 * @param world 实际参与编解码的卡数。
 * @param restored 共同恢复的整页前缀长度。
 * @return 主机适配层，保留公共调度、控制回执合并和批次进度检查。
 */
GenerationBackend Host(size_t world, uint32_t restored) {
    GenerationBackend backend;
    backend.ranks = world;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [=](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply row{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            row.kvPages = 16;
            row.rankKVPages.assign(world, 16);
            return row;
        }
        if (cmd.op == ExecutorOp::BeginRequest) {
            if (cmd.restoreLimit != 1024 || cmd.restorePages < restored / 128)
                throw std::runtime_error("unexpected restore limit");
            row.computed = restored;
            row.usage = {restored / 128, 1, 0};
        } else if (cmd.op != ExecutorOp::EndRequest && cmd.op != ExecutorOp::UnloadModel) {
            throw std::runtime_error("unexpected control command");
        }
        std::vector<protocol::Message> frames(world);
        for (size_t rank = 0; rank < world; ++rank)
            frames[rank].payload = protocol::EncodeReply(cmd, row, rank);
        return protocol::DecodeGroupControlReply(cmd, frames, world);
    };
    backend.batch = [=](const std::vector<ExecutorCommand> &plans) {
        const auto &cmd = plans.at(0);
        if (plans.size() != 1 || cmd.start != restored || cmd.count != 1152 - restored ||
            cmd.phase != Phase::Prefill || cmd.step != 1)
            throw std::runtime_error("bad uncached execution range");
        ExecutorReply row{32};
        row.computed = cmd.start + cmd.count;
        row.usage = {9, 1, 0};
        row.token = 7;
        std::vector<protocol::Message> frames(world);
        for (size_t rank = 0; rank < world; ++rank)
            frames[rank].payload = protocol::EncodePlanReplies(plans, {row}, rank);
        std::cout << "PLAN " << frames.size() << ' ' << cmd.start << ' ' << cmd.count << '\n';
        return protocol::DecodeGroupPlanReplies(plans, frames, world);
    };
    return backend;
}

/**
 * 用一轮完成一个生成请求，同时记录首块的预算变化和真正交付的结果。
 * @param session 正式生成会话。设备路径与预热共用同一批 Worker。
 * @param warm 只填充首个共享页，后续输入从第二页起不同。
 * @param device 设备模式以实际返回的完整词表复核贪心选取。
 * @param cancel 计划入批后、发往设备前取消，验证只退还未执行部分。
 */
void Request(ProcessGeneration &session, bool warm, bool device, bool cancel) {
    GenerationOptions options;
    options.maxNewTokens = 1;
    std::vector<uint32_t> prompt(warm ? 129 : 1152);
    std::iota(prompt.begin(), prompt.end(), 1000u);
    if (warm) prompt.back() = 2000;
    if (!device) std::fill(prompt.begin(), prompt.end(), 5u);

    const uint32_t seq = warm ? 1 : 2;
    GenerationEvents events;
    bool withdrawn = false, completed = false;
    std::vector<uint32_t> delivered;
    events.trace = [=](uint32_t) { return device; };
    events.cancelled = [&](uint32_t) { return withdrawn; };
    events.budget = [&](BudgetPoint point, uint32_t id, AdmissionRoom left) {
        if (id != (point == BudgetPoint::Submit ? 0 : seq)) throw std::runtime_error("wrong budget owner");
        if (!warm) Snapshot(point, left);
        if (cancel && point == BudgetPoint::Planned) withdrawn = true;
    };
    events.token = [&](uint32_t id, uint32_t token, const std::vector<float> &logits) {
        if (id != seq || cancel || !delivered.empty() ||
            (device ? logits.empty() || token != SampleCpuRow(logits, SamplingParameters{}, 0.0) : token != 7))
            throw std::runtime_error("unexpected sample");
        delivered.push_back(token);
        std::cout << "OUTPUT " << id << ' ' << token << ' ' << logits.size() << '\n';
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        if (completed || id != seq || !error.empty() != cancel || delivered.size() != size_t(!cancel) ||
            delivered != result.tokenIds || result.finishReason != (cancel ? "cancelled" : "length"))
            throw std::runtime_error("incorrect final result");
        completed = true;
        std::cout << "DONE " << id << ' ' << result.restoredTokens << ' ' << result.finishReason << '\n';
    };

    session.Enqueue(seq, std::to_string(seq) + "0112233445546778899aabbccddeeff", prompt, options);
    session.Advance(events);
    if (!completed || session.ActivePages()) throw std::runtime_error("incomplete round or active references");
}
} // namespace

/** 主机验证可控的恢复位置，设备模式由两个不同请求真实发布并命中同一页。 */
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "mixed") {
            Mixed();
            return 0;
        }
        if (argc != 5 && argc != 7) throw std::invalid_argument("missing budget arguments");
        const size_t world = std::stoul(argv[2]);
        const uint32_t restored = std::stoul(argv[3]);
        const bool cancel = std::string(argv[4]) == "1";
        if (argc == 7) {
            ProcessGroupOptions options;
            options.workerPath = argv[5];
            for (size_t i = 0; i < world; ++i) options.devices.push_back(int(i));
            options.operationTimeoutMs = 300000;
            options.pageSize = 128;
            options.cacheTokens = 2048;
            ProcessGroup group;
            group.Start(options);
            ProcessGeneration session(group, argv[6], "qwen3_5", 2048, 0.9, {2, 2048}, {}, PrefixOptions{128, 0});
            std::cout << "POOL " << session.ResidentLimit().pages << '\n';
            Request(session, true, true, false);
            Request(session, false, true, false);
            session.Unload();
            group.Stop();
            if (group.State() != ProcessGroupState::Stopped || !group.LastError().empty())
                throw std::runtime_error("unclean shutdown");
        } else {
            ProcessGeneration session(Host(world, restored), "host", "text", 2048, 0.9, {2, 2048}, {},
                                      PrefixOptions{128, 0});
            Request(session, false, false, cancel);
            session.Unload();
        }
        std::cout << "CHECKED " << argv[1] << ' ' << world << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
