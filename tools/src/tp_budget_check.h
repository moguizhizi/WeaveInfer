#pragma once

#include "distributed/process_generation.h"
#include "json11.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace weaveinfer::distributed::budget_check {

inline void Require(bool valid, const std::string &reason) {
    if (!valid) throw std::runtime_error(reason);
}

/** 比较四维预算，任一维度不一致都不接受。 */
inline bool Equal(AdmissionRoom a, AdmissionRoom b) {
    return a.slots == b.slots && a.tokens == b.tokens && a.pages == b.pages && a.stateSlots == b.stateSlots;
}

/**
 * 用同步主机回执驱动正式生成会话，验证同一首块在准入、组批及下一候选试算之间只扣一次。
 * @param cancel 在 B 入选后、设备提交前撤销 B，检查其槽位仍须等待归还。
 * @param report 输出各阶段的实际额度和提交范围。
 */
inline void CheckBatch(bool cancel, json11::Json::object &report) {
    std::map<uint32_t, uint32_t> positions;
    std::map<uint32_t, GenerationResult> results;
    std::vector<std::vector<uint32_t>> frames;
    GenerationBackend backend;
    backend.ranks = 1;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{64};
        const auto id = uint32_t(cmd.key.uuid[0] >> 4);
        if (cmd.op == ExecutorOp::LoadModel) {
            Require(cmd.requestSlots == 3 && cmd.prefillLimit == 2048, "incorrect load limits");
            reply.kvPages = 32;
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            Require(positions.size() < 3 && positions.emplace(id, 0).second, "slot reused");
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Require(positions.erase(id) == 1, "release without allocation");
        } else {
            Require(cmd.op == ExecutorOp::UnloadModel && positions.empty(), "unexpected control command");
        }
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        frames.emplace_back();
        std::vector<ExecutorReply> responses;
        for (const auto &cmd : plans) {
            const auto id = uint32_t(cmd.key.uuid[0] >> 4);
            Require(positions.at(id) == cmd.start && cmd.count && !(cancel && id == 2), "bad submitted progress");
            frames.back().push_back(cmd.count);
            ExecutorReply reply{64};
            positions.at(id) += cmd.count;
            reply.computed = positions.at(id);
            reply.usage.slots = 1;
            reply.usage.pages = (reply.computed + 127) / 128;
            if (cmd.step) reply.token = id * 10 + cmd.step;
            responses.push_back(std::move(reply));
        }
        return responses;
    };

    ProcessGeneration generation(std::move(backend), "host", "budget", 2048, 0.9, {3, 2048});
    GenerationEvents events;
    bool withdraw = false;
    events.cancelled = [&](uint32_t id) { return id == 2 && withdraw; };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Require(!positions.count(id) && results.emplace(id, result).second, "premature completion");
        Require(!error.empty() == (cancel && id == 2), "incorrect cancellation status");
    };
    auto enqueue = [&](uint32_t id, uint32_t input, uint32_t count) {
        GenerationOptions options;
        options.maxNewTokens = count;
        generation.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                           std::vector<uint32_t>(input, id), options);
    };
    enqueue(1, 1, 2);
    generation.Advance(events);
    enqueue(2, 512, 1);
    enqueue(3, 1536, 1);

    std::map<std::pair<BudgetPoint, uint32_t>, AdmissionRoom> snapshots;
    json11::Json::array trace;
    events.budget = [&](BudgetPoint point, uint32_t id, AdmissionRoom room) {
        Require(snapshots.emplace(std::make_pair(point, id), room).second, "duplicate budget event");
        trace.emplace_back(json11::Json::array{int(point), int(id), int(room.slots), int(room.tokens),
                                              int(room.pages), int(room.stateSlots)});
        if (cancel && point == BudgetPoint::Planned && id == 2) withdraw = true;
    };
    generation.Advance(events);
    report["trace"] = trace;
    const AdmissionRoom afterB{1, 1535, 27, 1};
    Require(Equal(snapshots.at({BudgetPoint::Candidate, 2}), {2, 2047, 31, 2}), "Decode not accounted");
    Require(Equal(snapshots.at({BudgetPoint::Admitted, 2}), afterB) &&
            Equal(snapshots.at({BudgetPoint::Planned, 2}), afterB) &&
            Equal(snapshots.at({BudgetPoint::Candidate, 3}), afterB), "first chunk charged more than once");
    Require(Equal(snapshots.at({BudgetPoint::Planned, 3}), {0, 0, 15, 0}), "wrong dynamic chunk");
    if (cancel) {
        Require(Equal(snapshots.at({BudgetPoint::Withdrawn, 2}), {0, 512, 19, 0}),
                "withdrawal released a physical slot or retained unsubmitted KV");
    }
    const auto final = cancel ? AdmissionRoom{0, 512, 19, 0} : AdmissionRoom{0, 0, 15, 0};
    Require(Equal(snapshots.at({BudgetPoint::Submit, 0}), final), "submission changed remaining capacity");
    const std::vector<uint32_t> mixed = cancel ? std::vector<uint32_t>{1, 1535} : std::vector<uint32_t>{1, 512, 1535};
    Require(frames.size() == 2 && frames.at(1) == mixed, "submitted different batch");
    json11::Json::array sizes;
    for (auto size : frames.at(1)) sizes.emplace_back(int(size));
    report["mixed"] = sizes;

    events.budget = {};
    generation.Advance(events);
    generation.RequireIdle();
    generation.Unload();
    Require(frames.size() == 3 && frames.at(2) == std::vector<uint32_t>{1} && results.size() == 3 &&
            results.at(1).tokenIds == std::vector<uint32_t>{11, 12} &&
            results.at(3).tokenIds == std::vector<uint32_t>{31}, "wrong generated tokens or remaining work");
    const auto expected = cancel ? std::vector<uint32_t>{} : std::vector<uint32_t>{21};
    Require(results.at(2).tokenIds == expected && results.at(2).finishReason == (cancel ? "cancelled" : "length"),
            "incorrect second request outcome");
}

/** 独立限制各维度，并检查拒绝、跨页增长和撤回不改变既有占用。 */
inline void Run(const std::string &name, json11::Json::object &report) {
    if (name == "budget_shared" || name == "budget_cancel") {
        CheckBatch(name == "budget_cancel", report);
        return;
    }
    const bool slots = name == "budget_slots", tokens = name == "budget_tokens";
    const bool pages = name == "budget_pages", states = name == "budget_states";
    GenerationBudget room({pages ? 1u : 2u, 128}, slots ? 1 : 2, tokens ? 1 : 2, states ? 1 : 2, 2);
    room.Hold(slots || tokens || pages || states ? 1 : 127);
    if (slots || tokens || pages || states) {
        room.Debit(1, 1, 8, false);
        const auto before = room.Available();
        Require(!before.Fits(room.Minimum()), "minimum unexpectedly fits");
        try {
            room.Debit(0, 1, 8, true);
        } catch (const std::logic_error &) {
            Require(Equal(room.Available(), before), "rejection partially consumed capacity");
            return;
        }
        throw std::runtime_error("overcommitted first chunk");
    }
    if (name == "budget_growth" || name == "budget_retract") {
        room.Debit(127, 1, 129, false);
        Require(Equal(room.Available(), {1, 1, 0, 1}), "growth not withheld");
        if (name == "budget_retract") {
            room.Withdraw(127, 1, 129);
            Require(Equal(room.Available(), {1, 2, 1, 1}), "stale growth reservation");
        }
    } else if (name == "budget_tail") {
        room.Debit(0, 1, 1, true);
        Require(room.Continuation(127) == 1 && room.Continuation(128) == 0, "tail page allowance mismatch");
    } else if (name == "budget_last") {
        room.Debit(127, 1, 128, false);
        Require(Equal(room.Available(), {1, 1, 1, 1}), "reserved past end");
    } else {
        throw std::invalid_argument("unknown schedule budget case");
    }
}
} // namespace weaveinfer::distributed::budget_check
