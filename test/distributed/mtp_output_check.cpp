#include "distributed/executor_batch.h"
#include "distributed/qwen35_cache_state.h"
#include "distributed/executor_protocol.h"
#include "distributed/request_lifecycle.h"
#include <iostream>
#include <map>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::sync_worker;
using namespace weaveinfer::distributed::protocol;

/**
 * 验证同批等长前向完成后，各请求可以保留不同长度，未选择前缀时不得发布位置。
 * @param name 用例名。模拟层提交回执，不模拟 CUDA 图执行。
 * @return 两个独立请求最终可用的绝对位置，或已确认拒绝的非法操作。
 */
std::string VerifyPositions(const std::string &name) {
    using Position = qwen35::CachePosition;
    using Progress = weaveinfer::Qwen35CacheProgress;
    Position a, b;
    a.Restore(127);
    b.Restore(name == "pos_overflow" ? UINT32_MAX - 2 : 254);
    std::vector<Position *> rows{&a, &b};
    if (name == "pos_duplicate") rows.back() = &a;
    const auto width = name == "pos_zero" ? 0u : 5u;
    const auto write = [&](Progress &updates) {
        updates.Record(0, Progress::Write::KV, width);
        updates.Record(1, Progress::Write::Conv, width);
        if (name != "pos_incomplete") updates.Record(1, Progress::Write::Recurrent, width);
    };
    auto retain = [&](Position &position, unsigned start, unsigned end) {
        std::vector<int> pages((start + width + 127) / 128, 0);
        bool restored = false;
        position.Retain(start, width, end, 128, pages, 0, [&](auto slot, auto keep, auto tail) {
            if (slot != end - start - 1 || keep != (end + 127) / 128 || tail != (end - 1) % 128 + 1)
                throw std::runtime_error("wrong verification range");
            restored = true;
        }, [&] { return pages.size() == (end + 127) / 128 && restored == (end != start + width); });
    };

    if (name == "pos_confirm" || name == "pos_plain") {
        a.Submit(127, width, "FL", write, name == "pos_confirm");
        if (name == "pos_confirm") a.Confirm(132);
        else retain(a, 127, 132);
        throw std::runtime_error("accepted wrong completion type");
    }
    try {
        Position::UpdateDecodeBatch(rows, "FL", write, width);
    } catch (...) {
        const bool before = name != "pos_incomplete";
        if (a.UsableAt(127) != before || b.UsableAt(b.Confirmed()) != before)
            throw std::runtime_error("partial batch accepted");
        throw;
    }
    if (a.UsableAt(127) || b.UsableAt(254) || a.Confirmed() != 127 || b.Confirmed() != 254)
        throw std::runtime_error("published tentative verification");
    if (name == "pos_graph_confirm") a.Confirm(132);
    if (name == "pos_resubmit") Position::UpdateDecodeBatch(rows, "FL", write, width);
    const auto end = name == "pos_all" ? 132u : 128u;
    retain(a, 127, end);
    if (!a.UsableAt(end) || b.UsableAt(254)) throw std::runtime_error("lost request isolation");
    if (name == "pos_twice") retain(a, 127, end);
    retain(b, 254, 257);
    if (!b.UsableAt(257)) throw std::runtime_error("missing second prefix");
    return std::to_string(end) + " 257";
}

/** 用确定的主模型逐行选择驱动真实完成流程，跨页回退后独立验证根卡输出和进度。 */
std::string Verify(const std::string &name) {
    const RequestKey key{{1}, 1}, other{{2}, 1};
    ExecutorCommand cmd{ExecutorOp::ExecuteBatch, key};
    cmd.start = 127;
    cmd.phase = Phase::Decode;
    cmd.step = 2;
    cmd.draftCount = 4;
    cmd.count = 5;
    auto plain = cmd;
    plain.key = other;
    plain.count = 1;
    plain.draftCount = 0;

    ActiveRequests active;
    for (const auto &id : {key, other}) {
        BeginInfo begin{id, id.uuid.front(), 0, {1, 1, 0}, false, "test"};
        ActiveRequest req{begin, 127, 0, 1, uint32_t(id.uuid.front() - 1)};
        auto &eos = req.guard.emplace().eos;
        req.nextDraftLimit = 4;
        if (name == "eos_first") eos.push_back(1);
        if (name == "eos_second" || name == "peer_accept") eos.push_back(2);
        if (name == "eos_last") eos.push_back(4);
        if (name == "eos_correction") eos.push_back(7);
        if (name == "eos_bonus") eos.push_back(5);
        active.emplace(id.uuid, std::move(req));
    }
    const float slots[2]{};
    const std::vector<ExecutorCommand> plans{cmd, plain};
    const auto batch = PrepareBatch(plans, active, slots, 2, 4);

    auto storage = std::make_shared<std::array<float, 48>>();
    LogitsView logits;
    logits.stride = logits.vocabCount = 8;
    logits.buffer = {std::shared_ptr<const void>(storage, storage->data()), sizeof(*storage), {}};
    for (uint64_t i = 0; i < 5; ++i) logits.rows.push_back({key, i + 2});
    logits.rows.push_back({other, 2});
    if (name == "bad_row") logits.rows.back().key = key;
    if (name == "stale_step") --logits.rows[4].step;
    if (name == "truncated") logits.rows.pop_back();

    if (!batch.items.at(0).prepareDraft || !batch.items.at(1).prepareDraft)
        throw std::logic_error("missing prediction preparation");
    qwen35::CachePosition position;
    position.Restore(127);
    position.Submit(127, 5, "FL", [](weaveinfer::Qwen35CacheProgress &writes) {
        using Write = weaveinfer::Qwen35CacheProgress::Write;
        writes.Record(0, Write::KV, 5);
        writes.Record(1, Write::Conv, 5);
        writes.Record(1, Write::Recurrent, 5);
    }, true);
    std::vector<int> pages{3, 1};
    if (name == "short_map") pages.pop_back();
    unsigned retained = 0, calls = 0, restored = 0;
    ItemProgress verified{127, 5, {1, 0, 0}, {}, 0};
    if (name == "lost_page") verified.allocated.pages = 0;
    auto &v = verified.verification.emplace();
    v.candidates = {1, 2, 3, 4};
    if (name == "bad_candidate") v.candidates.back() = 8;
    if (name == "few_candidates") v.candidates.pop_back();
    v.retain = [&](uint32_t end) -> ResourceUsage {
        if (retained || end < 128 || end > 132) throw std::logic_error("wrong retained position");
        position.Retain(name == "old_start" ? 126 : 127, 5, name == "zero_keep" ? 127 :
                        (name == "over_keep" ? 133 : end), 128, pages, name == "freeze_tail" ? 1 : 0,
            [&](uint32_t slot, uint32_t keep, uint32_t tail) {
                if (slot != end - 128 || keep != (end + 127) / 128 || tail != end - 128 * (keep - 1) ||
                    ++restored != 1 || end == 132 || position.UsableAt(127))
                    throw std::logic_error("wrong rollback position");
                if (name == "restore_error") throw std::runtime_error("state restoration failed");
            }, [&] {
                return name != "invalid_layout" && pages.size() == (end + 127) / 128 && pages.front() == 3 &&
                       (pages.size() == 1 || pages.back() == 1) && restored == unsigned(end < 132);
            });
        if (!position.UsableAt(end)) throw std::logic_error("invalid committed position");
        retained = end;
        return {name == "stale_pages" ? 3u : (end + 127) / 128, 1, 0};
    };
    if (name == "no_restore") v.retain = {};
    if (name == "no_result") verified.verification.reset();
    BatchReport report;
    const bool room = name == "page_room" || name == "no_room" || name == "bad_room";
    if (room) {
        report.readyPages = 0;
        report.safePages = 1;
        if (name != "no_room") report.retainedRoom = [&] {
            if (retained != 128 || !position.UsableAt(128)) throw std::logic_error("premature page accounting");
            return std::make_pair(1u, name == "bad_room" ? 0u : 2u);
        };
    }
    report.items.emplace_back(key, std::move(verified));
    report.items.emplace_back(other, ItemProgress{127, 1, {}, {}, 5});

    std::array<uint32_t, 6> target{1, 2, 3, 4, 5, 6};
    if (name == "first" || name == "eos_correction" || name == "restore_error" ||
        name == "invalid_layout" || room) target[0] = 7;
    if (name == "middle") target[2] = 7;
    if (name == "last") target[3] = 7;
    if (name == "bad_token") target[2] = 8;
    if (name == "zero_id") target[0] = 0;
    std::vector<ExecutorReply> replies;
    try {
        replies = FinishBatch(active, batch, std::move(report), logits, VocabularyShard::Plan(8, 0, 1),
            [&](size_t i, size_t row, ExecutorReply &) {
                if (i > 1 || row != (i ? 5 : calls) || row >= target.size())
                    throw std::logic_error("wrong sample row");
                if (i && name == "late_failure") throw NonfiniteLogits();
                ++calls;
                return target[row];
            }, true);
    } catch (...) {
        for (const auto &entry : active)
            if (entry.second.accepted != 1 || entry.second.computed != 127)
                throw std::logic_error("partial publication after failure");
        if ((name == "bad_row" || name == "stale_step" || name == "truncated") && calls)
            throw std::logic_error("sampled malformed table");
        if ((name == "restore_error" || name == "invalid_layout") && (position.UsableAt(128) || position.UsableAt(127)))
            throw std::logic_error("reused invalid rollback");
        if (name == "late_failure" && retained) throw std::logic_error("premature cache commit");
        throw;
    }

    const auto &local = replies.front();
    if (calls != retained - 127 + 1 || retained != local.computed || !local.verified ||
        active.at(key.uuid).sample != local.token || active.at(key.uuid).computed != retained ||
        active.at(key.uuid).accepted != retained - 126 || active.at(other.uuid).sample != 6 ||
        active.at(other.uuid).accepted != 2 || replies.back().verified)
        throw std::logic_error("mixed progress mismatch");

    if (room && (replies.back().readyPages != 1u || replies.back().safePages != 2u))
        throw std::logic_error("stale verification room");
    auto root = EncodePlanReplies(plans, replies);
    if (name == "peer_accept") --replies.front().verified->accepted;
    if (name == "peer_position") {
        --replies.front().computed;
        replies.front().verified->prefix.pop_back();
        --replies.front().verified->accepted;
    }
    if (name == "over_accept") ++replies.front().verified->accepted;
    if (name == "bad_prefix") replies.front().verified->prefix.front() = 8;
    auto peer = EncodePlanReplies(plans, replies, 1);
    if (name == "peer_suffix") peer.push_back(1);
    if (name == "lost_tail") root.pop_back();
    if (name == "wrong_range") {
        auto stale = plans;
        stale.front().start -= 1;
        DecodePlanReplies(stale, root);
    }
    std::vector<Message> messages{{Kind::ExecutorReply, 1, 2, root}, {Kind::ExecutorReply, 1, 2, peer}};
    const auto received = DecodeGroupPlanReplies(plans, messages, 2);
    const auto &reply = received.front();
    if (!reply.HasUsageFrom(2) || reply.verified->prefix != local.verified->prefix ||
        reply.token != local.token || reply.computed != retained || received.back().token != 6)
        throw std::logic_error("wire progress mismatch");

    RequestLifecycle request(key.uuid, 2, 127);
    request.Enqueue();
    request.Admit();
    for (size_t rank = 0; rank < 2; ++rank) {
        request.AllocationSubmitted(key, rank);
        request.Allocated(key, rank);
        request.Execute(key, rank, Phase::Prefill);
    }
    ExecutorCommand input{ExecutorOp::ExecuteBatch, key};
    input.count = 127;
    input.step = 1;
    request.Submitted(input);
    if (!request.ForwardCompleted(input, 127) || !request.Sampled(key, 1))
        throw std::logic_error("prefill failed");
    for (size_t rank = 0; rank < 2; ++rank) request.Execute(key, rank, Phase::Decode);
    request.Submitted(cmd);
    if (name == "ahead") {
        plain.key = key;
        plain.start = 132;
        plain.step = 7;
        request.Submitted(plain);
    }
    if (!request.ForwardCompleted(cmd, retained) || request.Counts().planned != retained)
        throw std::logic_error("incorrect committed length");
    std::string sequence;
    auto tokens = reply.verified->prefix;
    tokens.push_back(reply.token);
    for (size_t j = 0; j < tokens.size(); ++j) {
        if (!request.HasPendingStep() || !request.Sampled(key, 2 + j) || request.Sampled(key, 2 + j))
            throw std::logic_error("invalid output handoff");
        sequence += std::to_string(tokens[j]);
    }
    if (request.HasPendingStep() || request.Counts().generated != 1 + tokens.size() ||
        request.Counts().computed != 127 + tokens.size()) throw std::logic_error("unconfirmed output");
    return std::to_string(reply.verified->accepted) + " " + sequence;
}
} // namespace

/** 每次进程只执行指定场景，拒绝路径必须匹配预期错误。 */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const std::map<std::string, std::string> rejected{
        {"pos_zero", "empty Qwen3.5 graph batch"}, {"pos_duplicate", "invalid Qwen3.5 graph position"},
        {"pos_overflow", "invalid Qwen3.5 graph position"}, {"pos_incomplete", "incomplete Qwen3.5 graph writes"},
        {"pos_confirm", "invalid Qwen3.5 cache completion"}, {"pos_graph_confirm", "invalid Qwen3.5 cache completion"},
        {"pos_plain", "invalid Qwen3.5 verification interval"}, {"pos_twice", "invalid Qwen3.5 verification interval"},
        {"pos_resubmit", "invalid Qwen3.5 graph position"},
        {"no_room", "missing or unexpected verification page accounting"},
        {"bad_room", "invalid retained page accounting"}, {"short_map", "invalid Qwen3.5 verification interval"},
        {"old_start", "invalid Qwen3.5 verification interval"}, {"freeze_tail", "invalid Qwen3.5 verification interval"},
        {"zero_keep", "invalid Qwen3.5 verification interval"}, {"over_keep", "invalid Qwen3.5 verification interval"},
        {"invalid_layout", "unconfirmed Qwen3.5 verification cache"},
        {"lost_page", "invalid verification allocation"},
        {"bad_row", "sample row mismatch"}, {"stale_step", "sample row mismatch"},
        {"truncated", "invalid batch logits"}, {"bad_candidate", "invalid verification candidates"},
        {"few_candidates", "invalid verification candidates"}, {"no_restore", "invalid verification candidates"},
        {"no_result", "missing or unexpected verification"}, {"bad_token", "invalid verified token"},
        {"restore_error", "state restoration failed"}, {"stale_pages", "unconfirmed retained verification prefix"},
        {"late_failure", "nonfinite model logits"}, {"peer_accept", "inconsistent TP batch progress"},
        {"peer_position", "inconsistent TP batch progress"}, {"over_accept", "invalid local mtp result"},
        {"bad_prefix", "invalid local mtp result"}, {"peer_suffix", "unexpected executor message suffix"},
        {"lost_tail", "truncated batch reply"}, {"wrong_range", "unexpected mtp result range"},
        {"ahead", "invalid generation step"}
    };
    try {
        const std::string name = argv[1];
        const auto result = name.rfind("pos_", 0) == 0 ? VerifyPositions(name) : Verify(name);
        if (rejected.count(argv[1])) return 1;
        std::cout << "OUTPUT " << argv[1] << ' ' << result << '\n';
    } catch (const std::exception &e) {
        const auto it = rejected.find(argv[1]);
        if (it == rejected.end() || std::string(e.what()).find(it->second) == std::string::npos) {
            std::cerr << argv[1] << ": " << e.what() << '\n';
            return 1;
        }
        std::cerr << e.what() << '\n';
        std::cout << "OUTPUT " << argv[1] << " rejected\n";
    }
}
