#include "distributed/executor_protocol.h"
#include "distributed/generation_budget.h"
#include "distributed/prefix_references.h"
#include "distributed/prefix_positions.h"
#include "distributed/qwen35_cache_state.h"
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace weaveinfer::distributed;

/** 使用异常报告失败，发布构建关闭断言时仍执行全部检查。 */
void Require(bool result) {
    if (!result) throw std::runtime_error("unexpected prefix result");
}

/** 错误帧或超额预算必须被正式路径拒绝。 */
template<class F>
void Reject(F check) {
    try {
        check();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("accepted invalid prefix state");
}

/**
 * 模拟逐位置取最小值，逐卡调用正式选择逻辑。每卡的返回值必须指向该卡本地的条目。
 * @param ranks 各卡已完成输入、快照和页预算过滤的候选完整页数。
 * @param expected 应恢复的 Token 数，零表示从头计算。
 */
void CheckPositions(const std::vector<std::vector<size_t>> &ranks, size_t expected) {
    for (const auto &local : ranks) {
        PrefixPositions<size_t, 16> positions;
        for (const auto &pages : local) positions.Add(pages, pages);
        int calls = 0;
        const auto *hit = positions.Select([&](auto &flags) {
            ++calls;
            Require(flags.size() == 16);
            for (size_t i = 0; i < flags.size(); ++i) {
                const auto has = [i](const auto &row) {
                    return std::find(row.begin(), row.end(), i + 1) != row.end();
                };
                Require(flags[i] == has(local));
                for (const auto &peer : ranks) flags[i] &= uint8_t(has(peer));
            }
        });
        Require(calls == 1);
        if (!expected) {
            Require(!hit);
        } else {
            const auto match = std::find(local.begin(), local.end(), expected / 128);
            Require(match != local.end() && hit == &*match);
        }
    }
}

/** 位置或共享页回执不一致、卡数不足时，不得向请求生命周期确认恢复进度。 */
void CheckPeers(const std::string &name) {
    ExecutorCommand cmd{ExecutorOp::BeginRequest, {{1}, 1}};
    cmd.prompt.assign(769, 3);
    cmd.capacity = 770;
    cmd.restoreLimit = 768;
    cmd.restorePages = 6;
    std::vector<protocol::Message> replies(2);
    for (size_t i = 0; i < replies.size(); ++i) {
        ExecutorReply reply{};
        reply.vocab = 128;
        reply.computed = i && name == "tp_different_position" ? 512 : 256;
        reply.usage = {reply.computed / 128, 1, 0};
        reply.sharedPages = i && name == "tp_different_sharing" ? 0 : 1;
        replies[i].payload = protocol::EncodeReply(cmd, reply);
    }
    if (name == "tp_partial") replies.pop_back();
    if (name == "tp_receipts") {
        const auto receipt = protocol::DecodeGroupControlReply(cmd, replies, 2);
        Require(receipt.HasUsageFrom(2) && receipt.sharedPages == 1 && receipt.computed == 256);
    } else {
        Reject([&] { protocol::DecodeGroupControlReply(cmd, replies, 2); });
    }
}

/**
 * 使用每卡本地来源键构造真实控制回执，检验调度端的共享引用和释放条件。
 * @param name 单一收发或归属错误。每次拒绝后继续检查剩余分配。
 */
void CheckReferences(const std::string &name) {
    const RequestKey a{{1}, 1}, b{{2}, 1}, c{{3}, 1}, next{{1}, 2};
    ExecutorCommand cmd{ExecutorOp::BeginRequest, c};
    cmd.prompt.assign(385, 7);
    cmd.restoreLimit = 384;
    cmd.restorePages = 3;
    cmd.capacity = 386;
    ExecutorReply reply{64};
    reply.computed = 384;
    reply.usage = {3, 1, 0};
    reply.sharedPages = 2;
    reply.sharedWith = {a};
    auto data = protocol::EncodeReply(cmd, reply);
    if (name == "refs_truncated") {
        data.pop_back();
        Reject([&] { protocol::DecodeReply(cmd, data); });
        return;
    }
    if (name == "refs_self") {
        data[data.size() - 24] = c.uuid.front();
        Reject([&] { protocol::DecodeReply(cmd, data); });
        return;
    }
    if (name == "refs_zero_generation") {
        std::fill(data.end() - 8, data.end(), 0);
        Reject([&] { protocol::DecodeReply(cmd, data); });
        return;
    }
    if (name == "refs_extra_source") {
        reply.sharedWith.push_back(b);
        Reject([&] { protocol::EncodeReply(cmd, reply); });
        return;
    }

    std::vector<protocol::Message> ranks(2);
    ranks.front().payload = data;
    reply.sharedWith = {b};
    if (name == "refs_missing_rank") reply.sharedWith.clear();
    ranks.back().payload = protocol::EncodeReply(cmd, reply);
    if (name == "refs_missing_rank") {
        Reject([&] { protocol::DecodeGroupControlReply(cmd, ranks, 2); });
        return;
    }
    const auto received = protocol::DecodeGroupControlReply(cmd, ranks, 2);
    Require(received.sharedWith == std::vector<RequestKey>{a, b});

    PrefixReferences refs;
    refs.Attach(a, 2, 0, 0, {});
    refs.Advance(a, 3);
    if (name == "refs_rank_order") {
        refs.Attach(b, 2, 3, 0, {});
        refs.Attach(c, 2, 3, 2, received.sharedWith);
        Require(refs.Shared(a, 0) == 2 && refs.Shared(a, 1) == 0);
        Require(refs.Shared(b, 0) == 0 && refs.Shared(b, 1) == 2);
        Reject([&] { refs.Detach(a, 2); });
        refs.Detach(c, 2);
        refs.Detach(b, 0);
        refs.Detach(a, 0);
        Require(refs.Empty());
        return;
    }
    if (name == "refs_unknown") {
        Reject([&] { refs.Attach(c, 2, 3, 2, received.sharedWith); });
    } else if (name == "refs_stale") {
        Reject([&] { refs.Attach(c, 2, 3, 2, {a, next}); });
    } else if (name == "refs_range") {
        Reject([&] { refs.Attach(c, 2, 4, 4, {a, a}); });
    } else if (name == "refs_legacy") {
        Reject([&] { refs.Attach(c, 2, 3, 2, {}); });
    } else if (name == "refs_rollback") {
        Reject([&] { refs.Advance(a, 2); });
    } else if (name != "refs_chain" && name != "refs_readmit" && name != "refs_duplicate") {
        throw std::invalid_argument("unknown reference case");
    }
    refs.Attach(b, 2, 3, 3, {a, a});
    refs.Attach(c, 2, 3, 2, received.sharedWith);
    Require(refs.Shared(a, 0) == 3 && refs.Shared(c, 1) == 2);
    refs.Detach(a, 3);
    if (name == "refs_duplicate") Reject([&] { refs.Detach(a, 3); });
    if (name == "refs_readmit") {
        refs.Attach(next, 2, 3, 0, {});
        Require(!refs.Shared(next, 0) && !refs.Shared(next, 1));
        Reject([&] { refs.Detach(a, 3); });
        refs.Detach(next, 0);
    }
    Require(refs.Shared(b, 0) == 2 && refs.Shared(b, 1) == 2);
    refs.Detach(b, 2);
    refs.Detach(c, 0);
    Require(refs.Empty());
}

/**
 * 核对缩短重试、通信故障和真实进度下的预算。使用正式消息编解码，不访问设备。
 * @param name 单个协议或预算边界用例。
 */
void CheckRetry(const std::string &name) {
    if (name == "retry_2048" || name == "retry_budget_zero" || name == "retry_chunk") {
        // 图 41 的 6144 Token 算例只验证调度预算，不放宽正式进程入口的长度上限。
        const uint32_t end = name == "retry_budget_zero" ? 0 : 2048;
        const uint32_t tokens = name == "retry_chunk" ? 512 : 6144;
        GenerationBudget room({48, 128}, 2, tokens, 2, 6144);
        auto free = room.Available();
        if (end) room.Restore(end, 0, free);
        const auto count = std::min(6144u - end, room.Allowance(end, free));
        const auto before = room.Available();
        room.Debit(end, count, 6144, true);
        const auto after = room.Available();
        Require(count == (tokens == 512 ? 512u : end ? 4096u : 6144u));
        // 512 个输入写满四页，尚未完成的请求还需为下一步保护一页。
        const auto growth = tokens == 512 ? 1u : 0u;
        Require(before.pages - after.pages == growth + (tokens == 512 ? 4u : end ? 32u : 48u));
        Require(after.tokens == tokens - count && after.slots == 1);
        return;
    }

    ExecutorCommand begin{ExecutorOp::BeginRequest, {{2}, 3}};
    begin.restoreLimit = 768;
    begin.restorePages = 6;
    begin.capacity = 780;
    begin.prompt.assign(769, 11);
    begin.step = 2;
    auto report = [&](const ExecutorCommand &cmd, uint32_t position, bool decline) {
        ExecutorReply reply{64};
        reply.computed = decline ? 0 : position;
        reply.declinedPrefix = decline ? position : 0;
        reply.usage = {reply.computed / 128, 1, 0};
        protocol::Message msg{};
        msg.payload = protocol::EncodeReply(cmd, reply);
        return msg;
    };

    const bool cold = name == "retry_last";
    const auto first = cold ? 128u : 768u;
    std::vector<protocol::Message> group{report(begin, first, name != "retry_normal"),
                                         report(begin, first, name == "retry_all")};
    auto collect = [&] { return protocol::DecodeGroupControlReply(begin, group, 2, true); };
    if (name == "retry_wrong_position") {
        group[1] = report(begin, 512, false);
        Reject(collect);
    } else if (name == "retry_wrong_key") {
        group[0].payload.at(4) ^= 1;
        Reject(collect);
    } else if (name == "retry_unaligned") {
        group[0].payload.at(group[0].payload.size() - 4) = 1;
        Reject(collect);
    } else if (name == "retry_truncated") {
        group[0].payload.pop_back();
        Reject(collect);
    } else if (name == "retry_implicit") {
        Reject([&] { protocol::DecodeGroupControlReply(begin, group, 2); });
    } else if (name == "retry_dirty") {
        ExecutorReply dirty{64};
        dirty.usage = {1, 1, 0};
        dirty.declinedPrefix = 768;
        Reject([&] { protocol::EncodeReply(begin, dirty); });
    } else if (name == "retry_transport") {
        int attempts = 0;
        Reject([&] {
            protocol::CompletePrefixRestore(begin, collect(), [&](const ExecutorCommand &) -> ExecutorReply {
                ++attempts;
                throw std::runtime_error("broken transport");
            });
        });
        Require(attempts == 1);
    } else if (name == "retry_extension" || name == "retry_bigger" || name == "retry_duplicate_prompt") {
        ExecutorCommand next{ExecutorOp::BeginRequest, begin.key};
        next.retryPrefix = 768;
        next.restoreLimit = 640;
        next.restorePages = 5;
        if (name == "retry_extension") {
            auto wire = protocol::EncodeCommand(next);
            wire.push_back(0);
            Reject([&] { protocol::DecodeCommand(wire); });
        } else {
            if (name == "retry_bigger") next.restorePages = 6;
            else next.prompt = begin.prompt;
            Reject([&] { protocol::EncodeCommand(next); });
        }
    } else if (cold || name == "retry_normal" || name == "retry_short" || name == "retry_all" ||
               name == "retry_twice" || name == "retry_single") {
        const size_t world = name == "retry_single" ? 1 : 2;
        group.resize(world);
        const auto result = protocol::DecodeGroupControlReply(begin, group, world, true);
        uint32_t tries = 0;
        const auto final = protocol::CompletePrefixRestore(begin, result, [&](const ExecutorCommand &next) {
            auto cmd = protocol::DecodeCommand(protocol::EncodeCommand(next));
            Require(cmd.key == begin.key && cmd.prompt.empty() && !cmd.capacity && !cmd.step);
            Require(cmd.retryPrefix == (tries ? 512u : first) && cmd.restoreLimit == cmd.retryPrefix - 128 &&
                    cmd.restorePages == cmd.restoreLimit / 128);
            ++tries;
            const bool again = name == "retry_twice" && tries == 1;
            const auto pos = cold ? 0u : again ? 512u : 256u;
            group[0] = report(cmd, pos, false);
            if (world == 2) group[1] = report(cmd, pos, again);
            return protocol::DecodeGroupControlReply(cmd, group, world, true);
        });
        Require(tries == (name == "retry_normal" ? 0u : name == "retry_twice" ? 2u : 1u));
        Require(!final.declinedPrefix && final.computed == (cold ? 0u : tries ? 256u : 768u) &&
                final.usage.pages == final.computed / 128 && final.HasUsageFrom(world));
    } else {
        throw std::invalid_argument("unknown retry case");
    }
}

/** 检查全页边界、共享物理占用和公共二进制协议，不分配设备资源。 */
void Check(const std::string &name) {
    if (name.rfind("retry_", 0) == 0) {
        CheckRetry(name);
    } else if (name.rfind("refs_", 0) == 0) {
        CheckReferences(name);
    } else if (name == "host_longer" || name == "host_resident" || name == "host_common" ||
               name == "host_forged" || name == "host_empty") {
        PrefixPositions<int, 16> positions;
        const int entry = 2;
        positions.Add(2, entry);
        int calls = 0;
        auto select = [&] {
            return positions.SelectIncluding([](size_t n) { return n == 1 || n == 2 || n == 4; }, [&](auto &flags) {
                ++calls;
                Require(flags[0] && flags[1] && !flags[2] && flags[3]);
                if (name == "host_forged") flags[2] = 1;
                if (name != "host_longer") flags[3] = 0;
                if (name == "host_common" || name == "host_empty") flags[1] = 0;
                if (name == "host_empty") flags[0] = 0;
            });
        };
        if (name == "host_forged") {
            Reject(select);
        } else {
            const auto [pages, hit] = select();
            const size_t expected = name == "host_longer" ? 4 : name == "host_resident" ? 2 :
                                    name == "host_common" ? 1 : 0;
            Require(pages == expected && hit == (expected == 2 ? &entry : nullptr));
        }
        Require(calls == 1);
    } else if (name == "sparse") {
        CheckPositions({{2, 6}, {2, 4}}, 256);
    } else if (name == "longest") {
        CheckPositions({{6, 2, 4}, {4, 2, 5}}, 512);
    } else if (name == "disjoint") {
        CheckPositions({{1, 3}, {2, 4}}, 0);
    } else if (name == "empty_local") {
        CheckPositions({{}, {1, 3}}, 0);
    } else if (name == "empty_peer") {
        CheckPositions({{2}, {2}, {}}, 0);
    } else if (name == "all_empty") {
        CheckPositions({{}, {}}, 0);
    } else if (name == "four_ranks") {
        CheckPositions({{2, 6, 9}, {6, 9}, {6, 8}, {4, 6}}, 768);
    } else if (name == "zero_pages" || name == "too_many_pages" || name == "duplicate_pages" || name == "collective_failure" ||
               name == "bad_intersection" || name == "bad_bit") {
        PrefixPositions<int, 16> positions;
        const int entry = 1;
        positions.Add(1, entry);
        if (name == "zero_pages") {
            Reject([&] { positions.Add(0, entry); });
        } else if (name == "too_many_pages") {
            Reject([&] { positions.Add(17, entry); });
        } else if (name == "duplicate_pages") {
            Reject([&] { positions.Add(1, entry); });
        } else {
            Reject([&] {
                positions.Select([&](auto &flags) {
                    if (name == "collective_failure") throw std::runtime_error("injected exchange failure");
                    if (name == "bad_intersection") flags[2] = 1;
                    else flags[0] = 2;
                });
            });
        }
    } else if (name == "tp_receipts" || name == "tp_partial" ||
               name == "tp_different_position" || name == "tp_different_sharing") {
        CheckPeers(name);
    } else if (name == "policy") {
        const auto base = qwen35::SnapshotPolicy::Plan(128, 0, 0);
        const auto fixed = qwen35::SnapshotPolicy::Plan(128, 256, 0);
        Require(base.interval == 2048 && base.Due(128, false) && !base.Due(256, true) && base.Due(2048, true));
        Require(!fixed.Due(128, false) && fixed.Due(256, false) && !fixed.Due(257, true));
        Require(qwen35::SnapshotPolicy::Plan(128, 0, 2).Due(128, false));
        Reject([] { qwen35::SnapshotPolicy::Plan(128, 127, 0); });
        Reject([] { qwen35::SnapshotPolicy::Plan(128, 128, 1); });
        Reject([] { qwen35::SnapshotPolicy::Plan(128, 0, 16777216); });
        qwen35::CachePosition position;
        position.Restore(256);
        Require(position.UsableAt(256));
        Reject([&] { position.Restore(128); });
    } else if (name == "sharing") {
        Require(qwen35::CompatiblePages({1, 3}, 1, {1, 2}, 1));
        Require(!qwen35::CompatiblePages({1, 3}, 0, {1, 2}, 1));
        Require(!qwen35::CompatiblePages({1, 3}, 2, {2, 3}, 2));
        Require(!qwen35::CompatiblePages({1, 3}, 2, {3, 1}, 2));
        Require(qwen35::SharedPagesMatch({1, 1, 3}, {0, 2, 0, 1}, {0}, {2}));
        Require(!qwen35::SharedPagesMatch({1, 1}, {0, 1}, {0}, {}));
        Require(!qwen35::SharedPagesMatch({1}, {0, 1}, {0}, {1}));
        Require(!qwen35::SharedPagesMatch({1}, {0, 2}, {0}, {}));
    } else if (name == "budget") {
        GenerationBudget room({8, 128}, 4, 256, 4, 256, 2);
        room.Hold(257);
        room.Hold(257);
        auto free = room.Available();
        Require(free.pages == 4);
        Reject([&] { room.Restore(512, 0, free); });
        room.Restore(384, 2, free);
        Require(free.pages == 3 && free.tokens == 256);
        Reject([&] { room.Debit(0, 1, 512, true); });
        room.Debit(384, 1, 512, true);
        Require(room.Available().pages == 2 && room.Available().tokens == 255);
    } else if (name == "load") {
        ExecutorCommand cmd{ExecutorOp::LoadModel};
        cmd.modelDir = "/model";
        cmd.modelType = "qwen3_5";
        cmd.prefix = PrefixOptions{256, 0};
        cmd.prefillLimit = 512;
        auto data = protocol::EncodeCommand(cmd);
        auto decoded = protocol::DecodeCommand(data);
        Require(decoded.prefix && decoded.prefix->tokens == 256 && decoded.prefillLimit == 512);
        data.pop_back();
        Reject([&] { protocol::DecodeCommand(data); });
        cmd.prefix->pages = 1;
        Reject([&] { protocol::EncodeCommand(cmd); });
    } else {
        ExecutorCommand cmd{ExecutorOp::BeginRequest, {{1}, 1}};
        cmd.prompt.assign(257, 3);
        cmd.capacity = 258;
        cmd.restoreLimit = 256;
        cmd.restorePages = 1;
        if (name == "restore") {
            cmd.guard = ContinuationGuard{42, {2}};
            auto decoded = protocol::DecodeCommand(protocol::EncodeCommand(cmd));
            Require(decoded.restoreLimit == 256 && decoded.restorePages == 1 && decoded.guard &&
                    decoded.guard->deadlineNs == 42);
            cmd.restorePages = 3;
            Reject([&] { protocol::EncodeCommand(cmd); });
            cmd.restorePages = 0;
            cmd.prompt.pop_back();
            Reject([&] { protocol::EncodeCommand(cmd); });
        } else if (name == "receipt") {
            ExecutorReply reply{};
            reply.vocab = 128;
            reply.computed = 256;
            reply.usage = {2, 1, 0};
            reply.sharedPages = 1;
            auto data = protocol::EncodeReply(cmd, reply);
            Require(protocol::DecodeReply(cmd, data).sharedPages == 1);
            data.resize(data.size() - 8);
            Reject([&] { protocol::DecodeReply(cmd, data); });
            for (auto count : {0u, 3u}) {
                reply.sharedPages = count;
                Reject([&] { protocol::DecodeReply(cmd, protocol::EncodeReply(cmd, reply)); });
            }
        } else {
            throw std::invalid_argument("unknown test case");
        }
    }
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        Check(argv[1]);
        std::cout << "PREFIX_PASS " << argv[1] << '\n';
        return 0;
    } catch (const std::exception &e) {
        std::cerr << argv[1] << ": " << e.what() << '\n';
        return 1;
    }
}
