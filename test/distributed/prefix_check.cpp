#include "distributed/executor_protocol.h"
#include "distributed/generation_budget.h"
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

/** 检查全页边界、共享物理占用和公共二进制协议，不分配设备资源。 */
void Check(const std::string &name) {
    if (name == "policy") {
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
