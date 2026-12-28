// 使用内存中的双卡回执走正式准入、计算、归还和终态交付路径。
#include "distributed/process_generation.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace weaveinfer::distributed;
const std::string uuid = "10112233445546778899aabbccddeeff";

/** 任一对象寿命、实际输出或归还次数不符合时让本例失败。 */
void Check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

/** 从控制线程观察是否已能进行下一次清理或卸载，不解引用过期的请求。 */
bool Idle(const ProcessGeneration &session) {
    try {
        session.RequireIdle();
        return true;
    } catch (const std::runtime_error &) {
        return false;
    }
}

/** 用确定的 Token 和两张卡的逐卡证据驱动同步入口和连续批处理。 */
void Drive(const std::string &mode) {
    const bool direct = mode == "direct" || mode == "direct_error" || mode == "direct_cancel";
    const bool cancel = mode == "cancel" || mode == "cancel_fail" || mode == "cancel_plain";
    const bool timeout = mode == "timeout";
    const bool fail = mode == "cancel_fail" || mode == "handoff_fail";
    const bool missing = mode == "missing_rank";
    Check(direct || cancel || timeout || fail || missing || mode == "length" || mode == "observer" ||
          mode == "eos", "unknown delivery scenario");

    int releases = 0, delivered = 0, forwards = 0, cleanup = 0;
    GenerationBackend backend;
    backend.ranks = 2;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{32};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = 32;
            reply.rankKVPages = {32, 40};
        } else if (cmd.op == ExecutorOp::BeginRequest) {
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::ExecuteBatch) {
            ++forwards;
            reply.computed = cmd.start + cmd.count;
            reply.usage = {1, 1, 0};
            reply.token = 7;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            Check(++releases == 1 && delivered == 0, "repeated or late release");
        }
        reply.rankUsage.assign(missing && cmd.op == ExecutorOp::EndRequest ? 1 : 2, reply.usage);
        return reply;
    };
    backend.batch = [submit = backend.submit](const std::vector<ExecutorCommand> &commands) {
        Check(commands.size() == 1, "unexpected batch size");
        return std::vector<ExecutorReply>{submit(commands.front(), GenerationInput{}).value()};
    };

    ProcessGeneration session(std::move(backend), "host", "text", 128, 0.9, {1, 128});
    GenerationOptions options;
    options.maxNewTokens = 1;
    if (mode == "eos") options.eosTokenIds = {7};
    if (direct) {
        try {
            auto result = session.Generate({1}, options, uuid, false, [&](uint32_t id, const auto &) {
                Check(id == 7 && !Idle(session), "lost direct request during observer");
                if (mode == "direct_error") throw std::runtime_error("observer");
            }, [&] { return mode == "direct_cancel"; });
            Check(mode == "direct" && result.tokenIds == std::vector<uint32_t>{7} &&
                  result.finishReason == "length", "wrong synchronous result");
        } catch (const GenerationCancelled &) {
            Check(mode == "direct_cancel", "unexpected cancellation");
        } catch (const std::runtime_error &error) {
            Check(mode == "direct_error" && std::string(error.what()) == "observer", "wrong observer failure");
        }
    } else {
        using Clock = AdmissionTicket::Clock;
        session.Enqueue(1, uuid, {1}, options, RequestPriority{}, timeout ? Clock::now() : Clock::time_point::max());
        GenerationEvents events;
        events.token = [&](uint32_t seq, uint32_t token, const auto &) {
            Check(seq == 1 && token == 7 && !Idle(session) && !delivered && !releases, "early retirement");
            if (mode == "observer") throw std::runtime_error("observer");
        };
        events.cleanupFailed = [&](uint32_t seq, const std::string &) {
            Check(missing && seq == 1 && session.CleanupFailure().has_value() && !Idle(session),
                  "lost isolated request");
            ++cleanup;
        };
        events.done = [&](uint32_t seq, const GenerationResult &result, const std::string &error) {
            const bool admitted = !cancel && !timeout;
            Check(++delivered == 1 && seq == 1 && !Idle(session) && !session.CancelWaiting(seq) &&
                  !session.NextWaiting() && !session.RunningCount(), "request still schedulable or already destroyed");
            Check(result.admitted == admitted && releases == int(admitted), "unconfirmed resource ownership");
            const auto reason = timeout ? "timeout" : cancel ? "cancelled" : mode == "observer" ? "error" :
                                mode == "eos" ? "eos" : "length";
            Check(result.finishReason == reason && error.empty() == (admitted && mode != "observer"),
                  "wrong terminal reason");
            Check(result.tokenIds == (admitted ? std::vector<uint32_t>{7} : std::vector<uint32_t>{}),
                  "lost accepted tokens");
            if (fail) throw std::runtime_error("delivery interrupted");
        };

        try {
            if (cancel) Check(session.CancelWaiting(1, mode == "cancel_plain" ? nullptr : &events), "cancel missed");
            else session.Advance(events);
            Check(!missing && !fail, "missing terminal exception");
        } catch (const std::runtime_error &error) {
            const std::string message = error.what();
            Check((missing && message == "unconfirmed request resource change") ||
                  (fail && message == "delivery interrupted"), "unexpected terminal failure");
        }
        Check(delivered == int(!missing && mode != "cancel_plain") && cleanup == int(missing),
              "incorrect handoff count");
    }
    const bool admitted = !cancel && !timeout && mode != "direct_cancel";
    Check(releases == int(admitted) && forwards == int(admitted), "unexpected worker traffic");
    Check(Idle(session) == (!missing && !fail), "incorrect ownership after callback");
    if (!missing && !fail) {
        session.Unload();
    } else {
        bool rejected = false;
        try {
            session.Enqueue(2, "20112233445546778899aabbccddeeff", {1}, options);
        } catch (const std::logic_error &) {
            rejected = true;
        }
        Check(rejected && !session.NextWaiting(), "unsafe request reused session");
    }
    std::cout << ",\"releases\":" << releases << ",\"delivered\":" << delivered << ",\"cleanup\":" << cleanup;
}
} // namespace

int main(int argc, char **argv) {
    try {
        Check(argc == 2, "expected scenario");
        std::cout << "{\"backend\":\"process/request-delivery\"";
        Drive(argv[1]);
        std::cout << ",\"status\":\"PASS\"}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        std::cout << ",\"status\":\"FAIL\"}\n";
        return 1;
    }
}
