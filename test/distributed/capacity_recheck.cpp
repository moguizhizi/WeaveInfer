#include "distributed/process_generation.h"

#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace weaveinfer::distributed;
using Clock = AdmissionTicket::Clock;

/** 任意一次提前交付、重复申请或证据不符都中止本项检查。 */
void Require(bool ok, const char *what) {
    if (!ok) throw std::runtime_error(what);
}

/**
 * 让第一个请求在初始化时丢失旧组，后面三个请求停留在原等待队列。
 * 新组以相同页长和不同逐卡容量接手。主机只替换设备动作，不替换准入与生命周期逻辑。
 * @param mode 选择容量、优先级或终止条件，分别核对新代执行和无需重新分配的结束路径。
 */
void Check(const std::string &mode) {
    const bool priority = mode == "priority";
    const bool retry = mode == "retry" || mode == "retry_cancel" || mode == "retry_late";
    const uint32_t target = retry ? 1 : 2;
    const bool cancel = mode == "cancel" || mode == "shrink_cancel" || mode == "retry_cancel" || mode == "both";
    const bool expire = mode == "late" || mode == "shrink_late" || mode == "retry_late" || mode == "both";
    const bool mismatch = mode == "vocabulary" || mode == "minimum" || mode == "alignment" ||
                          mode == "tail" || mode == "common" || mode == "rank";
    Require(mismatch || priority || retry || cancel || expire || mode == "equal" || mode == "grow" || mode == "same" ||
            mode == "shrink" || mode == "multiple" || mode == "reversed", "unknown recovery scenario");

    const uint64_t limit = mode == "grow" ? 1000 : mode == "same" ? 980 :
                           mode == "equal" || priority || mode == "cancel" || mode == "late" ? 960 : 950;
    const std::vector<uint32_t> pages{0, retry ? 960u : 1u, 960u,
                                      mode == "multiple" ? 955u : 1u, 2u};
    bool failed = false, replacing = false, incompatible = false;
    std::vector<uint32_t> begins, ends;
    std::map<uint32_t, GenerationResult> results;
    std::map<uint32_t, std::string> errors;
    GenerationBackend backend;
    backend.ranks = 2;
    backend.residentPageTokens = 128;
    backend.validate = [](const auto &, const auto &, uint32_t) {};
    const auto owner = [](const ExecutorCommand &cmd) { return uint32_t(cmd.key.uuid[0] >> 4); };
    backend.submit = [&](const ExecutorCommand &cmd, const GenerationInput &) {
        ExecutorReply reply{incompatible && mode == "vocabulary" ? 33u : 32u};
        if (cmd.op == ExecutorOp::LoadModel) {
            reply.kvPages = replacing ? limit : 980;
            reply.rankKVPages = {reply.kvPages, 1010};
            if (incompatible) {
                if (mode == "minimum") reply.prefill = PrefillLimits{2, 1, 1};
                if (mode == "alignment") reply.prefill = PrefillLimits{1, 128, 1};
                if (mode == "tail") reply.prefill = PrefillLimits{1, 1, 129};
                if (mode == "common") reply.enabled = {"gpu_sampling"};
                if (mode == "rank") reply.rankFeatures = {{}, {"gpu_sampling"}};
            }
            if (replacing && mode == "reversed") std::reverse(reply.rankKVPages.begin(), reply.rankKVPages.end());
            return reply;
        }
        const auto id = owner(cmd);
        if (cmd.op == ExecutorOp::BeginRequest) {
            if (!replacing) {
                Require(id == 1 && !failed, "wrong failing request");
                failed = true;
                throw std::runtime_error("old group lost");
            }
            Require(cmd.key.generation == (id == 1 ? 2u : 1u) && cmd.prompt.size() == pages.at(id) * 128 &&
                    cmd.prompt.front() == id && !results.count(id), "stale or rejected prompt resubmitted");
            begins.push_back(id);
            reply.usage.slots = 1;
        } else if (cmd.op == ExecutorOp::EndRequest) {
            ends.push_back(id);
        } else Require(cmd.op == ExecutorOp::UnloadModel, "unexpected control");
        reply.rankUsage.assign(2, reply.usage);
        return reply;
    };
    backend.batch = [&](const std::vector<ExecutorCommand> &plans) {
        Require(replacing && plans.size() == 1, "unexpected real batch");
        const auto &cmd = plans.front();
        const auto id = owner(cmd);
        Require(id == begins.back() && cmd.phase == Phase::Prefill && cmd.count, "wrong submitted request");
        ExecutorReply reply{32};
        reply.computed = cmd.start + cmd.count;
        reply.usage = {(reply.computed + 127) / 128, 1, 0};
        reply.rankUsage.assign(2, reply.usage);
        if (cmd.step) reply.token = id + 8;
        return std::vector<ExecutorReply>{reply};
    };

    GenerationEvents events;
    events.groupFailed = [&] { return failed && !replacing; };
    events.noOutput = [](uint32_t) { return true; };
    events.cancelled = [&](uint32_t id) { return replacing && cancel && id == target; };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        Require(replacing && results.emplace(id, result).second, "wrong completion");
        errors.emplace(id, error);
    };
    ProcessGeneration old(backend, "host", "history", 2048, 0.9, {1, 2048}, {priority});
    GenerationOptions options;
    options.maxNewTokens = 1;
    const auto deadline = Clock::now() + std::chrono::milliseconds(100);
    for (uint32_t id = 1; id <= 4; ++id) {
        old.Enqueue(id, std::to_string(id) + "0112233445546778899aabbccddeeff",
                    std::vector<uint32_t>(pages.at(id) * 128, id), options,
                    RequestPriority(priority && id == 2 ? "1" : "0"),
                    expire && id == target ? deadline : Clock::time_point::max());
    }
    try {
        old.Advance(events);
    } catch (const std::runtime_error &error) {
        Require(std::string(error.what()) == "old group lost", "unexpected generation failure");
    }
    Require(old.Interrupted() && results.empty() && old.RecoveryRequests().size() == 4, "missing original requests");

    replacing = true;
    if (expire) std::this_thread::sleep_until(deadline);
    if (mismatch) {
        // 错误的重建不能占用旧请求或发出结果。下一次成功重建仍应完整接手四条记录。
        incompatible = true;
        ProcessGeneration wrong(backend, "host", "history", 2048, 0.9, {1, 2048}, {priority});
        Require(!wrong.MatchesExecution(old), "incompatible group ready");
        bool rejected = false;
        try {
            wrong.RecoverFrom(old, events);
        } catch (const std::logic_error &error) {
            rejected = std::string(error.what()) == "invalid generation handoff";
        }
        Require(rejected && old.Interrupted() && old.RecoveryRequests().size() == 4 &&
                results.empty() && begins.empty() && ends.empty() && !wrong.NextWaiting(),
                "incompatible recovery modified original queue");
        wrong.Unload();
        incompatible = false;
    }
    ProcessGeneration next(backend, "host", "history", 2048, 0.9, {1, 2048}, {priority});
    Require(next.MatchesExecution(old), "capacity change prevented recovery");
    next.RecoverFrom(old, events);
    Require(!old.Interrupted() && begins.empty() && ends.empty() && !next.ActivePages(), "early allocation");
    std::vector<uint32_t> expected;
    for (uint32_t id = 1; id <= 4; ++id) {
        const bool stopped = id == target && (cancel || expire);
        if (pages[id] <= limit && !stopped) {
            Require(!results.count(id), "admissible request was dropped");
            expected.push_back(id);
            continue;
        }
        const auto &out = results.at(id);
        Require(out.admitted == (id == 1) && out.tokenIds.empty() && !next.CancelWaiting(id), "stale queue index");
        if (stopped) {
            Require(!out.kvRejection && !out.rejectedGeneration &&
                    out.finishReason == (cancel ? "cancelled" : "timeout") &&
                    errors.at(id) == (cancel ? GenerationCancelled().what() : "request deadline exceeded"),
                    "stop reason overwritten");
            continue;
        }
        const auto &kv = out.kvRejection;
        Require(errors.at(id) == "kv_cache_capacity_exceeded" && out.finishReason == "error" &&
                out.rejectedGeneration == (id == 1 ? 2u : 0u) && kv && kv->inputTokens == pages[id] * 128 &&
                kv->requiredPages == pages[id] && kv->limit.pages == limit && kv->limit.pageTokens == 128,
                "invalid capacity rejection");
    }

    if (priority) expected = {1, 3, 4, 2};
    for (unsigned round = 0; round < 130 && results.size() < 4; ++round) next.Advance(events);
    Require(results.size() == 4 && begins == expected && ends == expected && !next.NextWaiting() &&
            !next.ActivePages(), "incorrect queue order or release");
    for (auto id : expected) {
        const auto &out = results.at(id);
        Require(out.tokenIds == std::vector<uint32_t>{id + 8} && errors.at(id).empty() &&
                out.finishReason == "length" && !out.kvRejection, "wrong remaining output");
    }
    next.RequireIdle();
    next.Unload();
}
} // namespace

/** 每个场景使用独立会话，失败时保留用例名和最先发生的违约。 */
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        Check(argv[1]);
        std::cout << "CHECKED " << argv[1] << '\n';
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ": " << error.what() << '\n';
        return 1;
    }
}
