#include "distributed/executor_batch.h"
#include "distributed/executor_pending.h"

#include <iostream>
#include <sys/socket.h>
#include <unistd.h>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;
using namespace weaveinfer::distributed::sync_worker;
using Bytes = std::vector<uint8_t>;

const RequestKey key{{1}, 1};
const BeginInfo fresh{key, 11, 0, {0, 1, 0}, false, "test"};

/** 测试断言失败不能误判为预期的执行器故障。 */
void Check(bool ok, const char *reason) {
    if (!ok) throw std::logic_error(reason);
}

/**
 * 构造可确定推进次数的主机句柄。前三次探测无结果，最终只允许取走一次。
 * @param result 正常回执或模型返回的错误。
 * @param polls 由本次检查持有的探测次数。
 * @param immediate 是否首次直接完成。
 * @return 正式公共完成句柄，借用计数器至本次操作结束。
 */
template<class T>
Completion<T> Operation(Result<T> result, int &polls, bool immediate = false) {
    return Completion<T>([result = std::move(result), &polls, immediate]() mutable -> std::optional<Result<T>> {
        if (++polls > (immediate ? 1 : 4)) throw std::logic_error("repeated operation");
        if (!immediate && polls < 4) return std::nullopt;
        return std::move(result);
    });
}

/** 尝试第二次取结果。确认终结回调无法被重放。 */
void Consumed(PendingExecution &pending) {
    Check(!pending.Pending(), "unfinished operation");
    try {
        pending.Poll();
    } catch (const std::logic_error &error) {
        Check(std::string(error.what()) == "missing pending execution", "wrong consumption error");
        return;
    }
    throw std::logic_error("duplicate result");
}

/** 核对申请完成前不可见、失败不占槽、完成时逐项校验身份，换代或占槽不能覆盖。 */
void Begin(const std::string &mode) {
    PendingExecution pending;
    ActiveRequests active;
    ModelInfo model{};
    model.vocabSize = 32;
    model.capacity = {16, 2, 0};
    ExecutorCommand cmd{ExecutorOp::BeginRequest, key};
    BeginInfo info = fresh;
    int polls = 0, calls = 0;
    if (mode == "wrong_begin") ++info.key.generation;
    Result<BeginInfo> result = info;
    if (mode == "failed_begin")
        result = ExecutorError{ExecutorCode::RESTORE_FAILED, ErrorScope::Request, "restore", key};
    const bool immediate = mode == "instant_begin";
    try {
        auto bytes = pending.Start(Operation<BeginInfo>(std::move(result), polls, immediate),
                                   [&, cmd](BeginInfo record) mutable {
            ++calls;
            const auto reply = FinishBegin(active, model, cmd, 0, std::move(record), false);
            return Bytes{uint8_t(reply.usage.slots)};
        });
        if (!immediate) {
            Check(bytes.empty() && pending.Pending() && active.empty(), "published early");
            cmd.key.generation = 2;
            if (mode == "overlap") {
                bool refused = false;
                try {
                    pending.Start(Completion<Done>(Done{}), [](Done) { return Bytes{1}; });
                } catch (const std::logic_error &error) {
                    refused = std::string(error.what()) == "overlapping executor submissions";
                }
                Check(refused, "replaced pending initialization");
            }

            Check(!pending.Poll() && !pending.Poll() && active.empty() && !calls, "early slot");
            if (mode == "busy_slot") {
                auto other = fresh;
                other.key.uuid[0] = 2;
                ++other.context;
                active.emplace(other.key.uuid, ActiveRequest{other, 0, {}, 0, 0});
            }
            bytes = pending.Poll().value();
        }
        Check(bytes == Bytes{1} && calls == 1 && polls == (immediate ? 1 : 4) && active.size() == 1 &&
              active.at(key.uuid).begin.key == key && active.at(key.uuid).resultSlot == 0, "wrong allocation");
        Consumed(pending);
        std::cout << "BEGIN " << polls << " 1\n";
    } catch (const ExecutorFailure &error) {
        const bool failed = mode == "failed_begin";
        Check((failed || mode == "wrong_begin" || mode == "busy_slot") && polls == 4 &&
              calls == (failed ? 0 : 1) && !active.count(key.uuid) && active.size() == size_t(mode == "busy_slot") &&
              error.detail.code == (failed ? ExecutorCode::RESTORE_FAILED : ExecutorCode::INVALID_STATE),
              "bad initialization failure");
        std::cout << "REJECT BEGIN\n";
    }
}

/** 通过正式批次快照保存设备引用。故意改写外部计划、上下文和结果行，检查最终归属。 */
void Batch(const std::string &mode) {
    PendingExecution pending;
    ActiveRequests active;
    active.emplace(key.uuid, ActiveRequest{fresh, 0, {}, 0, 0});
    ExecutorCommand plan{ExecutorOp::ExecuteBatch, key};
    plan.count = 2;
    plan.step = 1;
    float slot = 0;
    auto input = PrepareBatch({plan}, active, &slot, 1);
    auto data = std::make_shared<std::array<float, 8>>();
    std::weak_ptr<std::array<float, 8>> borrowed = data;
    std::optional<LogitsView> view(std::in_place);
    view->buffer = {std::shared_ptr<const void>(data, data->data()), sizeof(*data), {}};
    view->stride = view->vocabCount = 8;
    view->rows.push_back({key, mode == "wrong_row" ? 2u : 1u});
    data.reset();

    BatchReport report;
    report.items.emplace_back(key, ItemProgress{0, 2, {1, 0, 0}, {}, 0u});
    Result<BatchReport> result = std::move(report);
    if (mode == "failed_batch")
        result = ExecutorError{ExecutorCode::COMPUTE_FAILED, ErrorScope::Batch, "compute"};
    int polls = 0, samples = 0, prefetches = 0;
    const bool immediate = mode == "instant_batch";
    auto &request = active.at(key.uuid);
    try {
        auto bytes = pending.Start(Operation<BatchReport>(std::move(result), polls, immediate),
                                   [&, input, view = std::move(view)](BatchReport done) {
            const auto replies = FinishBatch(active, input, std::move(done), view, VocabularyShard::Plan(8, 0, 1),
                [&](size_t index, size_t row, ExecutorReply &) {
                    Check(!index && !row && !borrowed.expired() && prefetches == 1, "lost sampling storage");
                    ++samples;
                    return 7u;
                });
            return Bytes{uint8_t(replies.at(0).token)};
        }, [&] { ++prefetches; });
        if (!immediate) {
            input.items.clear();
            Check(pending.Pending() && bytes.empty() && !pending.Poll() && !pending.Poll() && !samples &&
                  !request.computed && !request.sample && !borrowed.expired(), "posted early");
            if (mode == "new_generation") ++request.begin.key.generation;
            if (mode == "new_context") ++request.begin.context;
            bytes = pending.Poll().value();
        }
        Check(bytes == Bytes{7} && samples == 1 && polls == (immediate ? 1 : 4) && prefetches == 1 &&
              borrowed.expired() && request.computed == 2 && request.sample == 7 && request.accepted == 1 &&
              request.begin.usage.pages == 1, "lost progress");
        Consumed(pending);
        std::cout << "BATCH " << polls << " 2 7\n";
    } catch (const std::runtime_error &error) {
        const auto *typed = dynamic_cast<const ExecutorFailure *>(&error);
        const bool valid = mode == "failed_batch" ? typed && typed->detail.code == ExecutorCode::COMPUTE_FAILED :
            (mode == "wrong_row" ? std::string(error.what()) == "sample row mismatch" :
            ((mode == "new_context" || mode == "new_generation") &&
             std::string(error.what()) == "stale worker batch result"));
        Check(valid && polls == 4 && !request.computed && !request.sample && !samples, "invalid failed progress");
        std::cout << "REJECT BATCH\n";
    }
}

/** 抢占确认前不可撤销活动记录，错误的上下文或混合批次不能恢复可用额度。 */
void Preempt(const std::string &mode) {
    ActiveRequests active;
    auto restored = fresh;
    restored.restoredTokens = 128;
    restored.usage.pages = 1;
    active.emplace(key.uuid, ActiveRequest{restored, 128, {}, 0, 0});
    PendingExecution pending;
    int polls = 0;
    BatchReport report;
    report.release = ReleaseInfo{key, {{"test", 11}}, {}, 1, 3u};
    if (mode == "wrong_release") report.release->returned.front().id = 12;
    if (mode == "mixed_release") report.readyPages = 3;
    auto bytes = pending.Start(Operation<BatchReport>(std::move(report), polls), [&](BatchReport done) {
        ExecutorReply reply{32};
        FinishPreempted(active, key, done, {}, reply);
        return Bytes{uint8_t(reply.sharedPages), uint8_t(reply.readyPages.value())};
    });
    Check(bytes.empty() && !pending.Poll() && !pending.Poll() && active.count(key.uuid), "early preemption");
    try {
        Check(pending.Poll().value() == Bytes{1, 3} && active.empty(), "missing preemption");
        Consumed(pending);
        std::cout << "RELEASE 1 3\n";
    } catch (const std::runtime_error &error) {
        const auto why = std::string(error.what());
        Check(active.count(key.uuid) && ((mode == "wrong_release" && why == "release context mismatch") ||
              (mode == "mixed_release" && why == "missing or mixed preemption receipt")), "wrong release failure");
        std::cout << "REJECT RELEASE\n";
    }
}

/** 只有本卡事件推进时也要取得结果。半帧保留在连接中，断连不能发布成功。 */
void Drive(const std::string &mode) {
    int fd[2];
    Check(!socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fd), "socketpair");
    PendingExecution pending;
    PendingReply previous;
    int polls = 0, progress = 0;
    pending.Start(Operation<Done>(Done{}, polls), [](Done) { return Bytes{3}; });
    if (mode == "partial") Check(write(fd[1], "a", 1) == 1, "partial write failed");
    if (mode == "disconnect") close(fd[1]);
    try {
        auto bytes = DriveExecution(fd[0], previous, [&] { return pending.Poll(); }, [&] {
            Message next{};
            Check(!TryReceive(fd[0], next), "unexpected complete frame");
            ++progress;
        });
        Check(mode != "disconnect" && bytes == Bytes{3} && polls == 4 && progress == 2, "wrong poll count");
        if (mode == "partial") {
            char byte = 0;
            Check(read(fd[0], &byte, 1) == 1 && byte == 'a', "partial frame consumed");
        }
        Consumed(pending);
        std::cout << "IDLE 4 2\n";
    } catch (const std::runtime_error &error) {
        Check(mode == "disconnect" && std::string(error.what()) == "executor monitor disconnected" &&
              pending.Pending() && polls < 4, "false disconnect");
        std::cout << "DISCONNECT\n";
    }
    close(fd[0]);
    if (mode != "disconnect") close(fd[1]);
}
} // namespace

/** 每项用独立进程核对一次原生结果，未识别的用例不得静默通过。 */
int main(int argc, char **argv) {
    try {
        Check(argc == 2, "expected mode");
        const std::string mode = argv[1];
        if (mode == "instant_begin" || mode == "later_begin" || mode == "failed_begin" ||
            mode == "wrong_begin" || mode == "busy_slot" || mode == "overlap") Begin(mode);
        else if (mode == "instant_batch" || mode == "later_batch" || mode == "failed_batch" ||
                 mode == "wrong_row" || mode == "new_generation" || mode == "new_context") Batch(mode);
        else if (mode == "preempt" || mode == "mixed_release" || mode == "wrong_release") Preempt(mode);
        else if (mode == "idle" || mode == "partial" || mode == "disconnect") Drive(mode);
        else throw std::logic_error("unknown case");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
