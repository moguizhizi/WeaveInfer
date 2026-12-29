// 主机检查直接调用 Worker 回执索引和活动上下文核销逻辑，不创建设备上下文。
#include "distributed/executor_batch.h"
#include "distributed/release_history.h"

#include <iostream>

namespace {
using namespace weaveinfer::distributed;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
constexpr RequestKey first{{11}, 1};
constexpr RequestKey next{{11}, 2};
constexpr RequestKey other{{12}, 1};

/** 检查实际索引和回执内容，失败时中止当前独立场景。 */
void Check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

/** 构造已核验的上下文和共享引用，保留原卡报告的直接可用页数。 */
ReleaseInfo Info(RequestKey key, uint64_t id = 7) {
    return ReleaseInfo{key, {{"context", id}}, {{"prefix", 5}}, 2, 17};
}

/** 只读观察到期结果。没有新建、归还或手工扫表动作。 */
void AwaitExpiry(const ReleaseHistory &history, RequestKey key, Clock::time_point deadline) {
    while (history.Find(key)) {
        Check(Clock::now() < deadline, "idle expiration stalled");
        std::this_thread::sleep_for(5ms);
    }
}

/** 检查到期时刻及保留期内其他请求的独立清理，输出真实经过的毫秒数。 */
void Timed(const std::string &mode) {
    const auto limit = mode == "candidate" ? std::chrono::milliseconds(kReleaseHistoryMs) : 200ms;
    ReleaseHistory history(limit);
    const auto start = Clock::now();
    const auto end = start + limit + 3s;
    Check(history.Remember(Info(first)), "first confirmation");
    if (mode == "pinned" || mode == "reload") {
        {
            auto pin = history.Find(first);
            auto second = history.Find(first);
            Check(pin && second && history.Remember(Info(other)), "borrow confirmations");
            AwaitExpiry(history, other, end);
            Check(history.Find(first) && pin->info.readyPages == 17, "lost in-flight record");
            if (mode == "reload") {
                history.Clear();
                Check(!history.Find(first) && history.Remember(Info(first, 10)), "reload confirmation");
                Check(second->info.returned.front().id == 7, "borrowed record changed");
            }
        }
        if (mode == "reload") {
            auto after = history.Find(first);
            Check(after && after->info.returned.front().id == 10, "old borrower removed new record");
        } else {
            Check(!history.Find(first), "expired borrower retained");
        }
    } else {
        if (mode == "candidate") {
            std::this_thread::sleep_until(start + 30s);
            Check(bool(history.Find(first)), "retry window cut short");
        }
        AwaitExpiry(history, first, end);
        Check(!history.AlreadyReleased(first), "stale admission index");
    }
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start);
    Check(elapsed >= limit && elapsed < limit + 3s, "wrong expiration time");
    std::cout << ",\"elapsed_ms\":" << elapsed.count();
}

/** 通过正式收尾检查模拟旧回执到达，此时活动表已换代或复用了相同编号。 */
void Owner(RequestKey current) {
    ReleaseHistory history(100ms);
    Check(history.Remember(Info(first)), "original confirmation");
    sync_worker::ActiveRequests active;
    active[current.uuid].begin = BeginInfo{current, 7, 256, {2, 1, 0}, false, "context"};
    {
        auto saved = history.Find(first);
        Check(saved && !sync_worker::ConfirmRelease(active, first, saved->info), "removed new owner");
    }
    AwaitExpiry(history, first, Clock::now() + 3s);
    Check(!history.Find(first) && !sync_worker::ConfirmRelease(active, first, Info(first)), "stale replay");
    Check(active.size() == 1 && active.at(current.uuid).begin.key == current, "changed active identity");
    Check(sync_worker::ConfirmRelease(active, current, Info(current)) && active.empty(), "lost valid owner");
}

/**
 * 通过真实初始化完成入口验证独占上下文只能有一个持有者。不同资源池可使用相同编号。
 * @param mode 撞用同一记录、跨池同号、重新协商时指向本请求或占用同伴记录。
 */
void Claim(const std::string &mode) {
    using namespace sync_worker;
    ActiveRequests active;
    ModelInfo model{};
    model.vocabSize = 32;
    model.capacity = {16, 2, 0};
    ExecutorCommand cmd{ExecutorOp::BeginRequest, first};
    BeginInfo info{first, 7, 0, {0, 1, 0}, false, "context"};
    active.emplace(other.uuid, ActiveRequest{{other, 7, 128, {1, 1, 0}, false, "context"}, 128, {}, 0, 0});
    if (mode == "claim_other_pool") info.contextPool = "other";
    if (mode == "claim_retry" || mode == "claim_self") {
        active.emplace(first.uuid, ActiveRequest{{first, 8, 256, {2, 1, 0}, false, "context"}, 256, {}, 0, 1});
        cmd.retryPrefix = 256;
        cmd.restorePages = 1;
        cmd.restoreLimit = 128;
        info.restoredTokens = 128;
        info.usage.pages = 1;
        if (mode == "claim_self") {
            info.context = 9;
            info.sharedPages = 1;
            info.sharedWith = first;
        }
    }
    try {
        FinishBegin(active, model, cmd, 1, info, false);
    } catch (const ExecutorFailure &error) {
        const auto expected = mode == "claim_self" ? ExecutorCode::INVALID_STATE : ExecutorCode::RESOURCE_UNKNOWN;
        Check(mode != "claim_other_pool" && error.detail.code == expected &&
              error.detail.scope == ErrorScope::Worker && active.at(other.uuid).begin.context == 7 &&
              active.count(first.uuid) == size_t(cmd.retryPrefix != 0), "bad ownership rejection");
        if (cmd.retryPrefix)
            Check(active.at(first.uuid).begin.context == 8 && active.at(first.uuid).computed == 256,
                  "changed original retry record");
        return;
    }
    Check(mode == "claim_other_pool" && active.size() == 2 && active.at(first.uuid).begin.contextPool == "other",
          "accepted duplicate owner or rejected a distinct pool");
}

/**
 * 重复记录和跨请求核销必须被拒绝。活动表与首次回执仍可用于原请求的正确收尾。
 * @param mode 选择资源清单冲突、误报共享页数或同伴上下文。
 */
void Receipt(const std::string &mode) {
    sync_worker::ActiveRequests active;
    active[first.uuid].begin = BeginInfo{first, 7, 256, {2, 1, 0}, false, "context"};
    active[other.uuid].begin = BeginInfo{other, 7, 256, {2, 1, 0}, false, "other"};
    auto data = Info(first);
    if (mode == "ref_empty_pool") data.detached.front().pool.clear();
    else if (mode == "ref_duplicate") data.detached.push_back({"prefix", 5});
    else if (mode == "ref_cross") data.returned.push_back({"prefix", 5});
    else if (mode == "ref_returned") data.returned.push_back({"other", 7});
    else if (mode == "ref_detached") data.detached.push_back({"other", 7});
    else if (mode == "ref_excess") data.sharedPages = 3;
    else throw std::invalid_argument("unknown ownership case");

    ReleaseHistory history;
    if (mode == "ref_empty_pool" || mode == "ref_duplicate" || mode == "ref_cross")
        Check(!history.Remember(data) && !history.Find(first), "stored conflicting references");
    try {
        sync_worker::ConfirmRelease(active, first, data);
    } catch (const std::runtime_error &) {
        Check(active.size() == 2 && history.Remember(Info(first)), "corrupted active records");
        const auto saved = history.Find(first);
        Check(saved && sync_worker::ConfirmRelease(active, first, saved->info) && active.size() == 1 &&
              active.at(other.uuid).begin.context == 7, "corrupted valid owner");
        return;
    }
    throw std::runtime_error("accepted invalid ownership");
}

/**
 * 以完整请求键读取模型历史。未命中、抢占记录与无效参数均不可恢复页预算。
 * @param mode 单个查询情形，检查后确认原记录没有被消费或更新。
 */
void CheckQuery(const std::string &mode) {
    ReleaseHistory history;
    StateQuery query{QueryScope::Release, first.uuid, first.generation};
    const bool preempt = mode == "query_preempt";
    Check(preempt ? history.Remember(Info(first), ReleasePoint{4, 3}) : history.Remember(Info(first)),
          "missing release record");
    if (mode == "query_missing") query.uuid = other.uuid;
    else if (mode == "query_generation") query.generation = next.generation;
    else if (mode == "query_any") query.generation.reset();
    else if (mode == "query_unloaded") history.Clear();
    else if (!preempt && mode != "query_current") throw std::runtime_error("unknown query mode");

    const auto answer = history.QueryRelease(query);
    if (mode == "query_current") {
        const auto &state = std::get<StateSnapshot>(answer);
        Check(state.loaded && !state.request && state.usage && !state.usage->pages && !state.usage->slots &&
              !state.usage->bytes && state.released && state.released->key == first &&
              state.released->returned.at(0).id == 7 && state.released->detached.at(0).id == 5 &&
              state.released->sharedPages == 2 && state.released->readyPages == 17, "invalid historical release");
    } else {
        const auto &error = std::get<ExecutorError>(answer);
        Check(error.code == (mode == "query_any" ? ExecutorCode::INVALID_ARGUMENT : ExecutorCode::RESOURCE_UNKNOWN)
              && !error.usage, "unconfirmed release accepted");
    }
    Check(bool(history.Find(first)) == (mode != "query_unloaded"), "query changed history");
}

/** 核对保留期内的身份、快照、访问和销毁行为。 */
void Inspect(const std::string &mode) {
    if (mode == "shutdown") {
        const auto start = Clock::now();
        auto owner = std::make_unique<ReleaseHistory>();
        Check(owner->Remember(Info(first)), "original record");
        auto saved = owner->Find(first);
        owner.reset();
        Check(Clock::now() - start < 3s && saved && saved->info.key == first, "shutdown held by timer");
        return;
    }
    ReleaseHistory history;
    if (mode == "invalid") {
        Check(!history.Remember(Info({{}, 1})) && !history.Remember(Info({first.uuid, 0})) &&
              !history.Remember(ReleaseInfo{first, {}, {}}), "invalid identity accepted");
        return;
    }
    auto data = Info(first);
    Check(history.Remember(data, ReleasePoint{4, 3}), "missing original");
    if (mode == "worker") {
        ReleaseHistory peer;
        Check(!peer.Find(first) && peer.Remember(Info(first, 9)), "cross-worker record");
        auto a = history.Find(first);
        auto b = peer.Find(first);
        Check(a && b && a->info.returned.front().id == 7 && b->info.returned.front().id == 9, "aliased worker");
    } else if (mode == "immutable") {
        data.detached.clear();
        data.readyPages = 30;
        Check(!history.Remember(data), "overwrote confirmation");
        auto found = history.Find(first);
        Check(found && found->info.sharedPages == 2 && found->info.readyPages == 17 &&
              found->info.detached.size() == 1 && found->info.detached.front().id == 5 &&
              found->preempt && *found->preempt == ReleasePoint{4, 3}, "mutable receipt");
    } else if (mode == "generation") {
        Check(history.AlreadyReleased(first) && !history.AlreadyReleased(next) &&
              !history.AlreadyReleased(other) && !history.Find(next), "incorrect admission");
        Check(history.Remember(Info(next, 8)) && history.Remember(Info(other, 9)), "new confirmation");
        auto old = history.Find(first);
        auto current = history.Find(next);
        Check(old && current && old->info.returned.front().id == 7 &&
              current->info.returned.front().id == 8 && !current->preempt, "wrong replay");
    } else {
        throw std::runtime_error("unknown history case");
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        Check(argc == 2, "expected scenario");
        const std::string mode = argv[1];
        std::cout << "{\"backend\":\"process/release-history\"";
        if (mode == "idle" || mode == "pinned" || mode == "reload" || mode == "candidate") Timed(mode);
        else if (mode == "reuse") Owner(other);
        else if (mode == "new_generation") Owner(next);
        else if (mode.rfind("claim_", 0) == 0) Claim(mode);
        else if (mode.rfind("ref_", 0) == 0) Receipt(mode);
        else if (mode.rfind("query_", 0) == 0) CheckQuery(mode);
        else Inspect(mode);
        std::cout << ",\"status\":\"PASS\"}\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        std::cout << ",\"status\":\"FAIL\"}\n";
        return 1;
    }
}
