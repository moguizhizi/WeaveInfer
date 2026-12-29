#include "distributed/generation_budget.h"

#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace weaveinfer::distributed;

namespace {
using Clock = AdmissionTicket::Clock;
constexpr size_t requests = 40;
constexpr size_t constrainedRounds = 4;
constexpr size_t warmups = 2;
constexpr size_t samples = 7;
constexpr size_t iterations = 256;
constexpr ResidentKVLimit common{8, 128};

/** 主机微基准每轮的实际检查记录。序号从 1 开始，固定缓冲区不随搜索上限变化。 */
struct Trace {
    size_t checks{}; ///< 调用最低需求试算的次数，不含仅因无剩余名额而退出的候选。
    size_t count{}; ///< 通过首块扣账并移出队列的请求数。
    bool complete{true}; ///< 任一归属不合法或输入被截断时置假，本轮计时后拒绝样本。
    std::array<uint64_t, requests> checked{}; ///< 按试算顺序填写前 checks 项。
    std::array<uint64_t, requests> admitted{}; ///< 按成功顺序存放前 count 项。
};

/**
 * 同一时刻到达的固定 FCFS 序列。长输入只能放入第二个池，短输入可用任一池。
 * @param order 请求在本队列中的原始序号。
 * @return 输入长度，单位为 Token。
 */
uint32_t Length(uint64_t order) {
    return order <= 6 || (order >= 10 && order <= 15) ? 1025 : 4;
}

/**
 * 调用正式准入扫描与首块预算。模拟归属回执总是选择首个合格池，轮间释放本轮全部新请求。
 * @param limit 队首受阻后的最大额外检查数。
 * @param blocked 前四轮是否有一项背景任务占满第二个池。
 * @param reference 首次预热写入逐轮顺序，之后每次在计时区外复核。
 * @return 各轮扫描时间之和，单位纳秒。队列构造、资源快照准备和结果比对不计时。
 */
int64_t Replay(uint32_t limit, bool blocked, std::vector<Trace> &reference) {
    AdmissionQueue queue({false, limit, 5000});
    std::array<AdmissionTicket, requests> tickets{};
    const auto arrival = Clock::time_point{};
    for (size_t i = 0; i < tickets.size(); ++i) {
        tickets[i].order = i + 1;
        queue.Insert(tickets[i], arrival);
    }

    const bool initial = reference.empty();
    Clock::duration elapsed{};
    size_t round = 0;
    while (queue.First()) {
        if (round >= requests + constrainedRounds) throw std::runtime_error("admission stalled");
        const auto now = arrival + std::chrono::milliseconds(round);
        GenerationBudget budget(common, 9, 8200, 9, 1025, 0, std::nullopt, {}, std::nullopt, {8, 80});
        // 固定一个背景槽位。每轮有效名额都为 8，唯一变化是大池的页能否供新请求使用。
        budget.Hold(blocked && round < constrainedRounds ? 80 * 128 : 0, 1);
        Trace trace{};
        const auto start = Clock::now();
        queue.Scan(now, [&](uint64_t order) {
            return budget.Available(common.Required(Length(order)));
        }, [&](uint64_t order) {
            trace.checked.at(trace.checks++) = order;
            return budget.Minimum(Length(order));
        }, [&](uint64_t order, AdmissionRoom room) {
            const auto length = Length(order);
            const auto eligible = budget.Eligible(budget.Minimum(length).pages, common.Required(length));
            const size_t owner = eligible[0] ? 0 : 1;
            const auto count = budget.Allowance(0, room, length, owner, true);
            trace.complete &= eligible.at(owner) && count == length;
            budget.Debit(0, count, length, true, length, owner);
            queue.Remove(tickets.at(order - 1), now);
            trace.admitted.at(trace.count++) = order;
            return true;
        });
        elapsed += Clock::now() - start;

        if (!trace.complete) throw std::runtime_error("invalid owner or incomplete input");
        if (initial) reference.push_back(trace);
        const auto &expected = reference.at(round);
        if (trace.checked != expected.checked || trace.admitted != expected.admitted ||
            trace.count != expected.count || trace.checks != expected.checks)
            throw std::runtime_error("non-repeatable admission");
        ++round;
    }
    if (round != reference.size()) throw std::runtime_error("different round count");
    return std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
}

/**
 * 写出本轮的有效序号，未写入的缓冲区尾部不属于记录。
 * @param data 序号数组或测量样本。
 * @param count 有效元素数量。
 */
template<class Values> void Emit(const Values &data, size_t count) {
    std::cout << '[';
    for (size_t i = 0; i < count; ++i) std::cout << (i ? "," : "") << data.at(i);
    std::cout << ']';
}
} // namespace

/**
 * 仅运行指定的一个负载和搜索上限，机器可读输出交给 Python 独立重放判读。
 * @param argc 程序名和两个位置参数。
 * @param argv 场景 ready 或 blocked，然后是十进制搜索上限。
 * @return 成功为零，参数错误、卡死或结果不一致为非零。
 */
int main(int argc, char **argv) try {
    if (argc != 3) throw std::invalid_argument("expected scenario and limit");
    const std::string scenario = argv[1];
    const std::string value = argv[2];
    if ((scenario != "ready" && scenario != "blocked") ||
        (value != "0" && value != "8" && value != "16" && value != "32"))
        throw std::invalid_argument("unexpected admission benchmark configuration");

    const auto limit = static_cast<uint32_t>(std::stoul(value));
    std::vector<Trace> reference;
    std::array<int64_t, samples> totals{};
    for (size_t i = 0; i < warmups + samples; ++i) {
        int64_t duration = 0;
        for (size_t j = 0; j < iterations; ++j) duration += Replay(limit, scenario == "blocked", reference);
        if (i >= warmups) totals[i - warmups] = duration;
    }

    std::cout << R"({"status":"PASS","backend":"C++/AdmissionQueue+GenerationBudget","scenario":")"
              << scenario << R"(","lookahead":)" << limit << R"(,"warmup":)" << warmups
              << R"(,"iterations":)" << iterations << R"(,"sums_ns":)";
    Emit(totals, totals.size());
    std::cout << R"(,"rounds":[)";
    for (size_t i = 0; i < reference.size(); ++i) {
        const auto &r = reference[i];
        std::cout << (i ? "," : "") << R"({"checked":)";
        Emit(r.checked, r.checks);
        std::cout << R"(,"admitted":)";
        Emit(r.admitted, r.count);
        std::cout << '}';
    }
    std::cout << "]}\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
