#include "distributed/generation_budget.h"
#include "distributed/process_generation.h"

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

/** FCFS 每轮的实际检查记录。序号从 1 开始，固定缓冲区不随搜索上限变化。 */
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

constexpr size_t foreground = 18;
constexpr uint32_t background = foreground + 1;

/** 实机测量只保存本轮提交前的控制线程数据。打印和序列化在所有计时结束后执行。 */
struct DeviceRound {
    Trace scan; ///< 执行器返回初始化成功后才记入准入序列。
    uint64_t pages{}; ///< 首个试算候选可用的页数。未试算时无意义。
    int64_t planNs{}; ///< 从开始推进到提交批次的墙钟纳秒，含同步请求初始化。
};

/** 一个连续组批样本，前台为一长十七短，受压时另有一个已出首 Token 的在途请求。 */
struct DeviceSample {
    std::vector<DeviceRound> rounds; ///< 仅记录前台到达后的真实批次。
    std::array<uint64_t, foreground> queued{}; ///< 前台请求按到达序号记录的累计排队纳秒。
    std::array<std::vector<uint32_t>, background> outputs; ///< 各序号的实际生成序列，末项留给背景请求。
    int64_t elapsedNs{}; ///< 从前台入队至全部回收完成的时间，单位纳秒。
};

/**
 * 在同一常驻会话内重放固定的前台请求，通过正式回调观察实际试算、提交和输出。
 * @param session 已加载且无前缀缓存的稠密会话。
 * @param backgroundTokens 先行请求的提示长度，零表示不开先行请求，4 和 129 分别占一页和两页。
 * @param trial 本次模型加载内的样本号，用于生成不重复的请求 UUID。
 * @return 排空后的时间和输出。缺失提交、请求异常或未排空时抛错。
 */
DeviceSample Measure(ProcessGeneration &session, uint32_t backgroundTokens, uint32_t trial) {
    DeviceSample sample;
    sample.rounds.reserve(64);
    std::array<bool, background> finished{};
    size_t completed = 0;
    GenerationEvents events;
    events.measureContinuation = true;
    events.token = [&](uint32_t id, uint32_t token, const std::vector<float> &) {
        sample.outputs.at(id - 1).push_back(token);
    };
    events.done = [&](uint32_t id, const GenerationResult &result, const std::string &error) {
        if (finished.at(id - 1) || !error.empty() || !result.admitted || result.finishReason != "length" ||
            result.restoredTokens || result.tokenIds != sample.outputs.at(id - 1) ||
            result.tokenIds.size() != (id == background ? 4 : 2))
            throw std::runtime_error("invalid measured generation " + std::to_string(id) + ": " + error);
        if (id != background) sample.queued.at(id - 1) = result.continuation.queuedNs;
        finished.at(id - 1) = true;
        ++completed;
    };
    auto enqueue = [&](uint32_t id) {
        GenerationOptions options;
        options.maxNewTokens = id == background ? 4 : 2;
        const auto uuid = "00112233445546778899aabbccdd" + std::to_string(1000 + trial * 100 + id);
        const auto tokens = id == background ? backgroundTokens : (id == 1 ? 129u : 4u);
        session.Enqueue(id, uuid, std::vector<uint32_t>(tokens, 100 + id), options);
    };
    if (backgroundTokens) {
        enqueue(background);
        for (int i = 0; i < 4 && sample.outputs.back().empty(); ++i) session.Advance(events);
        if (sample.outputs.back().size() != 1 || completed) throw std::runtime_error("missing background prefix");
    }

    Clock::time_point planning;
    events.budget = [&](BudgetPoint point, uint32_t id, AdmissionRoom room) {
        auto &round = sample.rounds.back();
        if (point == BudgetPoint::Candidate) {
            if (!round.scan.checks) round.pages = room.pages;
            round.scan.checked.at(round.scan.checks++) = id;
        } else if (point == BudgetPoint::Admitted) {
            round.scan.admitted.at(round.scan.count++) = id;
        } else if (point == BudgetPoint::Submit) {
            if (round.planNs) throw std::runtime_error("unexpected second dispatch");
            round.planNs = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - planning).count();
        }
    };
    const auto start = Clock::now();
    for (uint32_t id = 1; id <= foreground; ++id) enqueue(id);
    while (completed < foreground + (backgroundTokens != 0)) {
        if (sample.rounds.size() >= 64) throw std::runtime_error("queue did not drain");
        sample.rounds.emplace_back();
        planning = Clock::now();
        session.Advance(events);
        if (!sample.rounds.back().planNs) throw std::runtime_error("missing batch submission");
    }
    sample.elapsedNs = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    session.RequireIdle();
    return sample;
}

/**
 * 运行正式单卡连续组批，加载及卸载不计时。核对实际容量和最终占用，禁止静默改用主机结果。
 * @param scenario ready 代表空闲，partial 占用一页，blocked 占用两页。
 * @param limit FCFS 向后搜索上限。
 * @param worker GPU Worker 可执行文件路径。
 * @param model Qwen3.5 稠密模型目录。
 * @return 输出完整样本后返回零，异常向入口传播。
 */
int RunDevice(const std::string &scenario, uint32_t limit, const char *worker, const char *model) {
    ProcessGroupOptions options;
    options.workerPath = worker;
    options.devices = {0};
    options.operationTimeoutMs = 300000;
    options.pageSize = 128;
    options.cacheTokens = 256;
    ProcessGroup group;
    group.Start(options);
    ProcessGeneration session(group, model, "qwen3_5", 128, 0.9, {2, 256}, {false, limit, 5000},
                              std::nullopt, 0, 256, 256);
    if (session.ResidentLimit().pages != 2) throw std::runtime_error("expected two resident KV pages");
    std::vector<DeviceSample> measurements;
    for (uint32_t trial = 0; trial <= 5; ++trial) {
        auto sample = Measure(session, scenario == "blocked" ? 129u : (scenario == "partial" ? 4u : 0u), trial);
        const auto state = group.QueryWorker(0, {ExecutorOp::QueryState});
        if (state.usage.slots || state.usage.pages || state.usage.bytes)
            throw std::runtime_error("request resources still held");
        if (trial) measurements.push_back(std::move(sample));
    }
    session.Unload();
    group.Stop();
    if (group.State() != ProcessGroupState::Stopped || !group.LastError().empty())
        throw std::runtime_error("unclean worker shutdown");

    std::cout << R"({"status":"PASS","backend":"ProcessGeneration/Qwen3.5/TP1/Eager","scenario":")"
              << scenario << R"(","lookahead":)" << limit << R"(,"warmup":1,"iterations":1,"samples":[)";
    for (const auto &s : measurements) {
        std::cout << (&s == &measurements.front() ? "" : ",") << R"({"elapsed_ns":)" << s.elapsedNs
                  << R"(,"queue_ns":)";
        Emit(s.queued, foreground);
        std::cout << R"(,"outputs":[)";
        for (size_t i = 0; i < s.outputs.size(); ++i) {
            if (i) std::cout << ',';
            Emit(s.outputs[i], s.outputs[i].size());
        }
        std::cout << R"(],"rounds":[)";
        for (const auto &r : s.rounds) {
            std::cout << (&r == &s.rounds.front() ? "" : ",") << R"({"plan_ns":)" << r.planNs
                      << R"(,"pages":)" << r.pages << R"(,"checked":)";
            Emit(r.scan.checked, r.scan.checks);
            std::cout << R"(,"admitted":)";
            Emit(r.scan.admitted, r.scan.count);
            std::cout << '}';
        }
        std::cout << "]}";
    }
    std::cout << "]}\n";
    return 0;
}
} // namespace

/**
 * 仅运行指定的一个负载和搜索上限，机器可读输出交给 Python 独立重放判读。
 * @param argc 程序名和两个位置参数，设备模式追加两个路径。
 * @param argv 场景 ready 或 blocked、搜索上限，设备模式追加 Worker 和模型目录。
 * @return 成功为零，参数错误、卡死或结果不一致为非零。
 */
int main(int argc, char **argv) try {
    if (argc != 3 && argc != 5) throw std::invalid_argument("expected scenario, limit and optional worker/model");
    const std::string scenario = argv[1];
    const std::string value = argv[2];
    if ((scenario != "ready" && scenario != "blocked" && !(argc == 5 && scenario == "partial")) ||
        (value != "0" && value != "8" && value != "16" && value != "32"))
        throw std::invalid_argument("unexpected admission benchmark configuration");

    const auto limit = static_cast<uint32_t>(std::stoul(value));
    if (argc == 5) return RunDevice(scenario, limit, argv[3], argv[4]);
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
