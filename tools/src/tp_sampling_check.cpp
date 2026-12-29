#include "distributed/process_sampling.h"
#include "distributed/sampling_agreement.h"
#include "json11.hpp"
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace weaveinfer::distributed;
using json11::Json;

/**
 * 对照原普通 TP 逐步从 MT19937-64 取高 53 位的实现，核对恢复、换序及错误步号。
 * @param name 单项名称，未知用例或序列偏差返回失败，逐次记录原始整数以避免小数舍入。
 * @return 零表示有效抽样、拒绝路径和参考序列均符合预期。
 */
static int CheckStream(const std::string &name) {
    Json::array draws;
    std::string error;
    try {
        const uint32_t seed = name == "seed_max" ? UINT32_MAX : name == "seed_zero" ? 0 : 42;
        RequestSamplingStream target(seed);
        std::mt19937_64 baseline(seed);
        auto compare = [&](RequestSamplingStream &stream, uint64_t step) {
            const auto before = stream.NextStep();
            const auto expected = baseline() >> 11;
            const double actual = stream.Draw(step);
            if (!(actual >= 0 && actual < 1)) throw std::runtime_error("invalid draw range");
            draws.emplace_back(Json::object{{"step", std::to_string(step)}, {"expected", std::to_string(expected)},
                {"actual", std::to_string(uint64_t(std::ldexp(actual, 53)))}});
            if (before != step || stream.NextStep() != step + 1 || actual != std::ldexp(double(expected), -53))
                throw std::runtime_error("changed request stream");
        };

        compare(target, 1);
        if (name == "seed_max" || name == "seed_zero" || name == "legacy") {
            compare(target, 2);
        } else if (name == "resume" || name == "resume_last") {
            const uint32_t accepted = name == "resume" ? 1 : 2047;
            baseline.discard(accepted - 1);
            RequestSamplingStream resumed(seed, accepted);
            compare(resumed, accepted + 1);
        } else if (name == "reorder") {
            RequestSamplingStream peer(77);
            peer.Draw(1);
            peer.Draw(2);
            compare(target, 2);
            compare(target, 3);
            peer.Draw(3);
        } else if (name == "ordinal") {
            RequestSamplingStream second(seed, 0, 1);
            std::mt19937_64 oracle((uint64_t{1} << 32) | seed);
            if (second.Draw(1) != std::ldexp(double(oracle() >> 11), -53))
                throw std::runtime_error("wrong draw ordinal");
            compare(target, 2);
        } else if (name == "zero_step" || name == "repeat" || name == "skip_step") {
            const uint64_t invalid = name == "repeat" ? 1 : name == "skip_step" ? 3 : 0;
            bool rejected = false;
            try {
                target.Draw(invalid);
            } catch (const std::logic_error &) {
                rejected = true;
            }
            if (!rejected) throw std::runtime_error("accepted wrong step");
            compare(target, 2);
        } else {
            throw std::invalid_argument("unknown stream check");
        }
    } catch (const std::exception &e) {
        error = e.what();
    }
    std::cout << Json(Json::object{{"status", error.empty() ? "PASS" : "FAIL"}, {"reason", error},
        {"stream", name}, {"draws", std::move(draws)}}).dump() << std::endl;
    return error.empty() ? 0 : 1;
}

/**
 * 对照正式多卡采样核对规则，分别破坏请求身份、步号、角色或结果。
 * @param name 唯一主机用例名，未知用例不返回成功回执。
 * @return 结果符合预期返回 0，证据错误返回 1，名称非法返回 2。
 */
static int CheckAgreement(const std::string &name) {
    RequestKey key{};
    key.uuid.front() = 9;
    key.uuid.back() = 42;
    key.generation = 3;
    const uint64_t draw = name == "greedy" ? UINT64_MAX : (uint64_t{1} << 53) - 1;
    const auto local = MakeSamplingProof(key, 5, draw, 0);
    std::vector<SamplingProof> rows(4, local);
    const bool expected = name == "greedy" || name == "random";
    if (name == "uuid_first") {
        key.uuid.front()++;
        rows[0] = MakeSamplingProof(key, 5, draw, 0);
    } else if (name == "uuid_last") {
        key.uuid.back()++;
        rows[3] = MakeSamplingProof(key, 5, draw, 0);
    } else if (name == "generation") {
        ++key.generation;
        rows[1] = MakeSamplingProof(key, 5, draw, 0);
    } else if (name == "step") rows[2] = MakeSamplingProof(key, 6, draw, 0);
    else if (name == "draw") rows[2] = MakeSamplingProof(key, 5, draw - 1, 0);
    else if (name == "receiver") rows[1] = MakeSamplingProof(key, 5, UINT64_MAX, 0);
    else if (name == "token") rows[3] = MakeSamplingProof(key, 5, draw, 1);
    else if (name == "missing") rows.pop_back();
    else if (!expected) return 2;

    const bool accepted = MatchingSamples(local, rows, 4);
    std::cout << Json(Json::object{{"status", accepted == expected ? "PASS" : "FAIL"}, {"agreement", name},
        {"accepted", accepted}, {"ranks", int(rows.size())}}).dump() << std::endl;
    return accepted == expected ? 0 : 1;
}

/**
 * 验证固定负载计时只在首个请求核对全组，拒绝失败的预热、变更输入或独立采样分歧。
 * @param name 单个主机用例名称。
 * @return 仅当判定结果及核对次数与预期一致时返回零。
 */
static int CheckWarmup(const std::string &name) {
    SamplingWarmup warm;
    RequestKey first{};
    first.uuid.front() = 1;
    first.generation = 1;
    auto next = first;
    ++next.uuid.front();
    SamplingParameters params{0.75, 5, 0.9, 7};
    std::vector<uint32_t> prompt{1, 2};
    warm.Begin(first, prompt, params);
    int checks = 0;
    auto verify = [&] {
        ++checks;
        if (name == "failed") throw std::runtime_error("verification failed");
    };
    bool accepted = false;
    if (name == "failed") {
        try {
            warm.Check(first, 1, 10, verify);
            return 1;
        } catch (const std::runtime_error &) {
            accepted = warm.Check(next, 1, 10, verify);
        }
    } else {
        if (!warm.Check(first, 1, 10, verify) || !warm.Check(first, 2, 11, verify)) return 1;
        if (name == "seed") ++params.seed;
        else if (name == "input") ++prompt.back();
        else if (name == "reentry") ++next.generation;
        else if (name != "match" && name != "diverged" && name != "longer") return 2;

        try {
            warm.Begin(next, prompt, params);
            accepted = warm.Check(next, 1, 10, verify) &&
                       warm.Check(next, 2, name == "diverged" ? 12 : 11, verify);
            if (name == "longer") accepted = accepted && warm.Check(next, 3, 12, verify);
        } catch (const std::invalid_argument &) {
            if (name != "input" && name != "seed" && name != "reentry") throw;
        }
    }
    const bool pass = accepted == (name == "match") && checks == (name == "failed" ? 1 : 2);
    std::cout << Json(Json::object{{"status", pass ? "PASS" : "FAIL"}, {"warmup", name},
        {"accepted", accepted}, {"checks", checks}}).dump() << std::endl;
    return pass ? 0 : 1;
}

/**
 * 用确定的概率边界验证正式 CPU 采样入口，不启动 worker 或 CUDA。
 * @param argc 无参数时保留旧版全部黄金用例，指定单项时传入两个附加参数。
 * @param argv --case 选择采样用例，--stream 选择随机数状态用例，--agreement 检查多卡记录，--warmup 检查预热基准。
 * @return 所有黄金输出和拒绝路径符合预期时为 0，否则为 1；输出逐例 JSON。
 */
int main(int argc, char **argv) {
    if (argc == 3 && std::string(argv[1]) == "--warmup") return CheckWarmup(argv[2]);
    if (argc == 3 && std::string(argv[1]) == "--agreement") return CheckAgreement(argv[2]);
    if (argc == 3 && std::string(argv[1]) == "--stream") return CheckStream(argv[2]);
    if (argc != 1 && (argc != 3 || std::string(argv[1]) != "--case")) return 2;
    Json::array cases;
    bool passed = true;
    auto check = [&](const std::string &name, const std::vector<float> &logits,
                     GenerationOptions options, double draw, int expected, const RepeatHistory &history = RepeatHistory{},
                     bool expectNonfinite = false) {
        if (argc == 3 && name != argv[2]) return;
        Json::object row{{"case", name}, {"expected", expected}, {"backend", "coordinator_cpu_sampler"}};
        bool correct = false;
        try {
            auto token = SampleCpuReference(logits, options, draw, history);
            row["actual"] = static_cast<long long>(token);
            correct = expected >= 0 && token == uint32_t(expected);
        } catch (const NonfiniteCpuLogits &error) {
            row["error"] = error.what();
            correct = expected < 0 && expectNonfinite;
        } catch (const std::exception &error) {
            row["error"] = error.what();
            correct = expected < 0 && !expectNonfinite;
        }
        row["status"] = correct ? "PASS" : "FAIL";
        row["max_abs_error"] = correct ? 0 : 1;
        row["mean_abs_error"] = correct ? 0 : 1;
        row["failed_elements"] = correct ? 0 : 1;
        if (!correct) row["reason"] = "sampled ID/rejection differs from golden expectation";
        cases.push_back(std::move(row));
        passed = passed && correct;
    };
    GenerationOptions options;
    if (argc == 3) {
        RepeatHistory history;
        history.Push(0);
        history.Push(0);
        GenerationOptions penalized;
        penalized.repeatPenalty = 2;
        check("penalty_positive", {8, 3}, penalized, 0, 1, history);
        check("penalty_negative", {-1, -3}, penalized, 0, 1, history);
        check("penalty_mul_overflow", {std::numeric_limits<float>::lowest(), 3}, penalized, 0, -1, history, true);
        penalized.temperature = 1;
        penalized.topK = 1;
        check("penalty_topk", {8, 3}, penalized, 0, 1, history);
        penalized.repeatPenalty = 0.5;
        check("penalty_div_overflow", {std::numeric_limits<float>::max(), 3}, penalized, 0, -1, history, true);
        penalized.repeatPenalty = 2;
        for (uint32_t i = 0; i < RepeatHistory::window; ++i) history.Push(1);
        check("penalty_window", {1, 2}, penalized, 0, 0, history);
        penalized.repeatPenalty = 0;
        check("penalty_zero", {1, 2}, penalized, 0, -1, history);
    }

    check("greedy_tie", {1, 3, 3, -2}, options, 0.9, 1);
    check("greedy_negative", {-5, -2, -4}, options, 0, 1);
    options.temperature = 1;
    check("uniform_left", {0, 0, 0, 0}, options, 0, 0);
    check("uniform_boundary", {0, 0, 0, 0}, options, 0.25, 1);
    check("uniform_below_boundary", {0, 0, 0, 0}, options, std::nextafter(0.25, 0.0), 0);
    check("uniform_right", {0, 0, 0, 0}, options, std::nextafter(1.0, 0.0), 3);
    options.topP = 0.5;
    check("top_p_boundary", {0, 0, 0, 0}, options, 0.75, 1);
    options.topP = std::nextafter(0.5, 1.0);
    check("top_p_above_boundary", {0, 0, 0, 0}, options, 0.9, 2);
    options.topP = std::nextafter(0.5, 0.0);
    check("top_p_below_boundary", {0, 0, 0, 0}, options, 0.9, 1);
    options.topP = 1;
    options.topK = 2;
    check("top_k", {0, 3, 2, 1}, options, 0.9, 2);
    options.topP = 0.5;
    check("top_k_then_p", {0, 3, 2, 1}, options, 0.99, 1);
    options.topP = 1;
    options.topK = 999;
    check("top_k_larger_than_vocab", {0, 0}, options, 0.75, 1);
    options.temperature = 1e-300;
    check("tiny_temperature", {-3.4e38f, 3.4e38f}, options, 0.99, 1);
    options = GenerationOptions{};
    check("empty", {}, options, 0, -1);
    check("nan_logits", {std::numeric_limits<float>::quiet_NaN()}, options, 0, -1, {}, true);
    check("inf_logits", {std::numeric_limits<float>::infinity()}, options, 0, -1, {}, true);
    check("draw_one", {0}, options, 1, -1);
    check("draw_negative", {0}, options, -0.1, -1);
    check("draw_nan", {0}, options, std::numeric_limits<double>::quiet_NaN(), -1);
    options.temperature = -1;
    check("negative_temperature", {0}, options, 0, -1);
    options.temperature = std::numeric_limits<double>::infinity();
    check("infinite_temperature", {0}, options, 0, -1);
    options.temperature = 0;
    options.topP = 0;
    check("zero_top_p", {0}, options, 0, -1);
    options.topP = 1.01;
    check("large_top_p", {0}, options, 0, -1);
    options.topP = std::numeric_limits<double>::quiet_NaN();
    check("nan_top_p", {0}, options, 0, -1);
    if (argc == 3 && cases.size() != 1) passed = false;
    std::cout << Json(Json::object{{"status", passed ? "PASS" : "FAIL"}, {"cases", cases}}).dump() << std::endl;
    return passed ? 0 : 1;
}
