#include "distributed/executor_protocol.h"
#include <iostream>
#include <map>

namespace {
using namespace weaveinfer::distributed;
using namespace weaveinfer::distributed::protocol;

/** 为同一轮构造逆序请求，回读后逐项检查 UUID、代次及位置，禁止把空行当成请求。 */
std::vector<ExecutorCommand> Plans(unsigned count) {
    std::vector<ExecutorCommand> result;
    for (auto i = count; i; --i) {
        ExecutorCommand cmd{ExecutorOp::ExecuteBatch};
        cmd.key.uuid.back() = uint8_t(i);
        cmd.key.generation = i + 1;
        cmd.phase = Phase::Decode;
        cmd.start = i + 7;
        cmd.count = 1;
        cmd.step = i + 2;
        result.push_back(cmd);
    }
    return result;
}

/**
 * 检查生产入口选图和帧解析。对非法输入只接受预期错误类型及原因。
 * @param mode 单个场景名称。
 * @return 实际规格，零为普通前向，负一表示异常路径通过。
 */
int Verify(const std::string &mode) {
    const std::map<std::string, std::string> invalid{
        {"empty", "decode_graph_"}, {"zero", "decode_graph_0"}, {"alias", "decode_graph_01"},
        {"suffix", "decode_graph_1x"}, {"overflow", "decode_graph_4294967296"}, {"slots", "decode_graph_9"},
        {"duplicate", "decode_graph_2"}, {"orphan", "decode_graph_pad_3"}
    };
    FeatureSet names{"text", "decode_graph_2", "decode_graph_pad_8", "decode_graph_8",
                     "decode_graph_4", "decode_graph_pad_4", "decode_graph_6"};
    if (invalid.count(mode)) {
        names.push_back(invalid.at(mode));
        try {
            DecodeGraphs::Read(names, 8);
        } catch (const std::invalid_argument &e) {
            if (std::string(e.what()) == (mode == "orphan" ? "unbound padded decode graph" :
                                          "invalid decode graph capability")) return -1;
            throw;
        }
        throw std::runtime_error("accepted invalid graph report");
    }

    if (mode == "no_graph") names.clear();
    const auto graphs = DecodeGraphs::Read(names, 16, mode != "exact_only" && mode != "missing_exact");
    auto plans = Plans(mode == "single" || mode == "trace" ? 1 :
                       mode == "exact" || mode == "exact_only" ? 2 :
                       mode == "skip_unsafe" ? 5 : mode == "large" ? 9 : 3);
    if (mode == "mixed" || mode == "bad_phase") plans.back().phase = Phase::Prefill;
    if (mode == "trace") plans.front().trace = true;
    if (mode == "silent") plans.back().step = 0;
    if (mode == "multiple") plans.back().count = 2;
    const auto plain = EncodePlans(plans);
    auto encoded = EncodeScheduledPlans(plans, graphs);
    if (mode.rfind("bad_", 0) == 0) {
        const bool ahead = mode == "bad_ahead";
        encoded = ahead ? EncodePlans(plans, true) : plain;
        Put32(encoded, kDecodeGraphRows);
        if (mode != "bad_short")
            Put32(encoded, mode == "bad_large" ? 17 : mode == "bad_small" ? 2 : mode == "bad_zero" ? 0 : 4);
        if (mode == "bad_extra") Put32(encoded, 0);
        try {
            DecodePlans(encoded, ahead);
        } catch (const std::runtime_error &e) {
            const std::string expected = ahead || mode == "bad_extra" ? "unexpected executor message suffix" :
                mode == "bad_short" ? "truncated process TP integer" : "invalid decode graph plan";
            if (e.what() == expected) return -1;
            throw;
        }
        throw std::runtime_error("accepted invalid graph plan");
    }

    uint32_t rows = 99;
    auto decoded = DecodePlans(encoded, false, &rows);
    if (decoded.size() != plans.size() || EncodePlans(decoded) != plain ||
        encoded.size() != plain.size() + (rows ? 8 : 0) || !std::equal(plain.begin(), plain.end(), encoded.begin()))
        throw std::runtime_error("corrupt request mapping");
    if (mode == "stale" || mode == "lost_padding") {
        const FeatureSet local = mode == "stale" ? FeatureSet{"decode_graph_8"} : FeatureSet{"decode_graph_4"};
        if (!rows || DecodeGraphs::Read(local, 16).Supports(plans.size(), rows))
            throw std::runtime_error("unexpected local fallback");
        return -1;
    }
    if (rows && !graphs.Supports(plans.size(), rows)) throw std::runtime_error("unsupported graph plan");
    return int(rows);
}
} // namespace

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    try {
        const auto rows = Verify(argv[1]);
        std::cout << "DECODE " << argv[1] << ' ' << rows << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << argv[1] << ' ' << error.what() << '\n';
        return 1;
    }
}
