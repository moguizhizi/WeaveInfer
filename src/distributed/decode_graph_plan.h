#pragma once
#include "distributed/executor_command.h"
#include <algorithm>
#include <charconv>

namespace weaveinfer::distributed {

/**
 * 模型加载时确认的普通 Decode 图规格。每个 Worker 只上报预热成功的规格，
 * 协调器从已校验的能力交集构造本组副本，随模型卸载或进程组重建清空。
 * 补齐能力独立于精确回放能力，以便部分卡无法隔离填充位置时仍能精确匹配。
 */
class DecodeGraphs {
    static_assert(kMaxLocalRequests <= 32);
    uint32_t exact{};  ///< 第 n-1 位表示可回放 n 行，空集合强制 Eager。
    uint32_t padded{}; ///< 精确集合中可安全填充尾行的子集。关闭补齐时清零。

    /** 解析一条已限定前缀的能力，拒绝别名、越界及重复规格。 */
    static void Add(uint32_t &mask, const std::string &name, size_t offset, size_t slots) {
        const char *end = name.data() + name.size();
        const char *begin = name.data() + offset;
        uint32_t rows = 0;
        const auto parsed = std::from_chars(begin, end, rows);
        if (parsed.ec != std::errc{} || parsed.ptr != end || !rows || *begin == '0' ||
            rows > kMaxLocalRequests || rows > slots || (mask & (1u << (rows - 1))))
            throw std::invalid_argument("invalid decode graph capability");
        mask |= 1u << (rows - 1);
    }

public:
    /**
     * 复用 CAP1 逐卡能力报告。未知的其他能力由对应模块解释。
     * @param names 单卡报告或本组交集。每个允许补齐的规格必须同时声明精确回放。
     * @param slots 本次加载的最大本地并发数，不能使用其他模型实例的规格。
     * @param padding 本组是否允许尾部补齐。
     * @return 加载期校验完成的规格，畸形报告抛异常。
     */
    static DecodeGraphs Read(const FeatureSet &names, size_t slots, bool padding = true) {
        DecodeGraphs result;
        for (const auto &name : names) {
            if (name.rfind("decode_graph_pad_", 0) == 0)
                Add(result.padded, name, sizeof("decode_graph_pad_") - 1, slots);
            else if (name.rfind("decode_graph_", 0) == 0)
                Add(result.exact, name, sizeof("decode_graph_") - 1, slots);
        }
        if (result.padded & ~result.exact) throw std::invalid_argument("unbound padded decode graph");
        if (!padding) result.padded = 0;
        return result;
    }

    /** 普通单步解码才可回放。重算、无采样、诊断和释放指令沿用原路径。 */
    static bool Eligible(const ExecutorCommand &plan) {
        return plan.op == ExecutorOp::ExecuteBatch && !plan.release && !plan.trace &&
               plan.phase == Phase::Decode && !plan.draftCount && plan.count == 1 && plan.step;
    }

    /** 按协调器指定的精确规格核对本卡能力。禁止自行改选更小的图或重试。 */
    bool Supports(size_t real, uint32_t rows) const {
        return real && rows >= real && rows <= kMaxLocalRequests &&
               ((rows == real ? exact : padded) & (1u << (rows - 1)));
    }

    /** 对已完成身份与范围检查的真实行选图。返回零时整批按原序执行 Eager。 */
    uint32_t Select(const std::vector<ExecutorCommand> &plans) const {
        if (!exact || plans.empty() || plans.size() > kMaxLocalRequests ||
            !std::all_of(plans.begin(), plans.end(), Eligible)) return 0;
        for (uint32_t n = uint32_t(plans.size()); n <= kMaxLocalRequests; ++n)
            if (Supports(plans.size(), n)) return n;
        return 0;
    }

    /** 没有共同规格时保留原有单请求编码，避免为 Eager 复制单项计划。 */
    bool Empty() const { return exact == 0; }
};

} // namespace weaveinfer::distributed
