#pragma once
#include "distributed/executor_command.h"
#include <algorithm>
#include <charconv>

namespace weaveinfer::distributed {

/**
 * 模型加载时确认的普通 Decode 图和 MTP 主模型验证图规格。每个 Worker 只上报预热成功的规格，
 * 协调器从已校验的能力交集构造本组副本，随模型卸载或进程组重建清空。
 * 补齐能力独立于精确回放能力，以便部分卡无法隔离填充位置时仍能精确匹配。
 */
class DecodeGraphs {
    static_assert(kMaxLocalRequests <= 32);
    uint32_t exact{};  ///< 第 n-1 位表示可回放 n 行，空集合强制 Eager。
    uint32_t padded{}; ///< 精确集合中可安全填充尾行的子集。关闭补齐时清零。

    /// 本次加载的验证图，键为真实请求数和每请求验证位置数。无填充，不能借用普通图。
    std::vector<std::pair<uint32_t, uint32_t>> verification;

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

    /**
     * 解析单卡或交集中的 mtp_graph_B_L 能力。每行包含真实输入及 L-1 个候选。
     * @param name 已核对前缀的完整能力名。
     * @param slots 最大本地请求数。
     * @param limit 本次配置和参与卡都允许的最大候选数。
     */
    void AddVerification(const std::string &name, size_t slots, uint32_t limit) {
        const char *end = name.data() + name.size();
        const char *begin = name.data() + sizeof("mtp_graph_") - 1;
        uint32_t count = 0, width = 0;
        const auto first = std::from_chars(begin, end, count);
        if (first.ec != std::errc{} || first.ptr == end || *first.ptr != '_' || *begin == '0' ||
            !count || count > slots || count > kMaxLocalRequests)
            throw std::invalid_argument("invalid mtp graph request count");

        begin = first.ptr + 1;
        const auto last = std::from_chars(begin, end, width);
        const auto shape = std::make_pair(count, width);
        if (last.ec != std::errc{} || last.ptr != end || *begin == '0' || width < 2 || width > kMaxProcessPositions ||
            width - 1 > limit || std::find(verification.begin(), verification.end(), shape) != verification.end())
            throw std::invalid_argument("invalid mtp graph verification width");
        verification.push_back(shape);
    }

public:
    /**
     * 复用 CAP1 逐卡能力报告。未知的其他能力由对应模块解释。
     * @param names 单卡报告或本组交集。每个允许补齐的规格必须同时声明精确回放。
     * @param slots 本次加载的最大本地并发数，不能使用其他模型实例的规格。
     * @param padding 本组是否允许普通 Decode 尾部补齐。
     * @param mtpLimit 当前作用域内已确认的候选上限。零禁止声明验证图。
     * @return 加载期校验完成的规格，畸形报告抛异常。
     */
    static DecodeGraphs Read(const FeatureSet &names, size_t slots, bool padding = true, uint32_t mtpLimit = 0) {
        DecodeGraphs result;
        for (const auto &name : names) {
            if (name.rfind("decode_graph_pad_", 0) == 0)
                Add(result.padded, name, sizeof("decode_graph_pad_") - 1, slots);
            else if (name.rfind("decode_graph_", 0) == 0)
                Add(result.exact, name, sizeof("decode_graph_") - 1, slots);
            else if (name.rfind("mtp_graph_", 0) == 0)
                result.AddVerification(name, slots, mtpLimit);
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

    /**
     * 判断每个请求的验证长度是否相同。此处只检查计划，能力归属由加载后保留的规格判断。
     * @param plans 已核对原始行顺序的真实请求。
     * @return 每个请求的验证长度 K+1。返回零表示混排、变长或普通解码。
     */
    static uint32_t VerificationWidth(const std::vector<ExecutorCommand> &plans) {
        if (plans.empty() || plans.size() > kMaxLocalRequests) return 0;
        const auto width = plans.front().count;
        if (width < 2 || width > kMaxProcessPositions) return 0;
        for (const auto &cmd : plans) {
            if (cmd.op != ExecutorOp::ExecuteBatch || cmd.release || cmd.trace || cmd.phase != Phase::Decode ||
                cmd.count != width || cmd.draftCount != width - 1 || cmd.step < 2 || !cmd.start ||
                cmd.start > kMaxProcessPositions - width)
                return 0;
        }
        return width;
    }

    /**
     * 对主模型验证单独选图。与候选生成、接受判断和缓存回退无关。
     * @param plans 组内统一下发的原始计划。
     * @return 精确命中时返回每请求的验证长度，否则为零并沿用 Eager。
     */
    uint32_t SelectVerification(const std::vector<ExecutorCommand> &plans) const {
        if (verification.empty()) return 0;
        const auto width = VerificationWidth(plans);
        const auto shape = std::make_pair(uint32_t(plans.size()), width);
        return std::find(verification.begin(), verification.end(), shape) != verification.end() ? width : 0;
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
    bool Empty() const { return exact == 0 && verification.empty(); }
};

} // namespace weaveinfer::distributed
