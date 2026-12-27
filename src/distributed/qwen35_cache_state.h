#pragma once

#include "models/qwen3_5_progress.h"
#include <vector>

namespace weaveinfer::distributed::qwen35 {

/**
 * 核对关闭前缀复用时一个 K 或 V 页池的全部物理页归属。调用方持有页池锁。
 * 每页只能由一个活动请求独占，或者恰好出现在一个可分配列表中。
 * @param owned 本卡所有活动请求在该层的页号，每个逻辑页只列一次。
 * @param references 分配器按物理页号保存的实际引用数。
 * @param free 未挂入前缀树的空闲页。
 * @param cached 前缀树内无活动引用的可回收页。
 * @return 出现越界、重复、遗漏、错误引用或仍在使用的可分配页时返回 false。
 */
inline bool ExclusivePagesMatch(const std::vector<int> &owned, const std::vector<int> &references,
                                const std::vector<int> &free, const std::vector<int> &cached) {
    if (owned.size() + free.size() + cached.size() != references.size()) return false;
    std::vector<uint8_t> seen(references.size());
    auto check = [&](const std::vector<int> &pages, int expected) {
        for (int page : pages) {
            if (page < 0 || size_t(page) >= references.size() || seen[page] || references[page] != expected)
                return false;
            seen[page] = 1;
        }
        return true;
    };
    return check(owned, 1) && check(free, 0) && check(cached, 0);
}

/**
 * 稠密 Worker 一个请求代次的缓存位置。历史完成长度可供故障诊断，
 * 只有本代次的三类可写状态仍有效时，才能据此继续计算或读取前缀。
 */
class CachePosition {
    uint32_t confirmed{};  ///< 上一次完整前向的结束位置，不包括本轮未确认的写入。
    bool valid{true};      ///< 开始原地写入即撤销，只有同一段成功提交才能恢复。

public:
    CachePosition() = default;
    CachePosition(const CachePosition &) = delete;
    CachePosition &operator=(const CachePosition &) = delete;

    /** @return 最近一次已确认的位置。单独读取它不能证明缓存仍然有效。 */
    uint32_t Confirmed() const { return confirmed; }

    /**
     * 核对可用于续算的连续前缀，零表示新建上下文。
     * @param start 本次输入的起点。
     * @return 写入中或曾中途失败时返回 false，旧完成位置也不可复用。
     */
    bool UsableAt(uint32_t start) const { return valid && start == confirmed; }

    /**
     * 执行一次原地更新。写入前撤销整个旧前缀的可用性，异常离开时保持失效，
     * 不能仅回退计数来恢复已经被覆盖的窗口、矩阵或 KV 页。
     * @param start 本段请求内起点。
     * @param count 本段实际输入位置数。
     * @param layers 本次借用的模型层序。
     * @param forward 同步执行本段前向、设备完成和实际布局核对，失败时必须抛出异常。
     */
    template<class Forward>
    void Update(uint32_t start, uint32_t count, std::string_view layers, Forward forward) {
        if (!UsableAt(start) || count > UINT32_MAX - start)
            throw std::logic_error("invalid Qwen3.5 cache position");
        Qwen35CacheProgress writes(layers, count);

        valid = false;
        forward(writes);
        if (!writes.Complete()) throw std::runtime_error("incomplete Qwen3.5 cache writes");

        confirmed = start + count;
        valid = true;
    }
};

} // namespace weaveinfer::distributed::qwen35
