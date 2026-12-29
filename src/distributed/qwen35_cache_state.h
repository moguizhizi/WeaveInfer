#pragma once

#include "models/qwen3_5_progress.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace weaveinfer::distributed::qwen35 {

/**
 * 在已通过设备预算复核的物理页池末尾规划一个补齐专用页。
 * @param pages 单个 K 或 V 池的物理页数，所有全注意力层的池规格一致。
 * @param required 本实例已承诺的请求容量，包含最大上下文的最低保障。
 * @param slots 已分配的独立请求槽数。
 * @param enabled 进程组是否允许本卡为解码图预留补齐资源。
 * @return 可保留的末页号，-1 表示只提供精确匹配。调用方仍须在所有池中取得实际引用。
 */
inline int PlanPaddingPage(uint64_t pages, uint64_t required, uint64_t slots, bool enabled) {
    if (!enabled || slots < 4 || pages <= required || pages > INT32_MAX) return -1;
    return int(pages - 1);
}

/** 稠密执行器的整页快照策略，加载时确定，所有请求按已计算的绝对位置计数。 */
struct SnapshotPolicy {
    uint32_t page{};       ///< 每页的 Token 数。
    uint32_t interval{};   ///< 两次定期保存间的 Token 数。
    bool explicitTokens{}; ///< 显式按 Token 指定时，第一份快照也必须对齐间隔。

    /** 校验互斥配置及实际页长。默认沿用 16 页，乘积不能超过分块接口的正整数范围。 */
    static SnapshotPolicy Plan(uint32_t page, uint32_t tokens, uint32_t pages) {
        if (!page || (tokens && pages) || tokens % page || tokens > INT32_MAX ||
            (!tokens && (pages ? pages : 16u) > INT32_MAX / page))
            throw std::invalid_argument("invalid Qwen3.5 snapshot interval");
        return {page, tokens ? tokens : (pages ? pages : 16u) * page, tokens != 0};
    }

    /** @return 输入段已全部确认后，当前位置是否应当保存一份快照。 */
    bool Due(uint32_t end, bool saved) const {
        return end && end % page == 0 && ((!explicitTokens && !saved) || end % interval == 0);
    }
};

/**
 * 核对两份活动页表的交集。仅允许在同一个已发布或已领取的只读前缀上共享物理页。
 * @param a,b 两个请求各自已核对过范围与唯一性的物理页号。
 * @param aRead,bRead 两个请求从位置零开始冻结的完整页数。
 * @return 非连续重叠、位置错开或可写页重叠均为 false。
 */
inline bool CompatiblePages(const std::vector<int> &a, size_t aRead, const std::vector<int> &b, size_t bRead) {
    if (aRead > a.size() || bRead > b.size()) return false;
    size_t common = 0;
    while (common < std::min(aRead, bRead) && a[common] == b[common]) ++common;
    for (auto it = a.begin() + common; it != a.end(); ++it)
        if (std::find(b.begin(), b.end(), *it) != b.end()) return false;
    return true;
}

/**
 * 核对允许完整页共享时的页池账目。调用方先校验各请求间共享的只读范围。
 * @param owned 每个请求持有的每个逻辑页各列一次，重复项即同一物理页的多个引用。
 * @param references 本池当前实际引用数。
 * @param free 未登记的空闲页。
 * @param cached 已登记、无活动引用的可淘汰页。
 * @return 所有引用完全对应且零引用页恰好在一个可用列表中时为 true。
 */
inline bool SharedPagesMatch(const std::vector<int> &owned, const std::vector<int> &references,
                             const std::vector<int> &free, const std::vector<int> &cached) {
    auto remaining = references;
    for (int p : owned) {
        if (p < 0 || size_t(p) >= remaining.size() || remaining[p] <= 0) return false;
        --remaining[p];
    }
    for (const auto *list : {&free, &cached}) {
        for (int p : *list) {
            if (p < 0 || size_t(p) >= remaining.size() || references[p] || remaining[p]) return false;
            remaining[p] = -1;
        }
    }
    for (size_t i = 0; i < remaining.size(); ++i)
        if (references[i] < 0 || remaining[i] != (references[i] ? 0 : -1)) return false;
    return true;
}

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
    uint32_t pendingEnd{}; ///< 收齐逐层提交后记录本段结束位置。零表示无可确认区间。
    bool valid{true};      ///< 开始原地写入即撤销，只有设备完成且布局核验成功才能恢复。
    bool pendingVerification{}; ///< 本段含未确认候选时置位，只能逐请求保留有效前缀，消费确认资格时清除。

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

    /** 只在新上下文的所有层都已领取完整页且私有状态复制成功后确认一次恢复位置。 */
    void Restore(uint32_t end) {
        if (!end || !UsableAt(0)) throw std::logic_error("invalid Qwen3.5 prefix restore");
        confirmed = end;
    }

    /**
     * 提交一次原地更新。写入前撤销整个旧前缀的可用性，异常离开时保持失效，
     * 不能仅回退计数来恢复已经被覆盖的窗口、矩阵或 KV 页。
     * @param start 本段请求内起点。
     * @param count 本段实际输入位置数。
     * @param layers 本次借用的模型层序。
     * @param forward 提交本段前向，失败时必须抛出异常。返回后仍需确认设备完成及布局。
     * @param verification 本段是否包含候选。即使全部被接受也只能通过 Retain 提交。
     */
    template<class Forward>
    void Submit(uint32_t start, uint32_t count, std::string_view layers, Forward &&forward,
                bool verification = false) {
        if (!UsableAt(start) || count > UINT32_MAX - start || (verification && (!start || count < 2)))
            throw std::logic_error("invalid Qwen3.5 cache position");
        Qwen35CacheProgress writes(layers, count);

        valid = false;
        forward(writes);
        if (!writes.Complete()) throw std::runtime_error("incomplete Qwen3.5 cache writes");

        pendingEnd = start + count;
        pendingVerification = verification;
    }

    /**
     * 仅由当前请求的执行器在设备访问结束且布局核对通过后调用。
     * @param end 本段独占结束位置，不允许用历史位置或其他段的长度确认。
     */
    void Confirm(uint32_t end) {
        if (valid || pendingVerification || !pendingEnd || pendingEnd != end)
            throw std::logic_error("invalid Qwen3.5 cache completion");

        confirmed = pendingEnd;
        pendingEnd = 0;
        valid = true;
    }

    /**
     * 验证前向完成后，仅提交已确认的输入前缀。回退失败会永久撤销本段的确认资格。
     * @param start 验证前的确认位置，至少已有一个输入。
     * @param count 验证行数，含上一轮的真实输入和所有候选。
     * @param end 主模型保留的绝对结束位置，不含尚未送入模型的补充输出。
     * @param page 页长，单位 Token。
     * @param pages 验证后各全注意力层共同的物理页号，回退时截去独占后缀。
     * @param readOnly 已由共享前缀冻结的完整页数。
     * @param rollback 部分接受时按快照下标、保留页数和尾页有效长度恢复所有层，失败抛异常。
     * @param check 核对三类状态的最终布局和设备访问结果，失败时不提交进度。
     */
    template<class Rollback, class Check>
    void Retain(uint32_t start, uint32_t count, uint32_t end, uint32_t page,
                std::vector<int> &pages, size_t readOnly, Rollback &&rollback, Check &&check) {
        if (valid || !pendingVerification || !start || start != confirmed || count < 2 || count > UINT32_MAX - start ||
            pendingEnd != start + count || end <= start || end > pendingEnd || !page ||
            pages.size() != (pendingEnd - 1) / page + 1 || readOnly > start / page)
            throw std::logic_error("invalid Qwen3.5 verification interval");

        const bool partial = end != pendingEnd;
        pendingEnd = 0;
        pendingVerification = false;
        if (partial) {
            const auto keep = (end - 1) / page + 1;
            rollback(end - start - 1, keep, (end - 1) % page + 1);
            pages.resize(keep);
        }
        if (!check()) throw std::runtime_error("unconfirmed Qwen3.5 verification cache");

        confirmed = end;
        valid = true;
    }

    /**
     * 对同一批的所有请求提交一次等长 Decode 或验证前向。先验证全部位置，再统一撤销旧前缀。
     * @param positions 按批次顺序借用的独立请求状态，不能重复或为空。
     * @param layers 当前实例的固定层序。
     * @param forward 返回前必须完成整批回放、逐行状态回写与布局核验。失败抛出异常，
     *                所有行均保持失效，不允许部分确认或原地重试。
     * @param width 每请求输入位置数。单步直接确认，验证前向只登记待定区间，各请求独立回退。
     */
    template<class Forward>
    static void UpdateDecodeBatch(const std::vector<CachePosition *> &positions, std::string_view layers,
                                  Forward &&forward, uint32_t width = 1) {
        if (positions.empty() || !width) throw std::logic_error("empty Qwen3.5 graph batch");
        for (auto it = positions.begin(); it != positions.end(); ++it) {
            auto *p = *it;
            if (!p || !p->valid || !p->confirmed || width > UINT32_MAX - p->confirmed ||
                std::find(positions.begin(), it, p) != it)
                throw std::logic_error("invalid Qwen3.5 graph position");
        }

        Qwen35CacheProgress writes(layers, width);
        for (auto *p : positions) p->valid = false;
        forward(writes);
        if (!writes.Complete()) throw std::runtime_error("incomplete Qwen3.5 graph writes");

        for (auto *p : positions) {
            if (width == 1) {
                ++p->confirmed;
                p->valid = true;
            } else {
                p->pendingEnd = p->confirmed + width;
                p->pendingVerification = true;
            }
        }
    }

    /**
     * 在同一调用内提交并确认已同步的原地更新。
     * @param start 本段请求内起点。
     * @param count 本段输入长度。
     * @param layers 固定的层序。
     * @param forward 在返回前完成设备同步和布局核对，失败抛出异常。
     */
    template<class Forward>
    void Update(uint32_t start, uint32_t count, std::string_view layers, Forward forward) {
        Submit(start, count, layers, forward);
        Confirm(start + count);
    }
};

} // namespace weaveinfer::distributed::qwen35
