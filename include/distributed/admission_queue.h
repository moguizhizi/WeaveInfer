#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace weaveinfer::distributed {

/** 一个推理副本的准入配置。启动后固定，不随请求携带给 GPU Worker。 */
struct AdmissionPolicy {
    bool priority{};                   ///< 默认 FCFS。开启后仅对等待请求排序和抢占对象选择生效。
    uint32_t lookahead = 8;             ///< 首个受阻请求之后每轮最多再检查的请求数，零表示停止向后检查。
    uint32_t protectionMs = 5000;       ///< 累计排队达到此毫秒数时获得保护资格，必须为正。
};

/**
 * 协调器内部使用的有符号整数。JSON 通道用规范十进制文本传送，避免经 double 丢失相邻整数的顺序。
 * 数值越小越优先。默认值零不需要服务层的额外授权。
 */
class RequestPriority {
    std::string digits; ///< 含可选负号，除零本身外没有前导零。生命周期与逻辑请求相同。

public:
    explicit RequestPriority(std::string text = "0") : digits(std::move(text)) {
        const std::size_t start = !digits.empty() && digits.front() == '-' ? 1 : 0;
        if (digits.size() == start || digits.find_first_not_of("0123456789", start) != std::string::npos ||
            (digits[start] == '0' && digits.size() != 1))
            throw std::invalid_argument("invalid request priority");
    }
    bool Zero() const { return digits == "0"; }
    bool operator<(const RequestPriority &other) const {
        const bool negative = digits.front() == '-';
        if (negative != (other.digits.front() == '-')) return negative;
        if (digits.size() != other.digits.size())
            return negative ? digits.size() > other.digits.size() : digits.size() < other.digits.size();
        return negative ? digits > other.digits : digits < other.digits;
    }
};

/** 请求记录持有的排队信息。抢占后继续累计各次等待时间，运行和资源归还时间不参与排序。 */
struct AdmissionTicket {
    using Clock = std::chrono::steady_clock;
    RequestPriority priority{};        ///< 来自可信服务的初始优先级，抢占和等待保护均不改写。
    uint64_t order{};                  ///< 副本内首次登记序号，非零，跨资源代次固定。
    Clock::duration elapsed{};         ///< 离开等待队列时累计的排队时间。
    Clock::time_point since{};         ///< 在队列中有效，等于本次入队时刻减去之前累计的等待时间。
    Clock::time_point deadline = Clock::time_point::max(); ///< 原请求绝对时限。最大值表示未指定，抢占和重新准入不延长。
};

/** 副本某次准入的资源快照。各维度独立保留，不修改物理占用或下一轮预算。 */
struct AdmissionRoom {
    uint32_t slots{}; ///< 本轮仍可分配的运行名额，独立于模型状态槽。
    uint32_t tokens{}; ///< 剩余计算位置。
    uint64_t pages{}; ///< 扣除在运行请求占用与增长后，必需的同规格页池各自可用的页数。
    uint32_t stateSlots{}; ///< 本卡剩余模型状态槽。一个槽同时保证卷积历史与递归状态。

    bool Fits(const AdmissionRoom &need) const {
        return slots >= need.slots && tokens >= need.tokens && pages >= need.pages && stateSlots >= need.stateSlots;
    }
    /** 只保留当前实际可用的部分。下一候选按最新剩余量重新取交集。 */
    void Withhold(const AdmissionRoom &need) {
        slots -= std::min(slots, need.slots);
        tokens -= std::min(tokens, need.tokens);
        pages -= std::min(pages, need.pages);
        stateSlots -= std::min(stateSlots, need.stateSlots);
    }
};

/**
 * C++ 控制线程独占的等待队列索引。按策略、累计等待时间和可选时限分别索引同一请求，
 * 只保存排序键。请求正文、生命周期及物理资源均归生成会话管理。
 */
class AdmissionQueue {
    using Clock = AdmissionTicket::Clock;
    AdmissionPolicy policy; ///< 本副本启动配置，首轮和重算使用同一策略。
    std::set<std::pair<RequestPriority, uint64_t>> ranked; ///< 普通搜索，优先级相同以首次登记序号判定。
    std::set<std::pair<Clock::time_point, uint64_t>> ages; ///< 按有效入队时刻取等待最久者，同值按首次序号。
    std::set<std::pair<Clock::time_point, uint64_t>> deadlines; ///< 仅索引有时限的等待请求，不受准入顺序和搜索范围限制。
    uint64_t protectedOrder{}; ///< 零表示空闲。保护对象准入或取消前不被其他候选替换。

public:
    explicit AdmissionQueue(AdmissionPolicy config = AdmissionPolicy{}) : policy(config) {
        if (!policy.protectionMs) throw std::invalid_argument("waiting protection must be positive");
    }

    uint64_t First() const { return ranked.empty() ? 0 : ranked.begin()->second; }

    /** 取最早的请求时限和原入队序号，空索引用最大时刻和零序号表示。 */
    std::pair<Clock::time_point, uint64_t> Earliest() const {
        if (deadlines.empty()) return {Clock::time_point::max(), 0};
        return *deadlines.begin();
    }

    /** 返回下一次需要复查保护资格的绝对时刻。已有保护对象或队列为空时取消这次定时等待。 */
    Clock::time_point ProtectionDeadline() const {
        if (protectedOrder || ages.empty()) return Clock::time_point::max();
        const auto delay = std::chrono::milliseconds(policy.protectionMs);
        const auto since = ages.begin()->first;
        return since > Clock::time_point::max() - delay ? Clock::time_point::max() : since + delay;
    }

    /** 只在保护名额空闲时选出累计等待最久者，计时到期不分配名额或物理页。 */
    void RefreshProtection(Clock::time_point now) {
        if (!protectedOrder && !ages.empty() && now >= ProtectionDeadline())
            protectedOrder = ages.begin()->second;
    }

    /** 登记初次排队或抢占退回。索引分配失败时回滚本次插入。 */
    void Insert(AdmissionTicket &ticket, Clock::time_point now) {
        if (!ticket.order || (!policy.priority && !ticket.priority.Zero()))
            throw std::invalid_argument("nonzero priority requires priority scheduling");
        ticket.since = now - ticket.elapsed;
        auto entry = ranked.emplace(ticket.priority, ticket.order);
        if (!entry.second) throw std::logic_error("duplicate admission ticket");
        try {
            const auto age = ages.emplace(ticket.since, ticket.order);
            if (!age.second) throw std::logic_error("duplicate waiting time key");
            try {
                if (ticket.deadline != Clock::time_point::max() &&
                    !deadlines.emplace(ticket.deadline, ticket.order).second)
                    throw std::logic_error("duplicate waiting deadline");
            } catch (...) {
                ages.erase(age.first);
                throw;
            }
        } catch (...) {
            ranked.erase(entry.first);
            throw;
        }
    }

    /** 准入或撤销时同步移除排队索引。返回此前是否持有等待保护，便于准入未执行时恢复。 */
    bool Remove(AdmissionTicket &ticket, Clock::time_point now) {
        const auto rank = ranked.find({ticket.priority, ticket.order});
        const auto age = ages.find({ticket.since, ticket.order});
        if (now < ticket.since || rank == ranked.end() || age == ages.end())
            throw std::logic_error("missing or inconsistent admission ticket");
        if (ticket.deadline != Clock::time_point::max() && !deadlines.erase({ticket.deadline, ticket.order}))
            throw std::logic_error("missing waiting deadline");
        ranked.erase(rank);
        ages.erase(age);
        ticket.elapsed = now - ticket.since;
        if (protectedOrder != ticket.order) return false;
        protectedOrder = 0;
        return true;
    }

    /**
     * 首次申请明确未占槽时撤销本次出队，保留等待原点、时限和已取得的保护。
     * @param ticket 原始登记记录，优先级与序号均不变。
     * @param removed 移出索引的时刻。使用同一时刻复原，预检期间继续累计等待。
     * @param protectedBefore 原请求是否已持有等待保护。
     */
    void Restore(AdmissionTicket &ticket, Clock::time_point removed, bool protectedBefore) {
        Insert(ticket, removed);
        if (protectedBefore) protectedOrder = ticket.order;
    }

    /**
     * 执行本轮唯一一次等待保护与有限搜索。命中保护的请求不计入普通搜索额度。
     * @param now 取自单调时钟的本轮准入时刻。
     * @param remaining 按候选序号返回可选归属卡扣除已规划用量和运行请求增长后的余量。
     * @param minimum 根据请求计算首个合法块的最低需求，不含本轮之后的输出。
     * @param admit 在给定余量内扣账并移除本请求。允许等待期间移除其他排队项，返回 false 停止接纳。
     * @param cutoff 本轮开始时的末尾登记序号。交接期间新到的请求留到下一轮。
     * @param reservePages 保护对象受阻时按其序号和首块需求预留独立池的页，返回仍需从公共额度扣除的页数。
     */
    template<class Remaining, class Minimum, class Admit, class ReservePages = std::nullptr_t>
    void Scan(Clock::time_point now, Remaining remaining, Minimum minimum, Admit admit,
              uint64_t cutoff = UINT64_MAX, ReservePages reservePages = nullptr) {
        if (ages.empty()) return;
        RefreshProtection(now);

        AdmissionRoom held{};
        if (protectedOrder) {
            const auto need = minimum(protectedOrder);
            const auto room = remaining(protectedOrder);
            if (!room.Fits(need)) {
                held = need;
                if constexpr (!std::is_same_v<ReservePages, std::nullptr_t>)
                    held.pages = reservePages(protectedOrder, need.pages);
            } else if (!admit(protectedOrder, room) || protectedOrder) return;
        }

        bool blocked = false;
        uint32_t left = policy.lookahead;
        for (auto it = ranked.begin(); it != ranked.end() && (!blocked || left);) {
            const auto order = it->second;
            if (order == protectedOrder || order > cutoff) {
                ++it;
                continue;
            }
            if (blocked) --left;
            auto room = remaining(order);
            room.Withhold(held);
            if (!room.slots || !room.tokens) break;
            if (!room.Fits(minimum(order))) {
                blocked = true;
                ++it;
                continue;
            }
            // 等待初始化回执时，下一个排队项也可能被取消。不得跨回调保存可失效的后继迭代器。
            const auto key = *it;
            const auto original = protectedOrder;
            if (!admit(order, room) || protectedOrder != original) break;
            it = ranked.upper_bound(key);
        }
    }
};

} // namespace weaveinfer::distributed
