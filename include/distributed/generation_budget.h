#pragma once

#include "distributed/admission_queue.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace weaveinfer::distributed {

/**
 * 完整历史常驻的页池上限。协调器只在加载确认后保存，不随分配、归还和临时预留改变。
 * 同一组页池规格一致且均已确认时，保存各池共同可用的上限，不汇总不同层的页数。
 */
struct ResidentKVLimit {
    uint64_t pages{};      ///< 单个必需页池扣除固定保留后的页数，零表示未确认。
    uint32_t pageTokens{}; ///< 每页可容纳的 Token 数，零表示当前路径不按完整历史检查。

    /** 计算完整输入最低驻留页数，避免向上取整时加法溢出。 */
    uint64_t Required(uint64_t tokens) const {
        if (!pageTokens) throw std::logic_error("missing KV page size");
        return tokens / pageTokens + (tokens % pageTokens != 0);
    }
};

/** 协调器发出的预算诊断时点。同一轮各次快照均为扣除运行请求增长后可供新候选使用的额度。 */
enum class BudgetPoint {
    Candidate, ///< 首块试算前，尚未扣除该候选的用量。
    Admitted,  ///< 已确认请求初始化并记入首块，后续组批沿用该次扣账。
    Planned,   ///< 执行项已添加到批次，包括续算。
    Withdrawn, ///< 提交前取消本项计算，名额和实际分配仍由该请求持有。
    Submit     ///< 整批复核完成，下一步交给通信层。空批次无设备提交。
};

/**
 * 单个副本一次组批的共享预算。由协调器控制线程独占，不直接分配或释放设备资源。
 * 当前适用于所有必需 KV 池同页长、无共享前缀、每个活动请求独占一份模型状态的常驻路径。
 * 试算读取快照，只有确认的占用与选定的计划可扣账。发生抢占并确认归还后重新建账。
 */
class GenerationBudget {
    ResidentKVLimit pool; ///< 单池可用上限和页长。各层及 K、V 池保持同样的占用，不跨池相加。
    AdmissionRoom limits; ///< 预热确认的本轮上限，提交前撤回计算时用于防止额度溢出。
    AdmissionRoom free;   ///< 未被实际占用和本轮计划占用的余量，包含仅为运行请求逻辑预留的页。
    uint32_t chunk;       ///< 本轮单请求最大计算位置数，受预热和分块配置约束。
    uint64_t reserved{};  ///< 下一步跨页的运行请求数，按已安排计划的结束位置计算，轮末作废。

    /** 精确计算新增页。已经占用的独占尾页有空位时先用尽空位。 */
    uint64_t Additional(uint32_t start, uint32_t count, uint32_t capacity) const {
        if (start > capacity || count > capacity - start || count > chunk)
            throw std::logic_error("invalid generation budget range");
        return pool.Required(start + count) - pool.Required(start);
    }

    bool Grows(uint32_t end, uint32_t capacity) const {
        return end < capacity && end % pool.pageTokens == 0;
    }

public:
    GenerationBudget(ResidentKVLimit kv, uint32_t slots, uint32_t tokens, uint32_t states, uint32_t chunkSize)
        : pool(kv), limits{slots, tokens, kv.pages, states}, free(limits), chunk(chunkSize) {
        if (!pool.pageTokens || !chunk) throw std::logic_error("incomplete generation budget");
    }

    /** 按已确认进度登记进入本轮时的物理占用。未被选中续算的活动请求也计入。 */
    void Hold(uint32_t computed) {
        const AdmissionRoom held{1, 0, pool.Required(computed), 1};
        if (!free.Fits(held)) throw std::logic_error("inconsistent active generation usage");
        free.Withhold(held);
    }

    /** 返回准入可用量。运行请求仍可使用逻辑预留，普通候选和等待保护均不能重复占用。 */
    AdmissionRoom Available() const {
        auto room = free;
        room.pages -= std::min(room.pages, reserved);
        return room;
    }

    /** 试算本路径的最小首块，抢占后重算也从空的本代资源开始。 */
    AdmissionRoom Minimum() const { return {1, 1, pool.Required(1), 1}; }

    /** 返回满足本次调用可用量的连续位置上限，调用本身不改预算。 */
    uint32_t Allowance(uint32_t start, const AdmissionRoom &room) const {
        const auto maximum = std::min(chunk, room.tokens);
        if (room.pages >= pool.Required(maximum)) return maximum;
        const auto tail = (pool.pageTokens - start % pool.pageTokens) % pool.pageTokens;
        return uint32_t(std::min<uint64_t>(maximum, tail + room.pages * pool.pageTokens));
    }

    uint32_t Continuation(uint32_t start) const { return Allowance(start, free); }

    /**
     * 一次计入确认选中的计算范围，所有维度检查通过后才改变余量。
     * @param start 本代已确认计算的位置数。
     * @param count 本次安排的计算位置数，零只用于未选中的运行请求。
     * @param capacity 当前请求的最大驻留长度，含后续需要输入的生成位置。
     * @param newcomer 是否新准入。只有新准入需要同时计入并发名额和模型状态槽。
     */
    void Debit(uint32_t start, uint32_t count, uint32_t capacity, bool newcomer) {
        const uint32_t extra = newcomer ? 1 : 0;
        const AdmissionRoom need{extra, count, Additional(start, count, capacity), extra};
        if ((newcomer && (start || !count)) || !(newcomer ? Available() : free).Fits(need))
            throw std::logic_error("generation budget exceeded");
        free.Withhold(need);
        if (Grows(start + count, capacity)) ++reserved;
    }

    /** 提交前撤回尚未发出的计算。保留旧页、并发名额和模型状态槽，直到本卡确认归还。 */
    void Withdraw(uint32_t start, uint32_t count, uint32_t capacity) {
        const auto pages = Additional(start, count, capacity);
        const bool growth = Grows(start + count, capacity);
        if (!count || count > limits.tokens - free.tokens || pages > limits.pages - free.pages ||
            (growth && !reserved))
            throw std::logic_error("invalid generation budget withdrawal");
        free.tokens += count;
        free.pages += pages;
        if (growth) --reserved;
    }
};

} // namespace weaveinfer::distributed
