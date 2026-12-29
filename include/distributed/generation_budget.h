#pragma once

#include "distributed/admission_queue.h"
#include "distributed/kv_page_demand.h"
#include "distributed/prefill_limits.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace weaveinfer::distributed {

/** 无法组批时对单个请求下一输入位置的只读诊断。仅限完整历史常驻且可按统一逻辑页记账的路径。 */
enum class KVStepAvailability {
    Writable, ///< 本请求有可写尾页或每张卡均能再分配一页，不能把其他调度限制归因于缺页。
    Busy,     ///< 单独执行可容纳，目前至少有一个必需池的余量不足。
    Exceeded  ///< 即使释放所有其他请求，本请求的下一位置仍超过至少一张卡的实际池上限。
};

/**
 * 调度器在模型加载后持有的本副本容量快照。保存各卡各层物理上限，动态调度使用已验证的共同逻辑页单位。
 * 旧回执只提供卡内最小值。仅当每卡所需页数相同，才可用共同上限折算组批余量。
 * 普通请求活动不改变快照，模型卸载后整体清空。
 */
class ResidentKVPools {
    ResidentKVLimit common{};        ///< 各卡需求相同时可用的共同上限及每页 Token 数。
    std::vector<uint64_t> capacities; ///< 按组内编号排列的本卡上限，空表示尚未取得有效容量。
    std::vector<KVPoolReport> layers; ///< 有逐池证据时与 capacities 一一对应，只在加载和重建时更新。

public:
    ResidentKVPools() = default;

    /**
     * 核实副本回执并接管各卡上限，拒绝缺卡、未知容量和错误的共同上限。
     * @param ranks 本副本参与计算的卡数。
     * @param limit 加载回执的共同上限及本路径页长。
     * @param pages 逐卡逻辑页数，单卡沿用不带列表的旧帧。
     * @param reports 每卡的完整逐层回执。可全部沿用旧协议，不允许部分卡缺报。
     */
    ResidentKVPools(size_t ranks, ResidentKVLimit limit, std::vector<uint64_t> pages,
                    std::vector<KVPoolReport> reports = std::vector<KVPoolReport>())
        : common(limit), capacities(std::move(pages)), layers(std::move(reports)) {
        if (ranks == 1 && capacities.empty()) capacities.push_back(limit.pages);
        if (!ranks || capacities.size() != ranks || !common.pages || !common.pageTokens ||
            *std::min_element(capacities.begin(), capacities.end()) != common.pages)
            throw std::runtime_error("unconfirmed per-rank KV capacity");
        if (!layers.empty() && layers.size() != ranks)
            throw std::runtime_error("incomplete per-rank KV pools");
        for (size_t rank = 0; rank < layers.size(); ++rank) {
            if (!ValidKVPoolReport(layers[rank], capacities[rank], common.pageTokens))
                throw std::runtime_error("inconsistent per-rank KV pools");
        }
    }

    /** 返回同等需求的共同上限，不包含当前动态占用。 */
    ResidentKVLimit Common() const { return common; }

    /** 借用加载期确认的每卡上限。仅 EP 组批将它们视为可独立分配的容量。 */
    const std::vector<uint64_t> &Capacities() const { return capacities; }

    /** 本卡所有必需池可共同覆盖的逻辑页上限。编号越界表示缺少容量证据。 */
    uint64_t Capacity(size_t rank) const { return capacities.at(rank); }

    /**
     * 按单张卡实际页长核算完整驻留需求，旧协议使用已核实的卡内共同上限。
     * @param rank 本次加载的组内编号，越界时抛异常。
     * @param tokens 完整历史位置数，包含命中的前缀。
     * @return 该卡的每个必需池均能容纳时为真。
     */
    bool FitsRank(size_t rank, uint64_t tokens) const {
        const auto needed = common.Required(tokens);
        if (layers.empty()) return needed <= Capacity(rank);
        for (const auto &pool : layers.at(rank)) {
            if (!pool.keyPageTokens) {
                // 旧帧在加载时已核实同页长，同卡所有层共用一次取整。
                if (needed > pool.keys || needed > pool.values) return false;
            } else if (!pool.Fits(tokens)) return false;
        }
        return true;
    }

    /**
     * 对照加载快照检查请求能否驻留，不查询 Worker 或扣减动态额度。
     * @param tokens 完成整个输入需要同时保留的 Token 数量。
     * @param independent 仅 EP 使用任一归属卡可容纳的规则。普通 TP 要求所有卡均可容纳。
     * @return 能容纳时为真。尚无有效快照时抛异常，禁止按容量不足拒绝请求。
     */
    bool FitsInput(uint64_t tokens, bool independent) const {
        if (capacities.empty()) throw std::logic_error("missing per-rank KV capacity");
        for (size_t rank = 0; rank < capacities.size(); ++rank) {
            const bool fits = FitsRank(rank, tokens);
            if (independent && fits) return true;
            if (!independent && !fits) return false;
        }
        return !independent;
    }

    /**
     * 抢占试算无解时分别核对下一位置的最低驻留量和实际增量，不扩大首次准入的检查范围。
     * @param computed 当前分配已确认的输入长度，包含已恢复的前缀。
     * @param occupied 副本内已占用的逻辑页数，已扣除重复引用，不含逻辑预留。
     * @param count 最小可执行的实际输入数，普通 Decode 默认为一步。
     * @param owner EP 的实际归属卡。普通 TP 留空，要求整个副本都能容纳。
     * @return 单步可执行性。未加载或账目矛盾时抛出异常，不能误报为容量超限。
     */
    KVStepAvailability CheckNext(uint32_t computed, uint64_t occupied, uint32_t count = 1,
                                 std::optional<size_t> owner = std::nullopt) const {
        if (!count) throw std::logic_error("missing minimum KV step");
        const auto held = common.Required(computed);
        const auto tokens = uint64_t(computed) + count;
        const auto next = common.Required(tokens);
        const auto limit = owner ? Capacity(*owner) : common.pages;
        if (occupied < held || occupied > limit)
            throw std::logic_error("inconsistent KV occupancy");
        const bool fits = owner ? FitsRank(*owner, tokens) : FitsInput(tokens, false);
        if (!fits) return KVStepAvailability::Exceeded;
        return limit - occupied < next - held ? KVStepAvailability::Busy : KVStepAvailability::Writable;
    }

    /**
     * 逐卡核对最低需求，等于上限时允许通过，禁止用另一张卡的富余页抵扣。
     * @param required 按组内编号返回该卡所需的逻辑页数，不触发 Worker 查询。
     * @return 首个容量不足的组内编号，全部满足时为空。未确认容量不能作拒绝依据。
     */
    template<class Required>
    std::optional<size_t> FirstExceeded(Required required) const {
        if (capacities.empty()) throw std::logic_error("missing per-rank KV capacity");
        for (size_t rank = 0; rank < capacities.size(); ++rank)
            if (required(rank) > Capacity(rank)) return rank;
        return std::nullopt;
    }
};

/** 协调器发出的预算诊断时点。同一轮各次快照均为扣除运行请求增长后可供新候选使用的额度。 */
enum class BudgetPoint {
    Candidate, ///< 首块试算前，尚未扣除该候选的用量。
    Admitted,  ///< 已确认请求初始化并记入首块，后续组批沿用该次扣账。
    Planned,   ///< 执行项已添加到批次，包括续算。
    Withdrawn, ///< 提交前取消本项计算，名额和实际分配仍由该请求持有。
    Submit,    ///< 整批复核完成，下一步交给通信层。空批次无设备提交。
    Prediction ///< 基本任务全部排定后，该行额外扣除 K 个验证位置。K 为零时不发出。
};

/**
 * 单个副本一次组批的共享预算。由协调器控制线程独占，不直接分配或释放设备资源。
 * 必需 KV 池同页长，各活动请求独占一份模型状态，共享前缀按已确认的物理占用扣账。
 * 试算读取快照，只有确认的占用与选定的计划可扣账。发生抢占并确认归还后重新建账。
 */
class GenerationBudget {
    ResidentKVLimit pool; ///< 单池可用上限和页长。各层及 K、V 池保持同样的占用，不跨池相加。
    AdmissionRoom limits; ///< 预热确认的本轮上限，提交前撤回计算时用于防止额度溢出。
    AdmissionRoom free;   ///< 未被实际占用和本轮计划占用的余量，包含仅为运行请求逻辑预留的页。
    uint32_t chunk;       ///< 本轮单请求最大预填充块长，不限制解码的额外验证位置。
    uint64_t reserved{};  ///< 下一步最小合法计算还需的页数，按已安排计划的结束位置计算，轮末作废。

    uint64_t overlap{};   ///< 登记本轮全部运行项时待抵扣的重复引用数，每个共享物理页只收取一次。
    uint32_t restored{};  ///< 正在准入的已领前缀长度，首次安排实际输入后清零。
    std::optional<uint32_t> immediate; ///< 上次整批或归还后各卡共同空闲量。无回执时沿用旧上限。
    std::optional<uint32_t> safe; ///< 最近回执给出的回收后物理余量，已含空闲页及已扣除的活动占用。旧帧为空。
    uint64_t appended{}; ///< 快照之后本轮新增物理页数，含在途候选的预计增长。撤回未提交的新增页时扣回。

    PrefillLimits rules; ///< 加载时核实的分块约束，作用于本轮及下一步增长，普通 Decode 不受限制。

    /** TP=1 专家组各卡在一次组批内独立维护页预算，控制线程逐轮从已确认的占用重建。 */
    struct ExpertPool {
        uint64_t capacity;    ///< 加载回执确认的本卡最小池容量。初次准入和重算独立核对完整输入。
        uint64_t remaining;   ///< 扣除运行项及本轮实际计划的物理余量，不含其他卡。
        uint64_t growth{};    ///< 已核算的下一次最小增长，仅限制新请求预占。
        uint64_t scheduled{}; ///< 仅本轮可撤回的新增页数，不能撤回已提交或原有占用。
        uint64_t protectedPages{}; ///< 仅本轮受保护请求的首块预留，不能作为在途占用或归还，预算重建后清空。

        uint64_t overlap{}; ///< 仅抵扣本卡已核实的完整页重复引用，登记完全部活动行后必须耗尽。
        std::optional<uint32_t> ready{}; ///< 本卡最近一次回执中的立即可用页数，首次上报前为空。
        std::optional<uint32_t> safe{};  ///< 同一回执中含可安全回收页的总余量，尚未扣本轮计划。

        /** 同时限制本卡未分配的物理页与设备确认可用的页，不借其他卡的额度。 */
        uint64_t Usable() const {
            if (overlap) throw std::logic_error("unaccounted expert shared pages");
            return safe ? std::min(remaining, *safe - std::min<uint64_t>(*safe, scheduled)) : remaining;
        }

        /** 返回可分给新请求的页数，运行项增长优先，等待保护只占剩余部分。 */
        uint64_t Available() const {
            const auto usable = Usable();
            const auto spare = usable - std::min(usable, growth);
            return spare - std::min(spare, protectedPages);
        }
    };
    std::vector<ExpertPool> experts; ///< EP 才有，索引采用本组物理 Rank。并发名额和 Token 仍由 free 统一扣除。

    /** 普通副本不携带归属卡，专家组每项真实占用都必须绑定一张卡。 */
    void CheckOwner(std::optional<size_t> owner) const {
        if (owner ? *owner >= experts.size() : !experts.empty())
            throw std::logic_error("invalid KV budget owner");
    }

    /** 取本轮物理上限和已确认回收后余量的交集。两者都只扣一次本轮追加。 */
    AdmissionRoom Spendable() const {
        auto room = free;
        if (safe) room.pages = std::min(room.pages, *safe - std::min<uint64_t>(*safe, appended));
        return room;
    }

    /** 精确计算新增页。已经占用的独占尾页有空位时先用尽空位。 */
    uint64_t Additional(uint32_t start, uint32_t count, uint32_t capacity) const {
        if (start > capacity || count > capacity - start || count > chunk)
            throw std::logic_error("invalid generation budget range");
        return pool.Additional(start, count);
    }

    /** 按下一合法输入计算跨页缺口，未调度的运行项仍保留原增长需求。 */
    uint64_t Growth(uint32_t end, uint32_t capacity, uint32_t prefillEnd) const {
        if (end == capacity) return 0;
        return Additional(end, rules.Next(end, prefillEnd), capacity);
    }

public:
    GenerationBudget(ResidentKVLimit kv, uint32_t slots, uint32_t tokens, uint32_t states, uint32_t chunkSize,
                     uint64_t shared = 0, std::optional<uint32_t> ready = std::nullopt,
                     PrefillLimits prefill = PrefillLimits{}, std::optional<uint32_t> afterReclaim = std::nullopt,
                     const std::vector<uint64_t> &expertPages = std::vector<uint64_t>{})
        : pool(kv), limits{slots, tokens, kv.pages, states}, free(limits), chunk(chunkSize), overlap(shared),
          immediate(ready), safe(afterReclaim), rules(prefill) {
        if (!rules.Valid() || !pool.pageTokens || !chunk || (ready && *ready > pool.pages) ||
            (safe && (!ready || *safe < *ready || *safe > pool.pages)))
            throw std::logic_error("incomplete generation budget");
        if (!expertPages.empty()) {
            if (shared || ready || afterReclaim || expertPages.size() < 2 || !pool.pages ||
                *std::min_element(expertPages.begin(), expertPages.end()) != pool.pages)
                throw std::logic_error("invalid expert pool capacities");
            for (auto pages : expertPages) experts.push_back({pages, pages});
        }
    }

    /**
     * 用归属卡的最近回执限制本轮分配。只在建账时传入活动重叠数，初始化后仅更新余量。
     * @param rank 专家组内物理编号。
     * @param now 本卡空闲栈容量，未取得首个回执时为空。
     * @param total 含可回收页的容量，已扣除新领取的前缀，尚未扣除本轮待发计算。
     * @param duplicates 登记现有活动请求时可以抵扣的共享页数。
     */
    void ExpertRoom(size_t rank, std::optional<uint32_t> now, std::optional<uint32_t> total,
                    uint64_t duplicates = 0) {
        auto &local = experts.at(rank);
        if (now.has_value() != total.has_value() || (local.safe && !total) ||
            (total && (*now > *total || *total > local.capacity || *total < local.scheduled)))
            throw std::logic_error("unconfirmed expert page room");
        local.ready = now;
        local.safe = total;
        local.overlap = duplicates;
    }

    /**
     * 返回各候选卡在保证首次实际输入后可供恢复领取的额度。共享整页由本卡核实，零额度仍允许共享。
     * @param first 需留给恢复后首次输入的页数。
     * @param maximum 由有效前缀长度与等待保护共同限定的最大领取页数。
     * @return 按物理 Rank 排列的本轮额度，仅在选卡时使用。
     */
    std::vector<uint32_t> RestoreLimits(uint64_t first, uint32_t maximum) const {
        std::vector<uint32_t> result;
        for (const auto &local : experts) {
            const auto room = local.Available();
            result.push_back(uint32_t(std::min<uint64_t>(maximum, room - std::min(room, first))));
        }
        return result;
    }

    /**
     * 在请求尚未绑定时筛选可容纳首块的卡，选卡仍由持有归属表的通信线程执行。
     * @param minimum 首个合法 Prefill 块需要的完整页数。
     * @param history 全部输入及已接受历史的驻留页数，仅核对静态上限，不预扣未来分块。
     * @return 按物理 Rank 排列的可选标记，普通 TP 返回空数组。
     */
    std::vector<bool> Eligible(uint64_t minimum, uint64_t history = 0) const {
        std::vector<bool> mask;
        for (const auto &local : experts)
            mask.push_back(local.capacity >= history && local.Available() >= minimum);
        return mask;
    }

    /**
     * 为本轮唯一受保护的等待请求保留首块页额度。仅影响后续准入，不绑定请求或分配物理页。
     * EP 选能容纳整段历史且当前余量最多的一卡试算，下一轮根据实际回执重新评估。
     * @param history 已确认完整输入所需的常驻页数。
     * @param minimum 首个合法分块需要的页数。
     * @return 普通 TP 由队列保留共同额度。EP 已在本地扣除，返回零以免重复占用其他卡。
     */
    uint64_t ProtectPages(uint64_t history, uint64_t minimum) {
        if (experts.empty()) return minimum;
        ExpertPool *best = nullptr;
        for (auto &local : experts) {
            if (local.capacity < history) continue;
            if (!best || local.Available() > best->Available()) best = &local;
        }
        if (!best) throw std::logic_error("protected input exceeds all expert capacities");
        best->protectedPages = std::min(minimum, best->Available());
        return 0;
    }

    /** 按已确认进度登记进入本轮时的物理占用。未被选中续算的活动请求也计入。 */
    void Hold(uint32_t computed, std::optional<size_t> owner = std::nullopt) {
        CheckOwner(owner);
        auto &duplicates = owner ? experts[*owner].overlap : overlap;
        const auto skip = std::min<uint64_t>(duplicates, computed / pool.pageTokens);
        AdmissionRoom held{1, 0, pool.Required(computed) - skip, 1};
        auto available = free;
        if (owner) available.pages = experts[*owner].remaining;
        if (!available.Fits(held)) throw std::logic_error("inconsistent active generation usage");
        if (owner) {
            experts[*owner].remaining -= held.pages;
            held.pages = 0;
        }
        free.Withhold(held);
        duplicates -= skip;
    }

    /**
     * 预排下一轮时本轮尚在执行，当前空闲量还没有反映本轮新增页。
     * @param confirmed 提交前已确认的位置。
     * @param planned 已提交的结束位置。仅扣本轮增量，原占用已在空闲量中排除。
     * @param owner 专家组预排沿用原请求的归属卡，普通副本留空。
     */
    void HoldPlanned(uint32_t confirmed, uint32_t planned, std::optional<size_t> owner = std::nullopt) {
        if (planned < confirmed) throw std::logic_error("invalid in-flight KV interval");
        Hold(planned, owner);
        if (owner) experts[*owner].scheduled += pool.Additional(confirmed, planned - confirmed);
        else appended += pool.Additional(confirmed, planned - confirmed);
    }

    /**
     * 确认新请求已领取的只读前缀。先从准入余量扣除原可回收页，不计计算 Token。
     * @param end 实际恢复位置，必须是完整页边界。
     * @param shared 已被其他活动请求使用的页数。
     * @param available 当前候选可见的剩余预算，可能已扣除等待保护。
     * @param owner 专家组只扣实际归属卡，普通 TP 留空。
     */
    void Restore(uint32_t end, uint32_t shared, AdmissionRoom &available,
                 std::optional<size_t> owner = std::nullopt) {
        CheckOwner(owner);
        if (restored || !end || end % pool.pageTokens || shared > pool.Required(end))
            throw std::logic_error("invalid generation restore");
        const auto charge = pool.Required(end) - shared;
        if (owner) {
            auto &local = experts[*owner];
            if (charge >= available.pages || charge >= local.remaining)
                throw std::logic_error("no room for restored expert input");
            local.remaining -= charge;
            available.pages = std::min(available.pages - charge, local.Available());
            if (!available.pages) throw std::logic_error("lost expert input reservation");
            restored = end;
            return;
        }
        // available 来自恢复前。当前快照已扣除新领取的页，仅在静态账本再扣一次。
        if (charge >= available.pages || charge >= free.pages || reserved >= free.pages - charge)
            throw std::logic_error("no room for restored request input");
        available.pages -= charge;
        free.pages -= charge;
        available.pages = std::min(available.pages, Available().pages);
        restored = end;
    }

    /**
     * 前缀初始化后用各卡最新空闲量重算可直接使用的额度，不改变物理占用账目。
     * @param ready 各卡上报的最小空闲量，已扣回载新页。缺少反馈时保留原快照。
     * @param submitted 此前计划已随重算初始化执行完毕，最新空闲量已反映其新增页。
     * @param afterReclaim 同帧上报的安全回收后总量，包含已空闲的页。
     */
    void RefreshReady(std::optional<uint32_t> ready, bool submitted = false,
                      std::optional<uint32_t> afterReclaim = std::nullopt) {
        if (!ready && !afterReclaim) return;
        if (!experts.empty() || !ready || *ready > pool.pages || (safe && !afterReclaim) ||
            (afterReclaim && (*afterReclaim < *ready || *afterReclaim > pool.pages ||
                              (!submitted && *afterReclaim < appended))))
            throw std::logic_error("unconfirmed ready pages");
        immediate = ready;
        safe = afterReclaim;
        if (submitted) appended = 0;
    }

    /** 初始化期间请求已结束。保留已领取的前缀、名额和状态槽，未发出计算不扣 Token。 */
    void HoldCancelledAdmission() {
        const AdmissionRoom held{1, 0, 0, 1};
        if (!Available().Fits(held)) throw std::logic_error("missing cancelled admission slot");
        free.Withhold(held);
        restored = 0;
    }

    /**
     * 计算扣除增长预留后可供新请求使用的额度。
     * @param history EP 候选的完整输入页数，零表示仅查看本轮总体预算。
     * @return EP 只在静态可容纳该输入的归属卡之间取最大余量，普通 TP 仍使用共同上限。
     */
    AdmissionRoom Available(uint64_t history = 0) const {
        if (overlap) throw std::logic_error("unaccounted shared pages");
        auto room = Spendable();
        if (experts.empty()) {
            room.pages -= std::min(room.pages, reserved);
        } else {
            // 仅供等待队列试算能否放入一个候选。真正分配前按选中卡再次限幅。
            room.pages = 0;
            for (const auto &local : experts)
                if (local.capacity >= history) room.pages = std::max(room.pages, local.Available());
        }
        return room;
    }

    /** 试算本路径的最小首块，抢占后重算也从空的本代资源开始。 */
    AdmissionRoom Minimum(uint32_t end = 1) const {
        const auto count = rules.Next(0, end);
        return {1, count, pool.Required(count), 1};
    }

    /**
     * 先核对 Token 和全部可用页，再尝试仅用尾页及空闲页推进。
     * @param start 本代实际或试算位置。
     * @param room 该请求在本轮可使用的额度，已扣其他请求的保护量。
     * @param end 本代 Prefill 结束位置。已进入 Decode 或只查原始预算时无需传入。
     * @param owner 专家组的本代归属卡，普通 TP 为空。
     * @param newcomer 新准入时还须保护当前卡已有运行请求的增长预留。
     * @return 最大合法块长。空闲量放不下最小块时，最多为最小块申请淘汰。
     */
    uint32_t Allowance(uint32_t start, const AdmissionRoom &room, uint32_t end = 0,
                       std::optional<size_t> owner = std::nullopt, bool newcomer = false) const {
        CheckOwner(owner);
        if (overlap) throw std::logic_error("unaccounted shared pages");
        const auto maximum = std::min(chunk, room.tokens);
        const auto minimum = rules.Next(start, end);
        const auto ceiling = owner ? (newcomer ? experts[*owner].Available() : experts[*owner].Usable()) :
                                     Spendable().pages;
        auto pages = std::min(room.pages, ceiling);
        if (maximum < minimum || pool.Additional(start, minimum) > pages)
            return 0;

        const auto &stack = owner ? experts[*owner].ready : immediate;
        if (stack) {
            // 恢复只读前缀不消耗空闲栈。实际追加、增长预留及其他请求的等待保护均须扣除。
            const auto protectedPages = ceiling - pages;
            const auto used = owner ? experts[*owner].scheduled : appended;
            const auto ready = *stack - std::min<uint64_t>(*stack, used);
            pages = std::min(pages, ready - std::min(ready, protectedPages));
        }
        const auto tail = (pool.pageTokens - start % pool.pageTokens) % pool.pageTokens;
        const auto fit = pages >= pool.Required(maximum) ? maximum :
            uint32_t(std::min<uint64_t>(maximum, tail + pages * pool.pageTokens));
        if (fit < minimum) return minimum;
        return start < end ? rules.Largest(start, end, fit) : fit;
    }

    /**
     * 试算续算量。归还与独立批次并行时，优先沿用已有尾页和已空闲页。
     * @param start 当前请求已确认的计算位置。
     * @param end 当前请求的 Prefill 终点，零表示只检查普通追加。
     * @param retiring 同一副本本次即将正常归还的另一请求的实际驻留长度，无归还时为零。
     * @param owner 绑定本次续算的专家组归属卡。
     * @return 可提交的预算上限。只有独占尾页恰好能补足最低需求时才暂缓本次淘汰。
     */
    uint32_t Continuation(uint32_t start, uint32_t end = 0, uint32_t retiring = 0,
                          std::optional<size_t> owner = std::nullopt) const {
        auto active = free;
        if (owner) active.pages = experts.at(*owner).remaining;
        const auto size = Allowance(start, active, end, owner);
        if (!size || !immediate || retiring % pool.pageTokens == 0) return size;

        // 各卡同布局，未满的尾页不可共享。整页可能仍由其他请求或前缀索引持有。
        // 这里只预测是否值得等本次归还，不增加预算。归还后必须用新回执重新计算。
        const auto ready = *immediate - std::min<uint64_t>(*immediate, appended);
        const auto minimum = pool.Additional(start, rules.Next(start, end));
        return minimum == ready + 1 ? 0 : size;
    }

    /**
     * 一次计入确认选中的计算范围，所有维度检查通过后才改变余量。
     * @param start 本代已确认计算的位置数。
     * @param count 本次安排的计算位置数，零只用于未选中的运行请求。
     * @param capacity 当前请求的最大驻留长度，含后续需要输入的生成位置。
     * @param newcomer 是否新准入。只有新准入需要同时计入并发名额和模型状态槽。
     * @param prefillEnd 本代提示词及重算历史的结束位置，用于下一步增长预留。
     * @param owner 本轮唯一允许扣减该请求 KV 的卡，普通 TP 为空。
     */
    void Debit(uint32_t start, uint32_t count, uint32_t capacity, bool newcomer, uint32_t prefillEnd = 0,
               std::optional<size_t> owner = std::nullopt) {
        CheckOwner(owner);
        const uint32_t extra = newcomer ? 1 : 0;
        AdmissionRoom need{extra, count, Additional(start, count, capacity), extra};
        auto available = newcomer ? Available() : Spendable();
        if (owner) available.pages = newcomer ? experts[*owner].Available() : experts[*owner].Usable();
        if ((newcomer ? (start != restored || !count) : restored != 0) || !available.Fits(need))
            throw std::logic_error("generation budget exceeded");
        if (prefillEnd > capacity ||
            (count && start < prefillEnd && rules.Largest(start, prefillEnd, count) != count))
            throw std::logic_error("invalid Prefill budget debit");
        const auto growth = Growth(start + count, capacity, prefillEnd);
        if (owner) {
            auto &local = experts[*owner];
            local.remaining -= need.pages;
            local.scheduled += need.pages;
            local.growth += growth;
            need.pages = 0;
        } else {
            appended += need.pages;
            reserved += growth;
        }
        free.Withhold(need);
        restored = 0;
    }

    /**
     * 在本轮基本解码、续算和首块已经扣账后，为单个解码行追加可执行的候选。
     * 只使用本卡已经空闲的新增页。用验证终点的下一步增长替换该行原来的增长预留，
     * 保留其他请求的额度。验证后缩短有效前缀不会退回本轮已经计算的 Token。
     * @param start 已扣账的单步 Decode 起点。每行仅调用一次。
     * @param capacity 本代最大可驻留输入长度，最后一个输出不用再输入。
     * @param limit 本代上一步确认的预测资源上限，已取参与卡和用户配置的最小值。
     * @return 已额外扣账的 K。零表示保留已安排的一步普通 Decode。
     */
    uint32_t ExtendDecode(uint32_t start, uint32_t capacity, uint32_t limit) {
        if (!experts.empty() || start >= capacity || overlap || restored || free.tokens == limits.tokens)
            throw std::logic_error("missing basic decode debit");
        const uint32_t end = start + 1;
        uint32_t upper = std::min({limit, free.tokens, capacity - end});
        if (!upper) return 0;

        const auto previous = Growth(end, capacity, 0);
        if (previous > reserved) throw std::logic_error("missing decode growth reservation");
        const auto other = reserved - previous;
        const auto pages = Spendable().pages;
        if (other > pages) return 0;
        const uint64_t ready = immediate ? *immediate - std::min<uint64_t>(*immediate, appended) : pages;

        // 候选越多，含下一步在内的总页需求单调不减。到达容量边界后不再预留下一步。
        uint32_t count = 0;
        while (count < upper) {
            const auto k = count + (upper - count + 1) / 2;
            const auto added = pool.Additional(end, k);
            if (added <= ready && added + Growth(end + k, capacity, 0) <= pages - other)
                count = k;
            else upper = k - 1;
        }
        if (count) {
            const auto extra = pool.Additional(end, count);
            reserved = other + Growth(end + count, capacity, 0);
            free.Withhold({0, count, extra, 0});
            appended += extra;
        }
        return count;
    }

    /** 提交前撤回尚未发出的计算。保留旧页、并发名额和模型状态槽，直到本卡确认归还。 */
    void Withdraw(uint32_t start, uint32_t count, uint32_t capacity, uint32_t prefillEnd = 0,
                  uint32_t drafts = 0, std::optional<size_t> owner = std::nullopt) {
        CheckOwner(owner);
        if (start > capacity || count > capacity - start ||
            (drafts ? (start < prefillEnd || uint64_t(drafts) + 1 != count) : count > chunk))
            throw std::logic_error("invalid generation budget range");
        const auto pages = pool.Additional(start, count);
        const auto growth = Growth(start + count, capacity, prefillEnd);
        if (!count || count > limits.tokens - free.tokens)
            throw std::logic_error("invalid generation budget withdrawal");
        if (owner) {
            auto &local = experts[*owner];
            if (drafts || pages > local.scheduled || growth > local.growth)
                throw std::logic_error("invalid expert withdrawal");
            local.remaining += pages;
            local.scheduled -= pages;
            local.growth -= growth;
        } else {
            if (pages > limits.pages - free.pages || pages > appended || growth > reserved)
                throw std::logic_error("invalid generation budget withdrawal");
            free.pages += pages;
            appended -= pages;
            reserved -= growth;
        }
        free.tokens += count;
    }
};

} // namespace weaveinfer::distributed
