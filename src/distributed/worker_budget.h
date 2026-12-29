#pragma once

#include "distributed/executor_command.h"
#include "distributed/startup_schedule.h"
#include "startup_cache.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <cstdint>
#include <cstddef>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>

namespace weaveinfer::distributed {

/** 驱动在同一时刻报告的设备容量，只约束当次申请，不能替代本卡预算。 */
struct DeviceMemoryInfo {
    size_t free{};  ///< 当前设备可分配的字节数，受其他进程影响。
    size_t total{}; ///< 绑定设备的总显存字节数。
};

/**
 * 按总显存计算本卡引擎上限，默认比例采用整数计算，安全预留向上取整。
 * 自定义比例按加载帧实际传递的二进制值拆成整数有效位和二的幂。
 * 先精确相乘再向下取整，避免不同主机的浮点中间精度把上限多算一字节。
 * @param total 本卡总显存字节数。
 * @param utilization 本次启动使用的比例，范围 (0, 1]。
 * @return 本卡预算字节数。显存总量或使用比例无效时拒绝规划。
 */
inline size_t WorkerEngineLimit(size_t total, double utilization) {
    if (!total || !ValidGpuMemoryUtilization(utilization))
        throw std::invalid_argument("invalid GPU memory utilization or device total");
    if (utilization == kDefaultGpuMemoryUtilization) return total - total / 10 - (total % 10 != 0);
    if (utilization == 1) return total;

    constexpr int digits = std::numeric_limits<double>::digits;
    static_assert(std::numeric_limits<double>::radix == 2 && digits <= 64 && sizeof(size_t) <= 8);
    int exponent = 0;
    const double fraction = std::frexp(utilization, &exponent);
    const int shift = digits - exponent;
    if (shift >= 128) return 0;
    const auto mantissa = static_cast<uint64_t>(std::ldexp(fraction, digits));
    return size_t((static_cast<unsigned __int128>(total) * mantissa) >> shift);
}

/** 本卡单次加载计划。只在同一 Worker 的加载和预热之间使用，不能跨模型复用。 */
struct WorkerStartupMemory {
    DeviceMemoryInfo before; ///< 绑定设备后、开始加载前的读数，已存在的外部占用只影响空闲量。
    size_t engineLimit{};    ///< 总显存乘以使用比例后的字节上限，已扣除安全余量。
    size_t modelStorageLimit{};    ///< 给后续托管分配留出空间后，权重及必需缓存的字节上限。
    size_t pending{};        ///< 托管申请总字节与尚未落实的工作区预留之和，托管申请进度另由管理器记录。
    std::optional<size_t> warmupKVLimit{}; ///< 预热观测给出的 KV 总量上限，未观测时只按常驻量核算。
    size_t batchScratch{}; ///< 尚未分配的执行器工作区字节，不能挪作托管额度。
    size_t residentScratch{}; ///< 已分配工作区字节，只计入常驻下限，与驱动观测取较大值。

    /**
     * 在确认常驻资源前，按执行器最终报告的绝对字节量扣除已落实的预留。
     * 预热时已经限制过 KV 和模型存储，转为常驻后保持这两个上限不变。
     * @param bytes 本卡工作区的常驻总字节。重复核对同一读数不再扣费，缩减或超出预留则拒绝发布。
     */
    void ConfirmScratch(uint64_t bytes) {
        if (bytes < residentScratch || bytes - residentScratch > batchScratch || batchScratch > pending)
            throw std::runtime_error("inconsistent worker resident workspace");

        const size_t allocated = size_t(bytes - residentScratch);
        batchScratch -= allocated;
        pending -= allocated;
        residentScratch = size_t(bytes);
    }

    /**
     * 用预热期间的最小空闲量限制扩容。设备占用增长与已知布局取较大值，
     * 按预热已经覆盖的基础 KV 和活动状态计算增量，额外槽位和待申请字节只留一次。
     * @param sample 本次加载的单卡观测。读数不一致、重复提交或容量不足时拒绝发布。
     * @param sampling 预热后待申请的公共采样工作区，单位字节。与托管结果槽分别计入一次。
     */
    void RecordWarmup(const WarmupMemory &sample, size_t sampling = 0) {
        if (warmupKVLimit || sample.samples < 3 || sample.total != before.total ||
            sample.minFree > before.total || !sample.weights || !sample.kv ||
            sample.activeState > sample.states || sample.weights > modelStorageLimit ||
            sample.kv > modelStorageLimit - sample.weights ||
            sample.states > modelStorageLimit - sample.weights - sample.kv)
            throw std::runtime_error("inconsistent worker warmup memory plan");

        const size_t storageRoom = modelStorageLimit - size_t(sample.weights + sample.kv + sample.states);
        if (sample.residentScratch > storageRoom)
            throw WarmupCapacityError("insufficient worker resident workspace");
        const size_t floor = size_t(sample.weights + sample.kv + sample.activeState + sample.residentScratch);
        const size_t growth = before.free > sample.minFree ? before.free - size_t(sample.minFree) : 0;
        const size_t peak = std::max(floor, growth);
        const size_t extra = size_t(sample.states - sample.activeState);
        const auto room = peak < engineLimit ? std::min(engineLimit - peak, size_t(sample.minFree)) : 0;
        if (peak > engineLimit || room < pending || room - pending < extra)
            throw WarmupCapacityError("insufficient worker warmup capacity: peak_bytes=" + std::to_string(peak) +
                " engine_bytes=" + std::to_string(engineLimit) + " min_free=" + std::to_string(sample.minFree) +
                " additional_states=" + std::to_string(extra) + " pending_bytes=" + std::to_string(pending));

        const auto available = std::min(room - pending - extra, storageRoom - size_t(sample.residentScratch));
        if (sampling > available)
            throw WarmupCapacityError("insufficient worker sampling workspace");
        if (sample.batchScratch > available - sampling)
            throw WarmupCapacityError("insufficient worker batch workspace");
        batchScratch = size_t(sample.batchScratch);
        pending += batchScratch + sampling;
        residentScratch = size_t(sample.residentScratch);
        modelStorageLimit -= batchScratch + sampling + residentScratch;
        warmupKVLimit = size_t(sample.kv) + (room - pending - extra);
    }
};

/**
 * GPU Worker 控制线程独占的本卡显存分配记录。专用池可单独管理其子分配。
 * 已登记字节只在底层释放成功后扣减，设备剩余量另从 CUDA 查询，避免将其他进程用量归给本实例。
 */
template<class Driver>
class WorkerMemoryManager {
public:
    explicit WorkerMemoryManager(Driver driver) : driver(std::move(driver)) {}
    WorkerMemoryManager(const WorkerMemoryManager &) = delete;
    WorkerMemoryManager &operator=(const WorkerMemoryManager &) = delete;

    /** 正常路径由所有者显式归还。析构时遇到设备错误即停止，交给进程隔离清理。 */
    ~WorkerMemoryManager() {
        if (allocations.empty() || isolated) return;
        try {
            CheckDevice();
            for (const auto &entry : allocations) driver.Release(entry.second.address);
        } catch (...) {
            // 不能从析构函数传播设备错误，也不能重试释放结果不明的地址。
        }
    }

    /** 设置本实例允许托管的字节上限。不能通过重新设限清除已有占用。 */
    void SetBudget(size_t bytes) {
        if (!bytes || bytes < used || isolated) throw std::invalid_argument("invalid worker memory limit");
        limit = bytes;
    }

    /**
     * 为加载模型计算本卡上限，安全余量仅在这里扣除一次。
     * @param pending 加载后必须由管理器申请的字节数，尚未计入实际占用。
     * @param utilization 本次加载的显存使用比例，分母固定为绑定卡总显存。
     * @return 加载前的本卡计划。拒绝带着上一模型的托管分配重新规划。
     */
    WorkerStartupMemory BeginLoad(size_t pending, double utilization = kDefaultGpuMemoryUtilization) {
        if (used) throw std::runtime_error("outstanding worker memory before load");
        limit = 0;
        auto before = DeviceInfo();
        const auto engine = WorkerEngineLimit(before.total, utilization);
        const size_t available = std::min(engine, before.free);
        if (available <= pending)
            throw std::runtime_error("no GPU memory for weights: engine_bytes=" + std::to_string(engine) +
                                     " free_bytes=" + std::to_string(before.free));
        return {before, engine, available - pending, pending};
    }

    /**
     * 按本卡预热后的读数计算可供 KV 使用的总字节数，不提交托管额度。
     * 仅抵回已确认的 KV 数据字节，分配器额外占用和工作区仍计入常驻量。
     * @param startup 本次加载的原始计划。
     * @param weights 实际权重字节数，作为常驻量下限。
     * @param states 尚未分配的状态池所需字节。
     * @param existing 已经包含在设备读数中的 KV 数据字节。
     * @return 本卡可分配的 KV 总量。空间不足返回零，读数矛盾时抛异常。
     */
    uint64_t KVBytes(const WorkerStartupMemory &startup, uint64_t weights, uint64_t states,
                     uint64_t existing) const {
        const auto now = DeviceInfo();
        if (used || limit || !weights || now.total != startup.before.total ||
            startup.engineLimit > now.total || startup.before.free > now.total ||
            startup.modelStorageLimit > startup.engineLimit || existing > now.total - now.free)
            throw std::runtime_error("inconsistent KV startup memory readings");

        const auto freeWithoutKV = now.free + size_t(existing);
        const auto growth = startup.before.free > freeWithoutKV ? startup.before.free - freeWithoutKV : 0;
        if (weights >= startup.modelStorageLimit || startup.residentScratch >= startup.engineLimit - weights)
            return 0;
        const auto resident = std::max(size_t(weights) + startup.residentScratch, growth);
        if (resident >= startup.engineLimit) return 0;
        const auto room = std::min(startup.engineLimit - resident, freeWithoutKV);
        if (room <= startup.pending) return 0;

        const auto available = std::min(room - startup.pending, startup.modelStorageLimit - size_t(weights));
        const auto capacity = available > states ? available - size_t(states) : 0;
        return startup.warmupKVLimit ? std::min(capacity, *startup.warmupKVLimit) : capacity;
    }

    /**
     * 预热结束后核对常驻资源，按权重和已建缓存给出占用下限。
     * 加载前后的空闲量差值还可能包含工作区和驱动开销，两种口径有重叠，只取较大者。
     * @param startup 本次加载前生成的计划。
     * @param weights 执行器确认的目标权重字节数，共享权重只计一次。
     * @param storage 已经分配的缓存存储，不含托管分配。
     * @param pools 按本卡候选槽数和执行模式计算的各状态池下限。
     * @return 预热后的设备读数。超出本卡预算或读数不一致时拒绝发布模型。
     */
    DeviceMemoryInfo PlanRemaining(const WorkerStartupMemory &startup, uint64_t weights,
                                   const CacheStorage &storage, const StatePoolPlan &pools) {
        auto after = DeviceInfo();
        if (used || limit || after.total != startup.before.total || !weights ||
            startup.engineLimit > after.total || startup.modelStorageLimit > startup.engineLimit ||
            weights > startup.modelStorageLimit)
            throw std::runtime_error("inconsistent worker startup memory plan");

        size_t known = size_t(weights);
        for (auto bytes : {storage.kvPool, storage.convolution, storage.recurrent}) {
            if (bytes > startup.modelStorageLimit - known)
                throw std::runtime_error("model storage exceeds worker budget: engine_bytes=" +
                                         std::to_string(startup.engineLimit) + " model_limit=" +
                                         std::to_string(startup.modelStorageLimit) + " counted_bytes=" +
                                         std::to_string(known) + " storage_bytes=" + std::to_string(bytes));
            known += size_t(bytes);
        }
        const size_t growth = startup.before.free > after.free ? startup.before.free - after.free : 0;
        if (startup.residentScratch > startup.engineLimit - known)
            throw std::runtime_error("resident workspace exceeds worker budget");
        const size_t resident = std::max(known + startup.residentScratch, growth);
        if (resident >= startup.engineLimit)
            throw std::runtime_error("no worker memory after warmup: engine_bytes=" +
                                     std::to_string(startup.engineLimit) + " resident_bytes=" +
                                     std::to_string(resident) + " free_bytes=" + std::to_string(after.free));

        const auto missing = pools.Additional(storage);
        const auto room = std::min(startup.engineLimit - resident, after.free);
        if (missing > startup.modelStorageLimit - known || room < startup.pending ||
            missing > room - startup.pending || missing == startup.engineLimit - resident)
            throw std::runtime_error("insufficient state capacity after warmup: convolution_bytes=" +
                std::to_string(pools.convolution) + " recurrent_bytes=" + std::to_string(pools.recurrent) +
                " missing_bytes=" + std::to_string(missing) + " available_bytes=" + std::to_string(room) +
                " pending_bytes=" + std::to_string(startup.pending));
        auto budget = startup.engineLimit - resident - size_t(missing);
        if (startup.warmupKVLimit) {
            if (storage.kvPool > *startup.warmupKVLimit)
                throw std::runtime_error("final KV pool exceeds warmup capacity");
            // 托管待申请量在预热上限中已经扣除，留给后续实际申请时记账。
            const auto spare = *startup.warmupKVLimit - size_t(storage.kvPool);
            budget = std::min(budget, spare + startup.pending);
        }
        if (budget < startup.batchScratch) throw std::runtime_error("missing batch workspace");
        SetBudget(budget - startup.batchScratch);
        return after;
    }

    size_t AllocatedBytes() const { return used; }
    size_t RemainingBytes() const { return isolated ? 0 : limit - used; }

    /**
     * 合并本卡三种独立口径，只读查询不改变托管预算或专用池生命周期。
     * @param storage 由资源所有者统计的专用缓存，不含托管分配。
     * @return 按字节记录的本卡快照。设备错误或容量冲突时抛异常，禁止用零代替未知值。
     */
    WorkerMemoryStats Snapshot(const CacheStorage &storage) const {
        const auto [free, total] = DeviceInfo();
        WorkerMemoryStats stats{total, free, AllocatedBytes(), RemainingBytes(), storage};
        if (!stats.Valid()) throw std::runtime_error("invalid local GPU memory statistics");
        return stats;
    }

    /**
     * 申请一段本卡常驻存储，返回不复用的登记编号。
     * @param bytes 正字节数，不能超过本实例当前余额。
     * @return 仅本实例有效的编号。失败时不计入已登记用量。
     */
    uint64_t Allocate(size_t bytes) {
        return AllocateChecked(bytes, DeviceInfo().free);
    }

    /**
     * 启动时按本卡实时余量逐笔申请。每次都保护其余待申请量、专用池缺口与批次工作区，
     * 避免其他进程占用显存后仅检查当前小块而提前耗尽整份预留。
     * @param plan 本次加载的预热计划，待申请量已经包含批次工作区。
     * @param missing 尚未建立的模型状态池字节数。
     * @param bytes 本次托管申请的字节数，不能跨越计划中的托管总量。
     * @return 本卡分配编号。读数变化造成容量不足时，在调用分配器前拒绝。
     */
    uint64_t AllocateForLoad(const WorkerStartupMemory &plan, uint64_t missing, size_t bytes) {
        const auto current = CheckLoadRoom(plan, missing);
        const auto pending = plan.pending - plan.batchScratch - used;
        if (bytes > pending) throw std::runtime_error("unplanned worker startup allocation");
        return AllocateChecked(bytes, current.free);
    }

    /**
     * 所有托管分配成功后复查本卡，覆盖最后一次分配产生的额外占用。
     * @param plan 与申请时相同的启动计划。
     * @param missing 尚未建立的模型状态池字节数。
     * @return 当前设备读数。托管存储不齐或预留不足时抛出异常，禁止发布就绪。
     */
    DeviceMemoryInfo ConfirmLoad(const WorkerStartupMemory &plan, uint64_t missing) const {
        const auto current = CheckLoadRoom(plan, missing);
        if (plan.pending - plan.batchScratch != used)
            throw std::runtime_error("incomplete worker startup allocation");
        return current;
    }

    /** 借用至对应编号释放之前；禁止用地址本身作为归还凭证。 */
    void *Address(uint64_t id) const {
        CheckDevice();
        return allocations.at(id).address;
    }

    /** 资源所有者确认本卡最后一次访问结束后调用，拒绝旧编号和重复释放。 */
    void Release(uint64_t id) {
        CheckDevice();
        auto it = allocations.find(id);
        if (it == allocations.end()) throw std::invalid_argument("unknown worker allocation");
        try {
            driver.Release(it->second.address);
        } catch (...) {
            isolated = true;
            throw;
        }
        used -= it->second.bytes;
        allocations.erase(it);
    }

private:
    /** 一次底层分配，池内槽位借还不改变该记录。 */
    struct Block {
        void *address{}; ///< 本卡实际地址，不跨进程传递。
        size_t bytes{};   ///< 申请的物理字节数。
    };
    Driver driver;                           ///< 本卡设备接口，由控制线程独占调用。
    size_t limit{};                          ///< 托管分配总上限，未规划时为零。
    size_t used{};                           ///< 已分配且尚未成功释放的字节。
    uint64_t serial{};                       ///< 本进程实例单调递增的分配编号。
    bool isolated{};                         ///< 释放结果异常时停止复用整个实例。
    std::map<uint64_t, Block> allocations;    ///< 未归还的底层分配，独占写入。

    /**
     * 比较同一块卡在规划和申请阶段的容量。实际占用已从驱动空闲量扣除，只保留未分配部分。
     * @param plan 在本卡完成预热并提交托管额度的计划。
     * @param missing 当前两种专用池尚需的物理字节，外部传入的无符号数不得导致累加溢出。
     * @return 满足预留要求的设备读数，否则抛出异常。
     */
    DeviceMemoryInfo CheckLoadRoom(const WorkerStartupMemory &plan, uint64_t missing) const {
        const auto current = DeviceInfo();
        if (!limit || current.total != plan.before.total || plan.pending < plan.batchScratch ||
            used > plan.pending - plan.batchScratch || plan.pending - plan.batchScratch > limit)
            throw std::runtime_error("inconsistent worker startup allocation");
        const auto pending = plan.pending - used;
        if (pending > current.free || missing > current.free - pending)
            throw std::runtime_error("worker startup reserve exhausted: free_bytes=" + std::to_string(current.free) +
                                     " pending_bytes=" + std::to_string(pending) +
                                     " state_bytes=" + std::to_string(missing));
        return current;
    }

    /**
     * 在同一次设备查询的结果上核对托管余额并登记实际分配。
     * @param bytes 本次申请字节数。
     * @param free 同一次预算核对取得的可用字节数。
     * @return 成功后返回本卡唯一编号。失败时保持原已用额度。
     */
    uint64_t AllocateChecked(size_t bytes, size_t free) {
        const size_t available = std::min(RemainingBytes(), free);
        if (!bytes || bytes > available || serial == UINT64_MAX)
            throw std::runtime_error("worker allocation exceeds budget: required_bytes=" +
                                     std::to_string(bytes) + " available_bytes=" + std::to_string(available));
        const auto id = ++serial;
        auto &block = allocations[id];
        try {
            block.address = driver.Allocate(bytes);
            if (!block.address) throw std::runtime_error("worker allocation returned null");
        } catch (...) {
            allocations.erase(id);
            throw;
        }
        block.bytes = bytes;
        used += bytes;
        return id;
    }

    void CheckDevice() const {
        if (isolated) throw std::runtime_error("worker GPU is isolated");
        driver.CheckDevice();
    }

    /** 每次新申请前重新读取，设备信息不可信时拒绝分配。 */
    DeviceMemoryInfo DeviceInfo() const {
        CheckDevice();
        auto info = driver.Info();
        if (!info.total || info.free > info.total) throw std::runtime_error("invalid GPU memory readings");
        return info;
    }
};
}
