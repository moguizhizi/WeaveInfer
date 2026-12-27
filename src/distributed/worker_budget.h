#pragma once

#include "distributed/executor_command.h"
#include <algorithm>
#include <utility>
#include <cstdint>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>

namespace weaveinfer::distributed {

/** 驱动在同一时刻报告的设备容量，只约束当次申请，不能替代本卡预算。 */
struct DeviceMemoryInfo {
    size_t free{};  ///< 当前设备可分配的字节数，受其他进程影响。
    size_t total{}; ///< 绑定设备的总显存字节数。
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

    /** 预热之后确定本模块可用余量，既有权重、缓存和外部分配已反映在驱动读数中。 */
    void PlanRemaining() {
        const auto [free, total] = DeviceInfo();
        const size_t reserve = total / 10 + (total % 10 != 0);
        if (free <= reserve)
            throw std::runtime_error("no memory left above worker reserve: required_bytes=" +
                                     std::to_string(reserve + 1) + " free_bytes=" + std::to_string(free));
        if (used > total - free) throw std::runtime_error("inconsistent worker allocation");
        SetBudget(used + (free - reserve));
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
        const size_t available = std::min(RemainingBytes(), DeviceInfo().free);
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
