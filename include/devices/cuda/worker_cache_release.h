#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace weaveinfer {

/**
 * 单个 Worker 卸载模型时的缓存归还记录。登记时只保存设备地址数值和描述符容量，
 * 不持有显存。记录的生命周期覆盖同步后的清点、释放和最终核对，不跨模型复用。
 */
class CacheReleaseLedger {
public:
    /** @param device 持有缓存的 Worker 本卡逻辑设备号。 */
    explicit CacheReleaseLedger(int device) : device(device) {}

    /**
     * 登记一块独占设备存储，重复登记或容量溢出会使本次核对失效。
     * @param address 分配首址，不能使用视图或偏移指针。
     * @param bytes 描述符占用字节数，不含底层池块多余空间。
     * @param direct 真表示应由 CUDA 直接释放，假表示应归还本卡分配池。
     * @return 本次登记成功且记录仍然有效时返回真。
     */
    bool Track(const void *address, uint64_t bytes, bool direct) {
        if (failed || device < 0 || !address || !bytes || bytes > UINT64_MAX - expected ||
            !entries.emplace(reinterpret_cast<uintptr_t>(address), Entry{bytes, direct, false}).second) {
            failed = true;
            return false;
        }
        expected += bytes;
        return true;
    }

    /**
     * 记录一次直接释放的实际结果，不访问已释放的地址。
     * @param address 释放前保存的地址数值。
     * @param success CUDA 释放调用是否成功。
     */
    void Direct(uintptr_t address, bool success) noexcept {
        Record(address, true, success, UINT64_MAX);
    }

    /**
     * 在本卡分配池锁内核对由占用转为空闲的操作，不产生新分配或设备调用。
     * @param address 当前池块首址。
     * @param owner 分配池所属设备号。
     * @param capacity 池块实际容量，单位字节。
     * @param reusable 此前处于占用状态且没有图固定引用或待完成事件。
     */
    void Pooled(const void *address, int owner, uint64_t capacity, bool reusable) noexcept {
        Record(reinterpret_cast<uintptr_t>(address), false, reusable && owner == device, capacity);
    }

    /** @return 只有所有登记项均按预期归还一次且字节总数一致时才成功。 */
    bool Confirmed() const noexcept {
        return !failed && expected && returned == entries.size() && released + pooled == expected;
    }

    uint64_t DirectBytes() const noexcept { return released; }
    uint64_t PooledBytes() const noexcept { return pooled; }
    size_t Count() const noexcept { return returned; }

private:
    /** 本次卸载期间同一底层分配仅允许登记一次。 */
    struct Entry {
        uint64_t bytes;  ///< 描述符容量，单位字节。
        bool direct;     ///< 登记时确定的释放途径。
        bool returned;   ///< 首次有效归还时置位，保留至核对结束以识别重复归还。
    };
    int device; ///< 本卡分配池的逻辑设备号。
    std::unordered_map<uintptr_t, Entry> entries; ///< 只记录本次清点的缓存，忽略权重等其他分配。
    uint64_t expected{}; ///< 清点时累计的物理缓存容量，单位字节。
    uint64_t released{}; ///< 已成功直接释放的字节数。
    uint64_t pooled{};   ///< 已交还底层池的描述符字节数，驱动仍可保有相应显存。
    size_t returned{};   ///< 确认成功的独立地址数。
    bool failed{};       ///< 登记或归还异常后保持置位，后续成功不能掩盖异常。

    /**
     * 核对已登记地址并分类累计，忽略同一线程释放的其他资源。
     * @param address 释放前的设备地址数值。
     * @param direct 本次操作是否直接释放。
     * @param success 释放或归还条件是否满足。
     * @param capacity 可核实的池块字节数，直接释放时无需核对上限。
     */
    void Record(uintptr_t address, bool direct, bool success, uint64_t capacity) noexcept {
        auto it = entries.find(address);
        if (it == entries.end()) return;
        auto &entry = it->second;
        if (!success || entry.returned || direct != entry.direct || capacity < entry.bytes) {
            failed = true;
            return;
        }
        entry.returned = true;
        ++returned;
        (direct ? released : pooled) += entry.bytes;
    }
};

/**
 * 在 Worker 卸载作用域内接收当前线程的 CUDA 释放通知。借用外部记录，
 * 正常退出及异常返回时均解除关联，其他线程和普通推理不收集释放记录。
 */
class CudaCacheReleaseProbe {
public:
    explicit CudaCacheReleaseProbe(CacheReleaseLedger &ledger);
    ~CudaCacheReleaseProbe();
    CudaCacheReleaseProbe(const CudaCacheReleaseProbe &) = delete;
    CudaCacheReleaseProbe &operator=(const CudaCacheReleaseProbe &) = delete;

    static CacheReleaseLedger *Current() noexcept { return active; }

private:
    static thread_local CacheReleaseLedger *active; ///< 当前卸载线程独占，不允许嵌套。
};
} // namespace weaveinfer
