#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace weaveinfer {
namespace hicache {

/** 启动时确定的模型或进程配置。副本间只共享可用量快照，不共享可写状态。 */
struct Config {
    bool enabled = false;                       // 仅由分层缓存总开关设置。
    bool metrics = false;                       // 独立服务指标开关，不控制策略计数。
    double hostFraction = 0.8;                   // 预留后本机可用量占比，取值 (0, 1]。
    std::string hostMode = "cache";             // 本阶段仅支持驻留副本。
    std::string layout = "layer_first";         // 同一层同一分量的槽位连续。
    std::string writeScope = "prompt";          // 允许写入的 Token 范围。
    std::string writePolicy = "write_through";  // 备份的触发时机。
    std::string evictionPolicy = "lru";         // CPU 槽位不足时的选择策略。
    std::string ioBackend = "auto";             // 双向拷贝路径。
    std::string reloadExperiment;             // 原生对照测试专用，空值执行正式动态决策。
    int snapshotTokens = 0;                     // 零沿用已有按页间隔和首次快照规则。
    uint64_t instanceBytes = 0;                 // 同一实例本机合计上限，单位为字节。
    uint64_t processBytes = 0;                  // 当前进程各设备和池共用的上限，单位为字节。
    std::string diskDirectory;                 // 本卡临时文件目录，空值表示不启用磁盘层。
    uint64_t diskBytes = 0;                    // 磁盘数据在单 Worker 内的上限，按实例本机进程数均分。
};

/**
 * 解析模型入口或 worker 接收的启动快照，校验全部配置并计算本进程上限。
 * @param json 含本机可用字节和本地进程总数的 JSON，关闭分层时无需容量信息。
 * @param groupSize 当前进程组的大小，普通 DP 的本地进程总数须覆盖所有组。
 * @return 配置副本。输入不合法时抛出异常，不初始化任何池。
 */
Config ParseConfig(const std::string &json, int groupSize = 1);

/**
 * 限制一次文本 Prefill 的长度，防止跨过需要保留真实线性状态的位置。
 * @param computed 已计算或已恢复的前缀长度，单位为 Token。
 * @param limit 原分块上限，单位为 Token。
 * @param interval 显式快照间隔，零表示沿用模型原规则。
 * @return 从当前位置到下一个边界的距离与原上限中的较小值。
 */
inline int ChunkLimit(int computed, int limit, int interval) {
    return interval > 0 ? std::min(limit, interval - computed % interval) : limit;
}

/** 进程内所有层、页和快照池共用的容量计数，由池持有至最后一个槽位解除引用。 */
class Budget {
public:
    /** 创建空账本，limit 为本进程的字节上限。 */
    explicit Budget(uint64_t limit) : limit(limit) {}

    /** 读取当前已为各池分配或预留的字节数。 */
    uint64_t Used() const;

private:
    friend class HostPool;
    mutable std::mutex mutex;  // 保护多个页池并发预留和释放。
    const uint64_t limit;      // 初始化后不可修改，零表示不能创建池。
    uint64_t used = 0;         // 包含空闲槽位，释放整个池后才归还。

    /** 先检查余量再增加占用，超限时不改变账本。 */
    bool Reserve(uint64_t bytes);
    /** 退回已预留的容量，失败清理和析构共用。 */
    void Release(uint64_t bytes);
};

/** 按层和分量排列的 CPU 存储，持有实际分配和空闲槽位。每个逻辑槽位覆盖全部分量。 */
class HostPool : public std::enable_shared_from_this<HostPool> {
public:
    using Allocation = std::shared_ptr<uint8_t>;  // 分配方提供匹配的释放函数。
    using Allocator = std::function<Allocation(size_t)>;  // 接收总字节数，返回连续存储。

    /** 一个逻辑页或快照的独占槽位。共享此句柄只延长占用，不重复归还槽位。 */
    class Slot {
    public:
        Slot(const Slot &) = delete;
        Slot &operator=(const Slot &) = delete;
        ~Slot();

        /** 返回指定层分量的起始地址。调用方须持有槽位至全部异步访问结束。 */
        uint8_t *Data(size_t component) const;

    private:
        friend class HostPool;
        /** 由池分配并绑定槽位序号，禁止从外部构造重复句柄。 */
        Slot(std::shared_ptr<HostPool> owner, size_t index) : owner(std::move(owner)), index(index) {}
        std::shared_ptr<HostPool> owner;  // 保证整个池及其预算不早于槽位销毁。
        size_t index;                    // 池内物理位置，不参与前缀匹配。
    };

    /**
     * 为模型本地分片创建一个层优先的池，先预留预算，失败时自动回滚。
     * @param budget 当前进程的共享账本。
     * @param sizes 每个逻辑对象按层列出的分量字节数，如 K0、V0、K1、V1。
     * @param count 逻辑槽位总数，必须为正数。
     * @param allocator 分配和释放主机内存的配对实现，可由搬运后端提供锁页内存。
     * @return 成功返回新池。预算不足返回空指针，参数错误、溢出或分配失败抛出异常。
     */
    static std::shared_ptr<HostPool> Create(const std::shared_ptr<Budget> &budget,
                                            const std::vector<size_t> &sizes, size_t count,
                                            const Allocator &allocator);
    ~HostPool();

    /** 取得一个空闲槽位，无可用槽位时返回空指针。 */
    std::shared_ptr<Slot> Acquire();

private:
    HostPool() = default;
    std::shared_ptr<Budget> budget;  // 成功预留后才设置，析构时释放一次。
    size_t bytes = 0;               // 已预留的池数据字节数。
    Allocation storage;              // 所有层共用的连续内存。
    std::vector<size_t> offsets;     // 每个分量在池中的起始字节偏移。
    std::vector<size_t> strides;     // 同分量相邻槽位间距，单位为字节。
    std::mutex mutex;                // 只保护槽位出入空闲表。
    std::vector<size_t> freeSlots;   // 已预留完整容量，归还时不再申请空间。
};

/** 原生模型或独立 worker 的启动上下文，线程并行共享同一进程预算。 */
struct Runtime {
    /** 只建立配置和容量账本，实际数据由各池按需要申请。 */
    explicit Runtime(Config settings) : config(std::move(settings)),
        budget(config.enabled ? std::make_shared<Budget>(config.processBytes) : nullptr) {}

    const Config config;                   // 本次模型生命周期内的配置快照。
    const std::shared_ptr<Budget> budget;   // 关闭分层时为空，显式开启但预算为零时保留零额账本。
};

} // namespace hicache
} // namespace weaveinfer
