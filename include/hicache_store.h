#pragma once

#include "hicache.h"
#include <atomic>
#include <map>
#include <set>

namespace weaveinfer {
class Data;
class PagedCacheManager;
namespace hicache {

/** 一个连续分量的传输描述。设备地址和主机地址必须在完成事件前保持有效。 */
struct Copy {
    uint8_t *device; // 设备分量首地址，CPU 后端测试时指向普通内存。
    uint8_t *host;   // 已预留的主机槽位分量地址。
    size_t bytes;    // 实际连续字节数，包含该分量的全部头。
    int gpu;         // CUDA 设备编号，负数表示主机。
};

/** 一批拷贝的完成查询。wait=true 时须等待所有在途访问结束，错误以异常上报。 */
using Completion = std::function<bool(bool)>;

/** 实际提交的搬运任务，返回对应完成查询。参数依次为区段、回载方向、后端。 */
using Submit = std::function<Completion(const std::vector<Copy>&, bool, const std::string&)>;

#if defined(USE_CUDA) && !defined(USE_ROCM)
/** 分配可映射的锁页内存。容量不足抛出 std::bad_alloc，其他设备错误按原始原因上报。 */
HostPool::Allocation Pinned(size_t bytes);
/** 按设备分批提交，完成查询持有事件直到所有设备都停止访问数据。 */
Completion Transfer(const std::vector<Copy> &copies, bool reload, const std::string &backend,
                    std::string *selected = nullptr);
#endif

/** 调度器对共享链路的剩余时间和实际带宽估计，零值表示尚无可信标定。 */
struct Cost {
    double bytesPerMs = 0; // 并行搬运有效字节数/毫秒。
    double tokensPerMs = 0; // 实测 Prefill 吞吐。
    double overlapMs = 0; // 当前仍可用于隐藏传输的毫秒数。
    uint64_t pending = 0; // 在途和本批已预留的不同区段总字节数。
    /** 在 GPU 命中之后按合法增量边界比较重算、部分回载和全回载。 */
    size_t Choose(const std::vector<std::pair<size_t, uint64_t>> &options) const;
};

/** 每个卸载调度器独立持有的连续紧急批次计数，仅成功提交才推进。 */
class Fairness {
public:
    /** 有可提交的普通批次时按上限切换，未就绪的批次不占用机会。 */
    bool Urgent(bool urgentReady, bool normalReady) const;
    /** 一个成功提交的非空批次只调用一次。 */
    void Submitted(bool urgent);
    /** 返回上一次实际提交后的饱和计数。 */
    unsigned Streak() const { return streak; }
private:
    unsigned streak = 0; // 跨调度周期饱和计数。
};

class Cache;
/** 一个请求持有的复用记录。副本所属请求结束时按前缀从长到短结算。 */
struct Request {
    uint64_t id; // 实例内递增请求号，抢占后继续使用。
    std::weak_ptr<Cache> owner; // 析构时通知所属缓存，不延长模型生命周期。
    std::set<uint64_t> reused; // 本请求实际用过的副本代号，防止槽位复用误计。
    std::shared_ptr<std::set<uint64_t>> adjusted = std::make_shared<std::set<uint64_t>>(); // 本次请求已处理的历史代号。
    ~Request();
};

/** 首个分量即将被覆盖时执行写回或等候已有传输。其余分量共享同一完成状态。 */
class Fence {
public:
    /** 保存不可变的提交回调，不持有页管理器的锁。 */
    explicit Fence(std::function<void()> action) : action(std::move(action)) {}
    /** 返回前保证不再有任何传输访问该源对象。 */
    void Retire();
private:
    std::mutex mutex; // 同一逻辑对象可能由多个设备同时回收。
    std::function<void()> action; // 首次成功后清空。
};

/** 单个完整页或状态快照的跨层物理分量，顺序与池的层优先布局一致。 */
struct Part {
    uint8_t *address; // 活动页中该层 K/V 或状态分量的基址。
    size_t bytes;     // 此分量大小。
    int gpu;          // 源或目标所在设备，负数为主机内存。
};

/**
 * 借用一层 K 或 V 的完整物理页。只校验布局和范围，页引用和传输完成由调用方保证。
 * @param manager 连续布局 [页数, 页长, 本卡头数, 头维度] 的池。
 * @param id 本池内的物理页号。
 * @return 页首地址、字节数及设备号，非法布局抛出异常。
 */
Part PageComponent(PagedCacheManager &manager, int id);

/** 单次查询取得的只读 CPU 引用。卸载、淘汰等路径必须跳过正在回载的槽位。 */
struct Hit {
    std::shared_ptr<HostPool::Slot> slot; // 保留至完成事件或取消后的清理结束。
    std::vector<size_t> sizes; // 逐层检查目标大小。
    uint64_t serial = 0; // CPU 驻留对象的目录编号。临时中转槽位为零，不登记 CPU 复用。
    std::shared_ptr<void> layout; // 模型在快照移出显存时移交的形状与切片说明，不持有实际张量。
};

/** 为本批生成前缀身份，连续页共享同一份 Token。比较时复核全部历史及 RoPE 起点。 */
struct Key {
    std::shared_ptr<const std::vector<int>> ids; // 同一序列按需延长，已登记的前缀不可改写。
    uint32_t position; // RoPE 起点。
    size_t end; // 已计算 Token 数，页尾或快照位置。
    uint64_t hash; // 前缀滚动哈希，仅用于定位。
    bool snapshot; // 区分状态和 KV 页。
    bool operator==(const Key &other) const;
};

/** 生成每个完整页的身份。未满页和超过有效长度的 Token 不参与。 */
std::vector<Key> Keys(const std::vector<int> &ids, uint32_t position, size_t valid, size_t page);

/** 每模型或每进程独立的 CPU 副本目录，持有有界队列、层优先池及搬运事件。 */
class Cache : public std::enable_shared_from_this<Cache> {
public:
    /** 构造目录。可注入同一接口的内存分配和传输实现以验证故障路径。 */
    Cache(const Runtime &runtime, HostPool::Allocator alloc = {}, Submit submit = {});
    ~Cache();
    std::shared_ptr<Request> Begin();
    /** 登记一次请求的实际复用结果，未命中的查询不更新顺序。 */
    void End(Request &request);
    /** 过滤不符合写入范围的对象。同一请求反复登记时只计一次访问。 */
    bool Eligible(const Key &key, size_t prompt, const std::shared_ptr<Request> &request);
    /** 为一页或快照登记卸载，返回须在物理复用前兑现的保护。 */
    std::shared_ptr<Fence> Save(const Key &key, std::vector<Part> parts, const std::shared_ptr<Request> &request);
    /** 将本轮可提交的尾批送交后端，异步完成由查询和回收路径跟踪。 */
    void Flush();
    /** 模型停机、维护和测试收尾时等待所有已接受的备份完成。 */
    void Drain();
    /** 只允许完整副本命中。 */
    Hit Lookup(const Key &key);
    /** 从同一主机预算借用独立中转槽位，调用者释放最后一个引用时归还，不发布为 CPU 命中。 */
    std::shared_ptr<HostPool::Slot> Stage(const std::vector<size_t> &sizes);
    /** 仅为仍然驻留的快照保留恢复所需的模型元数据。 */
    void Attach(const Key &key, std::shared_ptr<void> layout);
    /**
     * 按物理批次提交同层回载，已提交区段仍沿用原完成检查和局部重试。
     * @param copies 由调用方保护的主机和设备区段。
     * @param shareReadOnly 只读目标可复用完全相同的在途任务。
     * @param cancelled 可选同步探针，仅在本次调用期间检查，不交给共享任务持有。
     * @return 完成回调。提交中取消时排空本分量已提交批次并返回空回调，传输失败仍抛异常。
     */
    Completion Load(std::vector<Copy> copies, bool shareReadOnly = false,
                    const std::function<bool()> &cancelled = {});
    void Used(const Hit &hit, const std::shared_ptr<Request> &request);
    /** 取得当前目录版本。清空后不得发布旧目录中已经发起的回载。 */
    uint64_t Generation();
    void Clear();
    /** 取得实际统计，关闭采集时返回空字典。 */
    std::map<std::string, uint64_t> Stats();
    /** 汇总实测时间，供下一次回载决策使用。 */
    void Observe(size_t tokens, double ms);
    Cost Estimate();
    void Count(const std::string &name, uint64_t amount = 1);
    /** 在调度边界记录当前并发和待调度数。 */
    void QueueDepth(size_t active, size_t waiting);
    const Config config; // 配置在首次创建后固定。
private:
    /** 同层按区段数量和字节数拆批后，分别复用在途任务和控制队列容量。 */
    Completion QueueRead(std::vector<Copy> copies, bool shareReadOnly);
    /** 已获准的回载提交，完成检查和重试由唯一的共享任务驱动。 */
    Completion StartRead(std::vector<Copy> copies);
    struct State;
    std::unique_ptr<State> state; // 锁、索引、在途任务与池的唯一持有者。
};

/** 登记本次请求中所有层都有的完整页，重复调用只处理增量。 */
void SavePages(const std::shared_ptr<Cache> &cache, const std::shared_ptr<Request> &request,
               const std::vector<Data*> &layers, const std::vector<int> &tokens, uint32_t position,
               size_t prompt, size_t &recorded);

/** 回载期间持有目标页引用和逐层完成事件。结束前同步后续读写并释放临时引用。 */
class Reload {
public:
    Reload();
    ~Reload();
    /** 查询 GPU 和连续 CPU 前缀，返回保留最后一个 Token 后的最远合法位置。 */
    int Plan(const std::shared_ptr<Cache> &cache, const std::shared_ptr<Request> &request,
             const std::vector<PagedCacheManager*> &layers, const std::vector<int> &tokens,
             uint32_t position, int maximum, size_t concurrentTokens = 0);
    /**
     * 在 Rank 选定共同位置后预留物理页并按层提交。
     * @param length 完整页对齐的目标 Token 数，包含 GPU 命中部分。
     * @param prepared PD 预留目标，普通生成留空。
     * @param reserve 额外保留的空闲页数。
     * @param cancelled 可选的本请求取消探针，不影响其他请求的依赖。
     * @return false 表示已停止提交，调用方须协商整组取消并排空，禁止绑定或发布。
     */
    bool Start(int length, const std::vector<Data*> &prepared = {}, size_t reserve = 0,
               const std::function<bool()> &cancelled = {});
    /** 放弃绑定前的回载，等待已提交的分量并传播搬运错误，保持引用直到排空结束。 */
    void Cancel();
    /** 将尚未登记到公共索引的目标绑定给当前请求。 */
    void Bind(const std::vector<Data*> &layers);
    /** 计算只等待当前层的 K/V。 */
    void Wait(size_t component);
    /** 全部成功后登记 GPU 公共前缀。 */
    void Publish();
private:
    struct State;
    std::unique_ptr<State> state; // 析构时先排空传输，再解除引用。
};

} // namespace hicache
} // namespace weaveinfer
