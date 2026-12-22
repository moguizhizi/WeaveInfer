# FT KV 分层缓存设计方案

第一阶段在 GPU 显存（L1）和本机 CPU 内存（L2）之间缓存 KV 页和线性注意力状态快照，设计借鉴 SGLang 和 vLLM。GPU 淘汰前缀后，后续请求可以复用仍然有效的 CPU 副本，减少 Prefill 重算。

代码覆盖线程模型、Qwen3 进程执行器及 PD 的本地前缀交接。具体适用范围见[实现边界](#runtime-scope)，交付依赖见[实施计划](IMPLEMENTATION_PLAN.md)，验收方法见[测试方案](TEST_SCENARIOS.md)。当前状态见[分层缓存主表](../../project/TODO.md#通用-kv-与实例路由)和[可观测性主表](../../project/TODO.md#推理服务可观测性与性能监控)。

[1. 命令行参数](#cli) · [2. 卸载全过程](#offload-flow) · [3. 卸载范围及策略](#write-scope) · [4. 数据搬运方式](#io-backend) · [5. 内存管理](#memory-management)

[6. 回载全过程](#reload-flow) · [7. PD 分离场景](#pd-handoff) · [8. 可观测性](#metrics) · [9. 启动命令示例](#launch-example)

<a id="cli"></a>

## 1. 命令行参数

<a id="runtime-scope"></a>

### 实现边界

| 模块 | 实现语言与职责 | 入口 |
| --- | --- | --- |
| 启动配置 | Python 解析参数并采样主机和 cgroup 容量。仅开启分层时采样，显式关闭前缀缓存时拒绝这组参数 | [hicache.py:41](../../tools/weaveinfer/hicache.py#L41)、[hicache.py:98](../../tools/weaveinfer/hicache.py#L98)、[hicache.py:141](../../tools/weaveinfer/hicache.py#L141) |
| 线程模型 | Python 经 ctypes 将配置交给 C++ 模型，同一模型的设备共用预算 | [llm.py:2752](../../tools/weaveinfer/llm.py#L2752)、[pytools.cpp:235](../../tools/src/pytools.cpp#L235) |
| 进程模型 | Python 在父进程采样一次，将本机进程数和容量传给各 C++ worker。P、D 独立配置 | [process_dp.py:62](../../tools/weaveinfer/process_dp.py#L62)、[process_tp.py:218](../../tools/weaveinfer/process_tp.py#L218)、[cli.py:105](../../tools/weaveinfer/pd/cli.py#L105)、[tp_worker.cpp:661](../../tools/src/tp_worker.cpp#L661) |
| CPU 存储 | C++ 计算预算，按需分配锁页槽位。单个槽位按层排列 K、V，淘汰时复用同形状槽位。不同对象不要求物理连续 | [hicache.cpp:36](../../src/hicache.cpp#L36)、[hicache.cpp:99](../../src/hicache.cpp#L99) |
| 目录和淘汰 | C++ 按模型、Rank、位置、完整前缀和类型识别对象。目录保存写入中状态和完成事件，LRU 或 ARC 仅淘汰可用且未被持有的项 | [hicache_store.cpp:68](../../src/hicache_store.cpp#L68)、[hicache_store.cpp:264](../../src/hicache_store.cpp#L264)、[hicache_store.cpp:485](../../src/hicache_store.cpp#L485) |
| 卸载 | C++ 过滤未满页和越界页，分别实现直写、选择性直写、写回。即将覆盖物理页时优先处理阻塞回收的任务 | [hicache_paged.cpp:34](../../src/hicache_paged.cpp#L34)、[hicache_store.cpp:504](../../src/hicache_store.cpp#L504)、[hicache_store.cpp:329](../../src/hicache_store.cpp#L329)、[fastllm.cpp:5899](../../src/fastllm.cpp#L5899) |
| 设备传输 | CUDA C++ 用异步 DMA 或访问映射主机内存的 CUDA Kernel 搬运，通过流和事件保护源与目标。CPU 构建可用主机内存执行目录测试 | [hicache_transfer.cu:28](../../src/devices/cuda/hicache_transfer.cu#L28)、[hicache_transfer.cu:76](../../src/devices/cuda/hicache_transfer.cu#L76) |
| 回载与调度 | C++ 计算连续前缀、估计传输与重算耗时，保留候选页引用。回载按层提交，同一源和相同只读目标可共用在途事件。单批失败最多重试一次 | [hicache_paged.cpp:136](../../src/hicache_paged.cpp#L136)、[hicache_paged.cpp:194](../../src/hicache_paged.cpp#L194)、[hicache_paged.cpp:265](../../src/hicache_paged.cpp#L265)、[hicache_store.cpp:588](../../src/hicache_store.cpp#L588)、[hicache_store.cpp:652](../../src/hicache_store.cpp#L652) |
| 线程调度 | C++ 在准入时等待所需页全部就绪，在本批前向前最多预取下一条请求。对压缩过的 SWA 沿用模型窗口快照，通用索引只登记从首 Token 开始的完整页 | [basellm.cpp:592](../../src/models/basellm.cpp#L592)、[basellm.cpp:629](../../src/models/basellm.cpp#L629)、[basellm.cpp:2558](../../src/models/basellm.cpp#L2558) |
| 混合注意力 | Qwen3.5 CUDA 路径的 C++ 代码按配置生成独立的状态快照。L1 移出时保留 L2 快照形状和分片信息，恢复后深拷贝给可写请求 | [qwen3_5.cpp:3837](../../src/models/qwen3_5.cpp#L3837)、[qwen3_5.cpp:3858](../../src/models/qwen3_5.cpp#L3858)、[qwen3_5.cpp:3898](../../src/models/qwen3_5.cpp#L3898)、[qwen3_5.cpp:7178](../../src/models/qwen3_5.cpp#L7178) |
| 进程并行 | Qwen3 执行器中的 C++ 调度逻辑用 NCCL 协商 TP 共同长度。Attention DP/EP 按本地副本恢复。分层开启后登记已计算的 Decode 完整页，读取每层 KV 前等待本层事件 | [qwen3_layer.cu:343](../../src/distributed/qwen3_layer.cu#L343)、[qwen3_layer.cu:429](../../src/distributed/qwen3_layer.cu#L429)、[qwen3_layer.cu:793](../../src/distributed/qwen3_layer.cu#L793) |
| PD 交接 | C++ 复用已预留的 D 端目标页，按已完成的本地恢复长度裁剪双方传输清单，沿用原有导出引用与传输协议 | [pd_service.cpp:314](../../src/distributed/pd_service.cpp#L314)、[pd_service_transfer.cpp:250](../../src/distributed/pd_service_transfer.cpp#L250) |
| 可观测性 | C++ 汇总传输、容量和调度计数，Python 聚合本地 Rank 并在开启指标的服务上输出 Prometheus 文本 | [hicache_store.cpp:770](../../src/hicache_store.cpp#L770)、[server.py:318](../../tools/weaveinfer/server.py#L318)、[qwen3_process_server.py:552](../../tools/weaveinfer/qwen3_process_server.py#L552) |

**实现参数与验证范围**

- 调度器初值为连续 4 个紧急批次后给就绪普通任务一次机会。队列容量为 128，卸载为紧急任务预留 1 个位置。常规批次最多 32 项、32 MiB，单个超大对象独立提交。见 [hicache_store.cpp:19](../../src/hicache_store.cpp#L19)。
- `auto` 卸载走 DMA。回载的初始条件为同设备至少 8 个分量，每个不超过 64 KiB，源、目标和长度均按 16 字节对齐，且设备可访问映射地址。运行时传输与 Prefill 各累计至少 5 个样本后使用平滑速率，否则选择最长可恢复前缀。见 [hicache_transfer.cu:103](../../src/devices/cuda/hicache_transfer.cu#L103)、[hicache_store.cpp:752](../../src/hicache_store.cpp#L752)。这些初值需要目标 GPU 标定。
- 线程路径仅对文本分页请求开启本级缓存。逐层等待接在进程执行器，跨批次预取接在线程调度器。带宽预算按模型或进程估算，独立实例各自规划。写入队列在登记后提交当前尾批，跨请求合并受实际到达时间限制。回载重试粒度为后端能独立确认的提交批次。
- 以下章节说明完整设计和验收标准。逐层等待可否实际隐藏传输、动态决策是否优于固定策略，以及多卡、PD 和压力下的行为均须由对应测试确认。

| 编号 | 参数 | 默认值 | 功能 |
| --- | --- | --- | --- |
| [KV-03](../../project/TODO.md#kv-03) | `--enable-hierarchical-cache` | `false` | 分层缓存总开关，别名 `--enable-hicache` |
| [KV-04](../../project/TODO.md#kv-04) | [`--hicache-host-memory-fraction`](#capacity) | `0.8` | 自动分配时，先预留 10 GiB，再按剩余可用内存的比例限制本机合计预算，范围为 `(0, 1]` |
| [KV-08](../../project/TODO.md#kv-08) | [`--hicache-host-memory-mode`](#host-memory-mode) | `cache` | 第一阶段仅支持在 CPU 保留可复用副本 |
| [KV-14](../../project/TODO.md#kv-14) | [`--prefix-cache-snapshot-interval-tokens`](#snapshot-interval) | 省略时沿用页数配置 | 每处理多少个 Token 生成一次线性注意力状态快照 |
| 已有 | [`--prefix-cache-snapshot-interval-pages`](#snapshot-interval) | Qwen3.5 CUDA 默认 16 页 | 按页设置间隔，与 Token 参数互斥 |
| [KV-10](../../project/TODO.md#kv-10) | [`--hicache-write-scope`](#write-scope) | `prompt` | 选择允许卸载的 KV 页和快照，可选 `prompt`、`all` |
| [KV-05](../../project/TODO.md#kv-05) | [`--hicache-write-policy`](#write-policy) | `write_through` | 决定符合范围的 KV 页和快照何时进入卸载队列 |
| [KV-12](../../project/TODO.md#kv-12) | [`--hicache-eviction-policy`](#eviction-policy) | `lru` | CPU 空间不足时选择淘汰对象，可选 `lru`、`arc` |
| [KV-07](../../project/TODO.md#kv-07) | [`--hicache-io-backend`](#io-backend) | `auto` | 选择 GPU ↔ CPU 搬运方式，可选 `auto`、`direct`、`kernel` |
| [KV-11](../../project/TODO.md#kv-11) | [`--hicache-mem-layout`](#mem-layout) | `layer_first` | CPU 缓存布局，第一阶段仅支持按层组织、层内分页 |
| 已有 | [`--page_size`](#page-size) | `-1`（自动） | 每页 Token 数，卸载复用现有分页粒度 |
| [OBS-05](../../project/TODO.md#obs-05) | [`--enable-metrics`](#metrics) | `false` | 独立开启服务指标采集 |

分层缓存和指标采集是两个独立开关，默认都关闭，使用时无需附加参数值。省略分层缓存总开关时，保留现有 KV 缓存行为。单独指定 `--hicache-*` 子参数不会开启分层缓存。

<a id="offload-flow"></a>

## 2. KV Cache 卸载全过程（GPU → CPU）

**卸载成功表示 CPU 已有一份完整、可复用的副本。** GPU 可以继续使用原页。只有当传输结束、其他引用也已解除且页管理器需要回收时，GPU 空间才可归还。

<a id="hybrid-offload"></a>

### 2.1 整体流程图

启用分层缓存后，服务先按[本机预算](#capacity)初始化 CPU 缓存。混合模型按实际层类型走相应分支，各页和快照独立判断，无需等待其他分支。

#### 卸载流程（简化版）

卸载范围决定哪些对象可以备份，写入策略决定何时入队。框架自动去重，避免重复备份同一对象。

```mermaid
flowchart TD
    Compute["GPU 推理<br/>Prefill / Decode"]
    Compute --> Page["Full / SWA Attention<br/>完整 KV Page"]
    Compute --> Snapshot["Linear Attention<br/>状态快照"]
    Page --> Check["卸载条件判断<br/>卸载范围、写入策略、去重"]
    Snapshot --> Check
    Check -->|满足条件| Queue["统一卸载队列<br/>优先级调度、自动合批"]
    Queue --> Space["CPU 缓存空间分配<br/>空间不足时 LRU / ARC 淘汰"]
    Space --> Transfer["异步数据搬运<br/>DMA / Kernel"]
    Transfer --> Cache["CPU KV Cache<br/>传输成功后副本生效"]
```

#### 卸载流程（详细版）

```mermaid
flowchart TD
    Compute["GPU 推理<br/>Prefill 或 Decode"]
    Compute --> Full["Full Attention<br/>完整 KV 页"]
    Compute --> SWA["SWA<br/>窗口所需的完整 KV 页"]
    Compute --> Linear["Linear Attention<br/>按间隔生成独立状态快照"]
    Full --> Scope{"符合卸载范围？<br/>prompt / all"}
    SWA --> Scope
    Linear --> Scope
    Scope -->|否| Skip["本次不发起备份"]
    Scope -->|是| Policy{"已到写入时机？"}
    Policy -->|否| Skip
    Policy -->|是| State{"该前缀和对象类型的<br/>CPU 副本状态？"}
    State -->|VALID| Existing["保留已有副本"]
    State -->|WRITING| Pending["沿用在途传输<br/>不重复提交"]
    State -->|QUEUED| Reuse["复用已排队任务<br/>必要时提升优先级"]
    State -->|ABSENT| Queue["保护 GPU 源数据<br/>原子标记 QUEUED 并入队"]
    Reuse --> Schedule["每个 Rank 的统一卸载队列<br/>同级 FIFO，限制连续紧急批次"]
    Queue --> Schedule
    Schedule --> Batch["选择本批优先级<br/>同级就绪任务按兼容性合批"]
    Batch --> Space{"CPU 空间充足？"}
    Space -->|否| Evict["按 LRU 或 ARC 选择可淘汰副本"]
    Evict -->|能够腾出足够空间| Reserve["分配并保护 CPU 目标空间"]
    Evict -->|候选不足| NoSpace["本批暂不提交，保持计数<br/>保护现有副本，检查另一优先级"]
    Space -->|是| Reserve
    Reserve --> Plan["构造源和目标映射<br/>合并两端连续的区段"]
    Plan -->|auto 或 direct| DMA["异步提交 DMA 拷贝"]
    Plan -->|kernel| Kernel["异步启动 GPU 搬运算子"]
    DMA --> Flight["成功提交后更新连续紧急批次计数<br/>标记 WRITING，跟踪各对象的完成事件"]
    Kernel --> Flight
    Flight --> Result{"该对象的全部区段<br/>都已成功且任务未取消？"}
    Result -->|是| Valid["发布 CPU 副本<br/>标记 VALID"]
    Result -->|失败或取消| Cleanup["等在途访问结束<br/>清理无效副本，恢复 ABSENT"]
    Valid --> Release["解除传输保护<br/>GPU 页管理器按需回收"]
    Cleanup --> Release
```

### 2.2 各阶段处理

| 阶段 | 处理逻辑 |
| --- | --- |
| 1. 初始化 | 启用总开关后，计算本机所有 Rank 的[合计容量上限](#capacity)，按 [`layer_first` 布局](#mem-layout)管理 CPU 空间。 |
| 2. 生成对象 | Full 和 SWA 复用现有[分页粒度](#page-size)，跳过未满页。线性层在[快照边界](#snapshot-interval)保存独立状态，快照生成与卸载分开控制。 |
| 3. 筛选对象 | 先用[卸载范围](#write-scope)判断本轮是否允许写入，再用[写入策略](#write-policy)判断何时发起备份。 |
| 4. 去重和入队 | 按前缀和对象类型查[副本状态](#write-dedup)。只有 `ABSENT` 可新建任务。入队时保护源页或快照，队列中只存任务描述和引用。 |
| 5. 调度与合批 | 优先调度阻塞 GPU 回收的任务。达到[连续紧急批次上限](#offload-fairness)后，若普通批次可提交，先提交一批普通任务。同级允许[跨请求合批](#batch-transfer)，不跨轮等候凑批。 |
| 6. 准备 CPU 空间 | 空间不足时按[淘汰策略](#eviction-policy)腾出槽位，跳过在途、被引用或受保护的项。取得目标空间后立即保护，避免其他任务覆盖。 |
| 7. 异步传输 | 确定源、目标和字节数后合并兼容区段，交给 [DMA 或 Kernel](#io-backend)。提交后跟踪各对象的完成情况，批内各页和快照独立生效。 |
| 8. 完成或清理 | 检查该对象的全部拷贝结果，按[传输保护规则](#transfer-protection)发布有效副本或清理失败任务。只有 `VALID` 才可用于后续回载。 |

### 2.3 第一阶段设计汇总

| 设计项 | 默认行为与可选项 |
| --- | --- |
| 启用与容量 | [总开关](#cli)默认关闭。开启后使用本机 CPU 二级缓存，预留 10 GiB，再按剩余可用量的 80% 计算本机合计上限。 |
| 卸载对象 | 完整 KV 页或完整状态快照。同一前缀的两类对象独立去重，满足条件时可以合批。 |
| 范围与时机 | 默认 `prompt` + `write_through`。范围可选 `all`，写入时机可独立切换为选择性直写或写回。 |
| 队列与批量 | 每个 Rank 一条有界卸载队列，紧急优先、同级 FIFO，采用[连续紧急批次上限](#offload-fairness)防止普通任务长期等待。框架自动合批。 |
| 搬运与存储 | `auto` 卸载走 DMA，也可显式选择 `direct` 或 `kernel`。CPU 只支持 [`cache`](#host-memory-mode) 和 `layer_first`。 |
| CPU 淘汰 | 默认 `lru`，可选 [`arc`](#cpu-arc)。GPU 页仍由原有页管理器回收。 |
| 部署与监控 | [P、D](#pd-handoff) 独立启用本地卸载。[指标采集](#metrics)默认关闭，可单独开启。 |

<a id="write-scope"></a>

## 3. 卸载范围及策略

### 3.1 卸载范围

[`--hicache-write-scope`](../../project/TODO.md#kv-10) 决定哪些 KV 页和快照可以写入 CPU。快照按对应的前缀长度判断，`prompt` 只允许长度不超过本轮输入长度的快照，`all` 也允许 Decode 快照。三种写入策略都遵守范围限制。

| FT 参数值 | 对应 vLLM 的 `offload_prompt_only` | 可写入 CPU 的完整 KV 页 |
| --- | --- | --- |
| `prompt`（默认） | `true` | 整页都在本轮 Prompt 范围内。历史回答若作为本轮输入，也属于 Prompt |
| `all` | `false` | 包括本轮 Decode 生成的 KV，也允许跨越 Prompt 和 Decode 边界的完整页 |

例如每页 16 个 Token，输入 24 个 Token，再计算 8 个 Decode Token 的 KV。第一页全是输入，第二页包含 8 个输入和 8 个生成 Token。`prompt` 只允许备份第一页，`all` 允许备份两页。实际是否写入仍取决于写入策略和已有副本。

<a id="write-policy"></a>

### 3.2 写入时机

**开启分层缓存后，默认采用直写（`write_through`）。** 省略写入策略与显式指定 `--hicache-write-policy write_through` 等效。直写完成后，GPU 上的 KV 仍可继续使用。写回则把备份推迟到 GPU 需要回收该页时。写入策略决定入队时机，[队列优先级](#offload-queue)由 GPU 页面回收是否在等待该任务决定。

三种策略的业务对照见[测试场景设计（WP-01 至 WP-06）](TEST_SCENARIOS.md#write-policy)，包括各场景的 GPU 淘汰条件、预期行为和[统计方法](TEST_SCENARIOS.md#metrics)。

| 参数值 | 什么时候写入 CPU | 对推理的影响 |
| --- | --- | --- |
| `write_through`（直写，默认） | 首次缓存符合写入范围的完整 KV 页时就提交备份 | 首次使用后即可留下 CPU 副本，一次性前缀也占用传输带宽 |
| `write_through_selective`（选择性直写） | 建议同一前缀首次缓存计 1，另一个请求复用时计 2，达到 2 再提交备份 | 减少一次性写入。若第二次使用前 GPU 已淘汰该前缀，CPU 也没有副本 |
| `write_back`（写回） | GPU 选中要淘汰的 KV 且 CPU 尚无有效副本时才提交备份 | 留在 GPU 的 KV 不必提前传输，回收显存时可能需要等拷贝完成 |

**状态快照也按上表判断入队时机。** 现有 Qwen3.5 在复制快照时转到 CPU，见 [qwen3_5.cpp:3747](../../src/models/qwen3_5.cpp#L3747)。新分层路径先在 GPU 保留独立快照，包含恢复所需的递归状态和卷积历史（如有）。直写在首次符合条件时入队，选择性直写在复用达标时入队，写回在快照被选中淘汰时入队。

等待期间要计入 GPU 占用，不能引用下一步会覆盖的运行状态。旧路径和新队列不得重复备份同一份快照。混合模型复用前缀时的约束见[第 6 章](#reload-flow)。

<details>
<summary>同一个前缀在三种策略下的表现</summary>

假设三个请求有相同的完整前缀，第二个请求抵达时该前缀还在 GPU。CPU 容量充足，每次传输都在下一事件前完成，第三个请求的[回载决策](#reload-decision)选中全部可用前缀。

| 事件 | 直写 | 选择性直写 | 写回 |
| --- | --- | --- | --- |
| 请求 1 首次缓存前缀 | 写入 CPU | 只计数 | 留在 GPU |
| 请求 2 复用该前缀 | 已有副本 | 写入 CPU | 留在 GPU |
| GPU 淘汰该前缀 | 释放 GPU 页 | 释放 GPU 页 | 先写入 CPU，再释放 GPU 页 |
| 请求 3 再次命中，CPU 副本仍有效 | 从 CPU 加载 | 从 CPU 加载 | 从 CPU 加载 |

如果跳过请求 2，选择性直写会在 GPU 淘汰时直接丢弃该前缀，下一次使用需要重算。写回仍会尝试备份，即使前缀只用过一次。

</details>

<a id="snapshot-interval"></a>

### 3.3 线性注意力快照间隔

**快照生成和卸载独立控制。** 快照间隔决定在哪些位置保留状态，[写入范围](#write-scope)筛选允许卸载的对象，[写入策略](#write-policy)决定何时入队。框架[自动合并任务](#batch-transfer)，由[传输后端](#io-backend)执行拷贝。单独指定间隔不会启用前缀缓存或分层缓存。

- 显式指定 `--prefix-cache-snapshot-interval-tokens N` 时，`N` 为正整数。按请求中已计算的前缀长度，在 `N`、`2N`、`3N` 等位置保存各线性层的状态。Prefill 分块、切换到 Decode 或从前缀恢复时不重新计数。跨过多个边界时须在对应位置取到真实状态，不能用末尾状态补写。
- 混合模型需要与普通 KV 页共同恢复，`N` 必须是实际页长的整数倍，否则启动报错。纯线性模型无需对齐普通 KV 页。普通 KV 页大小和满页规则保持不变。
- 两个间隔参数在命令行同时指定时报错。显式 Token 参数优先于页数环境变量。省略 Token 参数时沿用原页数配置和模型的首次快照规则。现有入口见 [hicache.py:54](../../tools/weaveinfer/hicache.py#L54)，Qwen3.5 CUDA 默认间隔及首次例外见 [qwen3_5.cpp:3666](../../src/models/qwen3_5.cpp#L3666) 和 [qwen3_5.cpp:7217](../../src/models/qwen3_5.cpp#L7217)。

例如 `N=256`，Prompt 600 个 Token，之后再计算 200 个 Decode Token。生成快照的位置为 256、512、768。`prompt` 只允许前两份进入卸载策略判断，`all` 允许三份。切换范围不改变快照生成位置。

**单草稿 MTP 的快照需要匹配后继 Token。** 主模型在位置 N 的状态取决于前 N 个 Token。MTP 的输入向右移动一位，末行还取决于第 N+1 个 Token。[C++ 登记](../../src/models/qwen3_5.cpp#L7197)在提示刚好结束时等采样结果写入，按前 N+1 项去重。[GPU 查找](../../src/models/qwen3_5.cpp#L4092)核对相同输入，[CPU 登记](../../src/models/qwen3_5.cpp#L3828)与[回查](../../src/models/qwen3_5.cpp#L3884)将后继标识纳入草稿快照键。后继不同时可以回退到更早的共同位置。普通 KV 页仍按 N 项匹配。CUDA C++ 负责原有状态复制与回载，Python 仅用于组织测试、比对生成及快照证据。

<a id="io-backend"></a>

## 4. 数据搬运方式

`--hicache-write-policy` 决定何时写入 CPU。`--hicache-io-backend` 决定写入和回载时如何搬运 KV。例如选择 `write_back` 和 `direct` 时，GPU 淘汰需要备份的页才发起写回，写回和后续回载都走 DMA 拷贝路径。

| 参数值 | 卸载（GPU → CPU） | 回载（CPU → GPU） |
| --- | --- | --- |
| `auto`（默认） | 使用 DMA | 按主机内存条件、数据块大小、对齐和批量选择 DMA 或 GPU 搬运算子 |
| `direct` | 强制使用 DMA 拷贝路径 | 强制使用 DMA 拷贝路径 |
| `kernel` | 强制由 GPU 线程执行搬运算子 | 强制由 GPU 线程执行搬运算子 |

`auto` 回载时，只有 GPU 能直接访问锁页主机内存、搬运算子可用、数据块较小且对齐、同批拷贝任务足够多时，才选择 `kernel`。其余情况走 `direct`。显式指定的后端不可用时，应报告原因，避免静默切换。FT 的切换阈值由目标 GPU 实测确定。

### DMA 卸载 KV 页（GPU → CPU）

框架为每个拷贝区段准备 GPU 源地址、CPU 目标地址和字节数。两端都连续的区段可以合并，离散区段可在后端支持时批量提交。拷贝引擎异步搬运数据，CPU 端跟踪完成事件。一个批次可以包含多个区段，具体示例见[卸载任务自动合批](#batch-transfer)。

<a id="kernel-offload"></a>

### Kernel 卸载 KV 页（GPU → CPU）

显式选择 `kernel` 时，第一阶段采用 **Block 级并行、向量化读写和批量搬运**，沿用 [`layer_first` 布局](#mem-layout)。`auto` 卸载仍走 DMA。

框架将[同批](#batch-transfer)的源页和目标页按对提交。GPU 线程块（Block）按映射并行搬运各层的 K、V 数据，地址对齐时用向量化读写，将数据写入 GPU 可访问的 CPU 锁页内存。一次 Kernel 启动可以处理多个离散页。

线程块如何分工、每次读写多少字节、每批处理多少页，留到[目标 GPU 性能测试](../../project/TODO.md#kv-07b)时确定，不新增命令行参数。

<a id="memory-management"></a>

## 5. 内存管理

<a id="capacity"></a>

### 主机内存预算

**自动分配时固定为系统预留 10 GiB，第一阶段不新增预留量参数。** 先按主机可用内存和容器剩余额度确定可用量。同一实例在本机计算总预算时只扣除一次预留，再将剩余可用量乘以 `--hicache-host-memory-fraction`。实际分配量可以低于上限。

`本机 CPU KV 缓存合计上限 = max(0, 可用量 − 10 GiB) × 内存占比`

例如预留前有 100 GiB 可用内存，扣除 10 GiB 后剩余 90 GiB。假设同一实例在本机有 4 个 Rank，均分预算时各自的上限如下。

| 占比 | 本机合计上限 | 每个 Rank 的预算 |
| --- | ---: | ---: |
| `0.8`（默认） | 72 GiB | 18 GiB |
| `0.5` | 45 GiB | 11.25 GiB |
| `1` | 90 GiB | 22.5 GiB |

**同机多实例由部署方分别规划预算。** 上表的 4 个 Rank 属于同一个实例。若同机独立启动 P、D 两个实例，两者都读到预留前可用内存 100 GiB，且都按默认比例计算，各自的预算上限就是 72 GiB，合计 144 GiB，可能超分。若手动将两端的比例各设为 `0.4`，在相同条件下各自上限为 36 GiB。

<a id="host-memory-mode"></a>

### 主机内存模式

**第一阶段只支持 [`cache`](../../project/TODO.md#kv-08)。** 开启分层缓存后，省略此参数与显式指定 `--hicache-host-memory-mode cache` 等效。CPU 内存作为二级缓存，GPU 淘汰前缀后仍可从 CPU 回载有效副本，无需硬盘或其他存储后端。

[Python 命令行](../../tools/weaveinfer/hicache.py#L42)和[程序化配置](../../tools/weaveinfer/hicache.py#L68)在构造启动快照前拒绝 `buffer_only`。[C++ 原生解析](../../src/hicache.cpp#L16)独立检查传入的配置。三处均提示该模式需要 L3 支持，并列出当前可选值 `cache`。

**接入 L3 后再支持 [`buffer_only`](../../project/TODO.md#kv-09)。** KV 在 GPU 与 L3 之间传输时，CPU 内存只做临时中转。传输完成后即可复用缓冲区，后续请求在 GPU 未命中时从 L3 查找。L3 可使用文件存储或分布式内存池，具体后端另行选型。

<a id="mem-layout"></a>

### CPU KV 缓存布局

FT 的 [`--hicache-mem-layout`](../../project/TODO.md#kv-11) 默认且仅支持 `layer_first`。省略参数与显式指定 `--hicache-mem-layout layer_first` 等效。传入 `page_first`、`page_first_direct` 或其他值时，启动应报错并提示唯一可用值。

CPU 按层组织 KV，每层内部分页。每页的 Token 数沿用现有分页配置。[`auto`、`direct` 和 `kernel`](#io-backend) 共用同一份 CPU 缓存。例如 `auto` 用 DMA 写入一页后，满足回载条件时，GPU 搬运算子可以直接读取该页，无需重排。

<details>
<summary>两层、四个 Token 的布局对照</summary>

下表仅用于比较布局，FT 只采用第一行。模型有 A、B 两层，输入共 4 个 Token，每页 2 个 Token。只画 K 的排列，省略 Head 等维度。A1 表示第 1 个 Token 在 A 层的 K，B1 表示同一 Token 在 B 层的 K。

| CPU 布局 | 内存中的先后顺序 |
| --- | --- |
| `layer_first` | A 层 `[A1 A2] [A3 A4]`，B 层 `[B1 B2] [B3 B4]` |
| `page_first` | 第 1 页 `[A1 B1 A2 B2]`，第 2 页 `[A3 B3 A4 B4]` |
| `page_first_direct` | 第 1 页 `[A1 A2 B1 B2]`，第 2 页 `[A3 A4 B3 B4]` |

三种布局中第 1 页都对应 Token 1 和 2。若只搬运这一页 A 层的数据，`layer_first` 和 `page_first_direct` 中 A1 和 A2 相邻，`page_first` 中两者之间隔着 B1。

</details>

<a id="page-size"></a>

### 分页与卸载粒度

`--page_size` 的单位是 Token。省略时，`multicuda` 默认每页 16 个 Token，可由环境配置调整。其他设备沿用后端设置，通用 C++ 页长初始值为 128。参数定义见 [util.py:541](../../tools/weaveinfer/util.py#L541)，默认值处理见 [util.py:309–317](../../tools/weaveinfer/util.py#L309-L317)、[util.py:1099–1101](../../tools/weaveinfer/util.py#L1099-L1101) 和 [fastllm.cpp:308](../../src/fastllm.cpp#L308)。

例如指定 `--page_size 128`，300 个 Prompt Token 占两页完整 KV 和一页 44 个 Token 的尾页。若前两页都满足写入条件，可以一起提交，尾页暂留 GPU。第一阶段不新增卸载块大小或每批页数参数。

<a id="write-dedup"></a>

### CPU 副本去重

**先识别同一份 KV，再检查 CPU 副本状态。** 同一模型、同一 Rank 的同一缓存池内，复用 FT 的前缀树匹配规则。按位置起点从根逐页查到当前页，用哈希定位，再核对 Token 序列。无需比较 KV 张量。现有前缀树和查询逻辑见 [fastllm.h:755](../../include/fastllm.h#L755) 和 [fastllm.cpp:6230](../../src/fastllm.cpp#L6230)。

例如每页 4 个 Token，`[1 2 3 4] [5 6 7 8]` 和 `[9 9 9 9] [5 6 7 8]` 的第二页内容受前一页影响，必须分别备份。相同前缀换了 GPU 物理页号，仍可复用有效的 CPU 副本。GPU 页回收后，CPU 索引保留该前缀的身份。相同前缀的 KV 页和状态快照分别管理。

| CPU 副本状态 | 含义 | 再次触发卸载时 |
| --- | --- | --- |
| `ABSENT` | 无副本，也无待处理任务 | 允许入队 |
| `QUEUED` | 已排队，尚未开始传输 | 不重复入队，若阻塞 GPU 页面回收则[提升原任务优先级](#offload-queue) |
| `WRITING` | 已开始传输，尚未全部完成 | 不重复提交，回收方等待原任务完成 |
| `VALID` | 该对象的全部拷贝均已成功 | 跳过，可用于回载 |

检查 `ABSENT` 和标记 `QUEUED` 必须原子完成，确保并发请求只提交一份任务。入队失败时撤销标记。传输失败或任务取消时，等在途访问全部结束、释放相关占用后再恢复为 `ABSENT`，允许下次重试。CPU 淘汰有效副本后也恢复为 `ABSENT`。三种写入策略共用这套规则，无需新增命令行参数。

<a id="offload-queue"></a>

### 统一卸载队列与优先级

**写入策略决定何时入队，GPU 页面回收需求决定任务优先级。** 每个 Rank 用一条有容量上限的卸载队列管理 KV 页和状态快照。队列只保存任务描述和源数据引用，数据仍在 GPU 上。每批提交前按[防饥饿规则](#offload-fairness)选择优先级。同级就绪任务按进入该优先级的先后顺序提交（FIFO）。

一项任务对应一个逻辑 KV 页或一份状态快照。建议按以下字段组织任务描述，具体数据结构留到实现阶段确定。

| 信息 | 建议字段 | 用途 |
| --- | --- | --- |
| 任务与来源 | `task_id`、`request_id` | 关联提交、完成事件及来源请求。跨请求去重使用缓存标识 |
| 缓存对象 | `type`、`cache_key`、`token_range` | 区分 KV 页与快照，定位前缀和 Token 范围 |
| 搬运数据 | `src`、`dst`、`size` | 保留 GPU 源引用与字节数，取得 CPU 目标空间后填写目标位置 |
| 调度条件 | `priority`、`ready_event` | 记录当前优先级和源数据就绪事件，防止提前读取 |

| 优先级 | 判定条件 |
| --- | --- |
| 紧急 | GPU 已请求回收该任务占用的源页或快照空间，正在等待搬运完成 |
| 普通 | GPU 回收当前无需等待该任务 |

三种写入策略共用上述判断。`write_back` 不自动获得高优先级。回收需求出现时，已排队的任务直接提升优先级，保留原任务和源页保护。已提交的拷贝继续执行，不抢占、不重复提交。提升优先级不会绕过[卸载范围](#write-scope)、写入条件或[副本去重](#write-dedup)。

申请 GPU 页时，按同一页池计算 `页面缺口 = max(0, 申请页数 − 空闲页数 − 可立即回收页数)`，空闲页和可立即回收页分开计数。有缺口时，将搬运完成后即可释放所需页的任务标为紧急。仍被推理占用的页无法立即填补缺口。

例如请求 A、B、C 的直写任务依次入队，均已就绪，连续紧急批次计数为 0。新请求需要 5 页，当前空闲 3 页，无其他可立即回收的页。A、B 的源页仍在推理，C 的 2 页只等卸载完成。此时将 C 的两个任务合为紧急批先提交，A、B 随后可合批。若 A 已在传输，保持原传输，下一批先提交 C。

队列容量由框架管理，为紧急任务预留位置。队列满时先提交已就绪任务，腾出位置后再接收新任务。紧急任务无需等到下一轮 Forward 或凑满一批。第一阶段不新增队列参数。

<a id="future-work"></a>
<a id="offload-fairness"></a>

#### 卸载队列防饥饿机制

**采用连续紧急批次上限。** 当紧急和普通任务都持续可提交时，每连续提交 `N` 个紧急批次，下一批必须提交一个普通批次，随后恢复紧急优先。该规则只用于 GPU → CPU 卸载，三种写入策略以及 DMA、Kernel 共用同一套规则。回载队列仍按计算层的依赖调度。

每个 Rank 为自己的卸载队列维护一个计数器，初始为 0，跨 Forward 保留。以调度器成功提交给搬运后端的**非空批次**为单位。同一批包含多页、多个区段或多次底层拷贝时只计一次。因容量或布局拆成多批时，每提交一批就重新选择下一批的优先级。

| 当前可提交的任务 | 本次选择 | 成功提交后的计数 |
| --- | --- | --- |
| 两类都有，计数小于 `N` | 紧急批次 | 加 1 |
| 两类都有，计数已达 `N` | 普通批次 | 清零 |
| 只有紧急任务 | 继续提交紧急批次，不等待普通任务 | 加 1，最多记到 `N` |
| 只有普通任务 | 立即提交普通批次 | 清零 |
| 两类都无法提交 | 等待就绪或资源可用 | 保持不变 |

普通任务尚未就绪或无法取得 CPU 目标空间时，继续处理可提交的紧急批次。计数已达上限时，普通批次一旦具备提交条件，下一次调度就先选它。入队、提升优先级、提交前取消或提交失败均不更新计数。已提交的批次不被抢占，传输完成或失败时不再调整计数。

例如 `N = 4`，紧急批次 A 至 H 和普通批次 P、Q 均持续可提交，计数从 0 开始。提交顺序为 **A → B → C → D → P → E → F → G → H → Q**。若 D 提交后 P、Q 尚未就绪，则继续提交 E，计数保持为 4。此时 P 就绪，下一批先提交 P。

普通批次和紧急批次都受[单批任务数与字节数上限](#batch-transfer)约束，避免一次普通批次占用过多传输时间。该机制保障普通任务获得提交机会，实际带宽占比和每项任务的等待时间还取决于批次大小、排队深度及后端进度。

`N` 为框架内部正整数，不新增命令行参数。示例和功能测试使用 `N = 4`，本方案未指定生产默认值。防饥饿机制仅按 [OQ-05A 至 OQ-07F](TEST_SCENARIOS.md#offload-fairness-cases) 的 13 个功能场景验收，进度见 [KV-15D](../../project/TODO.md#kv-15d)。

<a id="batch-transfer"></a>

### 卸载任务自动合批

**每个 Rank 独立合批，允许跨请求，不新增命令行参数。** 每轮前向计算（Forward）结束后，框架更新 KV 页和快照，收集已就绪任务。合批减少提交开销，传输总字节数保持不变。

| 步骤 | 处理规则 |
| --- | --- |
| 选任务 | 按[连续紧急批次上限](#offload-fairness)选择本批优先级，同级 FIFO。紧急任务就绪时即可触发调度，无需等下一轮 Forward 或凑批 |
| 组批 | 沿出队顺序，仅将同优先级、同设备、同传输方向、同搬运后端且布局兼容的任务放入同一批。遇到不兼容任务就另起一批 |
| 控制批量 | 单批任务数或累计字节数达到内部上限即提交。加入下一项会超限时先提交当前批。队列为空时跳过，只有一项或尾批未满也在本轮提交 |
| 合并区段 | 仅当相邻区段的 GPU 源地址和 CPU 目标地址都按相同顺序连续、布局兼容时，才能合成一次连续拷贝。任一端不连续就保留独立区段 |
| 异步传输 | 离散区段可通过批量 DMA 提交，或由 Kernel 按页映射并行搬运。各页和快照独立保留前缀标识和完成状态，某个对象的全部区段成功后才能使用其 CPU 副本 |

例如三个请求的 6 页都为普通优先级，且满足同批条件。以同一层的 K 数据为例，假设相邻页号对应连续地址。

| 请求 | GPU 源页 | CPU 目标页 | 合并后区段数 |
| --- | --- | --- | --- |
| A | 1、2、3 | 10、11、12 | 1 |
| B | 7、8 | 15、16 | 1 |
| C | 20 | 25 | 1 |

这 6 页可组成 **1 批、3 个拷贝区段**。若 B 的目标页改为 15、17，则仍可同批，共 4 个区段。一次批量提交可以包含多次底层拷贝。单批任务数和字节数上限由[目标 GPU 性能测试](../../project/TODO.md#kv-07b)确定，独立于卸载队列总容量。

<a id="eviction-policy"></a>

### CPU KV 缓存淘汰策略

[`--hicache-eviction-policy`](../../project/TODO.md#kv-12) 的取值和默认值对齐 vLLM 的内置淘汰策略。传输中的页不参与淘汰。

| 参数值 | 如何选择淘汰对象 |
| --- | --- |
| `lru`（默认） | 优先淘汰最久未访问的 CPU 副本 |
| [`arc`](#cpu-arc) | 对齐 vLLM 的 ARC，根据被淘汰对象再次申请写入的情况，调整优先从哪一类副本中淘汰 |

例如同时指定 `--hicache-write-policy write_back` 和 `--hicache-eviction-policy lru`。GPU 淘汰一页时若需要写回，且 CPU 缓存已满，就先从可淘汰的 CPU 副本中选出最久未访问的一页，为写回腾出空间。

<a id="cpu-arc"></a>

#### ARC 自适应淘汰（对齐 vLLM）

指定 `--hicache-eviction-policy arc` 时，按 vLLM 原生 CPU 卸载策略处理。默认仍为 `lru`。ARC 仅在 CPU 需要腾出空间时选择淘汰对象，不改变 GPU 淘汰策略、卸载范围或写入时机。

**四个队列。** 设 `C` 为当前 CPU 缓存池的槽位数。T1 和 T2 共用这些槽位，`p` 是 T1 的目标槽位数，初始为 0。调整 `p` 只改变后续淘汰顺序，无需重新分配内存。重置缓存时清空四个队列和请求记录，并将 `p` 归零。

| 队列 | 保存内容 | 更新规则 |
| --- | --- | --- |
| T1 | 新分配的 CPU 缓存项 | 首次写入和淘汰后重新写入都进入 T1，同时移除对应的历史标识。写入完成前不可复用或淘汰 |
| T2 | 被后续请求复用过的缓存项 | 请求结束时，将复用的 T1 项移入 T2，已在 T2 的移到最近使用端 |
| B1、B2 | 分别从 T1、T2 淘汰的标识，不含 KV 数据 | 两个队列各最多保留 `C` 条记录，超限时删除最旧标识 |

**复用按请求计。** 回载其他请求已写好的副本，或申请备份时发现其他请求已写好同一副本，都算复用。同一请求对同一对象最多计一次。[去重](#write-dedup)跳过拷贝时仍需记录这种复用。单纯查询、尚未完成的写入、同一请求重复读写自己新写的页均不计复用。请求结束时按 Token 位置从尾到头更新顺序，同一队列内前缀更靠近最近使用端。

**调整目标。** 对符合写入条件且 CPU 缺失的对象，按本批提交顺序的逆序查 B1、B2，再尝试分配槽位。同一请求对同一标识最多调整一次，分配失败后重试也不重复调整。命中历史标识时将它移到历史队列的最近端，仍需重新搬运数据。

```text
命中 B1    p = min(C, p + max(1, |B2| / |B1|))
命中 B2    p = max(0, p - max(1, |B1| / |B2|))
```

`|B1|` 和 `|B2|` 表示各队列的标识数。`p` 保留小数，仅在选择淘汰队列时向下取整。两边都未命中则保持原值。

**空间不足时的选择顺序**

1. 跳过正在传输、仍被引用或本批写入需要保护的项。vLLM 在普通项不足时才考虑有保留租约的项。FT 未配置租约时按普通项处理。
2. 当 `T1 当前项数 >= floor(p)` 时优先从 T1 选，否则优先从 T2 选。首选队列没有合格项时改查另一队列。一般从最久未使用端选取。
3. 若选中未结束请求的 T1 项，先从该请求尾部选可淘汰项。多个请求共享前缀时，先处理各分支可淘汰的后缀，再考虑共享前缀。
4. 一次需淘汰多项时，每预选一项就按预选后的 T1 数量重新判断。凑齐后统一淘汰并更新 B1、B2，数量不足则本次不淘汰。写入失败清理的项不进入淘汰历史。

例如 T1 有 2 项，T2 有 2 项，均可淘汰。`p = 2` 时优先淘汰 T1。若本次写入命中 B1 并使 `p` 增至 3，则改为优先淘汰 T2，给 T1 留出空间。

对齐基准为 vLLM `bf95372c`。队列和目标调整见 [arc.py:64](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/policies/arc.py#L64-L75)、[arc.py:116](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/policies/arc.py#L116-L122) 和 [arc.py:142](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/policies/arc.py#L142-L194)。请求去重见 [manager.py:229](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/manager.py#L229-L252) 和 [manager.py:401](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/manager.py#L401-L444)。候选筛选与批量淘汰见 [arc.py:207](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/policies/arc.py#L207-L385)。

<a id="transfer-protection"></a>

### 传输保护与完成处理

- **提交前**，从入队起保护 GPU 源数据，CPU 目标空间分配后也要保护。确认源数据就绪才能读取。入队失败时撤销本次占用和排队标记。
- **传输中**，按任务跟踪在途拷贝和完成事件。禁止回收或覆盖源数据及目标空间。即使多个对象同批提交，也要分别核对每个对象的全部区段。
- **成功**，将该对象标为 `VALID`，使 CPU 副本可被查找和复用。解除本次传输占用，保留其他请求、推理和 [PD 交接](#pd-handoff)仍需的引用。
- **失败或取消**，未完成的副本不可命中。等所有相关在途访问结束后，清理无效副本并解除传输占用，恢复为 `ABSENT`，下次满足条件时可重试。

<a id="reload-flow"></a>

## 6. KV Cache 回载全过程（CPU → GPU）

**CPU 命中后，调度器按预计首 Token 延迟（TTFT）选择全部回载、部分回载或直接重算。** 保留 GPU 已能复用的前缀，只为选中的恢复位置搬运缺少的 KV 页和快照。当前批次计算期间可以预取下一批的数据。下一批开始后，当前层就绪即可计算，后续层可继续回载。成功后保留 CPU 副本。

### 6.1 整体流程图

以下两张图描述单个实例内的回载。P、D 之间的 KV 交接见[第 7 章](#pd-handoff)。

#### 回载流程（简化版）

只有 CPU 能补充连续前缀时，才需要比较回载与重算的耗时。若两级缓存均未命中，则从头计算。

```mermaid
flowchart TD
    A["前缀匹配<br/>先查 GPU，按需查 CPU"]
    A -->|CPU 可补充前缀| B["回载决策<br/>比较回载与重算耗时"]
    B -->|全部或部分回载| C["逐层回载<br/>CPU → GPU"]
    C -->|当前层就绪| D["GPU 推理<br/>计算剩余 Token"]
    A -->|无需回载| D
    B -->|直接重算| D
```

#### 回载流程（详细版）

```mermaid
flowchart TD
    Request["新请求或抢占后重新调度"] --> GPU["匹配 GPU 前缀"]
    GPU --> Enough{"GPU 已满足复用需求？"}
    Enough -->|是| Local["沿用 GPU 上可恢复的前缀<br/>计算剩余 Token"]
    Enough -->|否| CPU["查询 CPU 有效副本<br/>检查各层所需的 KV 页和快照"]
    CPU --> Match{"能延长可恢复前缀？"}
    Match -->|否| Local
    Match -->|是| Plan["列出各层和协作 Rank 共同可恢复的位置<br/>估算当前批次计算期间能回载多少数据"]
    Plan --> Choice{"哪种方案预计最早产生首 Token？"}
    Choice -->|直接重算| Local
    Choice -->|部分或全部回载| Select["确定恢复位置和待搬运对象<br/>将重算量计入批次预算"]
    Select --> Space{"空闲及可回收空间足够？"}
    Space -->|否| Defer["暂缓准入，按需加急卸载<br/>资源可用后重新匹配"]
    Space -->|是| Reserve["复核并保护 CPU 源数据<br/>复用在途任务或分配并保护 GPU 目标"]
    Reserve -->|新增任务| Queue["每个 Rank 的回载队列<br/>按层合批，允许跨请求"]
    Queue --> Copy["DMA 或 Kernel 异步搬运<br/>记录各层完成事件"]
    Reserve -->|共享已有任务| Wait["等待当前层所需的完成事件"]
    Copy --> Wait
    Wait --> Ready{"当前层所需数据<br/>是否全部传输成功？"}
    Ready -->|是| Compute["计算当前层剩余 Token<br/>并行回载后续层"]
    Compute --> More{"还有下一层？"}
    More -->|是| Next["进入下一层"]
    Next --> Wait
    More -->|否| Done["继续推理<br/>保留 CPU 有效副本"]
    Ready -->|失败| Retry{"能安全局部重试？"}
    Retry -->|是| Fix["仅重传失败的页或快照分量<br/>更新完成事件"]
    Fix --> Wait
    Retry -->|否或重试仍失败| Cleanup["隔离无效目标，等待在途访问结束<br/>重新调度、重算或报告错误"]
```

### 6.2 回载触发条件

| 调度场景 | 处理方式 |
| --- | --- |
| 新请求，GPU 已命中全部可复用前缀 | 直接复用，无需回载 |
| GPU 部分命中，CPU 可补齐后续前缀 | 保留 GPU 前缀，评估从 CPU 补多少 |
| GPU 未命中，CPU 可从起点恢复前缀 | 比较从头计算、部分回载与全部回载 |
| 两级均未命中，或 CPU 无法延长可恢复前缀 | 从 GPU 已能恢复的位置继续计算，无可用前缀时从头计算 |
| 正常连续 Decode | 沿用当前请求在 GPU 上的 KV 和状态，无需逐 Token 回查 CPU |
| 请求被抢占后重新调度 | 重新匹配仍有效的前缀，按当前可用带宽和计算时间重新决策 |

显存紧张可能触发回收或卸载。抢占本身不保证已经备份 KV。回载由请求的复用需求触发，无需再次判断[写入范围和时机](#write-scope)。

<a id="reload-prefix"></a>

### 6.3 前缀查找

**先查 GPU，再查 CPU，最后计算缺失部分。** 沿用[前缀识别规则](#write-dedup)，只接受同一缓存池内前缀和对象类型匹配的 `VALID` 副本。`QUEUED`、`WRITING` 均不可读。匹配阶段只查索引，不拷贝数据。

例如 Full Attention 请求有 5 页输入，每页 128 个 Token，假设[回载决策](#reload-decision)选中全部可恢复的前缀。

| 页号 | GPU | CPU | 本次操作 |
| --- | --- | --- | --- |
| 1、2 | 命中 | 命中 | 直接复用 256 个 Token，不重复搬运 |
| 3、4 | 缺失 | 命中 | 回载 256 个 Token 的 KV |
| 5 | 缺失 | 缺失 | 对剩余 128 个 Token 执行 Prefill |

若第 3 页也缺失，连续前缀止于第 2 页。即使 CPU 保留第 4 页，本次也只复用前 256 个 Token，从第 3 页开始计算。

<a id="reload-boundary"></a>

### 6.4 不同注意力机制的恢复位置

| 类型 | 在候选恢复位置需要的数据 |
| --- | --- |
| Full Attention | 从起点到该位置的连续完整 KV 页 |
| SWA | 该位置的滑动窗口所需的完整 KV 页，窗口外的旧页可缺失 |
| Linear Attention | 该位置各线性层的状态快照，包含递归状态和卷积历史（如有） |
| Hybrid Attention | 模型实际包含的各类层在同一位置所需的全部数据 |

**卸载时各对象独立，恢复时各层必须对齐。** 混合模型从长到短检查完整页边界。含线性层时，只检查与页边界对齐的[快照位置](#snapshot-interval)。各层和参与同一请求的协作 Rank 都能恢复的最长前缀给出复用上限。调度器从共同可恢复的位置中选一个，各 Rank 只搬运本地 GPU 缺少的部分。没有共同恢复位置时从头计算。

例如 Full KV 可覆盖 768 个 Token，各线性层最近的完整快照在 512。若第 512 个 Token 处的其他层数据也齐全，最多恢复到 512，后面 256 个 Token 需要重算。

<a id="reload-decision"></a>

#### 6.4.1 CPU 命中后如何决定回载量

**先估算当前批次计算期间能提前回载多少 KV，再判断剩余部分继续回载还是重算更快。** FT 借鉴 [CacheSched 第 3.3 节](https://kyleshu.github.io/assets/pdf/atc26_CacheSched_paper.pdf#page=6) 的批次预取方法。该决策只用于本实例内可以执行 Prefill 的请求。

**动态回载决策流程图（简化版）**

```mermaid
flowchart TD
    A["CPU 前缀缓存命中"] --> B["估算可提前回载的 Token 数<br/>GPU 剩余计算时间 × 有效带宽 ÷ 每 Token KV 字节数"]
    B --> C{"能否全部提前回载？"}
    C -->|是| D["全部回载"]
    C -->|否| E["针对剩余 Token<br/>比较继续回载与重算耗时"]
    E --> F{"继续回载耗时 ≤ 重算耗时？"}
    F -->|是| D
    F -->|否| G["提前回载可覆盖的部分<br/>剩余 Token 重新计算"]
```

图中的“剩余 Token”指 CPU 已命中、但预计来不及在当前批次计算结束前搬完的部分。如果能提前回载的 Token 数为 0，且重算更快，就直接重算。调度器先完成估算和选择，再提交回载任务。

**第一步，估算预取量。** 为下一批选定候选请求时，按当前批次**剩余**的 GPU 计算时间估算还能搬多少数据。单个 Rank、没有其他传输占用、每个 Token 的 KV 大小固定时，计算公式为

$$
N_{\mathrm{overlap}} =
\left\lfloor \frac{T_{\mathrm{remaining}}\times BW_{\mathrm{effective}}}
{B_{\mathrm{KV/token}}} \right\rfloor
$$

| 符号 | 含义 |
| --- | --- |
| $T_{\mathrm{remaining}}$ | 从可提交预取到当前批次预计算完的剩余时间，单位为秒 |
| $BW_{\mathrm{effective}}$ | 当前搬运后端与计算并行时实测的 CPU → GPU 有效带宽，单位为字节/秒 |
| $B_{\mathrm{KV/token}}$ | 本 Rank 每个 Token 在全部相关层的 KV 字节数 |
| $N_{\mathrm{overlap}}$ | 预计可提前搬完的 Token 数，向下取整。没有当前批次时取零，仍需比较回载和重算 |

同一链路上的请求共享这段时间。先从预计可传的字节数中扣除排在前面的剩余传输量，再按调度顺序扣除已分配的预取量，余额最低为零。共享的只读传输只计一次。SWA 和快照按候选位置实际缺少的页及状态字节数计算。多个 Rank 协作时，部分回载选各 Rank 都能在剩余预算内完成的最远共同位置。

**第二步，比较可行方案。** 从 GPU 已能恢复的位置向后检查，保持前缀连续。部分回载只选完整页和所需快照都齐全的边界，不能跳过中间缺页。合并相同的候选位置。

| 方案 | 选择的恢复位置 | 后续计算 |
| --- | --- | --- |
| 直接重算 | GPU 自身可恢复的最远位置 | 重算 GPU 缺少的历史，再计算新输入 |
| 部分回载 | 预计可提前搬完的最远合法位置 | 重算未选中的历史后缀，再计算新输入 |
| 全部回载 | GPU 与 CPU 共同可恢复的最远位置 | 仅计算该位置之后的输入 |

在同一调度时点，比较各方案的**预计剩余计算时间 + 预计无法被计算覆盖的等待时间**，选择预计首 Token 最早的方案。

- 根据目标设备、模型、批量和上下文长度标定 Prefill 耗时，计入重算历史和处理新输入的时间。
- 估算排队、申请页面和逐层等数据造成的额外等待。各层以最慢的协作 Rank 就绪为准，同一段等待只计一次。已被当前批次计算或下一批逐层计算覆盖的传输时间不再累加。
- 标定数据不足时，沿用最长可恢复前缀，暂不凭固定 Token 数截断。

**当前实现的估时范围**

- C++ 在同一缓存的在途回载由零变为非零时[开始计时](../../src/hicache_store.cpp#L659)，归零后按不同物理批次的总有效字节数除以主机跨度[更新一次带宽](../../src/hicache_store.cpp#L191)。共享等待和重试不重复计费，任一批最终失败就舍弃该区间。该速率为 estimated，可能包含排队、逐层计算和主机确认延迟。持续有请求在途时，直到归零才产生新样本。
- Qwen3 进程执行器的 CUDA C++ 主机逻辑只上报[无前缀复用的完整 Prefill](../../src/distributed/qwen3_layer.cu#L420)。C++ [过滤单 Token 及无效耗时](../../src/hicache_store.cpp#L743)。独立的 128 Token 输入仍可参与标定，命中后只剩 128 Token 的后缀不参与。原有 CUDA C++ 传输流、事件和逐层等候顺序保持不变。
- Qwen3.5 专用调度器使用 C++ [筛选整批无复用的文本预填充](../../src/models/qwen3_5.cpp#L17862)，仅在整批返回有效 Token 后[上报一次实际计算量与耗时](../../src/models/qwen3_5.cpp#L18360)。不计入草稿验证、单 Token、已复用的后缀或多模态批次。CUDA C++ 搬运与模型计算保持原有执行顺序。Python 测试读取调度和回载计数，不参与实际决策。
- 两种速率分别积累 [5 个有效样本](../../src/hicache_store.cpp#L752) 后参与决策，后续各按旧值 80%、新值 20% 平滑。大量命中且缺少完整 Prefill 时可能持续选择最长前缀。C++ [分页决策计数](../../src/hicache_paged.cpp#L184)将成本比较 `calibrated_choices` 和缺少标定 `fallback_choices` 分开，强制对照不计入两者。以上按本地候选统计，实际复用量以协商和发布后的计数为准。
- Python [服务](../../tools/weaveinfer/process_tp.py#L338)和[端到端测试](../../test/distributed/run_hicache_e2e.py#L29)共用[逻辑计数规则](../../tools/weaveinfer/hicache.py#L184)。普通 TP 按 Rank 0 统计逻辑 Token、方案及估时与回退次数，独立 Attention 副本逐个累计。物理传输字节和标定样本逐分片统计。核对多卡一致性时还需分别查看各 Rank 的原始值。
- [Qwen3 串行入口](../../src/distributed/qwen3_layer.cu#L377)没有提供上一批剩余计算量。等大 Full KV 页在此路径上通常只能比较全量和重算。Python 测试入口编排三种决策，C++ 用构造的计算成本和真实设备页验证[恢复边界](TEST_SCENARIOS.md#reload-decision)，模型端到端性能另测。

**示例。** 假设 CPU 能额外补齐 8192 个历史 Token，每页 128 个 Token，当前批次还要算 30 ms，有效带宽为 25 GiB/s，每个 Token 占 128 KiB。预计可提前搬完 768 MiB，即 6144 个 Token（48 页）。全部回载需 40 ms。假设余下 10 ms 都会阻塞计算，且直接重算全部历史更慢。

| 重算最后 2048 个 Token 增加的时间 | 选择 | 原因 |
| --- | --- | --- |
| 6 ms | 回载前 6144 个，重算后 2048 个 | 重算比等待少用 4 ms |
| 15 ms | 回载全部 8192 个 | 等待比重算少用 5 ms |

以上为示例，实际等待还受[逐层重叠](#reload-sync)影响。三种方案都保留原有前缀复用和末尾 Token 计算约束。选定后只为需要搬运的对象申请回载目标，重算部分按正常 Prefill 分配空间。调度器须将重算量计入批次计算预算，准入或批次变化时重新核对计划。验证方法见[回载策略测试场景](TEST_SCENARIOS.md#reload-decision)。

<a id="reload-space"></a>

### 6.5 GPU 空间管理

1. 保护已命中的 GPU 页，核对能共享的在途目标，计算本次还需分配的 GPU 页和状态空间。
2. 空间不足时，沿用 GPU 页管理器回收可释放的页。若所需页正在等待卸载，按[卸载队列优先级](#offload-queue)加急原任务。
3. 仍无法满足本次分配时，撤销本次临时预留，暂缓请求准入。资源可用后重新匹配，避免使用已被淘汰的副本。
4. 提交前复核 CPU 副本并取得保护引用，分配并保护 GPU 目标空间。若副本已失效或入队失败，撤销本次未提交的预留，重新调度。已提交的任务仍按[传输保护规则](#reload-protection)处理。

**追加写入前先确定本批物理页。** [CPU](../../src/devices/cpu/cpudevice.cpp#L11358)与 [CUDA 后端](../../src/devices/cuda/cudadevice.cpp#L9728)的 C++ 参数生成都调用[同一选页逻辑](../../src/fastllm.cpp#L6057)。先从空闲池取页，不足时按[正式分配规则](../../src/fastllm.cpp#L6028)模拟逐个移除无引用叶子。若子节点已全部预选，父节点才可成为后续候选。最近使用次序相同时按页号升序选择。预选不提前修改索引、淘汰计数或引用，覆盖之前先兑现旧页传输保护。CUDA C++ 按提交的页号和偏移写入设备 KV。单调度线程保证这次追加与正式领页之间没有其他分配者。Python 仅汇总页号、偏移和推理结果。

<a id="reload-queue"></a>

### 6.6 统一回载队列

每个 Rank 独立维护一条有界回载队列，与卸载队列分开。队列统一管理 KV 页和快照的分层搬运任务，只保存描述和引用。优先提交即将计算的层，同层就绪任务按入队顺序提交（FIFO）。队列满时先提交已就绪的任务，再接收后续任务。

| 建议字段 | 用途 |
| --- | --- |
| `task_id`、`request_id` | 关联任务和发起请求，共享时另记依赖该任务的请求及其引用 |
| `cache_key`、`type`、`layer_id` | 标识前缀、KV 页或快照，以及本次搬运的模型层 |
| `src`、`dst`、`size` | 记录各区段的 CPU 源地址、GPU 目标地址和字节数 |
| `completion_event` | 跟踪本次提交的完成事件，重试时更新，避免误用旧结果 |

同一前缀、同一层、同一对象且 GPU 目标可共享时，后续请求引用原任务并等待同一结果。检查和登记任务须原子完成。只读 KV 可以共享，恢复后会被请求修改的线性状态须使用各自的运行空间。

<a id="reload-batch"></a>

### 6.7 自动合批传输

下一批请求确定恢复位置并取得受保护的目标空间后，即可在当前批次计算期间提交预取。当前批次仍依赖的回载任务优先。没有提前预取机会时，在本批前向计算前提交。框架按层组批，允许跨请求，不等下一轮凑批。开始前向计算时复用已完成或在途的预取，批次变更或取消时按[传输保护规则](#reload-protection)处理。

| 步骤 | 处理规则 |
| --- | --- |
| 组批 | 同一 Rank、设备、层、传输方向和搬运后端，且布局兼容的任务可合批 |
| 合并区段 | CPU 源地址和 GPU 目标地址都按相同顺序连续时合并。任一端不连续就保留独立区段 |
| 提交 | 达到内部任务数或字节数上限时拆批，单项和未满尾批也在本轮提交。上限由目标 GPU 实测确定 |
| 跟踪 | 保留每个请求依赖的页、快照分量及其区段映射。同一层分多批时，全部所需区段成功后才允许该层读取 |

### 6.8 数据搬运方式

沿用 [`--hicache-io-backend`](#io-backend) 和 [`layer_first` 布局](#mem-layout)。`direct` 使用异步 DMA 拷贝，`kernel` 由 GPU 线程按映射搬运。默认 `auto` 根据 GPU 对锁页内存的访问能力、算子可用性、数据块大小、对齐和任务数量选择。显式指定的后端不可用时报告原因。

<a id="reload-sync"></a>

### 6.9 逐层同步与计算重叠

**计算流在读取某层 KV 或状态前，只等待该层所需的回载完成事件。** 回载流可以提前搬运后续层。下图展示 4 层的依赖关系。从第 2 层起，计算需要同时满足两个条件，即上一层已算完、本层缓存已就绪。

```mermaid
flowchart TD
    L1["回载第 1 层"] --> L2["回载第 2 层"]
    L1 --> C1["计算第 1 层"]
    L2 --> L3["回载第 3 层"]
    L2 --> C2["计算第 2 层"]
    C1 --> C2
    L3 --> L4["回载第 4 层"]
    L3 --> C3["计算第 3 层"]
    C2 --> C3
    L4 --> C4["计算第 4 层"]
    C3 --> C4
    C4 --> Finish["本轮前向计算完成"]
```

假设各层回载与计算耗时相近，理想情况下两条流可按下表推进。

| 阶段 | 回载流 | 计算流 |
| --- | --- | --- |
| 1 | 回载第 1 层 | 等待第 1 层 |
| 2 | 回载第 2 层 | 计算第 1 层 |
| 3 | 回载第 3 层 | 计算第 2 层 |
| 4 | 回载第 4 层 | 计算第 3 层 |
| 5 | 回载完成 | 计算第 4 层 |

若第 1 层算完时第 2 层仍未就绪，计算流在读取第 2 层前等待。实际重叠程度和首 Token 延迟收益需在目标 GPU 上验证。

<a id="reload-protection"></a>

### 6.10 回载保护与异常处理

| 阶段 | 处理方式 |
| --- | --- |
| 回载前及传输中 | 保护 CPU 源、GPU 目标和已复用的 GPU 页，禁止提前淘汰、回收或覆盖 |
| 单层完成 | 依赖该任务的请求可读取本层已就绪数据。其他层仍待传输时，不得将整个对象发布为 GPU 前缀命中 |
| 对象全部完成 | 所需层和区段均成功后，发布完整的只读 GPU 缓存对象，解除传输占用。请求私有的运行状态不参与共享。保留计算和共享引用，CPU 副本仍为 `VALID`，后续按 [LRU 或 ARC](#eviction-policy) 淘汰 |
| 单层回载失败 | 阻止依赖失败数据的计算继续。可安全重试时，仅重传失败的页或快照分量 |
| 请求取消 | 解除该请求的依赖，保留其他请求仍需的共享任务。所有相关在途读写结束后，才可回收无人使用的空间 |

**普通进程 Dense TP 的提前取消**

| 模块 | 实现语言 | 职责 |
| --- | --- | --- |
| 常驻客户端 | Python | 等待结果时检查外部取消事件。事件尚未转发时每次等待最多 1 ms，按请求 ID 发出一次数据报 |
| 生成协调器和进程组 | C++ | 在等待 Prefill 回复时同时监听取消通道。丢弃过期请求 ID，给全组发送带本次会话和命令序号的取消帧 |
| worker 和分页回载 | C++ | 提交每个物理批次前检查控制连接，收到匹配帧后停止发起新批次。已有任务保留源槽位和目标页，等待完成并传播错误 |
| 前缀协商 | CUDA C++、NCCL | 同时求全组最短可复用前缀和最短 GPU 前缀。只要有一张卡需要 CPU 回载，所有 Rank 均在绑定目标前表决一次是否继续 |
| 复验 | Python、C++ | Python 通过常驻会话发送取消并比对输出。独立 C++ 观测副本只记录引用并等待控制连接可读，控制帧由正式 worker 逻辑消费 |

任一 Rank 在表决前观察到取消，全组均放弃本次恢复。排空未确认的访问后解除临时引用，
跳过绑定、发布和模型计算。协调器只接受全组一致的回复，结束请求后仍可使用原会话。
实际完成的搬运计入物理批次与字节，放弃的前缀不计入复用 Token。普通 TP 的
`cancelled_reloads` 每请求只计一次。

全组已经决定进入计算后到达的取消会在采样边界处理。迟到帧不得影响下一条请求。
客户端发出信号、worker 观察到信号和 GPU 搬运完成是三个不同的时点。
这里的批次检查适用于普通 Dense 常驻会话，PD 预留页和 Attention DP/EP 保留各自的执行流程。

**局部重试示例。** 第 1、2 层已算完，第 3 层有一页拷贝失败，第 4 层已回载。此时第 3 层不能读取失败页，第 4 层仍须等待第 3 层输出。

1. 若能定位失败页、CPU 源仍有效、原拷贝已停止访问目标且执行环境可继续，保留前两层结果和其他成功页，只重传第 3 层失败页。多个请求共享同一任务时只重试一份。
2. 重新记录完成事件。该页全部区段成功后，从第 3 层继续计算，无需重算前两层或重传第 4 层。
3. 无法安全局部重试或重试仍失败时，隔离无效目标，丢弃本次受影响的中间结果。等相关在途访问结束后清理。执行环境可用时，从最近仍可完整恢复的前缀重新调度或重算，避开本次失败的回载路径。设备错误导致无法继续时，向上报告失败。

### 6.11 第一阶段设计汇总

| 设计项 | 第一阶段方案 |
| --- | --- |
| 触发与范围 | 新请求或抢占后重新匹配，保留 GPU 已命中的前缀 |
| [回载量选择](#reload-decision) | 用当前批次剩余计算时间估算预取量，按预计 TTFT 选择全部回载、部分回载或直接重算 |
| 对象与位置 | 完整 KV 页、窗口所需页和状态快照，混合模型取共同恢复位置 |
| 调度与传输 | 每 Rank 独立有界队列，按计算层优先，同层 FIFO，兼容任务跨请求合批 |
| 搬运与同步 | `auto` / `direct` / `kernel`，异步搬运、逐层同步，保留 CPU 副本 |
| 失败与取消 | 优先安全地局部重试，保护共享任务，在途访问结束后清理 |
| 参数 | 框架自动决定回载量，第一阶段不新增回载专属参数 |

<a id="pd-handoff"></a>

## 7. PD 分离场景

**跨实例传输指 P 服务和 D 服务之间传递 KV。** 即使两个服务运行在同一台机器上，它们仍是两个实例。每个实例内部的 GPU ↔ CPU 卸载和回载属于本地操作。

| 数据方向 | 用途 |
| --- | --- |
| P 或 D 内部的 GPU ↔ CPU | 本实例卸载或回载 KV，数据留在本实例 |
| P → D | P 将本轮 Prefill 已就绪的 Prompt KV 交给 D，供 D 生成回答 |
| 上一轮 D → 本轮 P | 可选的多轮回传。同一会话的下一轮到来时，P 优先复用本地前缀，再按需从上一轮 D 拉取仍有效的历史 KV |

### 已有的多轮回传参数

| 参数 | 默认值 | 配置位置与作用 |
| --- | --- | --- |
| `--pd-return-kv` | `false` | Router、P、D 三端均需指定，开启 D → P 历史 KV 回传 |
| `--pd-retention` | 480 秒 | 在 D 端设置历史 KV 的保留时间 |

关闭多轮回传仍保留本轮 P → D 交接。开启本地分层缓存也不会自动开启多轮回传。现有配置见 [RUNNING.md:110](../pd_disaggregation/RUNNING.md#L110)、[cli.py:23–24](../../tools/weaveinfer/pd/cli.py#L23-L24) 和 [cli.py:52](../../tools/weaveinfer/pd/cli.py#L52)。

### P、D 配置与缓存交接设计

| 编号 | 功能 | 设计 |
| --- | --- | --- |
| [KV-06](../../project/TODO.md#kv-06) | P、D 独立配置 | 复用同一套分层缓存参数，可仅 P 开启、仅 D 开启、两端都开启或都关闭 |
| [KV-06A](../../project/TODO.md#kv-06a) | D 命中前缀免重复传输 | 在 [PD-36](../../project/TODO.md#pd-36) 基础上，D 复用本地 GPU 页并从本地 CPU 回载有效前缀。push 和 pull 均只传缺失部分，所需 KV 全部就绪后才开始生成 |
| [KV-06B](../../project/TODO.md#kv-06b) | 传输保护 | P → D 交接和本地回载期间保护源页、目标页及复用页。即使请求取消或传输失败，也要等对应的在途访问结束后才能解除保护 |

例如 D 需要 5 页 Prompt KV。第 1、2 页已在 D 的 GPU 上，第 3、4 页可从 D 的 CPU 回载，只有第 5 页需要从 P 接收。此时 **D 本地回载 2 页，P → D 跨实例传输 1 页**。

<a id="metrics"></a>

## 8. 可观测性

**服务指标默认关闭，显式指定 [`--enable-metrics`](../../project/TODO.md#obs-05) 后开启。** 关闭时，跳过只用于监控的计时、计数和汇总，保留调度、选择性写入及淘汰策略所需的状态。

| 采集方 | 指标 | 采集条件 |
| --- | --- | --- |
| FT 分层缓存 | GPU → CPU 卸载字节数、CPU → GPU 回载字节数 | 同时开启分层缓存和服务指标 |
| [FT 缓存监控](../../project/TODO.md#obs-03) | CPU KV 使用率、CPU 命中率、从 CPU 复用的 Token 数 | 同时开启分层缓存和服务指标 |
| [FT 推理服务](../../project/TODO.md#obs-01) | 首 Token 延迟（TTFT）、相邻 Token 间隔（ITL）、输出吞吐量 | 开启服务指标 |
| [FT 调度器](../../project/TODO.md#obs-04) | 排队时间、并发请求数、抢占次数 | 开启服务指标 |
| [外部 GPU 监控](../../project/TODO.md#obs-02) | GPU 利用率、整卡显存占用 | 独立运行 nvidia-smi 或 DCGM |
| 外部硬件分析 | 实际显存带宽 | 按需使用 Nsight Compute，估算值标为 `estimated` |

GPU 硬件采集独立于两个开关。比较写入策略时，使用相同请求序列，同时核对双向传输量、CPU 复用 Token 数和 TTFT。命中率需注明统计对象和分母，避免把 GPU 与 CPU 的合计命中率当作 CPU 命中率。

<a id="launch-example"></a>

## 9. 启动命令示例

**以下示例用于服务器构建后的功能验证。** 示例使用仓库现行入口 `weaveinfer server`，见 [setup.py:61](../../tools/scripts/setup.py#L61) 和 [cli.py:88–89](../../tools/weaveinfer/cli.py#L88-L89)。

```bash
weaveinfer server /path/to/model \
    --enable-hierarchical-cache \
    --enable-metrics \
    --hicache-host-memory-fraction 0.8 \
    --hicache-host-memory-mode cache \
    --hicache-write-scope prompt \
    --hicache-write-policy write_through \
    --hicache-eviction-policy lru \
    --hicache-io-backend auto \
    --hicache-mem-layout layer_first \
    --prefix-cache-snapshot-interval-tokens 256 \
    --page_size 128
```

本例为混合模型设置每页 128 个 Token，快照间隔为 256 个 Token，并指定指标开关。快照需要模型支持且已启用前缀缓存。只需分层缓存时，省略 `--enable-metrics` 这一行。

<details>
<summary>设计依据与参考实现</summary>

vLLM 在 H100 上采用的参考条件是单块小于 28 KiB、大小按 8 字节对齐、每批至少 16 个拷贝任务。参考 [cuda.py:29–38](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L29-L38)、[cuda.py:78–88](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L78-L88) 和 [cuda.py:174–196](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L174-L196)。

- vLLM 的 `eviction_policy` 默认值见 [spec.py:242](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/spec.py#L242)，内置策略见 [factory.py:85–91](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/policies/factory.py#L85-L91)。
- vLLM 的 `offload_prompt_only` 默认值见 [base.py:880–886](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/base.py#L880-L886)，完整块和 Prompt 边界判断见 [state.py:416–446](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py#L416-L446)。
- [SGLang HiCache 设计说明](https://docs.sglang.io/docs/advanced_features/hicache_design)及参数定义 [memory.py:109–165](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/fields/memory.py#L109-L165)。
- SGLang 固定预留 10 GiB 的定义见 [base.py:47](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/pool_host/base.py#L47)，扣除预留与按本机 Rank 分摊见 [base.py:236–257](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/pool_host/base.py#L236-L257)。
- 自动分配条件见 [hicache_hook.py:167–176](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/hicache_hook.py#L167-L176)，CPU 布局见 [mha.py:405–418](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/pool_host/mha.py#L405-L418)。
- SGLang 按缓存树节点计数。阈值见 [unified_radix_cache.py:766–772](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_radix_cache.py#L766-L772)，计数与淘汰见 [unified_tree_core.py:1285–1303](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1285-L1303) 和 [unified_tree_core.py:2118–2133](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L2118-L2133)。

</details>
