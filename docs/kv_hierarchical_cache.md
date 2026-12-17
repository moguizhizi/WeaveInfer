# FT KV 分层缓存功能清单

**第一阶段规划 GPU 显存（L1）↔ 本机 CPU 内存（L2）两级缓存。** 设计借鉴 SGLang 和 vLLM。GPU 淘汰前缀后，后续请求可以从 CPU 回载仍然有效的 KV，减少重复 Prefill 计算。

**分层缓存仍处于设计阶段。** 第 1 节中的 `--page_size` 和按页设置快照间隔的参数已有，其余参数尚未接入。第 5 节另列已有的 PD 多轮回传参数。实现与验收进度见[分层缓存主表](../project/TODO.md#通用-kv-与实例路由)和[可观测性主表](../project/TODO.md#推理服务可观测性与性能监控)。

<a id="cli"></a>

## 1. 命令行参数

| 编号 | 参数 | 默认值 | 功能 |
| --- | --- | --- | --- |
| [KV-03](../project/TODO.md#kv-03) | `--enable-hierarchical-cache` | `false` | 分层缓存总开关，别名 `--enable-hicache` |
| [KV-04](../project/TODO.md#kv-04) | [`--hicache-host-memory-fraction`](#capacity) | `0.8` | 自动分配时，先预留 10 GiB，再按剩余可用内存的比例限制本机合计预算，范围为 `(0, 1]` |
| [KV-08](../project/TODO.md#kv-08) | [`--hicache-host-memory-mode`](#host-memory-mode) | `cache` | 第一阶段仅支持在 CPU 保留可复用副本 |
| [KV-14](../project/TODO.md#kv-14) | [`--prefix-cache-snapshot-interval-tokens`](#snapshot-interval) | 省略时沿用页数配置 | 每处理多少个 Token 生成一次线性注意力状态快照 |
| 已有 | [`--prefix-cache-snapshot-interval-pages`](#snapshot-interval) | Qwen3.5 CUDA 默认 16 页 | 按页设置间隔，与 Token 参数互斥 |
| [KV-10](../project/TODO.md#kv-10) | [`--hicache-write-scope`](#write-scope) | `prompt` | 选择允许卸载的 KV 页和快照，可选 `prompt`、`all` |
| [KV-05](../project/TODO.md#kv-05) | [`--hicache-write-policy`](#write-policy) | `write_through` | 决定符合范围的 KV 页和快照何时进入卸载队列 |
| [KV-12](../project/TODO.md#kv-12) | [`--hicache-eviction-policy`](#eviction-policy) | `lru` | CPU 空间不足时选择淘汰对象，可选 `lru`、`arc` |
| [KV-07](../project/TODO.md#kv-07) | [`--hicache-io-backend`](#io-backend) | `auto` | 选择 GPU ↔ CPU 搬运方式，可选 `auto`、`direct`、`kernel` |
| [KV-11](../project/TODO.md#kv-11) | [`--hicache-mem-layout`](#mem-layout) | `layer_first` | CPU 缓存布局，第一阶段仅支持按层组织、层内分页 |
| 已有 | [`--page_size`](#page-size) | `-1`（自动） | 每页 Token 数，卸载复用现有分页粒度 |
| [OBS-05](../project/TODO.md#obs-05) | [`--enable-metrics`](#metrics) | `false` | 独立开启服务指标采集 |

分层缓存和指标采集是两个独立开关，默认都关闭，使用时无需附加参数值。省略分层缓存总开关时，保留现有 KV 缓存行为。单独指定 `--hicache-*` 子参数不会开启分层缓存。

<a id="snapshot-interval"></a>

### 线性注意力快照间隔（已确认设计）

**快照生成和卸载独立控制。** 快照间隔决定在哪些位置保留状态，[写入范围](#write-scope)筛选允许卸载的对象，[写入策略](#write-policy)决定何时入队。框架[自动合并任务](#batch-transfer)，由[传输后端](#io-backend)执行拷贝。单独指定间隔不会启用前缀缓存或分层缓存。

- 显式指定 `--prefix-cache-snapshot-interval-tokens N` 时，`N` 为正整数。按请求中已计算的前缀长度，在 `N`、`2N`、`3N` 等位置保存各线性层的状态。Prefill 分块、切换到 Decode 或从前缀恢复时不重新计数。跨过多个边界时须在对应位置取到真实状态，不能用末尾状态补写。
- 混合模型需要与普通 KV 页共同恢复，`N` 必须是实际页长的整数倍，否则启动报错。纯线性模型无需对齐普通 KV 页。普通 KV 页大小和满页规则保持不变。
- 两个间隔参数在命令行同时指定时报错。显式 Token 参数优先于页数环境变量。省略 Token 参数时沿用原页数配置和模型的首次快照规则。现有入口见 [util.py:542](../tools/weaveinfer/util.py#L542)，Qwen3.5 CUDA 默认间隔及首次例外见 [qwen3_5.cpp:3658](../src/models/qwen3_5.cpp#L3658) 和 [qwen3_5.cpp:7033](../src/models/qwen3_5.cpp#L7033)。

例如 `N=256`，Prompt 600 个 Token，之后再计算 200 个 Decode Token。生成快照的位置为 256、512、768。`prompt` 只允许前两份进入卸载策略判断，`all` 允许三份。切换范围不改变快照生成位置。

<a id="write-scope"></a>

## 2. 卸载范围

[`--hicache-write-scope`](../project/TODO.md#kv-10) 决定哪些 KV 页和快照可以写入 CPU。快照按对应的前缀长度判断，`prompt` 只允许长度不超过本轮输入长度的快照，`all` 也允许 Decode 快照。三种写入策略都遵守范围限制。

| FT 参数值 | 对应 vLLM 的 `offload_prompt_only` | 可写入 CPU 的完整 KV 页 |
| --- | --- | --- |
| `prompt`（默认） | `true` | 整页都在本轮 Prompt 范围内。历史回答若作为本轮输入，也属于 Prompt |
| `all` | `false` | 包括本轮 Decode 生成的 KV，也允许跨越 Prompt 和 Decode 边界的完整页 |

例如每页 16 个 Token，输入 24 个 Token，再计算 8 个 Decode Token 的 KV。第一页全是输入，第二页包含 8 个输入和 8 个生成 Token。`prompt` 只允许备份第一页，`all` 允许备份两页。实际是否写入仍取决于写入策略和已有副本。

<a id="write-policy"></a>

## 3. 卸载策略

**开启分层缓存后，默认采用直写（`write_through`）。** 省略写入策略与显式指定 `--hicache-write-policy write_through` 等效。直写完成后，GPU 上的 KV 仍可继续使用。写回则把备份推迟到 GPU 需要回收该页时。

| 参数值 | 什么时候写入 CPU | 对推理的影响 |
| --- | --- | --- |
| `write_through`（直写，默认） | 首次缓存符合写入范围的完整 KV 页时就提交备份 | 首次使用后即可留下 CPU 副本，一次性前缀也占用传输带宽 |
| `write_through_selective`（选择性直写） | 建议同一前缀首次缓存计 1，另一个请求复用时计 2，达到 2 再提交备份 | 减少一次性写入。若第二次使用前 GPU 已淘汰该前缀，CPU 也没有副本 |
| `write_back`（写回） | GPU 选中要淘汰的 KV 且 CPU 尚无有效副本时才提交备份 | 留在 GPU 的 KV 不必提前传输，回收显存时可能需要等拷贝完成 |

**状态快照也按上表判断入队时机。** 现有 Qwen3.5 在复制快照时转到 CPU，见 [qwen3_5.cpp:3750](../src/models/qwen3_5.cpp#L3750)。新分层路径先在 GPU 保留独立快照，包含恢复所需的递归状态和卷积历史（如有）。直写在首次符合条件时入队，选择性直写在复用达标时入队，写回在快照被选中淘汰时入队。

等待期间要计入 GPU 占用，不能引用下一步会覆盖的运行状态。旧路径和新队列不得重复备份同一份快照。混合模型只能从普通 KV 和各层快照都能恢复的同一前缀继续计算。

<details>
<summary>同一个前缀在三种策略下的表现</summary>

假设三个请求有相同的完整前缀，第二个请求抵达时该前缀还在 GPU。CPU 容量充足，每次传输都在下一事件前完成。

| 事件 | 直写 | 选择性直写 | 写回 |
| --- | --- | --- | --- |
| 请求 1 首次缓存前缀 | 写入 CPU | 只计数 | 留在 GPU |
| 请求 2 复用该前缀 | 已有副本 | 写入 CPU | 留在 GPU |
| GPU 淘汰该前缀 | 释放 GPU 页 | 释放 GPU 页 | 先写入 CPU，再释放 GPU 页 |
| 请求 3 再次命中，CPU 副本仍有效 | 从 CPU 加载 | 从 CPU 加载 | 从 CPU 加载 |

如果跳过请求 2，选择性直写会在 GPU 淘汰时直接丢弃该前缀，下一次使用需要重算。写回仍会尝试备份，即使前缀只用过一次。

</details>

<a id="hybrid-offload"></a>

### Hybrid Attention 卸载流程（GPU → CPU）

混合模型按实际层类型生成卸载任务。Full 和 SWA 都按完整 KV 页卸载，SWA 沿用模型已有的滑动窗口逻辑确定所需页。Linear 按[快照间隔](#snapshot-interval)保存状态。

```mermaid
flowchart TD
    Hybrid["Hybrid Attention"] --> Full["Full Attention"]
    Hybrid --> SWA["SWA"]
    Hybrid --> Linear["Linear Attention"]

    Full --> Pages["完整 KV Page"]
    SWA --> Window["窗口所需 KV Page"]
    Linear --> Snapshot["状态快照"]

    Pages --> Policy["统一卸载范围及策略判断"]
    Window --> Policy
    Snapshot --> Policy

    Policy --> Queue["统一卸载队列"]
    Queue --> Batch["自动合批传输"]
    Batch --> CPU["CPU Cache"]
```

各页和快照独立判断[卸载范围](#write-scope)和[写入时机](#write-policy)，符合条件就进入同一 Rank 的卸载队列，无需等待其他分支。每轮 Forward 后，框架[自动合批](#batch-transfer)，由 [DMA 或 Kernel](#io-backend) 异步传输。每个对象的全部拷贝完成并成功后，其 CPU 副本才可用。

<a id="io-backend"></a>

## 4. 数据搬运方式

`--hicache-write-policy` 决定何时写入 CPU。`--hicache-io-backend` 决定写入和回载时如何搬运 KV。例如选择 `write_back` 和 `direct` 时，GPU 淘汰需要备份的页才发起写回，写回和后续回载都走 DMA 拷贝路径。

| 参数值 | 卸载（GPU → CPU） | 回载（CPU → GPU） |
| --- | --- | --- |
| `auto`（默认） | 使用 DMA | 按主机内存条件、数据块大小、对齐和批量选择 DMA 或 GPU 搬运算子 |
| `direct` | 强制使用 DMA 拷贝路径 | 强制使用 DMA 拷贝路径 |
| `kernel` | 强制由 GPU 线程执行搬运算子 | 强制由 GPU 线程执行搬运算子 |

`auto` 回载时，只有 GPU 能直接访问锁页主机内存、搬运算子可用、数据块较小且对齐、同批拷贝任务足够多时，才选择 `kernel`。其余情况走 `direct`。显式指定的后端不可用时，应报告原因，避免静默切换。FT 的切换阈值由目标 GPU 实测确定。

## 5. 内存管理

| 功能 | 第一阶段设计 |
| --- | --- |
| CPU 容量 | 自动分配，同一实例在本机只扣除一次 10 GiB 系统预留，所有本地 Rank 共用预算上限 |
| 缓存模式与布局 | 仅支持 `cache` 和 `layer_first`，DMA 与 Kernel 共用布局 |
| 卸载粒度 | 普通 KV 按完整 GPU Page 卸载，线性注意力按完整快照卸载 |
| 批量传输 | [自动合并兼容的卸载任务](#batch-transfer)，各页和快照独立管理 |
| 重复写入 | CPU 已有有效副本或相同对象已排队、正在传输时，跳过重复写入 |
| 前缀查找 | 先复用 GPU 命中的前缀，再查 CPU 上连续匹配的后续页，剩余部分重新计算 |
| 传输保护 | 从入队起保护源页或快照，分配后保护目标空间。所有相关拷贝成功后才能发布该对象，失败或取消时等在途访问结束再释放 |
| CPU 淘汰 | CPU 空间不足时按 `lru` 或 `arc` 选择可淘汰的副本，GPU 仍沿用原有策略 |

<a id="eviction-policy"></a>

### CPU KV 缓存淘汰策略

[`--hicache-eviction-policy`](../project/TODO.md#kv-12) 的取值和默认值对齐 vLLM 的内置淘汰策略。传输中的页不参与淘汰。

| 参数值 | 如何选择淘汰对象 |
| --- | --- |
| `lru`（默认） | 优先淘汰最久未访问的 CPU 副本 |
| `arc` | 记录已淘汰页的标识，根据这些页再次被访问的情况，动态调整最近访问和反复访问两类页的目标容量 |

例如同时指定 `--hicache-write-policy write_back` 和 `--hicache-eviction-policy lru`。GPU 淘汰一页时若需要写回，且 CPU 缓存已满，就先从可淘汰的 CPU 副本中选出最久未访问的一页，为写回腾出空间。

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

**同机多实例要分别核算。** 上表的 4 个 Rank 属于同一个实例。若同机独立启动 P、D 两个实例，两者都读到预留前可用内存 100 GiB，且都按默认比例计算，各自的预算上限就是 72 GiB，合计 144 GiB，可能超分。若手动将两端的比例各设为 `0.4`，在相同条件下各自上限为 36 GiB。该配置仅作示例，跨实例预算协调方案仍待讨论。

<a id="host-memory-mode"></a>

### 主机内存模式

**第一阶段只支持 [`cache`](../project/TODO.md#kv-08)。** 开启分层缓存后，省略此参数与显式指定 `--hicache-host-memory-mode cache` 等效。CPU 内存作为二级缓存，GPU 淘汰前缀后仍可从 CPU 回载有效副本，无需硬盘或其他存储后端。此阶段指定 `buffer_only` 时，启动应报错并提示该模式需要 L3 支持。

**接入 L3 后再支持 [`buffer_only`](../project/TODO.md#kv-09)。** KV 在 GPU 与 L3 之间传输时，CPU 内存只做临时中转。传输完成后即可复用缓冲区，后续请求在 GPU 未命中时从 L3 查找。L3 可使用文件存储或分布式内存池，具体后端另行选型。

<a id="page-size"></a>

### 分页与批量传输

`--page_size` 的单位是 Token。省略时，`multicuda` 默认每页 16 个 Token，可由环境配置调整。其他设备沿用后端设置，通用 C++ 页长初始值为 128。参数定义见 [util.py:539](../tools/weaveinfer/util.py#L539)，默认值处理见 [util.py:309–317](../tools/weaveinfer/util.py#L309-L317)、[util.py:1093–1095](../tools/weaveinfer/util.py#L1093-L1095) 和 [fastllm.cpp:308](../src/fastllm.cpp#L308)。

例如指定 `--page_size 128`，300 个 Prompt Token 占两页完整 KV 和一页 44 个 Token 的尾页。若前两页都满足写入条件，可以一起提交，尾页暂留 GPU。第一阶段不新增卸载块大小或每批页数参数。

<a id="batch-transfer"></a>

#### 自动合并卸载任务（已确认设计）

**第一阶段由框架自动合批，不增加命令行参数。** 一个调度周期通常对应一个 Batch 的一次前向计算（Forward）。每轮 Forward 后，更新 KV 页和快照，再由各 Rank 将本轮已就绪的卸载任务异步提交。

- 按设备、传输方向和后端合并兼容任务，允许跨请求。源和目标地址都连续且布局兼容时可合成一次拷贝，离散区段可以同批分段搬运。
- 队列为空时跳过，只有一项也在本轮提交，不跨轮等待凑批。达到内部批量上限或回收显存前可提前提交。
- 提交后继续调度。每个对象的拷贝成功完成后，才能使用对应的 CPU 副本。

例如同一步两个请求各有一份快照，同时有 4 个 KV 页待卸载。条件兼容时可一次提交 6 个对象，各自保留前缀标识和完成状态。合批可以减少提交次数，传输字节总量不变。增大间隔能减少周期快照数量，但可恢复的位置也会减少。

<a id="mem-layout"></a>

### CPU KV 缓存布局

FT 的 [`--hicache-mem-layout`](../project/TODO.md#kv-11) 默认且仅支持 `layer_first`。省略参数与显式指定 `--hicache-mem-layout layer_first` 等效。传入 `page_first`、`page_first_direct` 或其他值时，启动应报错并提示唯一可用值。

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

### 前缀查找与回载

例如请求的前缀有 5 个完整页，GPU 命中第 1、2 页，CPU 还保留第 3、4 页，第 5 页两级均未命中。

1. 直接复用 GPU 上的第 1、2 页。
2. 为第 3、4 页分配 GPU 目标页，从 CPU 回载。拷贝成功后，计算才能读取这两页。
3. 对第 5 页执行 Prefill。若满足卸载条件，写入 CPU 成功后才把新副本标为可用。

<a id="pd-handoff"></a>

### PD 分离时的 KV 交接

**跨实例传输指 P 服务和 D 服务之间传递 KV。** 即使两个服务运行在同一台机器上，它们仍是两个实例。每个实例内部的 GPU ↔ CPU 卸载和回载属于本地操作。

| 数据方向 | 用途 |
| --- | --- |
| P 或 D 内部的 GPU ↔ CPU | 本实例卸载或回载 KV，数据留在本实例 |
| P → D | P 将本轮 Prefill 已就绪的 Prompt KV 交给 D，供 D 生成回答 |
| 上一轮 D → 本轮 P | 可选的多轮回传。同一会话的下一轮到来时，P 优先复用本地前缀，再按需从上一轮 D 拉取仍有效的历史 KV |

#### 已有的多轮回传参数

| 参数 | 默认值 | 配置位置与作用 |
| --- | --- | --- |
| `--pd-return-kv` | `false` | Router、P、D 三端均需指定，开启 D → P 历史 KV 回传 |
| `--pd-retention` | 480 秒 | 在 D 端设置历史 KV 的保留时间 |

关闭多轮回传仍保留本轮 P → D 交接。开启本地分层缓存也不会自动开启多轮回传。现有配置见 [RUNNING.md:106](pd_disaggregation/RUNNING.md#L106)、[cli.py:23–24](../tools/weaveinfer/pd/cli.py#L23-L24) 和 [cli.py:52](../tools/weaveinfer/pd/cli.py#L52)。

#### 已确认的分层缓存设计（待实现）

| 编号 | 功能 | 设计 |
| --- | --- | --- |
| [KV-06](../project/TODO.md#kv-06) | P、D 独立配置 | 复用同一套分层缓存参数，可仅 P 开启、仅 D 开启、两端都开启或都关闭 |
| [KV-06A](../project/TODO.md#kv-06a) | D 命中前缀免重复传输 | 在 [PD-36](../project/TODO.md#pd-36) 基础上，D 复用本地 GPU 页并从本地 CPU 回载有效前缀。push 和 pull 均只传缺失部分，所需 KV 全部就绪后才开始生成 |
| [KV-06B](../project/TODO.md#kv-06b) | 传输保护 | P → D 交接和本地回载期间保护源页、目标页及复用页。即使请求取消或传输失败，也要等对应的在途访问结束后才能解除保护 |

例如 D 需要 5 页 Prompt KV。第 1、2 页已在 D 的 GPU 上，第 3、4 页可从 D 的 CPU 回载，只有第 5 页需要从 P 接收。此时 **D 本地回载 2 页，P → D 跨实例传输 1 页**。

## 6. 后续待讨论功能

| 功能 | 当前安排 |
| --- | --- |
| `--hicache-size` 手动指定容量 | 待讨论，参考 SGLang 按 Rank 指定容量，单位为 GB |
| `--hicache-ratio` 按 GPU 容量比例分配 | 待讨论，参考每个 Rank 的 GPU KV Token 容量设置倍数 |
| 同机多实例的内存预算协调 | 待讨论，需考虑多个实例同时按相同可用内存计算预算时的超分风险 |
| 每步卸载及回载总量上限 | 建议第一阶段暂不新增参数，保留讨论 |
| 每步同步回载预算 | 待讨论。vLLM 的 `sync_load_budget_bytes` 只限制每张 GPU 当步同步回载的字节数，超出剩余预算的命中请求仍可异步回载。见 [kv_offloading_usage.md:188](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/docs/features/kv_offloading_usage.md#L188) |
| CPU 缓存异步初始化 | 待讨论，评估启动期间在后台准备 CPU 缓存的收益 |
| [`buffer_only` 中转模式（KV-09）](../project/TODO.md#kv-09) | 接入 L3 后实现 |
| L3 硬盘或分布式缓存 | 后续阶段选型 |
| `--page-size` 连字符别名 | 待讨论，现有参数沿用 `--page_size` |

容量选型参考 SGLang 的优先级。正值 `size` 优先于 `ratio`，仅当 `size` 为 0 且未传 `ratio` 时自动分配。显式传入 `ratio=0` 也会关闭自动分配。FT 第一阶段仅规划自动分配。

<a id="metrics"></a>

## 7. 可观测性

**服务指标默认关闭，显式指定 [`--enable-metrics`](../project/TODO.md#obs-05) 后开启。** 关闭时，跳过只用于监控的计时、计数和汇总，保留调度、选择性写入及淘汰策略所需的状态。

| 采集方 | 指标 | 采集条件 |
| --- | --- | --- |
| FT 分层缓存 | GPU → CPU 卸载字节数、CPU → GPU 回载字节数 | 同时开启分层缓存和服务指标 |
| [FT 缓存监控](../project/TODO.md#obs-03) | CPU KV 使用率、CPU 命中率、从 CPU 复用的 Token 数 | 同时开启分层缓存和服务指标 |
| [FT 推理服务](../project/TODO.md#obs-01) | 首 Token 延迟（TTFT）、相邻 Token 间隔（ITL）、输出吞吐量 | 开启服务指标 |
| [FT 调度器](../project/TODO.md#obs-04) | 排队时间、并发请求数、抢占次数 | 开启服务指标 |
| [外部 GPU 监控](../project/TODO.md#obs-02) | GPU 利用率、整卡显存占用 | 独立运行 nvidia-smi 或 DCGM |
| 外部硬件分析 | 实际显存带宽 | 按需使用 Nsight Compute，估算值标为 `estimated` |

GPU 硬件采集独立于两个开关。比较写入策略时，使用相同请求序列，同时核对双向传输量、CPU 复用 Token 数和 TTFT。命中率需注明统计对象和分母，避免把 GPU 与 CPU 的合计命中率当作 CPU 命中率。

## 8. 启动命令设计示例

**以下为设计示例，当前版本尚未接入新增参数。** 示例使用仓库现行入口 `weaveinfer server`，见 [setup.py:61](../tools/scripts/setup.py#L61) 和 [cli.py:88–89](../tools/weaveinfer/cli.py#L88-L89)。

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

本例为混合模型设置每页 128 个 Token，每 256 个 Token 生成一次快照，并开启指标采集。只需分层缓存时，省略 `--enable-metrics` 这一行。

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
