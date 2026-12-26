# Qwen3.5 进程后端迁移设计方案

Qwen3.5 是全项目取消线程推理后端的首个迁移模型。本文说明如何复用现有进程框架，接入 Qwen3.5 的模型计算和混合注意力状态管理。首轮配置和实施顺序为建议。当前验收状态统一见 [TP 主表](../../project/TODO.md#tp-checklist)。

已确认保留 [Python 服务进程](#python-service)和 [C++ 推理协调进程](#cpp-coordinator)，GPU 采用[一卡一进程](#one-worker-per-gpu)，复用[现有工作进程管理机制](#gpu-worker-lifecycle)。每个副本的请求生命周期管理模块、请求调度器和推理协调器在同一个 C++ 推理协调进程中运行。

全项目共用[请求调度框架](#request-scheduler)、[推理协调器](#inference-coordinator)、[采样模块](#sampling)、[进程通信协议](#ipc-protocol)和[请求生命周期管理框架](#request-lifecycle)，各模型通过[统一执行接口](#model-executor)接入。请求采用[外部 ID 和内部 UUID](#request-id)，按[四个维度记录状态](#request-state)。[只有请求生命周期管理模块可以修改公共请求状态](#request-state-authority)，分别按已确认的规则更新[请求主状态](#request-state-transitions)和[执行阶段](#execution-phase-transitions)。[采样的执行位置](#sampling-placement)、[通信协议的具体设计](#ipc-design)和[其余生命周期规则](#request-lifecycle-design)待讨论。

**按图阅读**　[1. 进程部署](#fig-processes) · [2. 工作进程生命周期](#fig-worker-lifecycle) · [3. 模型执行与采样](#fig-executor) · [4. 请求 ID](#fig-request-id) · [5. 状态修改权限](#fig-state-authority) · [6. 主状态转换与抢占](#fig-transitions) · [7. 执行阶段转换](#fig-phase-transitions) · [8. 分块预填充](#fig-chunked-prefill) · [9. 结束原因裁决](#fig-finish-reason) · [10. 正常资源回收](#fig-resource-transitions) · [11. 资源状态未知时的处理](#fig-resource-unknown) · [12. 资源代次与迟到确认](#fig-resource-generation) · [13. 主状态与结束原因同步更新](#fig-finish-reason-consistency) · [14. 抢占后的资源处理](#fig-preemption-resources) · [15. 准入与资源分配](#fig-admission-resources) · [16. 资源状态未知时的请求收尾](#fig-unknown-finishing) · [17. TP4 各卡独立准备与计算](#fig-worker-overlap) · [18. 一轮 Decode 的任务下发与执行](#fig-decode-coordination) · [19. 重新准入后的共同前缀恢复](#fig-common-restore) · [20. 请求收尾与其他任务并行](#fig-request-cleanup) · [21. 跨卡等待的范围](#fig-minimal-sync) · [22. 断连与主动取消](#fig-cancel-target) · [23. 故障影响范围](#fig-fault-scope) · [24. 事件传递与中止协调](#fig-stop-coordination) · [25. 独占资源归还与共享引用解除](#fig-resource-ownership) · [26. 归还确认丢失后的重试](#fig-release-retry) · [27. 请求对象销毁与回收记录清理](#fig-request-retention) · [28. 各卡分配模型特有资源](#fig-model-resource-allocation) · [29. 模型特有资源回收通知](#fig-model-release-notification) · [30. 回收结果反馈与进度跟踪](#fig-model-release-feedback) · [31. 请求结束与前缀快照保留](#fig-prefix-cache-ownership) · [32. 线程后端的前缀命中与恢复](#fig-thread-prefix-cache) · [33. 进程后端缓存管理职责](#fig-cache-roles) · [34. 前缀缓存保存与恢复](#fig-model-cache-storage)

<a id="minimal-sync"></a>

## GPU Worker 独立执行与最小必要同步（顶层设计原则）

**2026-12-24 用户确认，以下七条原则适用于全项目的进程推理架构，覆盖从启动加载、请求执行到资源回收、故障处理和停服的整个生命周期。** 见 [TP-04AC](../../project/TODO.md#tp-04ac)。

1. **各卡独立管理资源并执行本地计算。** 每个 GPU Worker 按执行计划准备、使用和回收本卡资源，自行推进本卡计算。
2. **各卡独立判断执行条件。** Worker 检查本卡所需资源、输入和依赖。条件未满足时，暂停依赖这些条件的操作，其他已就绪的独立任务可以继续。
3. **禁止额外引入无数据依赖的全局同步屏障。** 本卡独立准备权重或分配请求资源时，无需等待所有卡完成同一步骤。
4. **协调器不得阻塞 Worker 可以独立完成的计算。** 协调器按任务下发计划，仅在使用结果时等待相关 Worker，禁止逐层要求全组上报后再放行。
5. **请求生命周期管理模块等待状态确认期间，不得阻塞无关请求及独立任务。** 例如，A 的资源回收确认尚未收齐时，已准入的 B 可以使用独立可用的资源继续计算。
6. **仅在必要场景同步。** 跨卡数据依赖、集合通信、全组一致性确认和故障协调只涉及相关参与方。各卡须遵守集合通信顺序，禁止使用未经确认的共同状态或提前复用资源。
7. **每处跨卡等待都必须明确等待对象、等待原因和解除条件。** 写清哪项操作在等哪些卡的什么结果、缺少结果会影响什么，以及收到哪些确认后才能继续。无法确认时，按故障规则处理。

跨卡等待的具体例子见[图 21 和对照表](#fig-minimal-sync)。发生取消、超时或故障时，按[故障影响范围最小化原则](#lifecycle-stop-scope)确定哪些任务必须停、哪些任务可以继续。现有进程后端的[五处等待](#batching-waits)仍留到连续批处理与线程设计时逐项评审。

## 首轮目标

**第一步，让同一个常驻 GPU 工作进程用 Qwen3.5-4B 依次处理短请求 A、长请求 B、原短请求 A。** 复用现有进程协调器，单卡每次处理一个请求，采用 FP16、Eager 和贪心采样。关闭前缀复用、分层缓存、MTP 和 CUDA Graph，保留单次请求内的 KV、卷积和递归状态。先用固定 Token ID 验证计算，再走聊天模板核对输入和输出。

这一阶段保留旧入口作独立对照。显式选择进程时，遇到未支持的组合应报告具体原因，禁止自动改用线程。全项目切换默认值和删除旧实现分别验收。

<a id="development-and-validation"></a>

## 设计讨论与开发安排

**2026-12-24 用户确认，架构、模块职责和资源安全问题逐项讨论，已确认的原则直接沿用。** 接口参数、返回值、错误码等实现细节集中整理成一份建议，一次性确认。

### 分阶段编码，分项验收

2026-12-23 用户明确要求按代码依赖连续开发，后续阶段无需等待上一阶段验收完毕。开发与服务器验证可以并行，具备条件的多项改动可以合并送测，逐项记录结果。

例如，统一接口接通后，Qwen3 回归期间可以继续编写 Qwen3.5 权重加载、单卡前向和请求回收。单卡结果尚未返回时，可以开发双卡分片和缓存恢复。双卡生成对照需要单卡输出时，只等待这项对照所需的数据。

代码完成后照常 Review 和静态检查。送测时记录对应代码版本，发现问题后修复、再次 Review 并复测受影响范围。各项依据实际验证结果更新[主表](../../project/TODO.md#tp-checklist)。

## 进程架构与模块职责

<a id="python-service"></a>

**2026-12-23 用户确认保留现有 Python 服务进程。** Qwen3.5 的 HTTP 服务复用现有[服务入口 process_tp.py:420](../../tools/weaveinfer/process_tp.py#L420)和 [HTTP 服务 qwen3_process_server.py:683](../../tools/weaveinfer/qwen3_process_server.py#L683)，无需额外启动一个 Python 服务进程。推理调度由 C++ 进程内的公共调度器负责，Python 服务入口[转发取消事件](#stop-coordination)，排队和限流如何与调度器衔接仍待讨论。

<a id="cpp-coordinator"></a>

**2026-12-23 用户确认保留现有独立的 C++ 推理协调进程。** Qwen3.5 复用普通 TP 的协调器。现有 Python 会话[启动协调进程 qwen3_process_session.py:238](../../tools/weaveinfer/qwen3_process_session.py#L238)，协调器[启动进程组 tp_generate.cpp:651](../../tools/src/tp_generate.cpp#L651)，由进程组[按设备创建 GPU 工作进程 process_group.cpp:929](../../src/distributed/process_group.cpp#L929)。

<a id="one-worker-per-gpu"></a>

**2026-12-23 用户确认 Qwen3.5 采用一卡一进程。** 每个 TP 副本内，每张参与推理的 GPU 对应一个独立的 C++ 工作进程，TP1 也沿用这一规则。单副本 HTTP 服务使用 N 张 GPU 时，共有 N + 2 个主要进程，包括 1 个 Python 服务进程、1 个 C++ 推理协调进程和 N 个 GPU 工作进程。TP1、TP2、TP4 分别对应 3、4、6 个主要进程。

<a id="fig-processes"></a>

**图 1　单副本 TP4 的六个主要进程**

三个公共模块共用中间的一个 C++ 进程。每张 GPU 对应一个独立的工作进程。切换到 TP1 时保留上面两层，底层只需一个工作进程。

```mermaid
flowchart TD
    API["Python 服务进程<br/>接收请求、返回结果"]
    subgraph Engine["C++ 推理协调进程"]
        Life["请求生命周期管理"] -->|提供请求状态| Scheduler["请求调度器"]
        Scheduler -->|执行计划| Coordinator["推理协调器"]
        Coordinator -->|执行反馈| Life
    end
    API <-->|请求、取消与结果| Engine
    Coordinator <--> W0["工作进程 0<br/>GPU 0"]
    Coordinator <--> W1["工作进程 1<br/>GPU 1"]
    Coordinator <--> W2["工作进程 2<br/>GPU 2"]
    Coordinator <--> W3["工作进程 3<br/>GPU 3"]
    classDef worker fill:#e1f3ef,stroke:#28776a,color:#133e38
    class W0,W1,W2,W3 worker
```

下表列出目标架构的模块分工。图中的连线表示通信关系。协调器是否参与每一步 Decode、采样在哪个进程执行以及进程内的线程分工仍待讨论。

| 模块 | 实现与职责 | 迁移边界 |
| --- | --- | --- |
| 命令行、Python 接口和 HTTP | Python 解析配置、套用模板、分词、提交请求、转发取消和流式结果 | 统一识别模型与能力，避免命令行和模型工厂各自选择后端。现有分支见 [cli.py:119](../../tools/weaveinfer/cli.py#L119)、[util.py:659](../../tools/weaveinfer/util.py#L659) |
| 请求调度器 | C++ 根据请求状态和资源预算选择本轮请求，生成执行计划 | 与协调器同进程，复用[公共请求调度框架](#request-scheduler) |
| [请求生命周期管理框架](#request-lifecycle) | C++ 根据各模块报告的事件和结果更新公共请求状态，管理执行进度 | 与调度器、协调器同进程，独享[公共请求状态修改权限](#request-state-authority) |
| [公共推理协调器](#inference-coordinator) | C++ 管理本副本进程组、下发执行计划、汇总结果并处理异常 | 各模型共用协调流程。模型适配层和工作进程负责选择具体执行器 |
| [公共进程通信协议](#ipc-protocol) | Python 服务与 C++ 协调进程交换请求和结果，C++ 协调进程与 GPU 工作进程交换指令和执行结果 | 全项目共用，具体设计见[协议待讨论事项](#ipc-design) |
| [公共采样模块](#sampling) | 根据词表分数和每个请求的采样参数、随机数状态选择下一个 Token | 全项目统一采样语义。CPU 上的 C++ 实现和 GPU 上的 CUDA C++ 实现均为[待讨论方案](#sampling-placement) |
| 每卡工作进程 | C++ 持有设备、流、通信资源和一个本地模型执行器 | 从[加载 tp_worker.cpp:183](../../tools/src/tp_worker.cpp#L183)和[执行 tp_worker.cpp:435](../../tools/src/tp_worker.cpp#L435)分离模型选择。传请求数据与分片结果，进程间不传 C++ 对象地址 |
| 模型执行器 | C++ 组织本卡权重、层计划、请求的本地计算状态和工作区，CUDA C++ 执行各层计算 | Qwen3 与 Qwen3.5 分别实现本卡前向，共享可复用的算子、页管理与通信。当前普通 TP 返回末位置的本地 FP32 词表分片，由协调器采样一次 |
| 构建和发布 | CMake 划分共用核心、各模型计算、进程程序和兼容接口，Python 负责装包 | 现有进程层会链接核心对象，见 [CMakeLists.txt:885](../../CMakeLists.txt#L885)、[CMakeLists.txt:918](../../CMakeLists.txt#L918)。先拆清依赖，再删除专用调度与打包项，保留共用组件 |

取消的是旧的推理调度方式。CPU 算子线程池、异步 I/O、服务并发等可以继续使用线程。判断是否迁移成功，要查实际运行的请求循环和资源所有者。若工作进程调用旧的[请求入口 basellm.cpp:2878](../../src/models/basellm.cpp#L2878)，仍会启动旧调度循环。

<a id="request-scheduler"></a>

## 公共请求调度框架

**2026-12-23 用户确认全项目共用一套请求调度框架，调度器与协调器部署在同一个 C++ 推理协调进程中。** 每个副本沿用现有协调进程，无需新增调度进程。各模型复用公共调度流程，不同副本可以各自维护请求队列和运行状态。

三个模块各有职责。[请求生命周期管理模块](#request-lifecycle)管理请求状态和执行进度。调度器根据请求状态和资源预算决定本轮执行哪些请求、每个请求处理多少 Token。请求仅跳过本轮时仍留在运行集合，发生[正式抢占](#request-preemption)时才退回等待队列。协调器[按本轮任务下发计划](#coordinator-execution-scope)，按需汇总并反馈执行结果。

当前普通 TP 的 HTTP 服务仍在 Python 中[接收请求入队 qwen3_process_server.py:204](../../tools/weaveinfer/qwen3_process_server.py#L204)并[取出请求 qwen3_process_server.py:364](../../tools/weaveinfer/qwen3_process_server.py#L364)。C++ 协调器负责[单个请求的生成循环 qwen3_generation.cpp:110](../../src/distributed/qwen3_generation.cpp#L110)。

<a id="batching-and-threads"></a>

### Continuous Batching（连续批处理）、线程设计与预期收益（待讨论）

本项由 [TP-04L](../../project/TODO.md#tp-04l) 跟踪。进程归属已确定，以下问题留待讨论。

1. **是否采用连续批处理？** 当请求 A 正在解码、请求 B 刚到达时，是否允许 B 在 A 结束前加入后续轮次？如何根据 KV 页、卷积和递归状态槽的余量决定准入，并平衡新请求的 Prefill 与已有请求的 Decode？
2. **如何安排进程内的线程？** 请求生命周期管理模块、调度器和协调器共用一个事件循环，还是由多个线程分工？如果并行准备下一轮计划，如何同步状态读取与更新，处理取消、资源回收和过期计划？
3. **如何衡量预期收益与代价？** 三个模块可以在进程内直接交换请求状态、执行计划和执行结果。连续批处理可能缩短排队时间、提高吞吐量，分线程可能让调度与 GPU 执行重叠，也会增加同步开销。后续应在相同负载下分别比较各项选择对排队时间、首 Token 延迟、逐 Token 延迟和吞吐量的影响。实际收益尚未测量。

<a id="batching-waits"></a>

#### 连续批处理下的五处等待（待讨论）

**2026-12-24 用户确认将以下五处等待留到第 5 项连续批处理与线程设计时一并讨论。** [TP-04L3](../../project/TODO.md#tp-04l3) 跟踪这次评审。下表列出当前 Qwen3 普通 TP 进程后端的行为，Qwen3.5 迁移时的具体处理方式尚未确定。

| 环节 | 当前行为 | 待讨论的问题 |
| --- | --- | --- |
| 请求准入 | [开始生成前查询所有 Worker 的请求状态 qwen3_generation.cpp:89](../../src/distributed/qwen3_generation.cpp#L89)，存在活动请求就拒绝启动 | A 正在解码时，依据哪些资源和调度信息决定 B 能否加入下一轮？ |
| Worker 应答 | 协调器[先向各卡发指令 process_group.cpp:455](../../src/distributed/process_group.cpp#L455)，再[按顺序接收应答 process_group.cpp:478](../../src/distributed/process_group.cpp#L478) | 一张卡回复较慢时，能否先处理其他卡已到达的应答？哪些结果必须收齐才能继续？ |
| 进程组加锁 | Prefill、Decode 在[持有进程组锁 process_group.cpp:505](../../src/distributed/process_group.cpp#L505)期间[发送指令并等待应答 process_group.cpp:513](../../src/distributed/process_group.cpp#L513) | 哪些操作必须串行？能否缩小锁的范围，同时保证各卡的指令顺序一致？ |
| 请求收尾 | [生成完成后 tp_generate.cpp:178](../../tools/src/tp_generate.cpp#L178)再次[查询全组并检查请求 KV 是否清空 tp_generate.cpp:112](../../tools/src/tp_generate.cpp#L112) | A 结束时，如何逐请求确认 A 的资源已归还，同时允许 B 继续持有自己的 KV？ |
| 常驻会话 | C++ 协调进程[读取命令 tp_generate.cpp:459](../../tools/src/tp_generate.cpp#L459)后[同步执行生成 tp_generate.cpp:511](../../tools/src/tp_generate.cpp#L511)，返回后才读取下一条命令 | A 生成期间如何继续接收 B，并将接收请求与调度执行分开？ |

评审时按[最小必要同步原则](#minimal-sync)逐项说明等待对象、原因和解除条件，并核对[协调器与 Worker 的执行约定](#coordinator-execution-scope)和[请求收尾期间继续处理独立任务的约定](#nonblocking-cleanup)。

<a id="chunked-prefill"></a>

### Chunked Prefill（分块预填充）

**已确认分块预填充期间保持 `PREFILL`，普通分块边界不切换到 `NONE`。** 具体规则和逐轮示例见[第 2.3 项图 8](#fig-chunked-prefill)，由 [TP-04L1](../../project/TODO.md#tp-04l1) 跟踪。

Qwen3.5 线程后端已能在一次调度内分块处理长输入，见[公共循环 basellm.cpp:2618](../../src/models/basellm.cpp#L2618)和[模型专用循环 qwen3_5.cpp:18068](../../src/models/qwen3_5.cpp#L18068)。现有 Qwen3 普通 TP 进程后端恢复缓存前缀后，[一次提交剩余输入 qwen3_layer.cu:1244](../../src/distributed/qwen3_layer.cu#L1244)。

<a id="chunked-prefill-policy"></a>

#### 分块调度与跨轮续算（待讨论）

以下问题由 [TP-04L2](../../project/TODO.md#tp-04l2) 跟踪，结合[连续批处理](#batching-and-threads)讨论。

1. **每块处理多少 Token？** Qwen3.5 迁移到进程后端时，如何复用已有分块计算？公共调度器如何结合每轮 Token 预算、可用显存和前缀快照边界确定块大小？
2. **分块之间是否重新调度？** 例如请求 A 正在解码，请求 B 的长输入分为四块。B 应连续算完四块，还是允许调度器在块间安排 A 的 Decode？如何比较两种方式对 A 的逐 Token 延迟、B 的首 Token 延迟和整体吞吐量的影响？
3. **跨轮如何续算？** 如何记录 B 已处理的 Token 数，使各卡的 KV Cache、卷积历史和递归状态从同一位置继续计算？

<a id="inference-coordinator"></a>

## 公共推理协调器

**2026-12-23 用户确认将推理协调器与具体模型解耦，全项目共用一套 C++ 协调流程。** 每个副本在已有协调进程中运行自己的协调器实例，独立管理本组 GPU 工作进程。该设计沿用[调度器与协调器同进程](#request-scheduler)的决定。

<a id="gpu-worker-lifecycle"></a>

### GPU 工作进程的创建、管理与销毁

**2026-12-23 用户确认全项目复用普通 TP 现有的 GPU 工作进程管理机制。** Qwen3.5 沿用按卡创建、运行监控和进程回收机制，新增模型无需在这些环节增加模型分支。

<a id="worker-local-load"></a>

**2026-12-24 用户确认，各卡具备本地加载条件后即可独立读取和准备权重，无需等待全部 Worker 初始化完成。** 例如，Worker 已取得读取本卡分片所需的配置和位置信息，就可以在其他卡仍在初始化时读取权重并校验布局，见 [TP-04M1](../../project/TODO.md#tp-04m1)。

通信组初始化仍须满足参与卡的通信依赖。若需要跨卡传输权重，须等相关通信通道及收发两端的资源就绪。协调进程在确认本 TP 组所有 Worker 加载成功、分片相互匹配、所需通信可用后，才对外提供推理服务。任何一张卡启动失败时，该组不得接单。

<a id="fig-worker-lifecycle"></a>

**图 2　TP4 各卡独立准备权重，协调进程确认全组就绪后接单**

例如，Worker 2 尚在初始化时，已具备本地加载条件的 Worker 0、1、3 可以先读取各自的权重。图中通信分支只约束依赖通信的操作。常驻服务启动后，后续请求复用同一组进程和已加载的权重。

```mermaid
flowchart TD
    Start["协调进程按卡创建 Worker<br/>各卡独立初始化"]
    Start --> W0["Worker 0<br/>具备本地加载条件"]
    Start --> W1["Worker 1<br/>具备本地加载条件"]
    Start --> W2["Worker 2<br/>具备本地加载条件"]
    Start --> W3["Worker 3<br/>具备本地加载条件"]
    W0 --> L0["读取并准备<br/>本卡权重"]
    W1 --> L1["读取并准备<br/>本卡权重"]
    W2 --> L2["读取并准备<br/>本卡权重"]
    W3 --> L3["读取并准备<br/>本卡权重"]
    Start --> Comm["满足通信依赖后<br/>初始化通信组"]
    Comm -->|需要跨卡传输| Transfer["收发两端就绪后<br/>传输跨卡权重"]
    L0 --> Check["协调进程核对全组加载结果<br/>分片匹配且通信可用"]
    L1 --> Check
    L2 --> Check
    L3 --> Check
    Comm -->|无跨卡传输| Check
    Transfer --> Check
    Check -->|全组就绪| Serve["常驻处理推理请求<br/>监控心跳与父进程连接"]
    Serve -->|正常停服| Stop["请求收尾，卸载模型<br/>协调进程通知全组关闭"]
    Stop --> Exit["工作进程清理资源并退出<br/>协调进程回收子进程"]
    Serve -->|工作进程异常或心跳失败| Fail["协调进程标记整组失败<br/>尝试终止并限时回收整组"]
    Check -->|启动失败，禁止接单| Fail
    Serve -->|父进程消失或连接断开| Lost["检测到异常的工作进程<br/>自行退出"]
    classDef localLoad fill:#e1f3ef,stroke:#28776a,color:#133e38
    class L0,L1,L2,L3 localLoad
    style Serve fill:#e5efff,stroke:#4172ae,color:#173a65
    classDef fault fill:#fff1d6,stroke:#a96818,color:#603b09
    class Fail,Lost fault
```

**现有实现与迁移范围**　当前普通 TP [启动进程组 tp_generate.cpp:651](../../tools/src/tp_generate.cpp#L651)，等待全组初始化后才发起 [Qwen3 权重加载 tp_generate.cpp:660](../../tools/src/tp_generate.cpp#L660)。图 2 展示的独立准备流程尚待实现。此次调整只涉及启动时序。

| 环节 | 现有实现 |
| --- | --- |
| 创建与初始化 | C++ 协调进程[按设备遍历 process_group.cpp:929](../../src/distributed/process_group.cpp#L929)，通过 [posix_spawn 创建工作进程 process_group.cpp:781](../../src/distributed/process_group.cpp#L781)。各工作进程[绑定 GPU tp_worker.cpp:74](../../tools/src/tp_worker.cpp#L74)，协调进程[等待全组初始化完成 process_group.cpp:962](../../src/distributed/process_group.cpp#L962) |
| 运行监控 | 协调进程[检查工作进程退出和心跳 process_group.cpp:858](../../src/distributed/process_group.cpp#L858)。工作进程[监控父进程及控制连接 tp_worker.cpp:633](../../tools/src/tp_worker.cpp#L633)，父进程消失或连接断开时自行退出 |
| 正常关闭 | 协调进程[通知全组关闭并回收子进程 process_group.cpp:1432](../../src/distributed/process_group.cpp#L1432)。工作进程[清理资源、应答并退出 tp_worker.cpp:871](../../tools/src/tp_worker.cpp#L871) |
| 异常回收 | 监测到工作进程异常退出或心跳失败时，[标记进程组失败 process_group.cpp:411](../../src/distributed/process_group.cpp#L411)，[尝试终止并限时回收整组工作进程 process_group.cpp:361](../../src/distributed/process_group.cpp#L361) |

现有协调入口仍直接调用 [Qwen3 生成循环 tp_generate.cpp:158](../../tools/src/tp_generate.cpp#L158)，工作进程也直接创建[具体执行器 tp_worker.cpp:192](../../tools/src/tp_worker.cpp#L192)。迁移时，模型执行器选择、权重加载与卸载按[统一模型执行接口](#model-executor)接入，相关控制指令纳入[公共进程通信协议](#ipc-protocol)。单次请求的取消与资源回收留在[请求生命周期管理](#request-lifecycle-design)中讨论。

### 解耦后的职责边界

| 环节 | 公共协调器负责 | 适配层与工作进程负责 |
| --- | --- | --- |
| 加载与就绪 | 提供各卡加载信息，核对各卡能力、分片范围及通信状态，全组就绪后再接单 | 识别模型配置，选择本卡执行器，按[本卡加载条件](#worker-local-load)独立读取和准备权重，报告加载结果、能力和分片信息 |
| 执行与反馈 | 接收调度器的执行计划，[按任务下发指令](#coordinator-execution-scope)，仅在需要结果时等待相关 Worker，向调度器反馈进度和资源状态 | 通过[统一模型执行接口](#model-executor)推进本卡各层计算，直接参与必要的集合通信，管理模型特有状态 |
| 取消与故障 | 按[影响范围](#lifecycle-stop-scope)协调相关卡停止受影响的任务并清理，禁止使用部分结果推进请求。组状态不可信时回收进程组 | 等待在途访问结束，归还本地资源，报告清理结果或失败原因 |

例如恢复前缀时，Qwen3.5 执行器负责判断本卡哪些位置同时具备 KV、卷积历史和递归快照。协调器只根据各卡报告的可恢复位置求交集，无需按模型名称判断缓存结构。

**验收边界**　见 [TP-04M](../../project/TODO.md#tp-04m)。在现有能力范围内，接入新模型只需提供模型适配和执行器，公共协调流程无需新增按模型名称选择的分支。旧消息的兼容转换可放在通信适配层。取消与故障处理的分工见[事件传递与中止协调](#stop-coordination)。

<a id="coordinator-execution-scope"></a>

### 协调器下发任务与 Worker 执行模型的边界（已确认）

**2026-12-24 用户确认，协调器按本轮推理任务下发计划，Worker 在进程内自行推进模型各层的计算。** 以一次 Decode 为例，每个参与的 Worker 收到本轮任务后，调用本卡模型执行器完成一次前向计算。交互过程见[图 18](#fig-decode-coordination)，验收范围见 [TP-04M2](../../project/TODO.md#tp-04m2)。

1. **协调器下发执行计划。** [调度器](#request-scheduler)决定本轮处理哪些请求和 Token，协调器向参与的 Worker 下发相应的 Prefill 或 Decode 任务。
2. **Worker 独立执行本卡任务。** 各卡按[本地资源和输入的就绪情况](#phase-resource-consistency)推进可以独立完成的计算。
3. **本卡模型执行器推进各层计算。** Worker 通过[统一模型执行接口](#model-executor)调用执行器，由执行器安排层内算子和层间依赖。进入下一层无需协调器再次发令。
4. **Worker 之间直接执行必要的集合通信。** 参与卡按约定顺序执行 AllReduce 等操作。模型中间张量无需经协调器转发，依赖通信结果的计算须等结果就绪。
5. **协调器按需等待相关 Worker 的结果。** 例如，若由协调进程使用完整词表分数采样，它须收齐所需分片才能交给采样模块。各卡可以继续执行不依赖该结果的本地计算。[采样位置](#sampling-placement)仍待讨论。
6. **禁止协调器在模型层之间额外设置同步屏障。** 禁止要求各卡每完成一层就上报并等待全组确认后才启动下一层。必要的数据依赖、取消和故障协调仍按对应流程处理。

<a id="sampling"></a>

## 公共采样模块（Sampling）

**2026-12-23 用户确认采样与具体模型解耦，全项目共用一套采样模块。** 模型执行器提供词表分数（Logits），公共采样模块按统一规则选出下一个 Token ID。贪心选择、温度、Top-K 和 Top-P 的语义由公共模块定义。各请求独立维护采样参数和随机数状态，模型特有的候选限制由适配层提供。见 [TP-04N](../../project/TODO.md#tp-04n)。

现有[普通 TP 生成流程 qwen3_generation.cpp:114](../../src/distributed/qwen3_generation.cpp#L114)和 [MoE 生成流程 moe_generate.cpp:188](../../tools/src/moe_generate.cpp#L188)已调用[同一采样函数 qwen3_generation.cpp:24](../../src/distributed/qwen3_generation.cpp#L24)。两条路径分别生成随机数，抽取公共模块时需明确随机数输入和状态更新规则。

<a id="sampling-placement"></a>

### 采样执行位置（待讨论）

由 [TP-04O](../../project/TODO.md#tp-04o) 单独跟踪。以下两种方案均使用公共采样模块，执行位置尚未选定。

| 候选方案 | 数据流 | 需要讨论的问题 |
| --- | --- | --- |
| C++ 协调进程在 CPU 上采样 | 沿用普通 TP [汇总词表分片 process_group.cpp:517](../../src/distributed/process_group.cpp#L517)的做法，由协调器选出 Token 并下发 | 词表和批次增大时，逐步传回完整分数的通信量和延迟是多少？ |
| GPU 工作进程在 GPU 上采样 | 由 CUDA C++ 在设备端处理分数，各卡取得同一个 Token ID，再向协调器报告结果 | 如何合并各卡候选、保证全词表 Top-P 语义并同步采样结果？请求需要返回候选分数时还需传输哪些数据？ |

讨论时使用相同输入、采样参数与随机数条件，核对单卡及多卡的选择结果，比较每步通信量、逐 Token 延迟和吞吐量。是否同时保留两条执行路径也留待讨论。

<a id="ipc-protocol"></a>

## 公共进程通信协议（IPC）

**2026-12-23 用户确认将进程通信协议与具体模型解耦，全项目共用。** 各模型复用进程间传递请求、指令、执行结果和错误的协议。GPU 工作进程通过[统一模型执行接口](#model-executor)调用具体模型。协议解耦由 [TP-04P](../../project/TODO.md#tp-04p) 跟踪。

<a id="ipc-design"></a>

### 进程通信协议的具体设计（待讨论）

以下四个问题合并为一个待讨论事项 [TP-04Q](../../project/TODO.md#tp-04q)，具体方案均未确定。

1. **公共指令集与消息格式。** 哪些指令和消息字段需要统一？如何传递已确定的[内部请求 ID](#request-id)，关联请求、应答与错误？归还指令如何超时和重试，各 Worker 应据此保留[已完成的回收记录](#request-retention)多久？
2. **模型特殊能力的扩展方式。** MTP、多模态等能力通过扩展字段还是扩展指令支持？如何处理不支持某项能力的接收端？
3. **两条通信链路的编码格式。** Python 服务与 C++ 协调进程之间、C++ 协调进程与 GPU 工作进程之间，是否分别选择适合各自场景的编码格式？是否沿用前者使用 JSON、后者使用二进制消息的方式？
4. **GPU 集合通信的管理边界。** NCCL、Custom AllReduce 等是否独立于进程控制协议管理？两者在初始化、同步和故障处理时如何配合？

<a id="model-executor"></a>

## 统一模型执行接口

**2026-12-23 用户确认采用统一模型执行接口。** Qwen3、Qwen3.5 及后续模型分别实现下表的七项操作。GPU 工作进程在加载时选择对应的执行器，此后通过公共接口调用。各模型的层计算、权重布局和缓存差异由各自的执行器处理。

<a id="fig-executor"></a>

**图 3　从公共指令到下一个 Token**

执行器是 GPU 工作进程内的 C++ 对象。每个工作进程在加载时选择一个模型执行器，图中两条分支表示可选实现。公共采样模块按同一套规则处理模型输出，图中只展示数据依赖，[采样执行位置](#sampling-placement)仍待讨论。

```mermaid
flowchart TD
    Coordinator["公共推理协调器"] -->|跨进程指令| Worker["GPU 工作进程"]
    Worker -->|进程内调用| Interface["统一模型执行接口"]
    Interface -->|加载 Qwen3 时| Q3["Qwen3 执行器"]
    Interface -->|加载 Qwen3.5 时| Q35["Qwen3.5 执行器"]
    Q3 --> Scores["本轮词表分数"]
    Q35 --> Scores
    Scores --> Sampling["公共采样模块"]
    Params["请求采样参数<br/>随机数状态"] --> Sampling
    Sampling --> Token["下一个 Token ID"]
    classDef shared fill:#e5efff,stroke:#4172ae,color:#173a65
    class Interface,Sampling shared
```

以生成两个 Token 为例，执行器先处理完整输入，公共采样模块根据末位置的词表分数选出第一个 Token。各卡使用这个 Token 和已有请求状态计算下一轮分数，公共采样模块再选出第二个 Token。

下表按普通 TP 文本推理说明各项职责。执行器返回本卡词表分片时，分片是否传回协调进程取决于采样方案。具体 C++ 参数类型和返回值在实现时细化。工作进程内部的接口与跨进程消息分别定义，首次接入可复用[现有协议 process_protocol.h:25](../../src/distributed/process_protocol.h#L25)中语义相同的操作。新增模型标识或能力字段时同步更新两端版本与校验。

| 操作 | 输入 | 每卡执行器负责 |
| --- | --- | --- |
| 加载模型 `LoadModel` | 模型目录、资源上限及运行选项 | 核对模型与选项，建立本地权重和工作区。各卡模型类型、层计划和词表总长一致，分片范围互相匹配后才对外就绪 |
| 开始请求 `BeginRequest` | 完整输入 Token、位置起点及容量 | 首轮单请求模式下检查没有活动请求。为已准入的请求创建本卡计算状态，执行预填充，返回最后位置的词表分片与范围 |
| 解码一步 `Decode` | 公共采样模块选定的 Token，传递方式待定 | 使用当前状态执行一次前向，成功后推进位置并返回新分片。任何卡失败时禁止用部分结果采样 |
| [结束请求 `EndRequest`](#model-release-notification) | 内部请求 UUID、资源代次、请求结束原因 | 停止为该请求提交新计算，立即[反馈回收完成、进行中或失败](#model-release-feedback)。确认相关设备访问结束后才能撤销未提交的缓存记录、归还资源。未完成时由 Worker 后续检查，失败时报告原因并按[影响范围](#lifecycle-stop-scope)处理 |
| 查询状态 `QueryState` | 查询范围 | 只读报告请求有效长度、缓存占用及资源使用情况 |
| 清理缓存 `ClearCache` | 要清理的前缀范围 | 使对应的 KV 与线性快照一起失效，保留活动请求仍在使用的资源 |
| 卸载模型 `UnloadModel` | 关闭当前模型的指令 | 确认请求和在途访问结束，释放模型持有的状态、工作区及权重 |

<a id="request-lifecycle"></a>

## 公共请求生命周期管理框架

**2026-12-23 用户确认全项目共用一套请求生命周期管理框架，并将该模块与[请求调度器](#request-scheduler)、[推理协调器](#inference-coordinator)部署在每个副本现有的 C++ 推理协调进程中。** 三个模块保持独立职责，无需新增进程。框架复用和部署位置见 [TP-04R](../../project/TODO.md#tp-04r)。

Python 服务进程负责客户端连接、请求提交、取消转发和结果返回。C++ 推理协调进程统一管理本副本的请求状态，GPU 工作进程执行本卡计算并报告设备访问和资源使用情况。[进程内的线程分工](#batching-and-threads)仍待讨论。

<a id="request-id"></a>

### 1.1 请求 ID 设计

**2026-12-23 用户确认全项目采用外部请求 ID 和内部请求 ID 两层标识。** 所有模型遵循相同规则，见 [TP-04T](../../project/TODO.md#tp-04t)。

| 标识 | 谁生成、何时生成 | 用途与有效范围 |
| --- | --- | --- |
| 外部请求 ID（字符串） | 保留现有 HTTP 机制。客户端可通过 [X-Request-ID 指定 qwen3_process_server.py:599](../../tools/weaveinfer/qwen3_process_server.py#L599)，未提供时由[服务入口生成 qwen3_process_server.py:186](../../tools/weaveinfer/qwen3_process_server.py#L186) | 供客户端关联请求、响应和查询。请求排队或执行期间，服务入口[拒绝重复的外部 ID qwen3_process_server.py:194](../../tools/weaveinfer/qwen3_process_server.py#L194)。请求结束后允许复用 |
| 内部请求 ID（128 位 UUID v4） | 服务入口在请求通过校验后、选择副本和入队之前独立生成一次，客户端不能指定 | 从接收请求到资源回收完成，同一请求跨进程、跨副本沿用同一个 UUID。每次新提交都生成新 UUID，C++ 内部用固定 16 字节的二进制表示 |

<a id="fig-request-id"></a>

**图 4　复用外部 ID 时如何区分两次提交**

请求 A 结束后，客户端可以再次使用 `chat-001`。图中用 A、B 简写两个不同的内部 UUID。每次提交只在入口生成一次 UUID，协调进程和各卡沿用同一个值。

```mermaid
sequenceDiagram
    participant Client as 客户端
    participant API as Python 服务入口
    participant C as C++ 协调进程
    participant W as 各 GPU 工作进程
    Client->>API: 提交 chat-001
    API->>API: 校验后生成 UUID A
    API->>C: 提交请求，携带 UUID A
    C->>W: 各卡沿用 UUID A
    Note over Client,W: 请求 A 结束，外部 ID 可再次使用
    Client->>API: 再次提交 chat-001
    API->>API: 校验后生成 UUID B
    API->>C: 提交请求，携带 UUID B
    C->>W: 各卡沿用 UUID B
```

入口记录两个 ID 的对应关系。调度器、协调器和各 GPU 工作进程沿用内部 UUID，关联排队、Prefill、每轮 Decode、取消、异常、资源回收和日志。

同一请求可以执行多轮 Decode，每轮的指令序号会变化，请求 UUID 保持不变。[会话 ID 和指令序号 process_protocol.h:53](../../src/distributed/process_protocol.h#L53)继续分别标识进程组会话和单次指令。同一请求的不同资源分配周期用[资源代次](#resource-generation)区分。GPU 资源槽位可复用，单独管理。两条通信链路如何编码 UUID 留给[协议设计](#ipc-design)讨论。

**取消必须定位到一次具体提交。** 图 4 中，A 的迟到取消消息只能匹配 UUID A，不能取消 B。断连时核对原请求对象，主动取消存在复用歧义时须提供额外标识，详见[第 3.1 项](#cancel-interface)。

<a id="request-state"></a>

### 1.2 请求状态定义

**2026-12-23 用户确认全项目按四个维度独立记录请求状态。** 每个副本的 C++ 请求生命周期管理模块用[请求 ID](#request-id)关联公共请求对象（Request）。主状态、执行阶段和结束原因按请求记录，资源回收状态按请求和参与执行的 GPU Worker 分别记录。各模型通过 Worker 报告执行情况、资源使用和回收进度。见 [TP-04U](../../project/TODO.md#tp-04u)。

| 维度 | 回答的问题 | 取值与含义 |
| --- | --- | --- |
| 请求主状态（Request State） | 请求处于生命周期的哪一步？ | `CREATED` 已创建、`WAITING` 等待调度、`RUNNING` 执行中、`FINISHING` 收尾中、`FINISHED` 请求处理和清理均已完成 |
| 执行阶段（Execution Phase） | 运行中的请求处于哪个计算阶段？ | [仅在 `RUNNING` 时有效](#phase-validity)。`NONE` 已准入但尚未开始计算、`PREFILL` 预填充、`DECODE` 解码。其他主状态下显示「—」 |
| 结束原因（Finish Reason） | [什么原因使请求进入收尾？](#finish-reason) | `NONE` 尚未确定、`EOS` 生成结束符、`STOP` 命中指定停止条件、`LENGTH` 达到长度上限、`CANCELLED` 已确认取消、`TIMEOUT` 超时、`ERROR` 执行异常 |
| 资源回收状态（Resource State） | 每个 Worker 上该请求的资源能否安全归还、是否已归还？ | 各 Worker 独立报告，取值见下表 |

| 资源回收状态 | 中文名称 | 对该请求在本卡所用资源的含义 |
| --- | --- | --- |
| `UNALLOCATED` | 未分配 | 尚未占用本卡请求资源 |
| `IN_USE` | 使用中 | 已占用资源，可能仍有设备访问 |
| `DRAINING` | 等待在途任务完成 | 已停止为该请求提交新计算，仍需确认此前提交的计算、异步拷贝或通信已结束对相关资源的访问 |
| `QUIESCENT` | 已停止访问 | 已确认相关访问全部结束，资源仍由该请求持有 |
| `RELEASED` | 已归还 | 已归还该请求持有的资源或解除相应引用，共享缓存可以继续保留 |
| `UNKNOWN` | 状态未知 | Worker 故障、通信中断或资源操作结果无法确认，禁止直接复用，见[异常转换规则](#resource-state-unknown) |

等待范围仅覆盖可能访问该请求待回收资源的任务，无需等整张 GPU 空闲。各卡回收进度不同的例子见[图 5](#fig-state-authority)，正常回收的两条路径见[图 10](#fig-resource-transitions)。

<a id="request-state-authority"></a>

### 2.1 公共请求状态修改权限

**2026-12-23 用户确认，只有本副本 C++ 推理协调进程中的请求生命周期管理模块可以修改公共请求状态。** 这项权限覆盖[请求主状态、执行阶段、结束原因和每个 GPU Worker 的资源回收状态](#request-state)，见 [TP-04V](../../project/TODO.md#tp-04v)。

其他模块通过事件或执行结果提供更新依据。调度器读取请求状态、报告调度决定，推理协调器汇总各卡的执行结果和异常。GPU Worker 和模型执行器维护本卡计算状态并报告资源使用和回收进度。即使与生命周期管理模块处于同一进程，调度器和协调器也不能直接改写公共请求对象中的状态。

<a id="fig-state-authority"></a>

**图 5　谁能修改公共请求状态**

以 TP2 请求在解码期间确认取消为例。上半部分展示各模块提供的信息，下半部分展示同一时刻的四个状态维度。图中只有请求生命周期管理模块写入公共请求对象。

```mermaid
flowchart TD
    API["Python 服务"] -->|转发取消请求| Life["请求生命周期管理模块"]
    Scheduler["请求调度器"] -->|报告调度决定| Life
    Coordinator["推理协调器"] -->|汇总各卡反馈| Life
    Life -->|更新四个维度的状态| Request["公共请求对象<br/>按内部 UUID 定位"]
    Request --- Main["请求主状态<br/>FINISHING"]
    Request --- Phase["执行阶段<br/>—（不适用）"]
    Request --- Reason["结束原因<br/>CANCELLED"]
    Request --- Resources["资源回收状态<br/>按卡记录"]
    Resources --- W0["Worker 0<br/>QUIESCENT"]
    Resources --- W1["Worker 1<br/>DRAINING"]
    style Life fill:#e5efff,stroke:#4172ae,color:#173a65
    style W0 fill:#e1f3ef,stroke:#28776a,color:#133e38
    style W1 fill:#fff1d6,stroke:#a96818,color:#603b09
```

确认取消后，请求进入 `FINISHING`，执行阶段立即失效。Worker 0 已停止访问，但仍持有资源。Worker 1 的异步拷贝仍在访问该请求的缓存，由该卡的 `DRAINING` 记录。两张卡都尚未归还资源。完整示例见[主状态与执行阶段的约束](#phase-validity)，[线程分工与同步方式](#batching-and-threads)另行讨论。

<a id="request-state-transitions"></a>

### 2.2 请求主状态转换

**2026-12-23 用户确认只允许下表中的七种主状态转换，未列出的转换一律禁止。** 请求对象创建时的初始状态为 `CREATED`。只有[请求生命周期管理模块](#request-state-authority)可以依据触发条件更新主状态，见 [TP-04Y](../../project/TODO.md#tp-04y)。

<a id="fig-transitions"></a>

**图 6　五种主状态与七条允许的转换**

正式抢占让请求回到等待队列，重新准入后可以继续运行。取消和异常都进入收尾流程。图中每条箭头对应下表的一条规则。

```mermaid
flowchart TD
    CREATED["CREATED<br/>已创建"] -->|正常入队| WAITING["WAITING<br/>等待调度"]
    WAITING -->|首次或再次准入| RUNNING["RUNNING<br/>执行中"]
    RUNNING -->|正式抢占| WAITING
    CREATED -->|入队前取消或异常| FINISHING["FINISHING<br/>收尾中"]
    WAITING -->|排队时取消、超时或异常| FINISHING
    RUNNING -->|结束、取消、超时或异常| FINISHING
    FINISHING -->|清理与资源回收完成| FINISHED["FINISHED<br/>已结束"]
    style WAITING fill:#e5efff,stroke:#4172ae,color:#173a65
    style RUNNING fill:#e1f3ef,stroke:#28776a,color:#133e38
    style FINISHING fill:#fff1d6,stroke:#a96818,color:#603b09
```

| 当前状态 | 目标状态 | 触发条件 |
| --- | --- | --- |
| `CREATED` | `WAITING` | 请求正常入队 |
| `CREATED` | `FINISHING` | 入队前取消或发生异常 |
| `WAITING` | `RUNNING` | 调度器准入，请求首次或再次获得执行资格 |
| `WAITING` | `FINISHING` | 排队期间取消、超时或发生异常 |
| `RUNNING` | `WAITING` | 请求被[正式抢占](#request-preemption)，退出运行集合并重新排队 |
| `RUNNING` | `FINISHING` | 生成正常结束、取消、超时或发生异常 |
| `FINISHING` | `FINISHED` | 确认[所有参与卡均未分配或已归还资源](#resource-finish-gate)，且其他请求清理工作全部完成 |

所有结束路径都必须经过 `FINISHING`，禁止从 `RUNNING` 直接进入 `FINISHED`。进入收尾后不能重新排队或恢复执行。`FINISHED` 是终态，已结束的请求不可重新激活。

<a id="request-preemption"></a>

#### 正式抢占与重新准入

调度器报告抢占或重新准入的决定，请求生命周期管理模块按上表更新主状态。抢占前后的请求连续性由 [TP-04W](../../project/TODO.md#tp-04w) 跟踪。 重新准入时各卡的准备和等待条件见[第 2.6.3 项](#readmission-sync)。

| 场景 | 主状态 | 请求如何处理 |
| --- | --- | --- |
| 仅跳过本轮 | 保持 `RUNNING` | 请求留在运行集合中，保留原执行阶段，本轮不参与计算 |
| 正式抢占 | `RUNNING → WAITING` | 退出运行集合并重新排队，执行阶段随即失效。保留原请求 ID、输入和已生成的 Token，抢占本身不结束请求 |
| 抢占后重新准入 | `WAITING → RUNNING` | 执行阶段重新生效。根据恢复情况重算或继续解码，已经返回给客户端的 Token 不重复发送 |

例如，请求已生成并返回 200 个 Token 后被抢占。即使恢复时需要重新计算这 200 个 Token，客户端接下来收到的仍应是第 201 个 Token。若抢占涉及归还资源，须先确认相关[在途任务已停止访问](#request-state)，仅凭 `WAITING` 无法判断资源是否可以复用。

<a id="preemption-policy"></a>

#### 抢占时机与请求选择（待讨论）

[TP-04X](../../project/TODO.md#tp-04x) 跟踪何时触发正式抢占、调度器如何选择被抢占的请求。抢占时需要保存哪些状态、重新准入后如何继续生成，另见[抢占后重新执行策略](#preemption-resume)。

<a id="execution-phase-transitions"></a>

### 2.3 执行阶段转换

**2026-12-24 用户确认，只有主状态为 `RUNNING` 的请求才有执行阶段。** [请求生命周期管理模块](#request-state-authority)在首次或再次准入后记录执行阶段。已准入但尚未开始预填充或解码时记为 `NONE`。一旦离开 `RUNNING`，执行阶段立即失效，表中用「—」表示不适用。见 [TP-04Z](../../project/TODO.md#tp-04z) 和[第 2.6.1 项](#phase-validity)。

<a id="fig-phase-transitions"></a>

**图 7　同一次 `RUNNING` 期间允许的执行阶段转换**

```mermaid
flowchart TD
    subgraph Active["请求主状态 RUNNING"]
        NONE["NONE<br/>已准入，尚未开始计算"] -->|首次预填充或抢占后重算| PREFILL["PREFILL<br/>预填充"]
        NONE -->|完整恢复后可直接解码| DECODE["DECODE<br/>解码"]
        PREFILL -->|预填充完成且需继续生成| DECODE
    end
    style NONE fill:#fff1d6,stroke:#a96818,color:#603b09
    style PREFILL fill:#e5efff,stroke:#4172ae,color:#173a65
    style DECODE fill:#e1f3ef,stroke:#28776a,color:#133e38
```

| 当前阶段 | 目标阶段 | 是否允许 | 触发条件或限制 |
| --- | --- | --- | --- |
| `NONE` | `PREFILL` | 允许 | 首次执行预填充，或抢占后需要重算 |
| `NONE` | `DECODE` | 允许 | 已完整恢复推理状态，具备直接解码条件 |
| `PREFILL` | `DECODE` | 允许 | 预填充完成，且需要继续生成 |
| `DECODE` | `PREFILL` | **禁止** | 抢占后需要重算时，先重新排队，获得执行资格后再开始预填充 |

正式抢占使请求进入 `WAITING`，生成结束、确认取消、超时或异常使运行中的请求进入 `FINISHING`。这两种退出都直接使执行阶段失效，无需先转到 `NONE`，也无需等待 GPU 停止访问。能否归还资源仍由[各卡的资源回收状态](#request-state)决定。

<a id="preemption-resume"></a>

#### 抢占后重新执行策略（待讨论）

2026-12-24 用户要求将此项单独列入 [TP-04X1](../../project/TODO.md#tp-04x1)。[图 7](#fig-phase-transitions)已确定允许的执行阶段转换。[重新准入后的跨卡等待规则](#readmission-sync)已确认。具体支持哪些恢复方式、何时选择哪一种，仍待讨论。

沿用[解码时已返回 200 个 Token 的例子](#request-preemption)，抢占前为 `RUNNING / DECODE`，重新排队后为 `WAITING / —`。下表只列再次进入 `RUNNING` 后的阶段。两种候选方案都应从第 201 个 Token 继续输出。

| 候选方案 | 重新准入后的执行阶段 | 如何继续生成 |
| --- | --- | --- |
| A. 重算（Recompute） | `NONE → PREFILL → DECODE` | 用原输入和已生成的 Token 重建缺失的推理状态，再继续解码。已返回的 Token 不重复发送 |
| B. 换出换入（Swap） | `NONE → DECODE` | 抢占时将推理状态换出到 CPU 内存，重新准入时换回 GPU。完整恢复并具备直接解码条件后继续生成 |

Qwen3.5 直接恢复解码需要各卡的 KV Cache、卷积历史和递归状态对齐到同一有效位置，下一步解码所需的 Token 和位置也必须正确。后续需讨论如何结合分层缓存验证这些条件、如何权衡重算与换出换入的开销，以及状态只能部分恢复时如何处理。

<a id="fig-chunked-prefill"></a>

#### 分块预填充期间的执行阶段

**2026-12-24 用户确认，同一请求在一次 `RUNNING` 期间的预填充分块共用一个 `PREFILL` 阶段。** 每完成一个中间块，已处理的 Token 数增加，执行阶段保持不变。等待下一块期间无需切回 `NONE`。最后一块完成且需要继续生成时，才转入 `DECODE`。若请求因[正式抢占](#request-preemption)重新排队或进入收尾，执行阶段立即失效。

**图 8　四轮预填充只发生一次从 `PREFILL` 到 `DECODE` 的转换**

假设输入共 8192 个 Token，每轮处理 2048 个。图中数字仅用于说明阶段变化，[块大小和每轮预算](#chunked-prefill-policy)仍待讨论。

```mermaid
flowchart TD
    subgraph PrefillPhase["PREFILL · 同一次预填充"]
        R1["第 1 轮 · 第 1 至 2048 个 Token"] --> R2["第 2 轮 · 第 2049 至 4096 个 Token"]
        R2 --> R3["第 3 轮 · 第 4097 至 6144 个 Token"]
        R3 --> R4["第 4 轮 · 第 6145 至 8192 个 Token"]
    end
    R4 -->|预填充完成且需继续生成| R5["第 5 轮 · DECODE<br/>继续生成"]
    style PrefillPhase fill:#e5efff,stroke:#4172ae,color:#173a65
    style R5 fill:#e1f3ef,stroke:#28776a,color:#133e38
```

<a id="finish-reason"></a>

### 2.4 结束原因的确定与修改（已确认）

**2026-12-24 用户确认，请求进入 `FINISHING` 时确定结束原因，进入 `FINISHED` 时保留该原因。** 由[请求生命周期管理模块](#request-state-authority)在切换主状态时同步写入，见 [TP-04AA](../../project/TODO.md#tp-04aa)。 其他模块读取这两个字段时须满足[第 2.6.2 项的一致性约束](#finish-reason-consistency)。

在 `CREATED`、`WAITING` 和 `RUNNING` 期间，结束原因为 `NONE`。正式抢占只让请求重新排队，结束原因仍为 `NONE`。从这三种主状态中的任一种进入 `FINISHING` 时，都要明确记录触发收尾的原因。清理完成后沿用该值，见[解码时确认取消的示例](#cancel-during-decode)。

<a id="finish-reason-update"></a>

#### 结束原因一经确定不可修改（已确认）

**2026-12-24 用户确认，每个请求的结束原因只允许从 `NONE` 写入一次具体值。** 一经确定，禁止覆盖或重置。迟到的取消、超时、执行结果和清理异常均不能改变已记录的原因。见 [TP-04AA1](../../project/TODO.md#tp-04aa1)。

例如，GPU 异常导致请求停止生成时，写入 `ERROR`。若先确认取消并写入 `CANCELLED`，随后 GPU 在清理时发生异常，结束原因仍为 `CANCELLED`。清理故障按同一请求 ID 单独记录并上报，资源安全性无法确认时仍禁止复用。

<a id="finish-reason-priority"></a>

#### 首次写入前的事件优先级（已确认）

**2026-12-24 用户确认，全项目共用同一套结束原因优先级。** 同时满足多个条件时，按下列顺序从左到右选择第一个有效原因。

**`ERROR` > `CANCELLED` > `TIMEOUT` > `EOS` > `STOP` > `LENGTH`**

模型执行器只报告事件和执行结果。C++ [请求生命周期管理模块](#request-state-authority)仅比较**同一请求在同一次裁决中已发现的有效结束条件**。`NONE` 表示尚未确定，不参与排序。只有一个候选时立即采用，无需等待其他事件。见 [TP-04AA2](../../project/TODO.md#tp-04aa2)。

`ERROR` 仅适用于独立发生的真实推理故障。取消操作引起的正常中止不计为 `ERROR`。原因一旦写入，即使后续收到优先级更高的事件，也要[保留原值](#finish-reason-update)，单独处理并上报故障。

<a id="fig-finish-reason"></a>

**图 9　请求生命周期管理模块如何确定唯一的结束原因**

```mermaid
flowchart TD
    Check["检查该请求的结束原因"] -->|已确定| Keep["保留原值<br/>后续故障单独处理"]
    Check -->|尚为 NONE| Count["检查本次裁决的有效候选数"]
    Count -->|零个| Skip["保持 NONE<br/>不触发收尾"]
    Count -->|一个| Single["立即采用该原因"]
    Count -->|多个| Choose["选择优先级最高的原因"]
    Single --> Write["进入 FINISHING<br/>同步写入唯一的结束原因"]
    Choose --> Write
    Write -->|清理完成| Done["进入 FINISHED<br/>保留原值"]
    style Choose fill:#fff1d6,stroke:#a96818,color:#603b09
    style Write fill:#e1f3ef,stroke:#28776a,color:#133e38
```

| 事件及发生时机 | 记录的结束原因 |
| --- | --- |
| 同一 Token 既是 EOS，又达到长度上限 | `EOS` |
| 同一次裁决发现用户取消和超时 | `CANCELLED` |
| 同一次裁决发现用户取消和独立的推理故障 | `ERROR` |
| 仅因取消而正常中止计算 | `CANCELLED` |
| 已写入 `CANCELLED`，随后收到 GPU 故障报告 | 保留 `CANCELLED`，另行上报故障 |

<a id="resource-state-transitions"></a>

### 2.5 资源回收状态转换（已确认）

#### 正常情况下的转换规则（已确认）

**2026-12-24 用户确认下表中的八条规则，允许五种转换，禁止三种直接转换。** 规则适用于同一请求在一个 GPU Worker 上的一次资源分配。各 Worker 报告本卡的资源使用和回收进度，由[请求生命周期管理模块](#request-state-authority)更新公共状态，见 [TP-04AB](../../project/TODO.md#tp-04ab)。

**可以跳过 `DRAINING`，但必须确认相关访问全部结束。** 停止提交新计算后，如果已确认此前的计算、异步拷贝和通信都不再访问待回收资源，可直接进入 `QUIESCENT`。此时请求仍持有资源，归还资源或解除相应引用后才进入 `RELEASED`。

<a id="fig-resource-transitions"></a>

**图 10　单个 GPU Worker 正常回收请求资源的两条路径**

图中仅展示允许的转换。从 `IN_USE` 开始回收时，两条路径都要求先停止提交新计算。

```mermaid
flowchart TD
    UNALLOCATED["UNALLOCATED<br/>未分配"] -->|分配成功| IN_USE["IN_USE<br/>请求持有资源"]
    IN_USE -->|仍有在途访问| DRAINING["DRAINING<br/>等待相关访问结束"]
    IN_USE -->|已确认无在途访问| QUIESCENT["QUIESCENT<br/>已停止访问，尚未归还"]
    DRAINING -->|确认相关访问全部结束| QUIESCENT
    QUIESCENT -->|完成归还或解除引用| RELEASED["RELEASED<br/>本次分配结束"]
    style IN_USE fill:#e5efff,stroke:#4172ae,color:#173a65
    style DRAINING fill:#fff1d6,stroke:#a96818,color:#603b09
    style QUIESCENT fill:#e1f3ef,stroke:#28776a,color:#133e38
    style RELEASED fill:#d9ead3,stroke:#38761d,color:#244619
```

| 当前状态 | 目标状态 | 是否允许 | 触发条件或限制 |
| --- | --- | --- | --- |
| `UNALLOCATED` | `IN_USE` | 允许 | 成功分配资源 |
| `IN_USE` | `DRAINING` | 允许 | 已停止提交新计算，仍有在途任务访问相关资源 |
| `IN_USE` | `QUIESCENT` | 允许 | 已停止提交新计算，且已确认没有在途任务访问相关资源 |
| `IN_USE` | `RELEASED` | **禁止** | 不能跳过停止访问的安全确认 |
| `DRAINING` | `QUIESCENT` | 允许 | 已确认相关设备访问全部结束 |
| `DRAINING` | `RELEASED` | **禁止** | 必须先进入 `QUIESCENT` |
| `QUIESCENT` | `RELEASED` | 允许 | 已完成资源归还或解除本请求持有的引用 |
| `RELEASED` | `IN_USE` | **禁止** | 本次资源分配已经结束，后续重新分配属于新的周期 |

例如，请求 A 在本卡只剩一页 KV Cache 待归还。即使最后一次写入已完成，只要还有异步拷贝读取该页，回收时就须进入 `DRAINING`。如果所有相关访问都已确认结束，就可以直接进入 `QUIESCENT`。解除 A 对该页的引用后，A 在本卡的资源状态为 `RELEASED`，共享缓存仍可保留该页。

<a id="resource-state-unknown"></a>

#### 异常情况下的转换规则（已确认）

**2026-12-24 用户确认以下七种场景的处理规则。** GPU Worker 崩溃、无响应、通信中断或资源操作结果无法确认时，[请求生命周期管理模块](#request-state-authority)将受影响请求在该 Worker 上的资源状态标记为 `UNKNOWN`。在状态查明前禁止复用相关资源，见 [TP-04AB1](../../project/TODO.md#tp-04ab1)。 此时请求主状态[进入或保持 `FINISHING`](#fig-unknown-finishing)。

| 场景 | 处理方式 |
| --- | --- |
| GPU Worker 崩溃、无响应或通信中断 | 进入 `UNKNOWN` |
| 资源分配指令已发送，执行结果未知 | 进入 `UNKNOWN` |
| 资源归还指令已发送，未收到归还确认 | 进入 `UNKNOWN` |
| 恢复通信，确认已停止新提交，仍有在途任务访问资源 | 从 `UNKNOWN` 转入 `DRAINING` |
| 确认相关访问全部结束，资源仍由请求持有 | 从 `UNKNOWN` 转入 `QUIESCENT` |
| 确认本次分配的资源已经归还或相应引用已解除 | 从 `UNKNOWN` 转入 `RELEASED` |
| 无法恢复通信或无法确认资源安全 | 保持 `UNKNOWN`，隔离相关资源，交由进程故障恢复机制处理 |

<a id="fig-resource-unknown"></a>

**图 11　如何根据核实结果处理未知的资源状态**

```mermaid
flowchart TD
    Worker["Worker 故障或通信中断"] --> UNKNOWN["UNKNOWN<br/>禁止复用，核实资源状态"]
    Allocate["分配结果未知"] --> UNKNOWN
    Release["归还未获确认"] --> UNKNOWN
    UNKNOWN -->|已停止新提交，仍有在途访问| DRAINING["DRAINING<br/>等待访问结束"]
    UNKNOWN -->|访问已结束，仍持有资源| QUIESCENT["QUIESCENT<br/>等待归还"]
    UNKNOWN -->|已确认归还| RELEASED["RELEASED<br/>本次分配结束"]
    UNKNOWN -->|无法恢复通信或确认安全| Isolate["保持 UNKNOWN 并隔离资源<br/>交由进程故障恢复机制处理"]
    style UNKNOWN fill:#fde8e6,stroke:#b84a44,color:#702822
    style Isolate fill:#fff1d6,stroke:#a96818,color:#603b09
```

例如，归还指令发出后通信中断，不能仅凭超时或通信恢复就判定资源已归还。若核实 Worker 已完成归还、只是确认消息丢失，可以直接记录 `RELEASED`，无需重复归还，见[图 26](#fig-release-retry)。若只确认访问已停止、请求仍持有资源，则先记录 `QUIESCENT`，再按[正常回收流程](#fig-resource-transitions)完成归还。

<a id="resource-generation"></a>

#### 抢占后重新分配与资源代次（已确认）

**2026-12-24 用户确认全项目统一使用资源代次（Resource Generation）。** 同一请求被抢占后，若归还原资源并重新分配，内部请求 ID 保持不变，资源代次递增。即使再次分到同一个 GPU 资源槽位，也能区分前后两次分配，见 [TP-04AB2](../../project/TODO.md#tp-04ab2)。

| 标识 | 用途 | 何时变化 |
| --- | --- | --- |
| [内部请求 ID](#request-id)（UUID） | 标识同一个请求 | 创建请求时生成，直到请求结束都不变 |
| 资源代次（Resource Generation） | 标识该请求的一次资源分配周期 | 首次分配时确定，归还后重新分配时递增 |
| 指令序号（Command ID） | 标识一次执行指令 | 每次发出新指令时更新 |

**只要沿用原资源，就沿用原代次。** 分块 Prefill、连续 Decode、跳过一轮调度，以及抢占后仍保留原资源，都不会改变代次。原分配进入 `RELEASED` 后，该周期结束。重新分配时，新一代从 `UNALLOCATED` 开始，分配成功后进入 `IN_USE`。

<a id="fig-resource-generation"></a>

**图 12　同一请求重新分配资源后，如何处理上一代迟到的归还确认**

```mermaid
sequenceDiagram
    participant L as C++ 请求生命周期管理模块
    participant W as GPU Worker 0
    Note over L,W: 请求 A 的内部 UUID 始终不变
    W->>L: 第 1 代分配成功
    L->>L: 第 1 代进入 IN_USE
    Note over L,W: 请求被抢占，停止提交新计算
    W->>L: 确认第 1 代的相关访问已全部结束
    L->>L: 第 1 代进入 QUIESCENT
    W->>L: 确认第 1 代资源已归还
    L->>L: 第 1 代进入 RELEASED
    Note over L,W: 请求重新准入，第 2 代从 UNALLOCATED 开始
    W->>L: 第 2 代分配成功
    L->>L: 第 2 代进入 IN_USE
    W-->>L: 第 1 代的重复归还确认迟到
    L->>L: 忽略旧确认，第 2 代保持 IN_USE
```

[请求生命周期管理模块](#request-state-authority)按内部请求 ID、GPU Worker 和资源代次核对反馈。若是指令应答，还需核对对应的指令序号。旧代次的迟到消息不能修改当前代次的资源状态，也不能触发重复归还。

**代次只用于识别分配周期。** 仍须按[正常回收规则](#fig-resource-transitions)确认相关访问已经结束。资源状态为 [`UNKNOWN`](#resource-state-unknown) 时，禁止通过增加代次复用尚未确认安全的资源。抢占后选择重算还是换出再换入，留给[抢占后重新执行策略](#preemption-resume)单独讨论。

<a id="state-consistency"></a>

### 2.6 四个维度之间的一致性约束（已确认）

<a id="phase-validity"></a>

#### 2.6.1 主状态与执行阶段（已确认）

**2026-12-24 用户确认，执行阶段仅在 `RUNNING` 时有效**，见 [TP-04Z1](../../project/TODO.md#tp-04z1)。请求生命周期管理模块在更新主状态时同步更新阶段的有效性。「—」仅用于展示不适用，执行阶段仍只有三个取值。

| 请求主状态 | 有效的执行阶段 | 能否参与本轮模型计算 |
| --- | --- | --- |
| `CREATED` | — | 否，尚未入队 |
| `WAITING` | — | 否，须先准入 |
| `RUNNING` | `NONE`、`PREFILL`、`DECODE` | 由调度器选择。开始计算时进入或保持相应阶段 |
| `FINISHING` | — | 禁止提交新计算，按卡跟踪在途访问 |
| `FINISHED` | — | 否，请求已结束 |

例如，在[连续批处理](#batching-and-threads)的讨论场景中，若本轮选中 A、B、C，仍在排队的 D 只出现在请求总览中，显示为 `WAITING / —`。另一个处于 `RUNNING` 的请求即使本轮未选中，也可保留原执行阶段。

<a id="finish-reason-consistency"></a>

#### 2.6.2 主状态与结束原因（已确认）

**2026-12-24 用户确认以下五条约束。** [第 2.4 项](#finish-reason)规定如何选定结束原因。本节规定调度器、推理协调器等模块在同一次读取中可以看到哪些组合，见 [TP-04Z2](../../project/TODO.md#tp-04z2)。

1. **收尾前没有结束原因。** 在 `CREATED`、`WAITING` 和 `RUNNING` 时，结束原因必须为 `NONE`。正式抢占后重新排队也遵守这条规则。
2. **开始收尾后必须有具体原因。** 在 `FINISHING` 和 `FINISHED` 时，结束原因必须为非 `NONE` 的值。
3. **主状态与结束原因同步更新。** 从创建、等待或运行进入 `FINISHING` 时，[请求生命周期管理模块](#request-state-authority)将主状态变更和结束原因写入作为一次不可分割的逻辑操作。其他模块只能读到更新前或更新后的完整组合。
4. **结束原因只写一次。** 一旦确定，任何后续事件都不得覆盖或重置该值。转入 `FINISHED` 时沿用原值。
5. **收尾异常单独记录。** 按同一请求 ID 记录并上报清理故障，保留触发收尾的原始原因。

<a id="fig-finish-reason-consistency"></a>

**图 13　运行中确认取消时，其他模块能读到的主状态与结束原因**

```mermaid
flowchart TD
    Created["CREATED<br/>结束原因 = NONE"] -->|入队| Waiting["WAITING<br/>结束原因 = NONE"]
    Waiting -->|准入| Running["RUNNING<br/>结束原因 = NONE"]
    Running -->|确认取消，同步更新两个字段| Finishing["FINISHING<br/>结束原因 = CANCELLED"]
    Finishing -->|清理完成，保留原值| Finished["FINISHED<br/>结束原因 = CANCELLED"]
    style Running fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Finishing fill:#fff1d6,stroke:#a96818,color:#603b09
    style Finished fill:#d9ead3,stroke:#38761d,color:#244619
```

图中确认取消的那一步，调度器只能读到 `RUNNING / NONE` 或 `FINISHING / CANCELLED`。禁止出现 `RUNNING / CANCELLED` 或 `FINISHING / NONE`。即使随后清理失败，结束原因仍为 `CANCELLED`。具体同步方式留给[线程设计](#batching-and-threads)讨论。

<a id="cancel-during-decode"></a>

**解码时确认取消的示例**　假设单卡正在计算第 100 个 Token。确认取消后，生命周期管理模块将主状态改为 `FINISHING`，同时写入 `CANCELLED` 并使执行阶段失效。调度器不再选取该请求，协调器停止提交新计算。此前提交的任务仍可能访问资源。

| 时点 | 主状态 | 执行阶段 | 结束原因 | 本卡资源回收状态 |
| --- | --- | --- | --- | --- |
| 正在解码 | `RUNNING` | `DECODE` | `NONE` | `IN_USE` |
| 已确认取消，GPU 仍在访问资源 | `FINISHING` | — | `CANCELLED` | `DRAINING` |
| 已确认相关访问全部结束，资源尚未归还 | `FINISHING` | — | `CANCELLED` | `QUIESCENT` |
| 资源已归还，请求清理完成 | `FINISHED` | — | `CANCELLED` | `RELEASED` |

多卡回收进度不同的示例见[图 5](#fig-state-authority)。

<a id="state-resource-consistency"></a>

#### 2.6.3 主状态与资源回收状态（已确认）

**2026-12-24 用户确认下表的 30 种组合和五条约束。** [请求生命周期管理模块](#request-state-authority)按请求逐卡核对主状态与资源回收状态，见 [TP-04Z3](../../project/TODO.md#tp-04z3)。表中「有条件」的组合仅在下文指定的场景成立。即使组合合法，提交计算前仍须满足调度和资源安全条件。

| 请求主状态 | `UNALLOCATED` | `IN_USE` | `DRAINING` | `QUIESCENT` | `RELEASED` | `UNKNOWN` |
| --- | --- | --- | --- | --- | --- | --- |
| `CREATED` | 允许 | 禁止 | 禁止 | 禁止 | 禁止 | 禁止 |
| `WAITING` | 允许 | 有条件 | 有条件 | 有条件 | 允许 | 禁止 |
| `RUNNING` | 有条件 | 允许 | 禁止 | 禁止 | 禁止 | 禁止 |
| `FINISHING` | 允许 | 有条件 | 允许 | 允许 | 允许 | 允许 |
| `FINISHED` | 允许 | 禁止 | 禁止 | 禁止 | 允许 | 禁止 |

1. **抢占后可保留资源。** 创建和首次排队时尚未分配 GPU 请求资源。[正式抢占](#request-preemption)后，请求回到 `WAITING`。保留原资源时可处于 `IN_USE`，确认能安全恢复后才可重新准入。若决定归还，允许在队列中经历 `DRAINING` 和 `QUIESCENT`，完成归还后才可重新准入。
2. **允许先准入、后分配。** 首次准入或归还后重新准入时，可短暂处于 `RUNNING / UNALLOCATED`。分配成功前禁止提交依赖这些资源的计算。归还后重新分配须使用新的[资源代次](#resource-generation)。
3. **收尾进度按卡记录。** 进入 `FINISHING` 后，协调器立即停止为该请求提交新计算。在 Worker 完成停止提交的操作前，允许短暂保留 `IN_USE`。各卡按[正常回收规则](#fig-resource-transitions)或[异常转换规则](#resource-state-unknown)分别推进。若请求在排队时被取消，从未为它分配资源的卡保持 `UNALLOCATED`。
4. **资源状态未知时停止推理并隔离资源。** 任一参与卡的资源状态变为 `UNKNOWN` 时，受影响的请求进入或保持 `FINISHING`，禁止复用相关资源。恢复通信后只继续核实和清理，已进入收尾的请求不能恢复推理。
5. **所有参与卡满足条件后才能结束。** 每张卡都须为 `UNALLOCATED`（未占用请求资源）或 `RELEASED`（已归还资源或解除引用），且其余请求清理工作全部完成，才允许 `FINISHING → FINISHED`。若因通信故障等原因无法确认分配结果，须按 `UNKNOWN` 处理，不能当作未分配。

<a id="fig-preemption-resources"></a>

**图 14　正式抢占后，保留原资源和归还资源的两条路径**

```mermaid
flowchart TD
    Run["RUNNING<br/>IN_USE"] -->|抢占后保留资源| Keep["WAITING<br/>IN_USE"]
    Run -->|抢占后停止提交，仍有在途访问| Drain["WAITING<br/>DRAINING"]
    Run -->|抢占后停止提交，确认无在途访问| Quiet["WAITING<br/>QUIESCENT"]
    Drain -->|确认访问结束| Quiet
    Quiet -->|完成归还| Released["WAITING<br/>RELEASED"]
    Released -->|重新准入，开启新代次| New["RUNNING<br/>UNALLOCATED"]
    New -->|分配成功| Ready["RUNNING<br/>IN_USE"]
    Keep -->|确认可安全恢复，重新准入| Ready
    style Drain fill:#fff1d6,stroke:#a96818,color:#603b09
    style Quiet fill:#fff1d6,stroke:#a96818,color:#603b09
    style Ready fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图 14 展示单卡的资源变化。多卡重新准入时，保留原资源的卡须确认可安全继续使用，归还原资源的卡须完成上一代回收。满足这些条件后，请求可以回到 `RUNNING`，无需等所有卡完成新一轮资源分配和状态恢复。

<a id="readmission-sync"></a>

**抢占后重新准入的跨卡等待规则（已确认）**

**2026-12-24 用户确认，重新准入后，各 Worker 独立准备本卡资源，按实际数据依赖推进计算。** 协调器不得在本地计算前额外要求所有卡报告准备完成。需要恢复共同前缀时，先确定各卡都能恢复的位置，再由各卡独立恢复，最后确认全部成功后共同启用。见 [TP-04W1](../../project/TODO.md#tp-04w1) 和 [TP-04W2](../../project/TODO.md#tp-04w2)。

| 操作 | 是否需要等待其他卡 | 执行条件 |
| --- | --- | --- |
| 本卡申请显存 | 无需等待 | 本卡满足分配条件即可申请 |
| 本卡分配 KV Cache | 无需等待 | 按本卡资源预算分配，遵守[资源代次规则](#resource-generation) |
| 本卡回载缓存 | 无跨卡依赖时无需等待 | 恢复范围已确定，本卡可独立读取缓存 |
| 本卡恢复卷积历史和递归状态 | 无跨卡依赖时无需等待 | 各卡独立恢复到约定位置，并校验本卡状态 |
| 确定多卡共同恢复位置 | 需要 | 协调器收齐参与卡的有效位置，取满足请求边界的最大共同位置 |
| 执行已满足依赖的本地计算 | 无需等待 | 本卡资源和输入已就绪，计算不依赖尚未启用的共同状态 |
| 启用共同恢复的状态 | 需要 | 所有参与卡确认在同一位置恢复成功后，才允许使用这份状态 |
| 执行依赖其他卡结果的计算 | 需要 | 等所需数据或集合通信结果就绪，其他独立任务可继续 |

**从头重算的例子。** 假设 TP4 已选定从头重算，四张卡同时开始准备资源，本地输入均已就绪。Worker 0、3 在第 10 毫秒就能开始本地计算，Worker 1 在第 15 毫秒开始。即使 Worker 2 到第 50 毫秒才准备好，前三张卡也只需在依赖它的结果时等待，见[图 17](#fig-worker-overlap)。时间仅用于说明执行顺序。

**恢复共同前缀的例子。** [图 19](#fig-common-restore)展示多卡位置协商与共同启用。某张卡提前完成回载，可以继续处理不依赖该前缀的工作。若有卡未确认成功，任何卡都不得使用这份共同状态。资源状态无法确认时，按[异常回收规则](#fig-unknown-finishing)处理。直接进入 `DECODE` 仍须满足[完整恢复条件](#execution-phase-transitions)。

上述规则只约定何时需要跨卡等待。具体采用重算（Recompute）还是换出换入（Swap），仍由[抢占后重新执行策略](#preemption-resume)单独讨论。

<a id="fig-admission-resources"></a>

**图 15　单卡首次准入后分配资源，再开始预填充的示例**

```mermaid
flowchart TD
    Waiting["WAITING<br/>UNALLOCATED"] -->|首次准入| Admitted["RUNNING · NONE<br/>UNALLOCATED"]
    Admitted -->|资源分配成功| Allocated["RUNNING · NONE<br/>IN_USE"]
    Allocated -->|开始预填充| Prefill["RUNNING · PREFILL<br/>IN_USE"]
    Prefill -->|预填充完成，继续生成| Decode["RUNNING · DECODE<br/>IN_USE"]
    style Admitted fill:#fff1d6,stroke:#a96818,color:#603b09
    style Allocated fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中的 `NONE` 表示[已准入但尚未开始计算](#phase-validity)。多卡场景中，本卡分配与其他卡计算可以重叠，见[图 17](#fig-worker-overlap)。

<a id="fig-unknown-finishing"></a>

**图 16　任一卡的资源状态未知时，请求如何收尾**

```mermaid
flowchart TD
    Fault["任一参与卡的资源状态无法确认"] --> Hold["请求进入或保持 FINISHING<br/>该卡标记 UNKNOWN，隔离相关资源"]
    Hold --> Check["核实该卡的访问和归还情况"]
    Check -->|仍无法确认| Isolate["保持隔离，交由进程故障恢复机制处理"]
    Isolate -->|取得新的核实结果| Check
    Check -->|停止提交，仍有在途访问| Drain["该卡 DRAINING"]
    Drain -->|确认访问结束| Quiet["该卡 QUIESCENT"]
    Check -->|访问已结束，仍持有资源| Quiet
    Quiet -->|归还资源或解除引用| Released["该卡 RELEASED"]
    Check -->|已确认归还| Released
    Released --> Wait["FINISHING<br/>核对其余各卡和请求清理进度"]
    Wait -->|所有参与卡均未分配或已归还，其他清理完成| Done["FINISHED"]
    style Hold fill:#fde8e6,stroke:#b84a44,color:#702822
    style Done fill:#d9ead3,stroke:#38761d,color:#244619
```

首次进入收尾时，按[结束事件优先级](#finish-reason-priority)确定原因并[同步更新主状态](#finish-reason-consistency)。若请求已在收尾，保留原结束原因，单独记录故障。各卡如何从 `UNKNOWN` 恢复到已核实的资源状态见[图 11](#fig-resource-unknown)。

<a id="resource-finish-gate"></a>

**TP4 示例**　假设请求已进入 `FINISHING`，其他清理工作均已完成，只剩 Worker 2 持有该请求的资源。

| 时点 | Worker 0 | Worker 1 | Worker 2 | Worker 3 | 请求主状态 |
| --- | --- | --- | --- | --- | --- |
| Worker 2 仍有在途访问 | `RELEASED` | `RELEASED` | `DRAINING` | `RELEASED` | `FINISHING` |
| Worker 2 已停止访问，尚未归还 | `RELEASED` | `RELEASED` | `QUIESCENT` | `RELEASED` | `FINISHING` |
| Worker 2 确认归还 | `RELEASED` | `RELEASED` | `RELEASED` | `RELEASED` | `FINISHED` |

这项检查只决定该请求何时结束。各卡可以继续执行已满足条件的其他任务，见[图 20](#fig-request-cleanup)。

<a id="phase-resource-consistency"></a>

#### 2.6.4 执行阶段与资源回收状态（已确认）

**2026-12-24 用户确认，各 GPU Worker 独立准备本卡资源，满足本地执行条件后即可开始计算。** 不在计算前额外设置要求所有卡就绪的全局同步屏障（Barrier）。仅在跨卡数据依赖、集合通信和故障协调等必要位置同步，见 [TP-04Z4](../../project/TODO.md#tp-04z4)。

[请求生命周期管理模块](#request-state-authority)为同一请求维护一个公共执行阶段，并按 Worker 记录资源回收状态。只有请求处于 `RUNNING` 时才适用下表。各卡按同一轮执行计划工作，分别检查本卡资源和输入是否就绪。某张卡仍在准备资源时，其他卡可以执行不依赖该卡结果的本地计算。

| 请求执行阶段 | 本卡 `UNALLOCATED` | 本卡 `IN_USE` |
| --- | --- | --- |
| `NONE` | 允许，已准入，尚未完成本卡分配 | 允许，已持有资源，请求尚未开始计算 |
| `PREFILL` | 有条件允许，请求已开始预填充，本卡仍在准备资源 | 允许，本卡所需资源和输入就绪后可执行预填充 |
| `DECODE` | 有条件允许，请求已进入解码阶段，本卡仍在准备资源 | 允许，本卡所需资源、解码上下文和输入就绪后可执行解码 |

**本卡资源未就绪时，禁止执行依赖这些资源的计算。** 表中「有条件允许」仅表示请求阶段与单卡准备进度可以不同。`IN_USE` 表示请求持有资源，Worker 仍须检查当前操作的数据依赖。各卡不得自行推进请求阶段或跳过[阶段转换条件](#execution-phase-transitions)。例如，抢占后直接进入 `DECODE` 仍须完整恢复推理状态。

<a id="fig-worker-overlap"></a>

**图 17　TP4 预填充期间，Worker 2 分配资源与其他三张卡的本地计算可以重叠**

```mermaid
flowchart TD
    Plan["同一请求，执行阶段 PREFILL"]
    Plan --> W0["Worker 0<br/>IN_USE"]
    Plan --> W1["Worker 1<br/>IN_USE"]
    Plan --> W2["Worker 2<br/>UNALLOCATED"]
    Plan --> W3["Worker 3<br/>IN_USE"]
    W0 --> C0["本卡计算"]
    W1 --> C1["本卡计算"]
    W2 --> Ready["本卡分配成功<br/>IN_USE"]
    Ready --> C2["本卡计算"]
    W3 --> C3["本卡计算"]
    C0 --> Reduce["本轮 AllReduce<br/>按约定顺序参与集合通信"]
    C1 --> Reduce
    C2 --> Reduce
    C3 --> Reduce
    Reduce --> Next["归约结果就绪后<br/>各卡继续依赖该结果的计算"]
    style W2 fill:#fff1d6,stroke:#a96818,color:#603b09
    style Ready fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Reduce fill:#e5efff,stroke:#4172ae,color:#173a65
```

图中 Worker 0、1、3 的本地输入已就绪，可以先算各自的分片。Worker 2 完成本卡准备后再计算自己的分片。四张卡必须按相同顺序参与约定的集合通信，任何依赖本轮归约结果的操作都须等结果就绪。

若 Worker 2 分配失败，它须向协调器报告故障。协调器组织各卡中止受影响的任务，避免其他卡一直等待 Worker 2 参与集合通信。若无法确认分配结果，按[资源状态未知时的收尾规则](#fig-unknown-finishing)隔离资源。请求结束时仍须[逐卡确认资源回收](#resource-finish-gate)。

<a id="fig-decode-coordination"></a>

**图 18　TP2 的一次 Decode 任务如何跨越多个模型层**

```mermaid
sequenceDiagram
    participant S as 请求调度器
    participant C as 推理协调器
    participant A as Worker 0
    participant B as Worker 1
    S->>C: 提交本轮执行计划
    C->>A: 下发本轮 Decode 任务
    C->>B: 下发本轮 Decode 任务
    loop 由各卡执行器按模型顺序推进
        par Worker 0 本地计算
            A->>A: 执行本层已就绪的算子
        and Worker 1 本地计算
            B->>B: 执行本层已就绪的算子
        end
        opt 本层需要集合通信
            Note over A,B: 两卡直接执行集合通信，按依赖使用结果
        end
        Note over A,B: 无需向协调器申请进入下一层
    end
    A-->>C: 返回本轮所需结果
    B-->>C: 返回本轮所需结果
    C-->>S: 核对必要结果，反馈本轮进度
```

图中两卡的本地计算可以重叠，返回顺序也可不同。假设模型有 32 层，每张卡收到一次 Decode 任务即可推进全部 32 层。即使多层都需要集合通信，协调器也无需逐层下发指令。详见[协调器与 Worker 的六条执行约定](#coordinator-execution-scope)。

<a id="cancel-interface"></a>

### 3.1 取消接口与目标定位

**2026-12-24 用户确认保留[双层请求 ID](#request-id)，引擎内部始终按本次提交的 UUID 取消。** 客户端可指定外部 ID，省略时由 Python 服务入口自动生成。排队和执行期间拒绝重复的外部 ID，请求结束后仍可复用。每次提交由服务端独立生成内部 UUID，客户端无需自行生成 UUID。

| 取消入口 | 已确认的目标定位规则 | 现有普通 TP 服务行为 |
| --- | --- | --- |
| [普通聊天断连取消](../../project/TODO.md#tp-04s2) | 优先通过中断本次 HTTP 请求取消。Python 服务入口核对该 HTTP 请求绑定的原请求对象，使用该对象绑定的内部 UUID。即使外部 ID 已被新请求复用，也不得改用新请求的 UUID | [流式断连 qwen3_process_server.py:508](../../tools/weaveinfer/qwen3_process_server.py#L508)和[非流式断连 qwen3_process_server.py:605](../../tools/weaveinfer/qwen3_process_server.py#L605)均传入原请求对象，取消前[校验对象身份 qwen3_process_server.py:250](../../tools/weaveinfer/qwen3_process_server.py#L250) |
| [客户端主动取消](../../project/TODO.md#tp-04s3) | 必须唯一确定本次提交。外部 ID 存在复用歧义时，须额外提供能区分两次提交的标识。缺失、失配或无法确认目标时，不向引擎发送取消指令 | [现有 DELETE 接口 qwen3_process_server.py:568](../../tools/weaveinfer/qwen3_process_server.py#L568)仅按外部 ID 查找当前请求，无法据此区分旧请求和复用该 ID 的新请求 |

确认目标后，Python 服务入口将取消事件与该 UUID 绑定。C++ 请求生命周期管理模块按[状态修改权限](#request-state-authority)和[结束原因裁决规则](#finish-reason-priority)处理。取消不代表 GPU 已停止访问或资源已归还，仍须遵循[请求收尾规则](#nonblocking-cleanup)。两条路径见[图 22](#fig-cancel-target)。

<a id="cancel-interface-details"></a>

#### 取消接口细节（集中确认）

1. **主动取消与旧接口兼容。** 额外标识由谁生成，客户端如何在排队或生成期间取得并传回？服务端如何判断仅凭外部 ID 能否唯一定位提交？旧客户端缺少额外标识且目标有歧义时如何反馈？
2. **重复和迟到的取消。** 同一提交已收到取消或已经结束时，接口分别返回什么？已确定的结束原因保持不变。
3. **取消结果反馈。** 接口何时返回，如何让调用方区分已收到取消指令、请求已停止生成和资源已归还？

<a id="lifecycle-stop-scope"></a>

### 故障影响范围最小化（已确认）

**2026-12-24 用户确认，取消、超时和异常只应中止受影响的工作。** 按计算、通信和资源的实际依赖判断范围。下列六条原则与[最小必要同步原则](#minimal-sync)共同适用，见[图 23](#fig-fault-scope)。

1. **请求级故障只处理该请求。** 停止为它安排新计算，其他请求在执行条件满足时继续。
2. **批次级故障只处理受影响的批次。** 仅该批次结果不可信且共享资源、通信组和设备状态仍可靠时，停止使用该批次的结果，其他批次可以继续。
3. **进程组级故障只停止受影响的组。** 组状态不可信时停止接单和提交新计算，禁止用部分卡的结果继续推理。
4. **健康的独立副本继续服务。** 一个 TP 组出错，无需让不依赖故障资源或通信组的副本停机或等待恢复。
5. **禁止为取消普通请求而终止 GPU Worker。** 已提交的共享计算和集合通信必须遵守原有依赖与通信顺序。
6. **资源安全性无法确认时必须隔离。** 将受影响的资源标为 [`UNKNOWN`](#resource-state-unknown)，禁止复用。若无法确认共享资源或通信组仍然安全，隔离范围须覆盖依赖它们的任务。

| 场景 | 已确认的处理方式 | 其他任务如何处理 |
| --- | --- | --- |
| 用户主动取消 A | 按[内部 UUID](#cancel-interface)停止 A 的后续调度 | B、C 继续 |
| 客户端断开 A 的连接 | 核对原请求对象，只取消 A | 复用同一外部 ID 的新请求不受影响 |
| A 超过请求时限 | A 进入收尾，停止为 A 提交新计算 | 请求超时本身不触发整组退出 |
| A 的参数非法 | 拒绝 A | 已接收的有效请求继续 |
| A 独占的资源分配明确失败 | 视资源条件等待或终止 A，已获准执行的请求重新排队须遵守[正式抢占规则](#request-preemption) | 确认故障局限于 A 时，其他请求继续。分配结果不明时先隔离 |
| A、B、C 同批执行时 A 被取消 | 组健康时，按约定顺序安全完成在途批次，丢弃 A 的迟到生成结果，后续批次移除 A | B、C 继续使用有效结果。任何卡都不能单方面跳过本轮集合通信 |
| 单个 GPU Worker 崩溃 | 停止该 Worker 所属的受影响 TP 组，按[进程组故障流程](#gpu-worker-lifecycle)回收 | 其他健康的独立副本继续服务 |
| NCCL 集合通信故障 | 协调中止受影响通信组的通信，停止使用不完整的结果 | 停止依赖故障通信组的任务，独立副本继续 |
| CUDA 上下文发生不可恢复的错误 | 隔离并重建受影响的进程组，重新[确认就绪](#worker-local-load)后才可接单 | 不重启其他健康的独立副本 |

取消 A 后，仍要处理 A 的资源回收确认。若随后发生独立的组级故障，应按组级范围处置，保留 A [已确定的结束原因](#finish-reason-update)，单独上报故障。每个请求仍须满足[请求结束条件](#resource-finish-gate)。

<a id="stop-coordination"></a>

### 3.2 事件传递与中止协调（已确认）

**2026-12-24 用户确认，请求生命周期管理模块统一裁决请求是否结束，推理协调器负责协调相关 GPU Worker 安全停止任务。** 各模块按[故障影响范围](#lifecycle-stop-scope)处理，见[图 24](#fig-stop-coordination)和 [TP-04S11](../../project/TODO.md#tp-04s11)。

| 事件 | 谁发现、向谁报告 |
| --- | --- |
| 用户主动取消或客户端断连 | Python 服务入口按[取消目标定位规则](#cancel-interface)核对原请求，向 C++ 请求生命周期管理模块转发带内部 UUID 的取消事件 |
| 请求超过时限 | 超时检测模块向请求生命周期管理模块报告目标请求超时 |
| GPU 计算、集合通信或本卡清理失败 | 仍能通信的 Worker 向推理协调器报告故障，协调器将故障及受影响的请求报告给生命周期管理模块 |
| GPU Worker 崩溃或失联 | 推理协调器通过[进程组监控](#gpu-worker-lifecycle)发现故障，直接报告给生命周期管理模块，无需等待失效 Worker 自行上报 |

**普通取消或请求超时。** 生命周期管理模块按[结束原因优先级](#finish-reason-priority)裁决。确认结束时，将请求转入 `FINISHING` 并写入原因，通知调度器和协调器。调度器不再选取该请求，协调器停止下发该请求的新计算，通知持有其资源或仍有在途任务的 Worker 收尾。

各 Worker 按本卡依赖安全完成已提交的工作，确认相关访问结束后独立归还资源并异步报告进度。普通取消无需强制中断每个 CUDA 算子，也不得额外设置全局同步屏障。若 A 和 B 共用健康的在途批次，各卡按原顺序完成必要的集合通信，保留 B 的有效结果，丢弃 A 的迟到生成结果。无关任务遵循[收尾期间继续执行的规则](#nonblocking-cleanup)。

**通信或进程组故障。** 协调器停止下发受影响的任务，协调仍可响应的参与方中止故障通信。生命周期管理模块逐请求裁决，已确定结束原因的请求保留原值，另行记录故障。各 Worker 报告实际清理结果，协调器逐卡异步转交。生命周期管理模块按请求、Worker 和[资源代次](#resource-generation)核对反馈，无法确认安全的资源按 [`UNKNOWN` 规则](#resource-state-unknown)隔离。

收到取消事件、设备停止访问和资源归还是三个不同的时点。只有满足[请求结束条件](#resource-finish-gate)，生命周期管理模块才能将请求转为 `FINISHED`。具体消息格式和通信中止机制留给[通信协议设计](#ipc-design)，接口字段、返回值和错误码留待[集中确认](#cancel-interface-details)。

<a id="resource-ownership"></a>

### 4.1 资源所有权（已确认）

**2026-12-24 用户确认以下七条资源所有权原则。** 回收时要区分请求持有的使用权、共享引用和底层物理资源。以[图 25](#fig-resource-ownership)为例，请求 A 结束后，B 仍可使用同一份前缀缓存。

1. **每项资源有且只有一个最终回收责任主体。** 持有者负责交还使用权或解除引用，资源所有者负责判断何时可以复用或销毁底层资源。
2. **资源所有权与使用权分离。** 请求取得某个 KV 页的独占使用权后，其他请求不得覆盖该页。请求不能自行释放内存池的物理显存。
3. **请求结束时归还独占资源使用权，解除共享资源引用。** 只解除本次请求持有的引用，保留其他请求的引用。最后一个请求解除引用后，缓存管理器仍可按缓存策略保留该页。
4. **模型常驻资源不得随普通请求结束而销毁。** 例如，模型权重随模型卸载释放。同一常驻模型可继续处理后续请求。
5. **公共资源由公共管理器管理，模型特有资源由模型执行器管理。** 例如，公共缓存管理器管理 KV 页池，Qwen3.5 执行器管理卷积历史和递归状态。执行器使用公共池提供的存储时，只归还相应使用权。
6. **各 GPU Worker 独立管理本卡物理资源。** 本卡的管理器和执行器执行回收操作。[请求生命周期管理模块](#request-state-authority)按卡核对反馈、更新公共状态，无需各卡同时归还。
7. **归还前确认相关设备访问已结束、引用关系有效，并防止重复归还。** 按[请求 UUID、Worker 和资源代次](#resource-generation)核对本次分配及其持有的具体资源。同一份使用权或引用只归还一次。迟到或重复的消息不得让同一页重复入池、重复扣减引用或影响新一代分配。

**归还确认的含义。** 只有 A 在本卡本次分配中的所有独占使用权都已交还、共享引用都已解除，才能将其资源状态记为 [`RELEASED`](#resource-state-transitions)。其他请求或缓存管理器仍可持有同一物理页。无法确认安全时按 [`UNKNOWN`](#resource-state-unknown) 处理。

<a id="release-idempotency"></a>

### 4.2 资源归还确认与重复回收防护（已确认）

**2026-12-24 用户确认全项目统一采用幂等资源回收机制。** 同一份独占使用权或共享引用只能归还一次。指令可以重试，确认可以重发，重试不能导致页面重复入池或共享引用重复扣减。见 [TP-04S15](../../project/TODO.md#tp-04s15)。

**各 GPU Worker 独立维护本卡回收记录。** 按内部请求 UUID、Worker、[资源代次](#resource-generation)和具体使用权或引用识别归还对象。指令序号用于匹配指令和应答，即使重试使用新的指令序号，仍须核对同一份回收记录。下表描述本卡处理方式，沿用已有的[六种资源状态](#request-state)。

| 本卡核对结果 | 收到归还指令时的处理 |
| --- | --- |
| 确认仍由该请求持有，尚未回收 | 只启动一次回收。按[正常回收流程](#resource-state-transitions)确认相关设备访问结束，再归还独占使用权或解除共享引用 |
| 正在回收 | 继续原回收操作，不重复启动，也不提前报告成功。完成后反馈结果 |
| 已经归还，记录可核实 | 直接返回本次分配的已归还确认，不再操作资源 |
| 指令对应旧代次 | 不触碰新代次的资源。旧代次的应答不能用于确认新代次已归还 |
| 记录缺失或结果无法核实 | 无法确认时上报不确定结果，按 [`UNKNOWN` 规则](#resource-state-unknown)隔离相关资源，禁止盲目重做或推定成功 |

**协调器异步跟踪各卡确认。** 协调器核对应答与指令的对应关系，逐卡转交结果。[请求生命周期管理模块](#request-state-authority)核对请求、Worker 和代次，只有该卡本次分配的全部使用权和引用都已归还，才记录 `RELEASED`。同一卡的重复确认只算一次，不能代替其他卡的确认。无需额外设置跨卡同步屏障，[其他独立任务可以继续](#nonblocking-cleanup)。

若确认丢失导致归还结果不明，生命周期管理模块将对应卡的资源状态记为 `UNKNOWN`。待核实本卡已完成归还，可按[异常转换规则](#resource-state-unknown)转入 `RELEASED`。请求仍须满足[结束条件](#resource-finish-gate)才能进入 `FINISHED`。重试时序见[图 26](#fig-release-retry)。

<a id="request-retention"></a>

### 4.3 请求对象销毁与回收记录保留（已确认）

**2026-12-24 用户确认请求对象和资源回收记录分别管理。** 请求对象可以先销毁，Worker 仍能凭本卡的轻量级记录处理重复归还指令，见[图 27](#fig-request-retention)。

| 对象 | 谁负责 | 何时清理 |
| --- | --- | --- |
| [公共请求对象](../../project/TODO.md#tp-04s16) | C++ 请求生命周期管理模块 | 请求已进入 [`FINISHED`](#resource-finish-gate)，结果或结束通知已移交，其他模块及在途回调均不再持有或访问该对象。三个条件同时满足后及时销毁，无需等回收记录过期 |
| [本卡已完成的回收记录](../../project/TODO.md#tp-04s17) | 各 GPU Worker 独立管理 | 有限期保留。保留期届满且记录不再用于处理在途归还或重试时，在后台异步清理，不阻塞推理，也不等待其他卡 |

回收记录只需保存核对归还操作所需的信息，包括内部请求 UUID、Worker、资源代次、具体使用权或引用、归还结果和时间。记录不持有完整请求对象，也不继续占用已归还的 KV 页。具体保留时长随[通信协议的超时和重试机制](#ipc-design)确定。

**记录清理后仍须防止误回收。** Worker 收到迟到指令时，核对请求 UUID、资源代次和本卡当前持有关系。能确认指令已失效时拒绝执行，保留新使用者的资源。无法核实归还结果时，沿用[第 4.2 项](#release-idempotency)的不确定结果处理规则，禁止盲目归还或推定成功。保留期限只适用于已完成的记录，不能靠超时解除 [`UNKNOWN` 资源的隔离](#resource-state-unknown)。

<a id="model-resource-allocation"></a>

### 5.1 模型特有资源的分配（已确认）

**2026-12-24 用户确认以下六条分配原则。** 本节对应整体设计第 4 大项「请求生命周期管理」下的 4.5.1。Qwen3.5 进程化优先复用现有显存管理机制，暂不引入统一显存池。职责划分见[图 28](#fig-model-resource-allocation)，分配和失败回滚分别由 [TP-04S18](../../project/TODO.md#tp-04s18) 和 [TP-04S19](../../project/TODO.md#tp-04s19) 跟踪。

1. **模型执行器负责模型特有资源的分配。** 各 GPU Worker 内的执行器根据本卡模型分片和请求需要，确定资源类型、大小及布局。
2. **公共资源由对应的公共管理器分配。** 例如，公共缓存管理器分配 KV 页，执行器按[资源所有权约定](#resource-ownership)取得使用权。
3. **执行器可以直接申请本卡显存，优先复用现有专用资源池。** 请求需要卷积历史或递归状态时，优先从本卡对应的状态池取得可用槽位。
4. **各卡独立分配并判断本卡执行条件。** 本卡资源就绪后即可推进满足依赖的计算，不增加分配完成后的全组同步屏障。跨卡数据依赖、集合通信和故障协调遵循[最小必要同步原则](#minimal-sync)。
5. **公共框架只需了解资源需求、可用容量和分配结果。** 模型执行器负责解释具体状态的形状和存储布局，调度器和协调器无需解析这些细节。
6. **分配失败时，执行器负责安全回滚并报告结果。** 执行器及时报告失败，只撤销本次新增的分配，按[幂等回收规则](#release-idempotency)确认设备访问已结束后再归还，并反馈回滚结果。无法核实时按 [`UNKNOWN` 规则](#resource-state-unknown)隔离，协调器按[故障影响范围](#lifecycle-stop-scope)组织处理。

| 资源 | 本卡分配责任主体 | 分配方式 |
| --- | --- | --- |
| 模型权重 | 模型执行器 | 加载模型时分配，常驻期间保留 |
| KV Cache | 公共缓存管理器 | 复用现有分页管理机制 |
| 卷积历史 | Qwen3.5 执行器 | 从卷积历史专用池分配槽位 |
| 递归状态 | Qwen3.5 执行器 | 从递归状态专用池分配槽位 |
| 模型计算工作区 | 模型执行器 | 按需分配，尽量复用。并发复用条件留到第 5.4 项讨论 |
| CUDA Graph 固定缓冲区 | 模型执行器 | 按捕获需求分配，保持回放所需地址稳定。释放和重新分配条件留到第 5.5 项讨论 |

<a id="unified-gpu-memory-manager"></a>

#### 是否建立全项目统一的显存管理器（后续独立讨论）

2026-12-24 用户要求将此问题单独列入 [TP-04AD](../../project/TODO.md#tp-04ad)。后续评估各 GPU Worker 是否需要共用一套本卡显存管理机制，结合显存预算、碎片和复用情况讨论适用范围，以及如何与现有 KV 页池和模型专用池配合。当前不预设采用方案，Qwen3.5 进程化无需等待这项决定。

### 5.2 模型特有资源的回收

<a id="model-release-notification"></a>

#### 5.2.1 回收通知机制（已确认）

**2026-12-24 用户确认 GPU Worker 通过统一模型执行接口 `EndRequest` 通知本卡执行器回收模型特有资源。** 本节对应整体设计的 4.5.2.1，见[图 29](#fig-model-release-notification)和 [TP-04S20](../../project/TODO.md#tp-04s20)。

1. **协调器通知相关 Worker。** 请求进入 `FINISHING` 后，推理协调器按[中止协调约定](#stop-coordination)向持有该请求资源或仍有在途任务的 Worker 发送结束请求指令。
2. **Worker 在进程内直接调用执行器。** Worker 调用本卡 C++ 模型执行器的 [`EndRequest`](#model-executor)，传入[内部请求 UUID](#request-id)、[资源代次](#resource-generation)和已确定的结束原因。这一步无需额外引入进程通信、消息队列或独立线程。
3. **执行器按本次分配处理。** 执行器核对请求及资源代次，按[幂等回收规则](#release-idempotency)处理本卡模型特有资源。重复通知不得重复归还，旧代次通知不得影响新分配。

发出通知只表示已要求执行器收尾。相关设备访问结束后才能归还资源，不能仅凭调用 `EndRequest` 将本卡状态记为 `RELEASED`。回收结果见[第 5.2.2 项](#model-release-feedback)。

<a id="model-release-feedback"></a>

#### 5.2.2 回收结果反馈机制（已确认）

**2026-12-24 用户确认执行器立即返回当前结果，尚未完成的回收异步推进。** 本节对应整体设计的 4.5.2.2。Worker 调用 [`EndRequest`](#model-release-notification) 时，执行器无需等待在途 GPU 任务结束。以下三种结果描述本次回收操作的进展，公共请求仍沿用[六种资源状态](#request-state)。见 [TP-04S21](../../project/TODO.md#tp-04s21)。

| 执行器返回的结果 | 判断依据 | GPU Worker 如何处理 |
| --- | --- | --- |
| 回收完成 | 已确认该请求的相关设备访问结束，执行器已归还该请求的使用权、解除其引用 | 记录该请求的模型特有资源已回收，再核对本卡其他资源的归还情况 |
| 回收进行中 | 仍有设备访问，或访问已结束但归还操作尚未完成 | 保留本次回收记录，后续检查进度。继续保护尚未归还的资源，不重复启动回收 |
| 回收失败 | 检测到清理异常，执行器同时返回失败原因 | 向协调器报告原因，按[故障影响范围](#lifecycle-stop-scope)处理。无法核实资源安全时按 [`UNKNOWN` 规则](#resource-state-unknown)隔离 |

**Worker 负责跟踪本卡未完成的回收。** 按内部请求 UUID、Worker 和资源代次关联[原回收记录](#release-idempotency)，在处理其他任务的同时继续检查，直至获得完成或失败结果。无需新增专用回收线程，也不能阻塞[已满足执行条件的独立任务](#nonblocking-cleanup)。见[图 30](#fig-model-release-feedback)和 [TP-04S22](../../project/TODO.md#tp-04s22)。

**执行器完成回收后，Worker 还要核对公共资源。** 例如，卷积历史和递归状态槽位均已归还，但请求仍持有 KV 页引用，此时本卡尚未完成回收。只有该请求在本卡本次分配中的全部使用权均已归还、引用均已解除，Worker 才能报告该请求在本卡回收完成。协调器异步转交结果，由[请求生命周期管理模块](#request-state-authority)核对并更新公共状态。

<a id="prefix-cache-ownership"></a>

#### 5.2.3 缓存资源的使用权与引用（已确认）

**2026-12-24 用户确认请求结束时只解除自身对缓存资源的占用，已保存的前缀快照可以继续供后续请求复用。** 本节对应整体设计的 4.5.2.3，沿用[资源所有权原则](#resource-ownership)。[图 31](#fig-prefix-cache-ownership)展示请求 A 结束后，请求 B 仍可读取同一份快照的过程。

1. **请求和缓存分别管理生命周期。** 请求进入收尾时，无需同时淘汰它创建或命中的前缀快照。
2. **缓存管理器独立持有已保存的快照。** 快照的保留不依赖原请求对象继续存在。尚未提交的缓存记录按[结束请求接口](#model-executor)处理。
3. **请求只归还自己的使用权、解除自己的引用。** 本卡确认该请求的相关设备访问结束后，按[幂等回收规则](#release-idempotency)处理。缓存管理器和其他请求的引用保持有效。
4. **共享前缀快照保持只读。** Qwen3.5 在同一前缀位置保存的 KV、卷积历史和递归状态应保持一致。任何请求继续生成时，只能更新自己的可写状态，不能覆盖共享快照。
5. **请求结束无需等待快照淘汰。** 各参与卡上该请求的资源均为 `UNALLOCATED` 或 `RELEASED`，且其余清理已完成后，请求可按[结束条件](#resource-finish-gate)进入 `FINISHED`。其他持有者仍可继续使用快照。
6. **底层存储须满足三个条件才能回收。** 缓存条目已淘汰、所有持有者均已解除引用、相关设备访问已全部结束。三个条件缺一不可。各 Worker 独立核对本卡存储，无法确认安全时按[异常回收规则](#resource-state-unknown)隔离。

分别核对[请求结束与快照保留](../../project/TODO.md#tp-04s23)、[共享快照只读](../../project/TODO.md#tp-04s24)和[底层存储回收条件](../../project/TODO.md#tp-04s25)。

<a id="model-state-caching"></a>

### 5.3 模型特有资源的缓存（六项设计已确认）

**2026-12-24 用户确认先梳理 Qwen3.5 线程后端的缓存机制，优先复用已有设计，再依次讨论以下六项。** 本节对应整体设计的 4.5.3，由 [TP-04S26](../../project/TODO.md#tp-04s26) 跟踪。沿用[第 5.2.3 项](#prefix-cache-ownership)的独立持有、共享快照只读和安全回收原则。以下六项设计均已确认。[写时复制](#model-cache-cow)仍作为后续优化单独讨论。

| 整体编号 | 设计内容 | 进程后端的设计决定 |
| --- | --- | --- |
| [4.5.3.1](../../project/TODO.md#tp-04s26a) | [缓存管理职责](#model-cache-roles) | 已确认由公共缓存管理器管理缓存，模型执行器解释快照内容，推理协调器确定多卡共同恢复位置 |
| [4.5.3.2](../../project/TODO.md#tp-04s26b) | [缓存保存方式](#model-cache-storage) | 已确认完整 KV 页共享引用，卷积历史和递归状态分别复制快照 |
| [4.5.3.3](../../project/TODO.md#tp-04s26c) | [缓存保存时机](#model-cache-timing) | 已确认显式按 Token 配置时，预填充和解码沿用同一间隔，预填充结束时不补存。新部署推荐 2048 个 Token，兼容按页配置 |
| [4.5.3.4](../../project/TODO.md#tp-04s26d) | [缓存一致性](#model-cache-consistency) | 已确认只复用所有参与卡都能完整恢复的同一前缀。校验失败时回退到更短的有效前缀，无可用前缀则从头计算 |
| [4.5.3.5](../../project/TODO.md#tp-04s26e) | [缓存恢复机制](#model-cache-restore) | 已确认部分恢复失败时，先安全清理本次恢复产生的状态，再回退或重算 |
| [4.5.3.6](../../project/TODO.md#tp-04s26f) | [缓存淘汰机制](#model-cache-eviction) | 已确认各卡独立淘汰并更新本卡索引。仍可完整恢复的位置允许命中，失效位置禁止命中 |

<a id="thread-prefix-cache-review"></a>

#### Qwen3.5 线程后端现状

下表依据现有 C++ 代码静态梳理。全注意力层复用完整 KV 页，线性注意力层在特定位置复制卷积历史和递归状态。两类数据的保存、恢复和淘汰方式不同，见[图 32](#fig-thread-prefix-cache)。

| 环节 | 当前线程后端的处理 |
| --- | --- |
| 管理职责 | 公共请求上下文调用模型的[额外状态保存入口 basellm.cpp:643](../../src/models/basellm.cpp#L643)，再按条件[登记 KV 前缀 basellm.cpp:716](../../src/models/basellm.cpp#L716)。Qwen3.5 在[按模型实例索引的快照表 qwen3_5.cpp:7272](../../src/models/qwen3_5.cpp#L7272)中管理线性状态，启用分层缓存时可[提交备份 qwen3_5.cpp:3837](../../src/models/qwen3_5.cpp#L3837) |
| 保存方式 | KV 只[登记完整页 fastllm.cpp:5876](../../src/fastllm.cpp#L5876)，命中时[取得页引用 fastllm.cpp:5857](../../src/fastllm.cpp#L5857)。Qwen3.5 [逐层保存两份状态 qwen3_5.cpp:7237](../../src/models/qwen3_5.cpp#L7237)，[保存时复制张量 qwen3_5.cpp:3747](../../src/models/qwen3_5.cpp#L3747)，[恢复时复制到请求 qwen3_5.cpp:3988](../../src/models/qwen3_5.cpp#L3988) |
| 保存时机 | [公共循环 basellm.cpp:2746](../../src/models/basellm.cpp#L2746)和模型专用循环的[长输入分块 qwen3_5.cpp:18158](../../src/models/qwen3_5.cpp#L18158)、[采样后处理 qwen3_5.cpp:18483](../../src/models/qwen3_5.cpp#L18483)均有记录入口。实际保存前还需校验[有效长度、页对齐、是否重复及快照间隔 qwen3_5.cpp:7202](../../src/models/qwen3_5.cpp#L7202) |
| 一致性 | 公共循环先算[各 KV 层的共同覆盖范围 basellm.cpp:2018](../../src/models/basellm.cpp#L2018)，再用[模型查询结果缩短命中长度 basellm.cpp:2047](../../src/models/basellm.cpp#L2047)。模型核对[前缀内容、位置和 MTP 所需的后继 Token qwen3_5.cpp:4082](../../src/models/qwen3_5.cpp#L4082)，还可[查询分层快照 qwen3_5.cpp:7348](../../src/models/qwen3_5.cpp#L7348) |
| 恢复 | 模型[按指定位置查找 qwen3_5.cpp:7364](../../src/models/qwen3_5.cpp#L7364)，[逐层校验并恢复两份状态 qwen3_5.cpp:7380](../../src/models/qwen3_5.cpp#L7380)。公共循环[全部恢复成功后才跳过已命中的输入，失败则清理并重新预填充 basellm.cpp:2222](../../src/models/basellm.cpp#L2222)。模型专用循环也有[独立的恢复调用 qwen3_5.cpp:16961](../../src/models/qwen3_5.cpp#L16961)和[失败后重新初始化 qwen3_5.cpp:17668](../../src/models/qwen3_5.cpp#L17668) |
| 淘汰 | 公共页管理器在需要空闲页时[选择无引用的前缀叶子页 fastllm.cpp:6115](../../src/fastllm.cpp#L6115)。Qwen3.5 分别限制[单请求快照数 qwen3_5.cpp:7293](../../src/models/qwen3_5.cpp#L7293)和[模型快照总数 qwen3_5.cpp:7321](../../src/models/qwen3_5.cpp#L7321)，[淘汰时处理分层写回 qwen3_5.cpp:3858](../../src/models/qwen3_5.cpp#L3858) |

<a id="model-cache-roles"></a>

#### 5.3.1 缓存管理职责（已确认）

**2026-12-24 用户确认公共缓存管理器负责管理缓存，模型执行器负责解释缓存内容，推理协调器负责确定多卡共同可恢复的前缀位置。** 本节对应整体设计的 4.5.3.1，见[图 33](#fig-cache-roles)和 [TP-04S26A](../../project/TODO.md#tp-04s26a)。

| 模块 | 已确认的职责 |
| --- | --- |
| 本卡公共缓存管理器 | 管理前缀索引、KV 页、存储引用和缓存生命周期，独立持有已保存的快照，负责淘汰管理 |
| 本卡 Qwen3.5 模型执行器 | 生成、保存、校验和恢复卷积历史与递归状态。结合本卡 KV 覆盖范围和模型状态完整性，判断哪些位置可恢复。按需校验 MTP 状态 |
| C++ 推理协调器 | 按[多卡共同恢复位置的规则](#fig-common-restore)汇总各卡报告的有效位置，选出满足请求边界的最大共同位置。模型状态留在各 Worker |

例如，某卡的公共缓存管理器查到 KV 覆盖前 4096 个 Token，执行器确认对应输入最近一份完整的线性状态快照在 3072。本卡最多可复用前 3072 个 Token。多卡推理时，协调器还要核对其他卡是否也能从这一位置恢复。

<a id="model-cache-storage"></a>

#### 5.3.2 缓存保存方式（已确认）

**2026-12-24 用户确认 Qwen3.5 进程后端沿用[线程后端的保存与恢复方式](#thread-prefix-cache-review)。** 本节对应整体设计的 4.5.3.2。完整 KV 页可直接共享，卷积历史和递归状态会随生成更新，因此保存时复制快照，恢复时复制到请求自己的可写状态。见[图 34](#fig-model-cache-storage)和 [TP-04S26B](../../project/TODO.md#tp-04s26b)。

| 缓存类型 | 保存前缀时 | 后续请求命中时 |
| --- | --- | --- |
| KV Cache 完整页 | 公共缓存管理器只登记完整页，排除末尾尚未写满的页 | 本卡 GPU 上已有的完整页通过增加引用计数复用，保留页内容不变 |
| 卷积历史 | 模型执行器将各线性层在该前缀位置的卷积历史复制到独立快照 | 将快照中的卷积历史复制到新请求，由新请求独立更新 |
| 递归状态 | 模型执行器将各线性层在同一位置的递归状态复制到独立快照 | 将快照中的递归状态复制到新请求，后续递推不修改原快照 |

公共缓存管理器按[职责划分](#model-cache-roles)持有已保存的快照。共享引用适用于 GPU 上已驻留的完整 KV 页，从其他缓存层回载时仍可能需要搬运数据。请求结束时沿用[使用权与引用规则](#prefix-cache-ownership)。

<a id="model-cache-cow"></a>

**后续优化议题（待讨论）。** 是否对卷积历史或递归状态采用写时复制（Copy-on-Write），由 [TP-04S26B1](../../project/TODO.md#tp-04s26b1) 单独跟踪。当前迁移沿用独立复制快照的方式。

<a id="model-cache-timing"></a>

#### 5.3.3 缓存保存时机（已确认）

**2026-12-24 用户确认优先按已计算的 Token 数描述和配置快照间隔，保留按 KV 页数配置的兼容入口。Qwen3.5 混合注意力模型按实际 KV 页长校验，间隔必须为整页。** 本节对应整体设计的 4.5.3.3，见[图 35](#fig-snapshot-interval)和 [TP-04S26C](../../project/TODO.md#tp-04s26c)。

间隔沿输入和生成的 Token 序列计数。模型层数决定一份快照包含哪些状态。每到一个保存位置，模型执行器复制[各线性注意力层的卷积历史和递归状态](#model-cache-storage)，并与同一位置的完整 KV 页配合使用。正常计算仍持续更新 KV。是否把快照备份到 CPU 由[分层缓存的写入范围和策略](../kv_hierarchical_cache/kv_hierarchical_cache.md#write-scope)单独决定。

**线程后端的两种现有行为。** [间隔参数互斥 hicache.py:61](../../tools/weaveinfer/hicache.py#L61)。显式指定 Token 数时，[按实际页长校验 qwen3_5.cpp:7188](../../src/models/qwen3_5.cpp#L7188)，从第一份快照起就检查间隔倍数。省略 Token 参数时，沿用[页数配置，默认 16 页 qwen3_5.cpp:3666](../../src/models/qwen3_5.cpp#L3666)。此时[第一份快照可不在间隔倍数上 qwen3_5.cpp:7217](../../src/models/qwen3_5.cpp#L7217)，仍须满足[完整页和状态有效性要求 qwen3_5.cpp:7202](../../src/models/qwen3_5.cpp#L7202)。

<a id="model-cache-timing-rules"></a>

**2026-12-24 用户确认以下四项规则。** 前三项适用于已启用前缀缓存且显式指定间隔为 `N` 个 Token 的请求，沿用[现有快照生成规则](../kv_hierarchical_cache/kv_hierarchical_cache.md#snapshot-interval)。

| 整体编号 | 设计内容 | 已确认的规则 |
| --- | --- | --- |
| [4.5.3.3.1](../../project/TODO.md#tp-04s26c1) | Prefill 定期保存 | 在已计算前缀长度达到 `N`、`2N`、`3N` 等位置时保存。分块和命中前缀后继续按原序列位置计数。若一块会跨过保存位置，沿用[分块上限 hicache.h:48](../../include/hicache.h#L48)，在该位置取得真实状态后继续计算 |
| [4.5.3.3.2](../../project/TODO.md#tp-04s26c2) | Prefill 结束 | 默认不额外保存。输入长度恰好为间隔的整数倍时只保存一次。短于一个间隔的输入可能没有可复用快照，长输入末段可能需要重算 |
| [4.5.3.3.3](../../project/TODO.md#tp-04s26c3) | Decode 定期保存 | 延续 Prefill 的累计计数，按相同间隔保存，方便下一轮对话复用生成内容。只计入[已完成 KV 计算的 Token qwen3_5.cpp:18483](../../src/models/qwen3_5.cpp#L18483)。启用 MTP 时还需核对[后继 Token qwen3_5.cpp:7208](../../src/models/qwen3_5.cpp#L7208)和[对应的 MTP 状态 qwen3_5.cpp:7249](../../src/models/qwen3_5.cpp#L7249) |
| [4.5.3.3.4](../../project/TODO.md#tp-04s26c4) | 间隔配置与默认值 | 新部署推荐显式设置 `--prefix-cache-snapshot-interval-tokens 2048`。未指定 Token 间隔时沿用[按页配置和首次快照规则](../../project/TODO.md#kv-14)，页数也未指定时默认 16 页。2048 是初始推荐值，进程后端的性能仍需验证 |

以[图 36](#fig-snapshot-timing)为例，每页 128 个 Token，显式间隔为 2048 个 Token。Prefill 结束时已算完 4608 个 Token，虽然写满了 36 页，但距离上次保存仅过了 512 个 Token。Decode 再算 1536 个 Token 就到达下一个保存位置 6144。

<a id="model-cache-consistency"></a>

#### 5.3.4 缓存一致性（已确认）

**2026-12-24 用户确认，宁可重新计算，也不使用不一致的缓存。** 本节对应整体设计的 4.5.3.4，见 [TP-04S26D](../../project/TODO.md#tp-04s26d)。

各 GPU Worker 独立核对模型、影响缓存内容的配置和输入 Token 前缀。只有快照保存完成、所有相关层的状态完整有效，且 KV Cache、卷积历史和递归状态能恢复到同一 Token 位置，才允许复用该位置的缓存。

多卡时，推理协调器从各卡上报的有效位置中选取满足请求边界的最大共同位置，按[图 19](#fig-common-restore)确认各卡恢复成功后共同启用。遵循[最小必要同步原则](#minimal-sync)，不额外引入全局同步屏障。校验失败时回退到更短的共同有效前缀。没有可用前缀时从头计算。

<a id="model-cache-restore"></a>

#### 5.3.5 缓存恢复机制（已确认）

**2026-12-24 用户确认，部分恢复失败时，禁止使用部分恢复的状态继续推理。必须先安全清理本次恢复产生的状态，再回退或重算。** 本节对应整体设计的 4.5.3.5，见 [TP-04S26E](../../project/TODO.md#tp-04s26e)。

命中前缀后，按[图 34](#fig-model-cache-storage)复用完整 KV 页，将卷积历史和递归状态复制到请求自己的可写空间。多卡按[图 19](#fig-common-restore)共同启用。任一卡恢复失败，各卡按[资源使用权与引用规则](#prefix-cache-ownership)安全解除本次新增的引用，清理本次恢复的请求私有状态，保留原有共享缓存。清理完成后，按[一致性原则](#model-cache-consistency)尝试更短的有效前缀，无可用前缀则从头计算。

<a id="model-cache-eviction"></a>

#### 5.3.6 缓存淘汰机制（已确认）

**2026-12-24 用户确认沿用现有缓存淘汰机制。各 GPU Worker 独立淘汰本卡缓存，无需跨卡同步淘汰。** 本节对应整体设计的 4.5.3.6，见 [TP-04S26F](../../project/TODO.md#tp-04s26f)。

KV 页或线性状态快照被淘汰时，本卡公共缓存管理器及时更新索引，模型执行器按[一致性原则](#model-cache-consistency)核对受影响的前缀位置。若仍有有效副本可供完整恢复，该位置仍可命中。若缺少必要的 KV 页、卷积历史或递归状态，后续查询不得命中该位置。多卡恢复时，协调器按[图 19](#fig-common-restore)选取各卡共同可恢复的位置。

[图 31](#fig-prefix-cache-ownership)展示淘汰对新查询和已有引用的影响。已持有的引用继续有效。只有条目已淘汰、所有引用均已解除且相关设备访问已结束，本卡才能[回收底层存储](#prefix-cache-ownership)。

<a id="model-workspace"></a>

### 5.4 模型计算工作区的并发复用（已确认）

**2026-12-24 用户确认以下七条原则。** 本节对应整体设计的 4.5.4，见[图 37](#fig-model-workspace)和 [TP-04S27](../../project/TODO.md#tp-04s27)。工作区用于存放一次计算的临时数据。连续批处理（Continuous Batching）中，同一批次的多个请求可以共用该次批量计算的工作区，各请求需要跨轮保留的状态仍独立管理。

1. 各 GPU Worker 独立管理本卡工作区。
2. 本卡模型执行器负责申请、复用和释放工作区。
3. 串行执行的任务可以复用同一块存储。
4. 并发任务若可能读写冲突，必须使用互不重叠的存储区域。
5. 只有确认此前对相应区域的 GPU 访问全部结束，后续任务才能覆盖该区域。仅提交完计算或收到取消通知都不足以确认访问结束。
6. 执行器按实际并发计算需求扩展工作区，无需为每个请求永久预留一份。
7. 工作区复用遵循[最小必要同步原则](#minimal-sync)，不额外引入跨卡同步屏障。

<a id="graph-buffers"></a>

### 5.5 CUDA Graph 固定缓冲区的生命周期（已确认）

**2026-12-24 用户确认以下六条原则。** 本节对应整体设计的 4.5.5，见[图 38](#fig-graph-buffers)和 [TP-04S28](../../project/TODO.md#tp-04s28)。固定缓冲区用于存放回放所需的输入、位置和中间计算结果等数据。固定的是图依赖的显存地址，每轮回放可以更新数据内容。

1. 各 GPU Worker 内的模型执行器独立管理本卡固定缓冲区。
2. 普通请求结束时，保留仍供后续回放使用的缓冲区，按[资源所有权规则](#resource-ownership)只解除本次请求的占用。
3. 图有效期间，保持其依赖的显存地址稳定。覆盖同一区域前，确认此前的相关 GPU 访问已结束。
4. 并发回放若存在读写冲突，按[工作区复用规则](#model-workspace)使用互不重叠的存储区域。
5. 需要重新分配时，先停止提交依赖旧地址的新回放，确认相关在途访问结束，使依赖旧地址的图失效，再重新分配缓冲区并捕获新图。
6. 销毁图或卸载模型时，只有确认缓冲区已无其他使用者且相关在途访问全部结束，执行器才能释放该缓冲区。

捕获策略、批次规格和回放优化留到第 11 大项讨论。

<a id="request-lifecycle-design"></a>

### 请求生命周期管理的具体设计

以下五项由 [TP-04S](../../project/TODO.md#tp-04s) 统一跟踪。第 1 项和第 2 项已确认。第 3 项已确认取消目标、故障影响范围及事件传递与中止协调的职责。第 4 项已确认请求结束和资源回收的原则。第 5 项已确认模型特有资源的分配、回收规则、[六项缓存设计](#model-state-caching)、[模型计算工作区的并发复用](#model-workspace)和[CUDA Graph 固定缓冲区的生命周期](#graph-buffers)。

1. **请求标识和状态定义。** 已确认 [1.1 请求 ID](#request-id) 和 [1.2 请求状态定义](#request-state)。
2. **请求状态转换规则。** 已确认 [2.1 公共请求状态修改权限](#request-state-authority)、[2.2 请求主状态转换](#request-state-transitions)和 [2.3 执行阶段转换](#execution-phase-transitions)。[2.4 结束原因](#finish-reason)按[统一优先级](#finish-reason-priority)选定，在进入 `FINISHING` 时写入，[一经确定不可修改](#finish-reason-update)。[2.5 资源回收状态转换](#resource-state-transitions)已确认正常路径、[异常转换规则](#resource-state-unknown)和[抢占后重新分配与资源代次](#resource-generation)。[2.6.1 主状态与执行阶段](#phase-validity)、[2.6.2 主状态与结束原因](#finish-reason-consistency)、[2.6.3 主状态与资源回收状态](#state-resource-consistency)和 [2.6.4 执行阶段与资源回收状态](#phase-resource-consistency)均已确认。
3. **取消、超时和异常处理。** 已确认[断连与主动取消的目标定位](#cancel-interface)、[故障影响范围最小化原则](#lifecycle-stop-scope)和[事件传递与中止协调的分工](#stop-coordination)。[接口兼容与反馈](#cancel-interface-details)留待集中确认。同一次裁决中的结束原因选择见[图 9](#fig-finish-reason)。
4. **请求结束和资源回收。** 已确认[请求进入 `FINISHED` 的条件](#resource-finish-gate)、[收尾期间继续处理独立任务](#nonblocking-cleanup)、[七条资源所有权原则](#resource-ownership)、[归还确认与重复回收防护](#release-idempotency)以及[请求对象销毁与回收记录保留](#request-retention)。
5. **模型特有资源的管理。** 已确认[5.1 分配职责和失败回滚](#model-resource-allocation)、[5.2.1 回收通知机制](#model-release-notification)、[5.2.2 回收结果反馈](#model-release-feedback)和[5.2.3 缓存资源的使用权与引用](#prefix-cache-ownership)。[5.3 模型特有资源的缓存](#model-state-caching)已确认[5.3.1 缓存管理职责](#model-cache-roles)、[5.3.2 缓存保存方式](#model-cache-storage)、[5.3.3 缓存保存时机](#model-cache-timing)、[5.3.4 缓存一致性](#model-cache-consistency)、[5.3.5 缓存恢复机制](#model-cache-restore)和[5.3.6 缓存淘汰机制](#model-cache-eviction)。[5.4 模型计算工作区的并发复用](#model-workspace)和 [5.5 CUDA Graph 固定缓冲区的生命周期](#graph-buffers)已确认。[是否建立全项目统一的显存管理器](#unified-gpu-memory-manager)单独讨论。

### 请求、模型和工作进程的生命周期

| 范围 | 正常结束时机 | 资源处理 |
| --- | --- | --- |
| 请求 | 生成完成或取消 | 解除本次请求的页引用，归还线性状态槽。常驻服务保留模型权重，空闲时也可继续接单。参考 [qwen3_layer.cu:1484](../../src/distributed/qwen3_layer.cu#L1484) |
| 模型 | 常驻会话关闭，或一次性推理任务完成 | 先清理执行器，再释放权重。现有流程见 [tp_generate.cpp:544](../../tools/src/tp_generate.cpp#L544)、[tp_generate.cpp:666](../../tools/src/tp_generate.cpp#L666) 和 [tp_worker.cpp:230](../../tools/src/tp_worker.cpp#L230) |
| 工作进程 | 协调器关闭进程组 | 确认模型已卸载，销毁通信资源并退出。参考 [tp_worker.cpp:140](../../tools/src/tp_worker.cpp#L140) |

正常停服依次结束请求、卸载模型、关闭进程组。强制终止时无法保证执行清理逻辑，验收需另查进程残留。首轮每个工作进程只服务一个模型，休眠唤醒、在线更新权重以及保留工作进程跨架构切换模型均留作可选扩展。

## 首轮开发建议

1. **先固定对照。** 用同一模型版本保存两条不同长度的输入、模板、EOS、采样参数、逐步候选和输出 Token。短请求后接长请求，再重复短请求，检查状态隔离。沿用[旧版整模测试 hicache_qwen35.cpp:109](../../test/distributed/hicache_qwen35.cpp#L109)的生成证据格式。冻结基线后可离线复查，切换期间保留独立旧版构建。
2. **抽取公共推理协调器，让现有 Qwen3 接入统一接口。** 将加载、执行计划下发、结果汇总和异常处理移入[公共协调流程](#inference-coordinator)。普通 TP 工作进程将[七项公共操作](#model-executor)委托给 Qwen3 执行器。保持现有通信格式、采样及取消语义。验证 Qwen3 生成、状态查询、缓存清理和资源回收，回归 Qwen2 MoE，暂保留后者的专用操作。
3. **增加 Qwen3.5 的模型准备。** C++ 按模型配置读取文本参数、位置编码、层类型、词表、权重前缀和绑定关系，校验每层权重，再生成本卡计划。Python 用相同的文本词表和 EOS 规则校验请求。拒绝未支持的 MoE、量化与图像输入，允许带视觉配置的目标模型执行纯文本。见下表。
4. **抽取单卡前向。** 从现有[单卡入口 qwen3_5.cpp:9413](../../src/models/qwen3_5.cpp#L9413)提取接受本卡权重、流和请求状态的计算。逐步去除对[多卡对象查找 qwen3_5.cpp:9476](../../src/models/qwen3_5.cpp#L9476)和[线程组 qwen3_5.cpp:12536](../../src/models/qwen3_5.cpp#L12536)的依赖。首轮先验证完整预填充的首个输出，再验证携带状态的连续解码。无需同时重写 CUDA 算子或实现多卡通信。
5. **接通正式入口。** Python 只开放已实现的组合。启动回执和生成结果都要校验模型、执行后端与工作进程身份。现有会话会校验固定后端标识，见 [qwen3_process_session.py:260](../../tools/weaveinfer/qwen3_process_session.py#L260)、[qwen3_process_session.py:365](../../tools/weaveinfer/qwen3_process_session.py#L365)。保留对旧模型的校验，协议变化时明确版本，错配直接拒绝。

| 需要单独处理的差异 | 现有依据 | 设计决定 |
| --- | --- | --- |
| 模型识别与嵌套文本配置 | [process_tp.py:187](../../tools/weaveinfer/process_tp.py#L187)、[qwen3_process_chat.py:44](../../tools/weaveinfer/qwen3_process_chat.py#L44)、[process_tp.py:246](../../tools/weaveinfer/process_tp.py#L246)、[qwen3_5.cpp:18543](../../src/models/qwen3_5.cpp#L18543) | 统一解析外层模型与内层文本配置，核对词表、EOS 和部分旋转位置编码。只改模型白名单会漏掉请求校验和本地权重规划 |
| 权重与层布局 | [qwen3_shard_loader.cpp:230](../../src/distributed/qwen3_shard_loader.cpp#L230)、[qwen3_5.cpp:9607](../../src/models/qwen3_5.cpp#L9607)、[qwen3_5.cpp:9678](../../src/models/qwen3_5.cpp#L9678) | 复用文件读取和校验，独立规划门控全注意力与线性注意力层。先核对合并投影顺序、归一化、卷积及递归权重的布局与精度 |
| 显存预算 | [qwen3_device_weights.cpp:68](../../src/distributed/qwen3_device_weights.cpp#L68)、[qwen3_5.cpp:7118](../../src/models/qwen3_5.cpp#L7118) | 全注意力按实际层数、分片头数和页容量计算显存。线性层按请求槽位、卷积历史与递归矩阵计算，单列工作区和后续快照预算 |
| 请求范围和结果大小 | [qwen3_generation.cpp:85](../../src/distributed/qwen3_generation.cpp#L85)、[process_protocol.h:20](../../src/distributed/process_protocol.h#L20)、[process_group.cpp:523](../../src/distributed/process_group.cpp#L523) | 首轮沿用输入长度加最大输出长度减一不超过 2048 的限制。预检每卡词表分片的 24 字节头及 FP32 数据能否装入 1 MiB 消息。长上下文单列 [EP-14](../../project/TODO.md#ep-14) |

## 请求状态如何迁移

**同一请求内**，全注意力层逐步追加分页 KV，线性注意力层更新[卷积历史 qwen3_5.cpp:10133](../../src/models/qwen3_5.cpp#L10133)和[递归状态 qwen3_5.cpp:10981](../../src/models/qwen3_5.cpp#L10981)。每次成功执行后共同推进有效位置。正常结束、取消或失败都要处理这三类状态。等待在途访问结束，再解除页引用和归还状态槽。按[故障影响范围](#lifecycle-stop-scope)隔离安全性不明的资源。进程或通信故障使整个 TP 组状态不可信时，回收受影响的组，禁止带着部分状态继续接单。

**跨请求复用**按单卡快照和多卡共同恢复分别验收。每个 rank 只报告本地 KV 连续覆盖、全部线性层快照有效且输入匹配的位置。取所有 rank 可恢复位置的交集，选取其中满足请求边界的最大位置，预留并确认各卡准备成功后一起启用。没有共同位置时从头计算。回载执行失败另见[回载无法局部恢复时的处理](../../project/TODO.md#kv-19b)。

例如两卡的 KV 均覆盖 768，第一张卡只有 256、768 两份完整快照，第二张卡只有 256、512。各卡最长值取最小会得到 512，但第一张卡没有这份状态。共同位置是 **256**。当前[普通 TP 的长度协商 qwen3_layer.cu:346](../../src/distributed/qwen3_layer.cu#L346)可以处理连续覆盖，离散快照还需要验证共同位置。MTP 另需校验[后继 Token qwen3_5.cpp:7208](../../src/models/qwen3_5.cpp#L7208)，保留[原有分块 512 的差异记录](../../project/TODO.md#kv-20e12)。

<a id="fig-common-restore"></a>

**图 19　TP4 重新准入后恢复共同前缀的两个确认点**

假设四张卡报告的有效快照位置如下，输入匹配且请求允许复用前 512 个 Token。每个位置表示快照覆盖的前缀长度，单位为 Token。

```mermaid
flowchart TD
    W0["Worker 0<br/>256、512、768"] --> Pick["协调器取交集 256、512<br/>确定共同位置 512"]
    W1["Worker 1<br/>256、512"] --> Pick
    W2["Worker 2<br/>256、512、768、1024"] --> Pick
    W3["Worker 3<br/>256、512、768"] --> Pick
    Pick --> R0["Worker 0<br/>本卡恢复与校验"]
    Pick --> R1["Worker 1<br/>本卡恢复与校验"]
    Pick --> R2["Worker 2<br/>本卡恢复与校验"]
    Pick --> R3["Worker 3<br/>本卡恢复与校验"]
    R0 --> Check["核对四张卡在位置 512 的恢复结果"]
    R1 --> Check
    R2 --> Check
    R3 --> Check
    Check -->|全部成功| Use["共同启用前 512 个 Token 的状态<br/>从第 513 个 Token 继续计算"]
    Check -->|有卡未确认成功| Hold["禁止使用这份共同状态"]
    classDef confirm fill:#fff1d6,stroke:#a96818,color:#603b09
    class Pick,Check confirm
    style Use fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Hold fill:#fde8e6,stroke:#b84a44,color:#702822
```

第一个确认点决定各卡恢复到哪里，第二个确认点决定依赖这份状态的计算何时可以开始。两个确认点之间，各卡独立回载 KV Cache、卷积历史与递归状态。完整规则见[第 2.6.3 项](#readmission-sync)。

<a id="nonblocking-cleanup"></a>

### 请求收尾期间继续处理独立任务（已确认）

**2026-12-24 用户确认，请求 A 等待资源归还期间，调度器、协调器和 GPU Worker 应继续处理已满足执行条件的其他任务。** 只有 A 的结束判定需要收齐 A 的回收确认，见 [TP-04S1](../../project/TODO.md#tp-04s1)。

- **请求生命周期管理模块**异步接收各 Worker 的回收确认，按[内部请求 ID](#request-id)、Worker 和[资源代次](#resource-generation)核对并更新对应卡的资源状态。确认尚未收齐时，A 保持 `FINISHING`，模块继续处理其他事件。仅当所有参与卡均为 `UNALLOCATED` 或 `RELEASED` 且其余清理完成，才将 A 转为 `FINISHED`。
- **调度器和协调器**继续按资源预算和任务依赖调度、下发其他请求。不得把 A 进入 `FINISHED` 设为无关任务的启动条件。
- **GPU Worker**可以为已准入的请求 B 使用独立可用的资源，执行输入已就绪的本地计算。即使本卡仍在回收 A 的资源，只要没有资源冲突或数据依赖，也可以推进 B。禁止将 A 尚未安全归还的资源重新分配给 B。

<a id="fig-request-cleanup"></a>

**图 20　TP4 中请求 A 等待最后一张卡归还资源时，请求 B 可以继续执行**

```mermaid
flowchart TD
    A["请求 A 进入 FINISHING<br/>停止为 A 提交新计算"]
    A --> Free["Worker 0、1、3<br/>A 的资源已归还"]
    A --> Busy["Worker 2<br/>DRAINING，仍有在途访问"]
    Free -.->|上报 RELEASED| Track["生命周期管理模块<br/>异步记录 A 的回收进度"]
    Busy -->|确认访问结束| Quiet["Worker 2<br/>QUIESCENT，尚未归还"]
    Quiet -->|完成归还| Released["Worker 2<br/>RELEASED"]
    Released -.->|上报最后一张卡的确认| Track
    Track -->|各卡均已归还且其他清理完成| Done["请求 A 进入 FINISHED"]
    Free --> Work["Worker 0、1、3<br/>各自为 B 准备资源并执行本地计算"]
    Busy -->|有独立资源且无依赖冲突时| Other["Worker 2<br/>也可并行处理 B 的本地任务"]
    style Busy fill:#fff1d6,stroke:#a96818,color:#603b09
    style Track fill:#e5efff,stroke:#4172ae,color:#173a65
    style Work fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Other fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中假设 B 已获准执行，虚线表示 A 的回收确认。若 B 随后需要四卡 AllReduce，仍须遵守[集合通信顺序与数据依赖](#phase-resource-consistency)。若发生故障，则遵守[资源隔离及故障处理规则](#fig-unknown-finishing)。具体线程分工与连续批处理策略留给[调度设计](#batching-and-threads)讨论。

<a id="fig-minimal-sync"></a>

## 如何判断跨卡等待的范围

**图 21　TP2 中，只有依赖归约结果的计算需要等待该结果**

假设 Worker 0 先完成本卡分片计算。它可以按约定顺序提交 AllReduce，同时推进已就绪且不依赖归约结果的本地任务。具体能否重叠执行取决于可用资源和执行顺序。

```mermaid
flowchart TD
    Plan["协调器下发本轮执行计划"] --> W0["Worker 0<br/>先完成本卡分片计算"]
    Plan --> W1["Worker 1<br/>继续计算本卡分片"]
    W0 --> Local["Worker 0 可推进独立任务<br/>输入就绪且资源无冲突"]
    W0 --> Submit0["Worker 0 提交 AllReduce"]
    W1 --> Submit1["Worker 1 完成分片计算<br/>提交同一次 AllReduce"]
    Submit0 --> Result["本次归约结果在使用方就绪"]
    Submit1 --> Result
    Result --> Use["使用方继续依赖归约结果的计算"]
    style Local fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Result fill:#fff1d6,stroke:#a96818,color:#603b09
```

按[第 7 条原则](#minimal-sync)，设计跨卡等待时要写清等待对象、等待原因和解除条件。下表列出五个已确认的场景。

| 需要等待的操作 | 等待对象 | 等待原因 | 解除条件 |
| --- | --- | --- | --- |
| [启动后对外接单](#worker-local-load) | 本 TP 组各卡的加载和通信就绪报告 | 一个副本需要完整且匹配的分片 | 全组加载成功、分片匹配、所需通信可用。单卡读取本地权重无需等到此时 |
| [使用 AllReduce 结果](#coordinator-execution-scope) | 本次集合通信的归约结果 | 缺少任一参与卡的贡献，结果就不完整 | 使用方所需结果已就绪，无需协调器额外放行 |
| [确定共同恢复位置](#readmission-sync) | 各参与卡可恢复的位置集合 | 单卡可恢复的位置可能在其他卡上无效 | 收齐有效位置并确定共同位置。没有共同位置时从头计算 |
| [启用共同恢复的状态](#fig-common-restore) | 各参与卡在约定位置的恢复确认 | 混用不同位置的状态会破坏推理一致性 | 所有参与卡在同一位置恢复并校验成功 |
| [将请求 A 标为已结束](#nonblocking-cleanup) | A 在各参与卡上的资源状态和其余清理结果 | 仍有卡可能访问或持有 A 的资源 | 各卡均为 `UNALLOCATED` 或 `RELEASED`，且其余清理完成。独立任务无需等待 A 结束 |

上述解除条件适用于正常路径。通信中断或状态无法核实时，禁止将超时视为成功确认。资源安全性不明时按[异常回收规则](#resource-state-unknown)隔离，由[推理协调器](#stop-coordination)协调中止受影响的集合通信。

<a id="fig-cancel-target"></a>

## 外部 ID 复用后如何避免误取消

**图 22　断连与主动取消如何定位原请求**

沿用[图 4](#fig-request-id)的例子，A 已结束，B 正在使用同一个外部 ID `chat-001`。即使当前只有 B 在运行，服务端也不能据此断定迟到的取消指令指向 B。

```mermaid
flowchart TD
    Late["A 的断连回调迟到"] --> Check["核对原请求对象<br/>原对象绑定 UUID A"]
    Check -->|A 已结束| Skip["不取消 B"]
    Explicit["主动取消 chat-001<br/>该 ID 已复用"] --> Match["核对本次提交的额外标识"]
    Match -->|缺失或无法匹配| Skip
    Match -->|指向已结束的 A| Skip
    Match -->|明确指向 B| Cancel["向引擎提交取消事件<br/>目标为 UUID B"]
    Live["B 的连接中断"] --> Bound["核对 B 的原请求对象"]
    Bound -->|仍是 B| Cancel
    style Skip fill:#fff1d6,stroke:#a96818,color:#603b09
    style Cancel fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中各条路径是独立示例。[第 3.1 项](#cancel-interface)仅确定取消目标的匹配规则，额外标识的形式及接口返回值仍待讨论。

<a id="fig-fault-scope"></a>

## 同批取消、批次故障和进程组故障的区别

**图 23　同一 TP 组处理 A、B、C 时，哪些任务可以继续**

假设三个请求共用一轮计算。下图展示三种独立场景，另一健康副本与该组没有共享故障依赖。

```mermaid
flowchart TD
    Batch["TP 组正在执行 A、B、C"] --> A["仅 A 被取消<br/>批次和进程组健康"]
    Batch --> B["本批次结果不可信<br/>已确认故障局限于本批次"]
    Batch --> G["Worker 崩溃<br/>该 TP 组无法继续计算"]
    A --> Finish["安全完成在途批次<br/>停止 A 的后续计算"]
    Finish --> Continue["B、C 继续生成"]
    B --> Discard["丢弃本批次的不可信结果<br/>处理受影响的请求"]
    Discard --> Next["其他独立批次可以继续"]
    G --> Stop["停止该组接单和计算<br/>隔离不明资源并回收该组"]
    G --> Healthy["其他健康独立副本继续服务<br/>无需等待故障组恢复"]
    classDef ready fill:#e1f3ef,stroke:#28776a,color:#133e38
    class Continue,Next,Healthy ready
    style Stop fill:#fde8e6,stroke:#b84a44,color:#702822
```

单个请求取消时，其他卡仍须完成当前批次所需的通信。若通信本身失败，则按[受影响通信组的规则](#lifecycle-stop-scope)中止，不能继续等待失效的 Worker 返回正常结果。资源回收仍按[各卡确认进度](#nonblocking-cleanup)独立跟踪。

<a id="fig-stop-coordination"></a>

## 从收到事件到安全停止

**图 24　普通取消与通信故障的处理路径**

图中调度器、生命周期管理模块和协调器同处一个 C++ 进程。两条路径分别以取消 A 和集合通信失败为例。Worker 一列代表各相关工作进程，各卡独立报告进度。

```mermaid
sequenceDiagram
    participant API as Python 服务入口
    participant L as 生命周期管理
    participant S as 调度器
    participant C as 推理协调器
    participant W as 相关 Worker
    alt 请求 A 被取消，通信组健康
        API->>L: 转发 A 的取消事件和 UUID
        L->>L: 确认取消，写入 FINISHING 和 CANCELLED
        L->>S: 停止调度 A
        L->>C: 停止为 A 下发新计算
        C->>W: 通知相关卡收尾
        W->>W: 安全完成在途批次和必要通信
        Note over S,W: 其他已就绪的独立任务继续
    else 集合通信故障
        W-->>C: 报告通信失败
        C->>L: 报告故障和受影响的请求
        L->>L: 逐请求裁决，进入或保持 FINISHING
        L->>S: 停止调度受影响的请求
        C->>W: 停止相关提交，协调中止故障通信
        Note over C,W: 不等待失效的卡返回正常计算结果
    end
    W-->>C: 各卡异步报告停止访问、资源归还或清理失败
    C-->>L: 逐卡转交反馈
    L->>L: 核对资源状态，无法确认时保持隔离
    opt 各参与卡均未占用或已归还资源，其他清理也已完成
        L->>L: 将对应请求转为 FINISHED
    end
```

图中的通知表示[职责与信息流向](#stop-coordination)，具体线程分工仍待讨论。若某个 Worker 已崩溃，协调器直接报告监控结果，缺失的反馈不能视为资源已归还。

<a id="fig-resource-ownership"></a>

## 请求结束后，哪些资源可以复用

**图 25　A 归还独占 KV 页并解除共享前缀引用，B 继续使用共享页**

假设 A 在本卡只持有独占页 P 和共享前缀页 S。S 的请求引用数为 2，分别来自 A 和 B。下图只统计请求引用，缓存管理器自身的保留策略另行判断。

```mermaid
flowchart TD
    A["A 进入收尾，停止为 A 提交新计算"] --> Check["确认 A 的相关设备访问已结束<br/>核对本次分配及持有关系"]
    Check -->|独占页 P| Private["归还 A 的独占使用权<br/>P 回到本卡空闲页池"]
    Check -->|共享页 S| Shared["仅解除 A 的引用<br/>S 的请求引用数从 2 降为 1"]
    Private --> Done["本卡已完成 A 的全部归还<br/>上报回收结果"]
    Shared --> Done
    Done --> Released["生命周期管理模块核对后<br/>将 A 在本卡的资源状态记为 RELEASED"]
    B["B 持有 S 的引用"] --> Keep["B 继续读取 S<br/>无需等待 A 收尾"]
    style Private fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Shared fill:#fff1d6,stroke:#a96818,color:#603b09
    style Keep fill:#e5efff,stroke:#4172ae,color:#173a65
```

若随后再次收到 A 的同一条归还消息，P 不得再次入池，S 的请求引用数仍为 1。即使 P 已分给 C，旧消息也不能撤销 C 的使用权。各卡按[资源所有权原则](#resource-ownership)独立处理，请求 A 何时进入 `FINISHED` 仍按[请求结束条件](#resource-finish-gate)判断。

<a id="fig-release-retry"></a>

## 确认消息丢失后如何避免重复归还

**图 26　Worker 2 重发归还确认，B 的共享引用保持不变**

沿用[图 25](#fig-resource-ownership)的例子。假设 TP4 中其余三卡已确认，Worker 2 只剩 A 对共享页 S 的一份引用需要解除。第一次确认丢失，但 Worker 2 仍保留本次分配的回收记录。

```mermaid
sequenceDiagram
    participant L as 请求生命周期管理
    participant C as 推理协调器
    participant W as Worker 2
    participant M as 本卡缓存管理器
    C->>W: 归还 A 第 1 代资源
    W->>W: 核对持有关系，确认 A 的设备访问已结束
    W->>M: 解除 A 对 S 的引用
    M-->>W: 请求引用数从 2 降为 1
    W->>W: 记录 A 第 1 代已归还
    W--xC: 归还确认丢失
    C-->>L: 无法确认 Worker 2 的归还结果
    L->>L: 该卡记录为 UNKNOWN，A 保持 FINISHING
    C->>W: 重试同一次归还
    W->>W: 核对记录，确认已完成
    Note over W,M: 不再扣减引用，B 仍持有 S
    W-->>C: 重发 A 第 1 代的归还确认
    C-->>L: 转交已核对的 Worker 2 应答
    L->>L: 核对 UUID、Worker 和代次，记录 RELEASED
```

图中 `UNKNOWN` 表示生命周期管理模块当时无法确认 A 在 Worker 2 上的归还结果。若重试时仍无法核实，继续隔离相关资源，不能将超时或记录缺失当作已归还。重试间隔、次数及应答编码留给[通信协议设计](#ipc-design)讨论。

<a id="fig-request-retention"></a>

## 请求对象销毁后如何处理迟到的归还指令

**图 27　请求对象和本卡回收记录各自按条件清理**

沿用[图 25](#fig-resource-ownership)的独占页 P。协调进程核对所有参与卡的归还情况，各卡独立保留本次归还的记录。即使 A 的请求对象已销毁，本卡仍能判断迟到的指令能否操作 P。

```mermaid
flowchart TD
    Done["Worker 完成 A 在本卡的归还<br/>记录结果并上报"] -->|各卡均未分配或已归还，其他清理完成| Finished["协调进程中的请求 A 进入 FINISHED"]
    Finished --> Handoff["确认结果或结束通知已移交<br/>其他模块和回调均不再引用 A"]
    Handoff --> Destroy["销毁 A 的请求对象"]
    Done --> Keep["Worker 有限期保留本卡回收记录"]
    Keep -->|期间收到同一次归还指令| Replay["核对记录，只重发确认"]
    Keep -->|保留期届满且记录不再被使用| Cleanup["本卡后台清理已完成的记录"]
    Cleanup -->|此后收到 A 的旧指令| Check["核对 UUID、资源代次和当前归属"]
    Check -->|确认 P 已分给 C| Reject["拒绝旧指令，C 继续使用 P"]
    Check -->|无法核实归还结果| Unknown["上报不确定结果，禁止盲目归还"]
    style Destroy fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Cleanup fill:#fff1d6,stroke:#a96818,color:#603b09
    style Reject fill:#e5efff,stroke:#4172ae,color:#173a65
```

<a id="fig-model-resource-allocation"></a>

## 各卡如何分配 Qwen3.5 请求资源

**图 28　TP2 中公共缓存管理器和模型执行器分别在本卡分配资源**

```mermaid
flowchart TD
    Scheduler["请求调度器"] --> Coordinator["推理协调器"]
    Coordinator --> W0
    Coordinator --> W1
    subgraph GPU0["GPU Worker 0"]
        W0["接收本卡任务"] --> Cache0["公共缓存管理器"]
        W0 --> Executor0["Qwen3.5 执行器"]
        Cache0 --> KV0["GPU 0 的 KV 页池"]
        Executor0 --> State0["GPU 0 的卷积历史池和递归状态池"]
        Executor0 --> Work0["GPU 0 的计算工作区"]
    end
    subgraph GPU1["GPU Worker 1"]
        W1["接收本卡任务"] --> Cache1["公共缓存管理器"]
        W1 --> Executor1["Qwen3.5 执行器"]
        Cache1 --> KV1["GPU 1 的 KV 页池"]
        Executor1 --> State1["GPU 1 的卷积历史池和递归状态池"]
        Executor1 --> Work1["GPU 1 的计算工作区"]
    end
    style Executor0 fill:#fff1d6,stroke:#a96818,color:#603b09
    style Executor1 fill:#fff1d6,stroke:#a96818,color:#603b09
```

例如，Worker 1 为请求 A 新取得了卷积历史槽位，随后申请递归状态槽位失败。它应报告失败，确认访问安全后归还刚取得的槽位，保留其他请求的资源。Worker 0 可继续推进无关任务，涉及 A 的跨卡计算按[故障协调规则](#fig-worker-overlap)处理。

<a id="fig-model-release-notification"></a>

## GPU Worker 如何通知本卡执行器收尾

**图 29　请求 A 的结束指令与进程内回收通知**

```mermaid
flowchart TD
    subgraph Control["C++ 推理协调进程"]
        Life["请求生命周期管理模块<br/>A 进入 FINISHING，确定结束原因"] --> Coordinator["推理协调器"]
    end
    subgraph GPU["一个参与请求 A 的 GPU Worker 进程"]
        Worker["Worker 公共逻辑"] -->|进程内直接调用 EndRequest| Executor["Qwen3.5 执行器<br/>核对 A 的内部 UUID 和资源代次"]
        Executor -->|匹配本次分配| Cleanup["按设备访问情况处理 A 的卷积历史和递归状态"]
        Executor -->|旧代次通知| Protect["保留新代次的资源"]
    end
    Coordinator -->|跨进程发送结束请求指令| Worker
    style Worker fill:#e5efff,stroke:#4172ae,color:#173a65
    style Executor fill:#fff1d6,stroke:#a96818,color:#603b09
```

例如，用户取消 A 时，GPU 可能仍在读取 A 的递归状态。Worker 可以先调用 `EndRequest` 通知执行器收尾。执行器须等相关访问结束后才能归还该槽位，其他独立任务可继续执行。

<a id="fig-model-release-feedback"></a>

## Worker 如何跟踪未完成的回收

**图 30　执行器立即反馈，Worker 继续处理独立任务并检查回收进度**

```mermaid
flowchart TD
    Call["Worker 调用 EndRequest"] --> Result["执行器立即反馈当前结果"]
    Result -->|回收完成| Check["Worker 核对本卡其他资源"]
    Result -->|回收进行中| Track["保留 A 的回收记录<br/>不提前复用槽位"]
    Result -->|回收失败| Fault["上报失败原因<br/>隔离安全性不明的资源"]
    Track -->|有独立任务时| Work["继续执行请求 B 的就绪任务"]
    Track -->|后续检查原回收任务| Result
    Check -->|全部归还或解除引用| Report["报告本卡回收完成"]
    Check -->|其他资源尚在回收| Pending["继续跟踪其他资源的归还情况"]
    Pending -->|进度更新| Check
    style Track fill:#fff1d6,stroke:#a96818,color:#603b09
    style Work fill:#e5efff,stroke:#4172ae,color:#173a65
    style Report fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Fault fill:#fde8e6,stroke:#b84a44,color:#702822
```

沿用[图 29](#fig-model-release-notification)的例子。A 的递归状态仍在被读取时，执行器立即返回「回收进行中」。若 B 使用独立槽位且已满足执行条件，Worker 可继续处理 B。即使没有新请求到达，Worker 也要继续检查 A 的回收进度。

<a id="fig-prefix-cache-ownership"></a>

## 请求结束后，前缀快照还能保留多久

**图 31　请求 A 结束、请求 B 继续读取和快照存储回收**

假设 A 和 B 的前 4096 个 Token 相同。缓存管理器已保存这一位置的快照，A 和 B 都持有引用。图中展示一次可能的先后顺序，4096 仅为示例。

```mermaid
flowchart TD
    Shared["只读前缀快照<br/>缓存管理器、A 和 B 分别持有引用"] --> Release["A 的相关设备访问结束<br/>只解除 A 的引用"]
    Release -->|各卡均满足结束条件，其他清理完成| Finished["A 进入 FINISHED"]
    Release --> Keep["缓存管理器和 B 仍持有快照<br/>B 继续读取，写入自己的状态"]
    Keep --> Evict["缓存管理器淘汰条目并解除自身引用<br/>B 仍持有引用，存储继续保留"]
    Evict --> Check["本卡检查快照存储的回收条件"]
    Check -->|仍有引用或设备访问| Hold["保护底层存储，禁止复用"]
    Hold -->|引用或访问情况变化| Check
    Check -->|已淘汰、无引用且设备访问结束| Free["允许回收本卡的快照存储"]
    style Finished fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Keep fill:#e5efff,stroke:#4172ae,color:#173a65
    style Hold fill:#fff1d6,stroke:#a96818,color:#603b09
```

如果 B 先解除引用，缓存管理器仍可保留快照，供后续请求命中。即使所有请求都已结束，也不能据此回收仍由缓存管理器持有的存储。

<a id="fig-thread-prefix-cache"></a>

## 为什么 KV 命中长度还要经过模型校验

**图 32　现有线程后端公共循环如何确定 Qwen3.5 的可复用前缀**

以下示例假设不启用 MTP，输入超过 4096 个 Token。流程依据[线程后端的命中与恢复逻辑](#thread-prefix-cache-review)，数字仅用于说明。

```mermaid
flowchart TD
    Input["新请求进入预填充"] --> Pages["公共循环查询完整 KV 页<br/>各层共同覆盖 4096 个 Token"]
    Pages --> Match["Qwen3.5 在覆盖范围内查找<br/>输入前缀匹配的线性状态快照"]
    Match -->|最长有效快照在 3072| Restore["恢复 3072 处的卷积历史与递归状态"]
    Restore -->|模型状态恢复成功| Bind["挂接同一前缀的 KV 页引用"]
    Bind -->|全部恢复成功| Continue["跳过前 3072 个 Token<br/>从第 3073 个 Token 继续预填充"]
    Match -->|没有匹配的快照| Prefill["从头预填充"]
    Restore -->|恢复失败| Reset["清理本次已恢复的部分状态"]
    Bind -->|挂接失败| Reset
    Reset --> Prefill
    style Continue fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Reset fill:#fff1d6,stroke:#a96818,color:#603b09
```

<a id="fig-cache-roles"></a>

## 进程后端如何划分缓存管理职责

**图 33　公共缓存管理器、Qwen3.5 模型执行器和推理协调器的分工**

```mermaid
flowchart TD
    Coordinator["C++ 推理协调器<br/>确定多卡共同恢复位置"] --> Worker["GPU Worker"]
    Worker --> Cache["本卡公共缓存管理器"]
    Worker --> Executor["Qwen3.5 模型执行器"]
    Cache --> Index["前缀索引管理"]
    Cache --> Pages["KV 页管理"]
    Cache --> Refs["引用与淘汰管理"]
    Cache --> Snapshot["持有已保存的快照"]
    Executor --> Conv["卷积历史保存与恢复"]
    Executor --> Recurrent["递归状态保存与恢复"]
    Executor --> Validate["模型状态完整性校验"]
    style Cache fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Executor fill:#fff1d6,stroke:#a96818,color:#603b09
```

图中展示一张卡的分工。每个 Worker 都在本卡完成查询和校验，再向协调器报告可恢复的位置。保存时，执行器生成与前缀对应的快照，公共缓存管理器登记并持有快照。命中时，执行器校验快照内容并恢复模型状态。

<a id="fig-model-cache-storage"></a>

## 请求 B 如何复用请求 A 保存的前缀

**图 34　完整 KV 页共享引用，卷积历史和递归状态分别复制**

假设 B 命中 A 保存的前缀，前缀对应的完整 KV 页仍在本卡 GPU 上。图中两份线性状态是同一前缀快照的两个组成部分。

```mermaid
flowchart TD
    A["请求 A 完成前缀计算"] -->|登记完整页| Pages["公共缓存管理器持有 KV 页"]
    A -->|复制卷积历史| Conv["前缀快照中的只读卷积历史"]
    A -->|复制递归状态| State["前缀快照中的只读递归状态"]
    Pages -->|增加页引用计数| Refs["B 引用已有完整 KV 页"]
    Conv -->|复制恢复| LocalConv["B 的可写卷积历史"]
    State -->|复制恢复| LocalState["B 的可写递归状态"]
    Refs --> B["请求 B 从匹配位置继续计算"]
    LocalConv --> B
    LocalState --> B
    style Pages fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Conv fill:#fff1d6,stroke:#a96818,color:#603b09
    style State fill:#fff1d6,stroke:#a96818,color:#603b09
```

<a id="fig-snapshot-interval"></a>

**图 35　相同 Token 间隔在不同 KV 页长下对应的页数**

[第 5.3.3 项](#model-cache-timing)推荐新部署显式配置 2048 个 Token。若沿用默认的 16 页，页长为 128 时对应 2048 个 Token，页长为 16 时对应 256 个 Token。

```mermaid
flowchart TD
    N["显式设置间隔为 2048 个 Token"] --> A["每页 128 个 Token"]
    N --> B["每页 16 个 Token"]
    A --> C["2048 ÷ 128 = 16 页"]
    B --> D["2048 ÷ 16 = 128 页"]
    C --> E["覆盖相同长度的前缀<br/>各线性层保存同一位置的状态"]
    D --> E
    style E fill:#e1f3ef,stroke:#28776a,color:#133e38
```

<a id="fig-snapshot-timing"></a>

**图 36　从 Prefill 到 Decode 按累计已计算的 Token 数保存快照**

按[四项保存规则](#model-cache-timing-rules)，假设请求从头计算，间隔为 2048 个 Token，各保存位置的状态均完整。图中数字表示已完成 KV 计算的前缀长度。

```mermaid
flowchart TD
    Start["Prefill 开始"] --> First["累计 2048<br/>保存第一份快照"]
    First --> Second["累计 4096<br/>保存第二份快照"]
    Second -->|再计算 512 个 Token| Prompt["累计 4608，Prefill 结束<br/>不额外保存"]
    Prompt -->|Decode 再计算 1536 个 Token| Third["累计 6144<br/>保存第三份快照"]
    style First fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Second fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Prompt fill:#fff1d6,stroke:#a96818,color:#603b09
    style Third fill:#e1f3ef,stroke:#28776a,color:#133e38
```

<a id="fig-model-workspace"></a>

**图 37　同一张 GPU 上的批内共享、并发隔离和串行复用**

按[第 5.4 项](#model-workspace)，请求 A、B 合成一个批次，任务 C 与该批次并发执行。两项计算都要写入临时数据，执行器为它们分配互不重叠的区域。图中的两个区域仅为示例。

```mermaid
flowchart TD
    Executor["本卡模型执行器"] --> Batch["请求 A、B 合批计算"]
    Executor --> Other["并发任务 C"]
    Batch --> AB["本批次共用区域 0"]
    Other --> C["使用独立区域 1"]
    AB --> Done["确认该批次对区域 0 的 GPU 访问已结束"]
    Done --> D["后续任务 D 可复用区域 0"]
    style AB fill:#e5efff,stroke:#4172ae,color:#173a65
    style C fill:#fff1d6,stroke:#a96818,color:#603b09
    style D fill:#e1f3ef,stroke:#28776a,color:#133e38
```

如果 D 与 C 没有其他依赖，即使 C 仍在访问区域 1，D 也可以开始使用区域 0。

<a id="fig-graph-buffers"></a>

**图 38　CUDA Graph 固定缓冲区的保留、重新分配与释放**

按[第 5.5 项](#graph-buffers)，请求 A 结束后，若请求 B 可复用同一张图，执行器在 A 对缓冲区的访问结束后写入 B 的数据，继续使用原地址回放。销毁一张图时，其他图仍在使用的缓冲区必须保留。

```mermaid
flowchart TD
    Allocate["本卡执行器分配固定缓冲区<br/>捕获使用这些地址的图"] --> Replay["使用固定地址回放"]
    Replay -->|普通请求结束| Keep["保留图和缓冲区"]
    Keep -->|此前访问结束，更新输入| Replay
    Replay -->|需要换址、销毁图或卸载模型| Stop["停止提交相关图的新回放"]
    Stop --> Drain["确认相关图的在途回放结束<br/>使这些图失效"]
    Drain -->|需要重新分配| Allocate
    Drain --> Check["检查旧缓冲区的使用者和在途访问"]
    Check -->|仍有使用者或在途访问| Hold["保留旧缓冲区"]
    Hold -->|占用情况变化| Check
    Check -->|无使用者且访问已结束| Free["释放旧缓冲区"]
    style Keep fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Hold fill:#fff1d6,stroke:#a96818,color:#603b09
    style Free fill:#e5efff,stroke:#4172ae,color:#173a65
```

## Qwen3.5 验收与扩展

- **单卡生成**。先核对固定输入的首个 Token 和连续 16 个输出，再测真实模板。逐请求依次比较 exact、top5、top5_near_tie，记录首次分歧、候选与接受等级。候选通过保留先前 WARNING，后续未执行项记 SKIP。执行异常或证据缺失判 FAIL。旧线程版验收只作参考。
- **生命周期**。验证连续请求、预填充或解码取消、异常退出、重新加载。核对进程身份、活动请求、引用计数、状态槽和卸载后资源。常驻权重和空闲页池与活动请求占用分开统计。断开工作进程时确认整组退出且无残留。
- **扩展 Qwen3.5**。TP2 先分别核对全注意力头和线性注意力头分片，保证所有 rank 的集合通信次序一致，再测生成。后续按独立范围验证前缀快照、分层回载、MTP、CUDA Graph、并发、MoE、多模态、量化和性能。每次扩展保留相同配置的对照，性能单独报告。

## 后续目标与全项目切换

- **全项目清点**。从[模型工厂 model.cpp:724](../../src/model.cpp#L724)、[Python 直连入口 llm.py:1196](../../tools/weaveinfer/llm.py#L1196)、[原生库 CMakeLists.txt:985](../../CMakeLists.txt#L985)向外查 CLI、HTTP、WebUI、工具调用、C/C++ 接口和发行包。逐项记录模型、格式、设备、平台、使用入口、进程替代路径与验证证据。CPU、CPU/GPU 混合、其他加速器和平台需要单独设计进程支持，未确认放弃的能力保留在迁移清单中。
- **分批切换与删除**。先对验证过的组合切换默认入口，保留旧版本用于回滚，运行时失败须明确上报。保留能力都完成迁移或经用户明确取舍后，统一切换，拒绝旧线程配置，删除旧调度、线程 TP 专用代码和专属构建项。最后从干净构建安装发布包，逐入口验证无旧路径依赖，并复测既有 Qwen3、Qwen2 MoE、DP/EP 和 PD。
