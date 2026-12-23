# Qwen3.5 进程后端迁移设计方案

Qwen3.5 是全项目取消线程推理后端的首个迁移模型。本文说明如何复用现有进程框架，接入 Qwen3.5 的模型计算和混合注意力状态管理。首轮配置和实施顺序为建议。当前验收状态统一见 [TP 主表](../../project/TODO.md#tp-checklist)。

已确认保留 [Python 服务进程](#python-service)和 [C++ 推理协调进程](#cpp-coordinator)，GPU 采用[一卡一进程](#one-worker-per-gpu)，复用[现有工作进程管理机制](#gpu-worker-lifecycle)。每个副本的请求生命周期管理模块、请求调度器和推理协调器在同一个 C++ 推理协调进程中运行。

全项目共用[请求调度框架](#request-scheduler)、[推理协调器](#inference-coordinator)、[采样模块](#sampling)、[进程通信协议](#ipc-protocol)和[请求生命周期管理框架](#request-lifecycle)，各模型通过[统一执行接口](#model-executor)接入。请求采用[外部 ID 和内部 UUID](#request-id)，按[四个维度记录状态](#request-state)。[只有请求生命周期管理模块可以修改公共请求状态](#request-state-authority)，主状态按[已确认的七条规则](#request-state-transitions)转换。[采样的执行位置](#sampling-placement)、[通信协议的具体设计](#ipc-design)和[其余生命周期规则](#request-lifecycle-design)待讨论。

**按图阅读**　[1. 进程部署](#fig-processes) · [2. 工作进程生命周期](#fig-worker-lifecycle) · [3. 模型执行与采样](#fig-executor) · [4. 请求 ID](#fig-request-id) · [5. 状态修改权限](#fig-state-authority) · [6. 主状态转换与抢占](#fig-transitions)

## 首轮目标

**第一步，让同一个常驻 GPU 工作进程用 Qwen3.5-4B 依次处理短请求 A、长请求 B、原短请求 A。** 复用现有进程协调器，单卡每次处理一个请求，采用 FP16、Eager 和贪心采样。关闭前缀复用、分层缓存、MTP 和 CUDA Graph，保留单次请求内的 KV、卷积和递归状态。先用固定 Token ID 验证计算，再走聊天模板核对输入和输出。

这一阶段保留旧入口作独立对照。显式选择进程时，遇到未支持的组合应报告具体原因，禁止自动改用线程。全项目切换默认值和删除旧实现分别验收。

<a id="development-and-validation"></a>

## 分阶段编码，分项验收

2026-12-23 用户明确要求按代码依赖连续开发，后续阶段无需等待上一阶段验收完毕。开发与服务器验证可以并行，具备条件的多项改动可以合并送测，逐项记录结果。

例如，统一接口接通后，Qwen3 回归期间可以继续编写 Qwen3.5 权重加载、单卡前向和请求回收。单卡结果尚未返回时，可以开发双卡分片和缓存恢复。双卡生成对照需要单卡输出时，只等待这项对照所需的数据。

代码完成后照常 Review 和静态检查。送测时记录对应代码版本，发现问题后修复、再次 Review 并复测受影响范围。各项依据实际验证结果更新[主表](../../project/TODO.md#tp-checklist)。

## 进程架构与模块职责

<a id="python-service"></a>

**2026-12-23 用户确认保留现有 Python 服务进程。** Qwen3.5 的 HTTP 服务复用现有[服务入口 process_tp.py:420](../../tools/weaveinfer/process_tp.py#L420)和 [HTTP 服务 qwen3_process_server.py:683](../../tools/weaveinfer/qwen3_process_server.py#L683)，无需额外启动一个 Python 服务进程。推理调度由 C++ 进程内的公共调度器负责，HTTP 入口的排队、限流与取消如何衔接仍待讨论。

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

三个模块各有职责。[请求生命周期管理模块](#request-lifecycle)管理请求状态和执行进度。调度器根据请求状态和资源预算决定本轮执行哪些请求、每个请求处理多少 Token。请求仅跳过本轮时仍留在运行集合，发生[正式抢占](#request-preemption)时才退回等待队列。协调器将计划下发给 GPU 工作进程，汇总并反馈执行结果。

当前普通 TP 的 HTTP 服务仍在 Python 中[接收请求入队 qwen3_process_server.py:204](../../tools/weaveinfer/qwen3_process_server.py#L204)并[取出请求 qwen3_process_server.py:364](../../tools/weaveinfer/qwen3_process_server.py#L364)。C++ 协调器负责[单个请求的生成循环 qwen3_generation.cpp:110](../../src/distributed/qwen3_generation.cpp#L110)。

<a id="batching-and-threads"></a>

### Continuous Batching（连续批处理）、线程设计与预期收益（待讨论）

本项由 [TP-04L](../../project/TODO.md#tp-04l) 跟踪。进程归属已确定，以下问题留待讨论。

1. **是否采用连续批处理？** 当请求 A 正在解码、请求 B 刚到达时，是否允许 B 在 A 结束前加入后续轮次？如何根据 KV 页、卷积和递归状态槽的余量决定准入，并平衡新请求的 Prefill 与已有请求的 Decode？
2. **如何安排进程内的线程？** 请求生命周期管理模块、调度器和协调器共用一个事件循环，还是由多个线程分工？如果并行准备下一轮计划，如何同步状态读取与更新，处理取消、资源回收和过期计划？
3. **如何衡量预期收益与代价？** 三个模块可以在进程内直接交换请求状态、执行计划和执行结果。连续批处理可能缩短排队时间、提高吞吐量，分线程可能让调度与 GPU 执行重叠，也会增加同步开销。后续应在相同负载下分别比较各项选择对排队时间、首 Token 延迟、逐 Token 延迟和吞吐量的影响。实际收益尚未测量。

<a id="inference-coordinator"></a>

## 公共推理协调器

**2026-12-23 用户确认将推理协调器与具体模型解耦，全项目共用一套 C++ 协调流程。** 每个副本在已有协调进程中运行自己的协调器实例，独立管理本组 GPU 工作进程。该设计沿用[调度器与协调器同进程](#request-scheduler)的决定。

<a id="gpu-worker-lifecycle"></a>

### GPU 工作进程的创建、管理与销毁

**2026-12-23 用户确认全项目复用普通 TP 现有的 GPU 工作进程管理机制。** Qwen3.5 沿用以下流程，新增模型无需在进程创建、监控和回收逻辑中增加模型分支。

<a id="fig-worker-lifecycle"></a>

**图 2　协调进程怎样启动、监控和回收工作进程**

下图以常驻服务为例。工作进程组就绪后才加载模型。一次请求结束后，服务可以继续用同一组进程和权重处理下一次请求。

```mermaid
flowchart TD
    Start["协调进程<br/>每卡创建一个工作进程"] --> Init["工作进程绑定 GPU<br/>初始化进程组通信"]
    Init -->|全组就绪| Load["各卡加载本地权重"]
    Load -->|模型就绪| Serve["常驻处理推理请求<br/>监控心跳与父进程连接"]
    Serve -->|正常停服| Stop["请求收尾，卸载模型<br/>协调进程通知全组关闭"]
    Stop --> Exit["工作进程清理资源并退出<br/>协调进程回收子进程"]
    Serve -->|工作进程异常或心跳失败| Fail["协调进程标记整组失败<br/>尝试终止并限时回收整组"]
    Serve -->|父进程消失或连接断开| Lost["检测到异常的工作进程<br/>自行退出"]
    style Serve fill:#e5efff,stroke:#4172ae,color:#173a65
    classDef fault fill:#fff1d6,stroke:#a96818,color:#603b09
    class Fail,Lost fault
```

| 环节 | 复用的现有实现 |
| --- | --- |
| 创建与初始化 | C++ 协调进程[按设备遍历 process_group.cpp:929](../../src/distributed/process_group.cpp#L929)，通过 [posix_spawn 创建工作进程 process_group.cpp:781](../../src/distributed/process_group.cpp#L781)。各工作进程[绑定 GPU tp_worker.cpp:74](../../tools/src/tp_worker.cpp#L74)，协调进程[等待全组初始化完成 process_group.cpp:962](../../src/distributed/process_group.cpp#L962) |
| 运行监控 | 协调进程[检查工作进程退出和心跳 process_group.cpp:858](../../src/distributed/process_group.cpp#L858)。工作进程[监控父进程及控制连接 tp_worker.cpp:633](../../tools/src/tp_worker.cpp#L633)，父进程消失或连接断开时自行退出 |
| 正常关闭 | 协调进程[通知全组关闭并回收子进程 process_group.cpp:1432](../../src/distributed/process_group.cpp#L1432)。工作进程[清理资源、应答并退出 tp_worker.cpp:871](../../tools/src/tp_worker.cpp#L871) |
| 异常回收 | 监测到工作进程异常退出或心跳失败时，[标记进程组失败 process_group.cpp:411](../../src/distributed/process_group.cpp#L411)，[尝试终止并限时回收整组工作进程 process_group.cpp:361](../../src/distributed/process_group.cpp#L361) |

进程组就绪后才开始加载模型。现有协调入口仍直接调用 [Qwen3 加载流程 tp_generate.cpp:660](../../tools/src/tp_generate.cpp#L660)和[生成循环 tp_generate.cpp:158](../../tools/src/tp_generate.cpp#L158)，工作进程也直接创建[具体执行器 tp_worker.cpp:192](../../tools/src/tp_worker.cpp#L192)。迁移时，模型执行器选择、权重加载与卸载按[统一模型执行接口](#model-executor)接入，相关控制指令纳入[公共进程通信协议](#ipc-protocol)。单次请求的取消与资源回收留在[请求生命周期管理](#request-lifecycle-design)中讨论。

### 解耦后的职责边界

| 环节 | 公共协调器负责 | 适配层与工作进程负责 |
| --- | --- | --- |
| 加载与就绪 | 向各卡发起加载，确认各卡能力满足请求、分片范围相互匹配且全组就绪后再接单 | 识别模型配置，选择本卡执行器，校验并加载权重，报告能力和分片信息 |
| 执行与反馈 | 接收调度器的执行计划，向各卡下发同一轮任务，核对并汇总结果，向调度器反馈进度和资源状态 | 将任务交给[统一模型执行接口](#model-executor)，完成本卡计算，管理模型特有状态 |
| 取消与故障 | 协调各卡停止和清理，禁止使用部分结果推进请求。组状态不可信时回收进程组 | 等待在途访问结束，归还本地资源，报告清理结果或失败原因 |

例如恢复前缀时，Qwen3.5 执行器负责判断本卡哪些位置同时具备 KV、卷积历史和递归快照。协调器只根据各卡报告的可恢复位置求交集，无需按模型名称判断缓存结构。

**验收边界**　见 [TP-04M](../../project/TODO.md#tp-04m)。在现有能力范围内，接入新模型只需提供模型适配和执行器，公共协调流程无需新增按模型名称选择的分支。旧消息的兼容转换可放在通信适配层。上表中取消与故障处理的具体分工留待[请求生命周期管理设计](#request-lifecycle-design)讨论。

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

1. **公共指令集与消息格式。** 哪些指令和消息字段需要统一？如何传递已确定的[内部请求 ID](#request-id)，关联请求、应答与错误？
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
| 开始请求 `BeginRequest` | 完整输入 Token、位置起点及容量 | 检查没有活动请求，创建本卡计算所需的请求状态，执行预填充，返回最后位置的词表分片与范围 |
| 解码一步 `Decode` | 公共采样模块选定的 Token，传递方式待定 | 使用当前状态执行一次前向，成功后推进位置并返回新分片。任何卡失败时禁止用部分结果采样 |
| 结束请求 `EndRequest` | 正常结束或取消的原因 | 停止提交，等待已提交的设备访问完成，撤销未提交的缓存记录，归还请求资源。清理失败则整组退出 |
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

同一请求可以执行多轮 Decode，每轮的指令序号会变化，请求 UUID 保持不变。[会话 ID 和指令序号 process_protocol.h:53](../../src/distributed/process_protocol.h#L53)继续分别标识进程组会话和单次指令。GPU 资源槽位可复用，单独管理。两条通信链路如何编码 UUID 留给[协议设计](#ipc-design)讨论。

**取消必须定位到一次具体提交。** 图 4 中，A 的迟到取消消息只能匹配 UUID A，不能取消 B。[现有 HTTP 取消入口 qwen3_process_server.py:568](../../tools/weaveinfer/qwen3_process_server.py#L568)仅按外部 ID 查找请求。外部 ID 复用后，仅凭这个值无法区分两次提交。如何让客户端精确指定目标并兼容现有接口，留在[取消处理](#request-lifecycle-design)中讨论。

<a id="request-state"></a>

### 1.2 请求状态定义

**2026-12-23 用户确认全项目按四个维度独立记录请求状态。** 每个副本的 C++ 请求生命周期管理模块用[请求 ID](#request-id)关联公共请求对象（Request）。主状态、执行阶段和结束原因按请求记录，资源回收状态按请求和参与执行的 GPU Worker 分别记录。各模型通过 Worker 报告执行情况、资源使用和回收进度。见 [TP-04U](../../project/TODO.md#tp-04u)。

| 维度 | 回答的问题 | 取值与含义 |
| --- | --- | --- |
| 请求主状态（Request State） | 请求处于生命周期的哪一步？ | `CREATED` 已创建、`WAITING` 等待调度、`RUNNING` 执行中、`FINISHING` 收尾中、`FINISHED` 请求处理和清理均已完成 |
| 执行阶段（Execution Phase） | 当前在执行哪类模型计算？ | `NONE` 无模型计算、`PREFILL` 预填充、`DECODE` 解码 |
| 结束原因（Finish Reason） | 为什么结束生成？ | `NONE` 尚未确定、`EOS` 生成结束符、`STOP` 命中指定停止条件、`LENGTH` 达到长度上限、`CANCELLED` 已确认取消、`TIMEOUT` 超时、`ERROR` 执行异常 |
| 资源回收状态（Resource State） | 每个 Worker 上该请求的资源能否安全归还、是否已归还？ | 各 Worker 独立报告，取值见下表 |

| 资源回收状态 | 中文名称 | 对该请求在本卡所用资源的含义 |
| --- | --- | --- |
| `UNALLOCATED` | 未分配 | 尚未占用本卡请求资源 |
| `IN_USE` | 使用中 | 已占用资源，可能仍有设备访问 |
| `DRAINING` | 等待在途任务完成 | 已停止为该请求提交新计算，仍需确认此前提交的计算、异步拷贝或通信已结束对相关资源的访问 |
| `QUIESCENT` | 已停止访问 | 已确认相关访问全部结束，资源仍由该请求持有 |
| `RELEASED` | 已归还 | 已归还该请求持有的资源或解除相应引用，共享缓存可以继续保留 |
| `UNKNOWN` | 状态未知 | 因进程或通信故障无法确认资源安全性，禁止直接复用 |

等待范围仅覆盖可能访问该请求待回收资源的任务，无需等整张 GPU 空闲。各卡回收进度不同的例子见[图 5](#fig-state-authority)。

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
    Request --- Phase["执行阶段<br/>DECODE"]
    Request --- Reason["结束原因<br/>CANCELLED"]
    Request --- Resources["资源回收状态<br/>按卡记录"]
    Resources --- W0["Worker 0<br/>QUIESCENT"]
    Resources --- W1["Worker 1<br/>DRAINING"]
    style Life fill:#e5efff,stroke:#4172ae,color:#173a65
    style W0 fill:#e1f3ef,stroke:#28776a,color:#133e38
    style W1 fill:#fff1d6,stroke:#a96818,color:#603b09
```

Worker 0 已停止访问，但仍持有资源。Worker 1 的异步拷贝仍在访问该请求的缓存。两张卡都尚未归还资源。多个事件的处理顺序与各卡资源回收状态的判定见[待讨论事项](#request-lifecycle-design)，[线程分工与同步方式](#batching-and-threads)另行讨论。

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
| `FINISHING` | `FINISHED` | 确认请求清理和相关资源回收全部完成 |

所有结束路径都必须经过 `FINISHING`，禁止从 `RUNNING` 直接进入 `FINISHED`。进入收尾后不能重新排队或恢复执行。`FINISHED` 是终态，已结束的请求不可重新激活。

<a id="request-preemption"></a>

#### 正式抢占与重新准入

调度器报告抢占或重新准入的决定，请求生命周期管理模块按上表更新主状态。抢占前后的请求连续性由 [TP-04W](../../project/TODO.md#tp-04w) 跟踪。

| 场景 | 主状态 | 请求如何处理 |
| --- | --- | --- |
| 仅跳过本轮 | 保持 `RUNNING` | 请求仍在运行集合内，本轮未选中不会触发重新排队 |
| 正式抢占 | `RUNNING → WAITING` | 请求退出运行集合，重新进入等待队列。保留原请求 ID、输入和已生成的 Token，抢占本身不结束请求 |
| 抢占后重新准入 | `WAITING → RUNNING` | 恢复或重建推理状态后继续生成，已经返回给客户端的 Token 不重复发送 |

例如，请求已生成并返回 200 个 Token 后被抢占。即使恢复时需要重新计算这 200 个 Token，客户端接下来收到的仍应是第 201 个 Token。若抢占涉及归还资源，须先确认相关[在途任务已停止访问](#request-state)，仅凭 `WAITING` 无法判断资源是否可以复用。

<a id="preemption-policy"></a>

#### 抢占策略与状态恢复（待讨论）

[TP-04X](../../project/TODO.md#tp-04x) 跟踪以下问题。状态机允许重新排队，具体策略留给调度和缓存设计讨论。

1. 何时触发抢占，调度器如何选择被抢占的请求？
2. 重新准入时，如何选择根据输入和已生成的 Token 重算（Recompute），或将状态换出到 CPU 内存后再换入（Swap）？
3. 如何结合分层缓存，使 Qwen3.5 的 KV Cache、卷积历史和递归状态恢复到同一有效位置？

<a id="request-lifecycle-design"></a>

### 请求生命周期管理的具体设计

以下五项由 [TP-04S](../../project/TODO.md#tp-04s) 统一跟踪。第 1 项、第 2.1 项和第 2.2 项已确认，其余问题待讨论。前文执行接口和下文迁移方案中涉及请求清理与资源分工的描述均供讨论参考。

1. **请求标识和状态定义。** 已确认 [1.1 请求 ID](#request-id) 和 [1.2 请求状态定义](#request-state)。
2. **请求状态转换规则。** 已确认 [2.1 公共请求状态修改权限](#request-state-authority)和 [2.2 请求主状态转换](#request-state-transitions)。待讨论 2.3 执行阶段转换、2.4 结束原因的确定与修改、2.5 资源回收状态转换、2.6 四个维度之间的一致性约束。
3. **取消、超时和异常处理。** 如何兼容现有取消接口？取消、超时、异常和正常结束同时发生时，按什么顺序处理，如何确定最终结果？
4. **请求结束和资源回收。** 如何汇总各卡的资源回收状态，处理回报缺失或状态未知的情况？何时允许复用资源、确认整条请求清理完成？
5. **模型特有资源的管理。** 是否交由各模型执行器管理？以 Qwen3.5 的卷积历史和递归状态为例，公共框架与执行器如何分工？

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

**同一请求内**，全注意力层逐步追加分页 KV，线性注意力层更新[卷积历史 qwen3_5.cpp:10133](../../src/models/qwen3_5.cpp#L10133)和[递归状态 qwen3_5.cpp:10981](../../src/models/qwen3_5.cpp#L10981)。每次成功执行后共同推进有效位置。正常结束、取消或失败都要处理这三类状态。等待在途访问结束，再解除页引用和归还状态槽。进程或通信故障使状态不可信时，使整组失效并回收，禁止带着部分状态继续接单。

**跨请求复用**按单卡快照和多卡共同恢复分别验收。每个 rank 只报告本地 KV 连续覆盖、全部线性层快照有效且输入匹配的位置。取所有 rank 可恢复位置的交集，选取其中满足请求边界的最大位置，预留并确认各卡准备成功后一起启用。没有共同位置时从头计算。回载执行失败另见[回载无法局部恢复时的处理](../../project/TODO.md#kv-19b)。

例如两卡的 KV 均覆盖 768，第一张卡只有 256、768 两份完整快照，第二张卡只有 256、512。各卡最长值取最小会得到 512，但第一张卡没有这份状态。共同位置是 **256**。当前[普通 TP 的长度协商 qwen3_layer.cu:346](../../src/distributed/qwen3_layer.cu#L346)可以处理连续覆盖，离散快照还需要验证共同位置。MTP 另需校验[后继 Token qwen3_5.cpp:7208](../../src/models/qwen3_5.cpp#L7208)，保留[原有分块 512 的差异记录](../../project/TODO.md#kv-20e12)。

## Qwen3.5 验收与扩展

- **单卡生成**。先核对固定输入的首个 Token 和连续 16 个输出，再测真实模板。逐请求依次比较 exact、top5、top5_near_tie，记录首次分歧、候选与接受等级。候选通过保留先前 WARNING，后续未执行项记 SKIP。执行异常或证据缺失判 FAIL。旧线程版验收只作参考。
- **生命周期**。验证连续请求、预填充或解码取消、异常退出、重新加载。核对进程身份、活动请求、引用计数、状态槽和卸载后资源。常驻权重和空闲页池与活动请求占用分开统计。断开工作进程时确认整组退出且无残留。
- **扩展 Qwen3.5**。TP2 先分别核对全注意力头和线性注意力头分片，保证所有 rank 的集合通信次序一致，再测生成。后续按独立范围验证前缀快照、分层回载、MTP、CUDA Graph、并发、MoE、多模态、量化和性能。每次扩展保留相同配置的对照，性能单独报告。

## 后续目标与全项目切换

- **全项目清点**。从[模型工厂 model.cpp:724](../../src/model.cpp#L724)、[Python 直连入口 llm.py:1196](../../tools/weaveinfer/llm.py#L1196)、[原生库 CMakeLists.txt:985](../../CMakeLists.txt#L985)向外查 CLI、HTTP、WebUI、工具调用、C/C++ 接口和发行包。逐项记录模型、格式、设备、平台、使用入口、进程替代路径与验证证据。CPU、CPU/GPU 混合、其他加速器和平台需要单独设计进程支持，未确认放弃的能力保留在迁移清单中。
- **分批切换与删除**。先对验证过的组合切换默认入口，保留旧版本用于回滚，运行时失败须明确上报。保留能力都完成迁移或经用户明确取舍后，统一切换，拒绝旧线程配置，删除旧调度、线程 TP 专用代码和专属构建项。最后从干净构建安装发布包，逐入口验证无旧路径依赖，并复测既有 Qwen3、Qwen2 MoE、DP/EP 和 PD。
