# Qwen3.5 进程后端迁移设计方案

WeaveInfer 以 Qwen3.5 为首个迁移对象，把请求管理、调度和进程通信放在公共框架中。每张 GPU 上的工作进程加载本卡权重，执行模型计算，管理本卡缓存。

<a id="contents"></a>

**阅读路线**　先看[部署图](#fig-processes)，再跟随[一个请求](#fig-request-journey)从入队走到资源归还。查某个模块时，可直接使用下表。

| 阅读顺序 | 章节 |
| --- | --- |
| 全局视角 | [1 设计目标与范围](#design-overview) · [2 顶层架构设计原则](#design-principles) · [3 系统整体架构](#process-topology) · [4 核心模块与职责](#process-responsibilities) · [5 一次推理的完整流程](#inference-flow) |
| 请求如何运行 | [6 GPU 工作进程管理](#inference-coordinator) · [7 请求生命周期管理](#request-lifecycle) · [8 请求调度与连续批处理](#request-scheduler) · [9 协调进程内部的线程设计](#coordinator-threading) |
| 模块如何协作 | [10 进程通信与集合通信](#ipc-protocol) · [11 统一模型执行接口](#model-executor) · [12 公共采样框架](#sampling) · [13 公共缓存与资源管理](#resource-management) |
| Qwen3.5 如何接入 | [14 Qwen3.5 模型架构](#hybrid-attention) · [15 Qwen3.5 权重加载与多卡切分](#vocab-layout) · [16 Qwen3.5 混合状态管理](#hybrid-state) |
| 高级功能 | [17 CUDA Graph 捕获与回放](#advanced-features) · [18 多 Token 预测（MTP）](#mtp) |
| 故障与迁移 | [19 异常处理与故障恢复](#recovery-and-retirement) · [20 开发、迁移与验收](#rollout) |

[术语速查](#terms) · [原讨论编号对照](#topic-map) · [待细化问题](#open-decisions) · [图示索引](#figure-index) · [实施计划](IMPLEMENTATION_PLAN.md) · [实施与验收进度](../../project/TODO.md#tp-checklist)

<a id="design-overview"></a>

## 1 设计目标与范围

**目标是让不同模型共用一套进程推理框架。** 先让 Qwen3.5 稠密模型在常驻 GPU 工作进程中完成文本生成，再逐项迁移并验证需要保留的能力，最终全项目只维护进程推理架构。

<a id="delivery-scope"></a>

**2026-12-29 确认分两阶段交付。** 当前阶段独立开发和验收，保留旧线程后端作对照，默认入口不变。

| 阶段 | 范围 | 执行边界 |
| --- | --- | --- |
| 当前阶段 | 公共进程推理框架、Qwen3.5 稠密与 MoE 各自已确认的功能、Qwen3 和 Qwen2 MoE 现有兼容路径的适配与回归 | 包括当前范围的故障恢复。按模型和功能分别验收，无需等待其他模型和平台 |
| 后续阶段 | 其他模型、平台及其余存量能力迁移，全项目默认入口切换和旧线程推理后端移除 | 暂不开发。保留原设计和验收条件，待用户明确恢复后再启动 |

自动接续仅在当前阶段内按[实施计划](IMPLEMENTATION_PLAN.md#rollout-inventory)选择任务。完成当前阶段或只剩待验证项时，汇总结果和剩余条件，不自动转入后续阶段。

| 范围 | 设计目标 | 验证入口 |
| --- | --- | --- |
| 公共推理框架 | 新增模型时，复用请求生命周期、调度、进程通信、采样与资源管理 | [统一执行接口](#model-executor) |
| Qwen3.5 接入 | 按配置执行混合注意力，在多请求、多卡场景下保持每个请求的有效进度 | [模型架构](#hybrid-attention)与[混合状态](#hybrid-state) |
| 迁移与切换 | 逐项验证进程路径，按已验证的范围切换默认入口，保留回滚依据 | [迁移与验收](#rollout) |

**如何区分设计和现状。** 正文描述目标行为。标注“现有实现”或“迁移对照”的段落记录设计时的代码依据。架构决策已确认，具体功能是否实现、是否通过验证，以 [TP 主表](../../project/TODO.md#tp-checklist) 为准。

首轮以单卡、单请求、普通逐步执行（Eager）验证计算和状态隔离。连续批处理、多卡、缓存复用与高级功能各有独立验收范围。移除旧线程推理后端只涉及旧的推理调度路径，服务并发、异步 I/O 和算子线程池仍可使用线程。

[返回目录](#contents) · [下一章：顶层架构设计原则](#design-principles)

<a id="design-principles"></a>

## 2 顶层架构设计原则

架构有两条边界。第一条决定哪些代码可以跨模型复用，第二条决定哪些操作必须等其他 GPU。

<a id="model-version-isolation"></a>

### 2.1 公共框架复用与模型实现隔离

**进程后端按架构版本和模型类型划分专有代码。**

- **不同架构版本独立实现。** Qwen3 与 Qwen3.5 分别维护各自的模型代码。见 [TP-04B13](../../project/TODO.md#tp-04b13)。
- **同一版本的稠密模型和 MoE 模型独立实现。** 例如，Qwen3.5 稠密模型和 Qwen3.5 MoE 各有一套适配器、执行器和注册入口。即使注意力层相同，两者也各自维护模型层的组织与调用逻辑。见 [TP-04B15](../../project/TODO.md#tp-04b15)。
- **公共框架**统一提供请求调度、推理协调、生命周期管理、采样、进程通信、集合通信和[模型执行接口](#model-executor)。各版本可直接使用通用文件读取、权重加载、KV 页管理、[CUDA Graph 捕获与回放机制](#graph-capture-replay)和 GPU 算子。支持多 Token 预测的模型共用 [MTP 执行流程](#mtp-architecture)。
- **各模型的专有代码**独立解释模型配置，制定权重映射、切分、布局转换和校验规则，组织各层前向计算，管理模型特有的状态与缓存。允许移植代码后独立维护，禁止跨版本或跨类型继承、包装、调用对方的专有实现，也禁止在同一执行器或公共基类中按版本或模型类型切换专有逻辑。
- **同版本、同类型的模型**仅参数规模不同时，可以通过配置使用同一套实现。例如，若 4B 和 9B 仅层数、隐藏维度等规模参数不同，加载时按配置确定这些值。每次加载独立创建实例，分别持有权重和运行状态。见 [TP-04B14](../../project/TODO.md#tp-04b14)。

具体的模块依赖见[公共框架与模型实现边界](#fig-model-isolation)。

<a id="minimal-sync"></a>

### 2.2 GPU Worker 独立执行与最小必要同步

这些原则覆盖启动加载、请求执行、资源回收、故障处理和停服。见 [TP-04AC](../../project/TODO.md#tp-04ac)。

1. **各卡独立管理资源并执行本地计算。** 每个 GPU Worker 按执行计划准备、使用和回收本卡资源，自行推进本卡计算。
2. **各卡独立判断执行条件。** Worker 检查本卡所需资源、输入和依赖。条件未满足时，暂停依赖这些条件的操作，其他已就绪的独立任务可以继续。
3. **禁止额外引入无数据依赖的全局同步屏障。** 本卡独立准备权重或分配请求资源时，无需等待所有卡完成同一步骤。
4. **协调器不得阻塞 Worker 可以独立完成的计算。** 协调器按任务下发计划，仅在使用结果时等待相关 Worker，禁止逐层要求全组上报后再放行。
5. **请求生命周期管理模块等待状态确认期间，不得阻塞无关请求及独立任务。** 例如，A 的资源回收确认尚未收齐时，已准入的 B 可以使用独立可用的资源继续计算。
6. **仅在必要场景同步。** 跨卡数据依赖、集合通信、全组一致性确认和故障协调只涉及相关参与方。各卡须遵守集合通信顺序，禁止使用未经确认的共同状态或提前复用资源。
7. **每处跨卡等待都必须明确等待对象、等待原因和解除条件。** 写清哪项操作在等哪些卡的什么结果、缺少结果会影响什么，以及收到哪些确认后才能继续。无法确认时，按故障规则处理。

跨卡等待的具体例子见[图 5 和对照表](#fig-minimal-sync)。发生取消、超时或故障时，按[故障影响范围最小化原则](#lifecycle-stop-scope)确定哪些任务必须停、哪些任务可以继续。现有进程后端的[五处等待](#batching-waits)按此原则逐项评审。

[返回目录](#contents) · [下一章：系统整体架构](#process-topology)

<a id="process-topology"></a>

## 3 系统整体架构

一次 HTTP 推理经过三层。Python 服务连接客户端，C++ 推理协调进程管理一个推理副本，GPU 工作进程负责本卡计算。张量并行（TP）把同一次计算分给多张卡。下面以四卡协同完成一个请求为例。

<a id="fig-processes"></a>

**图 1　单副本 TP4 的六个主要进程**

橙色标出请求调度器。它在 C++ 协调进程内选择本轮请求，协调器下发计划，各卡的模型执行器完成本地计算。TP1 同样保留上面两层，只启动一个 GPU 工作进程。协调进程内部的线程分工见[图 56](#fig-coordinator-threads)。

```mermaid
flowchart TD
    API["Python 服务进程<br/>校验、限流、转发请求与结果"]
    subgraph Engine["C++ 推理协调进程"]
        Life["请求生命周期管理"] -->|提供请求状态| Scheduler["请求调度器<br/>本副本的等待队列与运行集合"]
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
    style Scheduler fill:#ffe0ac,stroke:#ac5c00,color:#512d00
```

<a id="deployment-scale"></a>

### 3.1 从单卡到多卡

<a id="one-worker-per-gpu"></a>

**Qwen3.5 采用一卡一进程。** 每个 TP 副本内，每张参与推理的 GPU 对应一个独立的 C++ 工作进程，TP1 也沿用这一规则。单副本 HTTP 服务使用 N 张 GPU 时，共有 N + 2 个主要进程，包括 1 个 Python 服务进程、1 个 C++ 推理协调进程和 N 个 GPU 工作进程。TP1、TP2、TP4 分别对应 3、4、6 个主要进程。

| 单副本部署 | Python 服务 | C++ 推理协调进程 | GPU 工作进程 | 主要进程合计 |
| --- | ---: | ---: | ---: | ---: |
| TP1 | 1 | 1 | 1 | 3 |
| TP2 | 1 | 1 | 2 | 4 |
| TP4 | 1 | 1 | 4 | 6 |

普通数据并行（DP）由多个副本分别接收请求。每个副本独立调度，内部仍可使用 TP。Attention DP 配合专家并行（EP）时，请求和缓存留在归属卡，按专家路由交换计算所需的数据。详见[并行权重布局](#parallel-weight-layout)。

<a id="communication-paths"></a>

### 3.2 请求与数据沿哪些路径传递

| 路径 | 传递内容 | 谁负责 |
| --- | --- | --- |
| Python 服务 ↔ C++ 协调进程 | 请求、取消、生成结果与错误 | 服务通信线程与 Python 会话 |
| C++ 协调进程 ↔ GPU Worker | 模型加载、批次计划、进度和资源确认 | GPU Worker 通信线程和各卡工作进程 |
| GPU Worker ↔ GPU Worker | 模型层之间依赖的数据、集合通信与必要的采样结果同步 | 参与计算的各卡直接通信 |

前两条链路发送[进程消息](#ipc-encoding)。第三条链路在 GPU 之间传输数据，协调器负责组织通信组，模型执行器按[计算依赖](#ipc-collectives)调用通信模块。

<a id="python-service"></a>

**Python 服务进程。** 保留现有 HTTP 入口，负责接口校验、入口限流、请求转发和结果返回。通过入口检查的请求直接提交给目标副本。Python 维护客户端连接和[取消事件](#stop-coordination)的对应关系，不再维护推理等待队列。

<a id="cpp-coordinator"></a>

**C++ 推理协调进程。** 保留独立的协调进程，在同一进程内运行请求调度器、生命周期管理模块和推理协调器。调度器管理[本副本唯一的推理等待队列](#entry-queue-boundary)，协调器负责启动本副本的 GPU 工作进程。

<details>
<summary>迁移对照：现有服务入口与工作进程的启动关系</summary>

Qwen3.5 的 HTTP 服务复用现有[服务入口 process_tp.py:494](../../tools/weaveinfer/process_tp.py#L494)和 [HTTP 服务 qwen3_process_server.py:901](../../tools/weaveinfer/qwen3_process_server.py#L901)，无需额外启动一个 Python 服务进程。

Qwen3.5 复用普通 TP 的协调器。现有 Python 会话[启动协调进程 qwen3_process_session.py:551](../../tools/weaveinfer/qwen3_process_session.py#L551)，协调器[启动进程组 tp_generate.cpp:727](../../tools/src/tp_generate.cpp#L727)，由进程组[按设备创建 GPU 工作进程 process_group.cpp:1034](../../src/distributed/process_group.cpp#L1034)。

</details>

[返回目录](#contents) · [下一章：核心模块与职责](#process-responsibilities)

<a id="process-responsibilities"></a>

## 4 核心模块与职责

一个请求会经过多个模块。沿着本轮执行计划看，调度器选择请求，协调器发出指令，Worker 准备输入并调用模型执行器。沿着结果返回的方向看，公共采样模块选出 Token，Worker 上报进度，生命周期管理模块更新公共状态。

<a id="module-roles"></a>

### 4.1 协调进程与工作进程的分工

[图 1](#fig-processes)的连线表示通信关系。全项目共用[调度框架](#request-scheduler)、[推理协调器](#inference-coordinator)、[采样模块](#sampling)、[进程通信协议](#ipc-protocol)和[请求生命周期管理框架](#request-lifecycle)，各模型通过[统一执行接口](#model-executor)接入。每个副本的协调进程采用[三个核心工作线程](#coordinator-threads)。协调器逐轮下发计划，[GPU Worker 在设备端采样](#sampling-placement)并[按请求映射准备下一轮输入](#sampling-async)。

| 所在位置 | 模块 | 负责的决定或数据 |
| --- | --- | --- |
| Python 服务 | 服务入口 | 解析配置、[校验请求优先级和客户端权限](#priority-validation)、[入口限流](#entry-queue-boundary)、套用模板、分词，向引擎提交或取消请求，返回流式结果 |
| C++ 协调进程 | [生命周期管理](#request-lifecycle) | 统一修改请求状态，确认进度、结束原因和资源回收情况 |
| C++ 协调进程 | [请求调度器](#request-scheduler) | 维护本副本的等待队列和运行集合，根据资源预算决定准入顺序、本轮请求及计算范围 |
| C++ 协调进程 | [推理协调器](#inference-coordinator) | 管理工作进程组，下发执行计划，汇总结果，协调故障处理 |
| GPU Worker | [公共显存管理器](#unified-gpu-memory-manager) | 每个 Worker 独立管理本卡显存，提供 C++ 申请、释放、统计和预算接口 |
| GPU Worker | [公共缓存管理器](#model-cache-roles) | 负责本卡的 [KV 页管理、前缀缓存管理和缓存淘汰管理](#fig-cache-manager-functions) |
| GPU Worker | [模型执行器](#model-executor) | 加载本卡权重，安排模型层计算，维护模型特有状态 |
| GPU Worker | [公共采样模块](#sampling) | 根据模型输出与采样参数选出下一个 Token，供后续计算使用 |

同一副本的调度器与协调器在同一个进程中。**调度器决定算什么，协调器决定向谁下发，Worker 根据本卡依赖安排执行。** 请求的公共状态始终由生命周期管理模块更新。

<a id="model-boundary"></a>

### 4.2 模型通过统一接口接入

<a id="fig-model-isolation"></a>

**图 2　公共框架与各版本稠密、MoE 模型的实现边界**

```mermaid
flowchart TD
    W["GPU Worker<br/>加载时按模型类型选择执行器"] --> I["统一模型执行接口"]
    I --> A["Qwen3 稠密模型<br/>专用适配器与执行器"]
    I --> B["Qwen3 MoE<br/>专用适配器与执行器"]
    I --> D["Qwen3.5 稠密模型<br/>专用适配器与执行器"]
    I --> E["Qwen3.5 MoE<br/>专用适配器与执行器"]
    A --> C["公共权重加载、KV 页管理、集合通信<br/>CUDA Graph 机制与通用算子"]
    B --> C
    D --> C
    E --> C
```

图中展示设计分工。每次加载只选择对应的一套实现。以[权重加载](#weight-loading)为例，Qwen3.5 稠密执行器制定稠密 MLP 的分片计划，Qwen3.5 MoE 执行器制定专家权重的加载计划。两者都调用公共加载模块读取权重并复制到显存。

<details>
<summary>按模块查阅实现语言、已有入口和迁移边界</summary>

| 模块 | 实现与职责 | 迁移边界 |
| --- | --- | --- |
| 命令行、Python 接口和 HTTP | Python 解析配置、套用模板、分词、提交请求、转发取消和流式结果 | 统一识别模型与能力，避免命令行和模型工厂各自选择后端。现有分支见 [cli.py:119](../../tools/weaveinfer/cli.py#L119)、[util.py:685](../../tools/weaveinfer/util.py#L685) |
| 请求调度器 | C++ 根据请求状态和资源预算选择本轮请求，生成执行计划 | 与协调器同进程，各模型复用[请求调度器的五个模块](#scheduler-modules) |
| [请求生命周期管理框架](#request-lifecycle) | C++ 根据各模块报告的事件和结果更新公共请求状态，管理执行进度 | 与调度器、协调器同进程，独享[公共请求状态修改权限](#request-state-authority) |
| [公共推理协调器](#inference-coordinator) | C++ 管理本副本进程组、下发执行计划、汇总结果并处理异常 | 各模型共用协调流程。模型适配层和工作进程负责选择具体执行器 |
| [公共进程通信协议](#ipc-protocol) | Python 服务与 C++ 协调进程交换请求和结果，C++ 协调进程与 GPU 工作进程交换指令和执行结果 | 全项目共用，已确认[公共指令集与消息格式](#ipc-commands)、[模型特殊能力的扩展方式](#ipc-extensions)和[两条链路的编码格式](#ipc-encoding) |
| [公共 GPU 集合通信模块](#ipc-collectives) | 各 GPU Worker 内的 C++ 通信模块管理本卡通信资源，通过 NCCL、Custom AllReduce 等执行卡间通信 | 全项目共用，独立于进程控制协议。模型执行器按计算依赖调用，协调器组织通信组的生命周期管理 |
| [公共采样模块](#sampling) | C++ 协调器管理采样参数并接收结果，GPU Worker 根据词表分数、参数和请求的随机数状态选出下一个 Token | 全项目共用。[默认在 GPU 上采样](#sampling-placement)，GPU 算子可采用 CUDA C++ 或 Triton，保留 C++ CPU 采样作参考验证 |
| 每卡工作进程 | C++ 持有设备、流、通信资源和一个本地模型执行器 | 通过[公共注册表和工厂](#executor-selection)按模型类型创建本卡实例。进程间传递模型类型和请求数据，不传 C++ 对象地址 |
| [公共权重加载模块](#weight-loading) | 在每个 Worker 内用 C++ 解析文件索引、按计划读取和整理权重，调用 CUDA 运行时将数据复制到本卡显存 | 全项目共用同一套加载逻辑。各模型执行器分别决定权重切分范围、目标布局和转换规则 |
| 模型执行器 | C++ 组织本卡权重、层计划、请求的本地计算状态和工作区，CUDA C++ 执行各层计算 | 各版本的稠密模型和 MoE 模型[分别实现本卡前向](#model-version-isolation)，共用通用算子、页管理与通信。设计时的普通 TP 路径将末位置的本地 FP32 词表分片交给协调器采样。迁移目标见[GPU 采样](#sampling-placement) |
| 构建和发布 | CMake 划分共用核心、各模型计算、进程程序和兼容接口，Python 负责装包 | 现有进程层会链接核心对象，见 [CMakeLists.txt:885](../../CMakeLists.txt#L885)、[CMakeLists.txt:918](../../CMakeLists.txt#L918)。先拆清依赖，再删除专用调度与打包项，保留共用组件 |

</details>

[返回目录](#contents) · [下一章：一次推理的完整流程](#inference-flow)

<a id="inference-flow"></a>

## 5 一次推理的完整流程

以普通文本生成为例，先对提示词做预填充（Prefill），再逐步解码（Decode），每个生成步采样一个 Token。先看正常路径，再看不同请求如何共享一轮计算。

<a id="request-journey"></a>

### 5.1 从服务启动到请求结束

<a id="fig-request-journey"></a>

**图 3　一个请求经过的模块与关键决策**

```mermaid
flowchart TD
    Boot["启动副本并加载模型<br/>组内必要条件就绪后接单"] --> In["Python 服务<br/>校验、限流并准备输入"]
    In -->|通过后转发| Init["目标副本的 C++ 协调进程<br/>创建请求并由调度器检查 KV 容量上限"]
    Init -->|通过| Q["进入本副本的等待队列"]
    Q --> Admit["满足准入条件后进入运行集合"]
    Admit --> Plan["调度器选出本轮请求与计算范围"]
    Plan --> Send["协调器下发执行计划"]
    Send --> Run["各 GPU Worker 执行本卡计算<br/>按需进行集合通信"]
    Run --> Need{"该请求需要采样？"}
    Need -->|还有输入分块| Advance["确认本块进度并保留状态"]
    Advance --> Plan
    Need -->|需要生成| Sample["GPU 采样并上报结果"]
    Sample --> Check["确认有效结果并检查停止条件"]
    Check -.->|有效输出| Stream["Python 服务向客户端返回结果"]
    Check --> Stop{"请求结束？"}
    Stop -->|继续生成| Plan
    Stop -->|停止| Finish["确定结束原因<br/>进入 FINISHING"]
    Finish --> Release["各卡独立停止访问并归还资源"]
    Release --> End["相关资源清理确认齐全<br/>进入 FINISHED"]
    style Plan fill:#fff1d6,stroke:#ac5c00
    style Run fill:#e1f3ef,stroke:#28776a
    style End fill:#e1f3ef,stroke:#28776a
```

图中的回路表示同一请求的逻辑依赖。CPU 可以在 GPU 计算期间[准备或提前提交下一轮计划](#scheduling-overlap)。需要上一轮 Token 的计算仍须等真实输入就绪，其他请求可以独立推进。

- **启动一次，服务多个请求。** 工作进程和模型实例跨请求保留。每个请求单独创建执行上下文，正常结束时只解除本次占用。
- **先检查能否容纳，再决定何时计算。** 入队前比较请求的最低需求和副本上限。通过后按当轮资源决定准入和分块。暂时资源不足时，保留排队位置或运行进度。
- **输出与回收分别确认。** 服务可以逐步返回有效输出。请求满足停止条件后进入收尾，待相关卡完成清理才标记结束。取消与故障另见[中止协调](#stop-coordination)和[故障恢复](#recovery-and-retirement)。

<a id="one-round-example"></a>

### 5.2 两个请求怎样共享一轮计算

假设 A 正在逐步解码（Decode），B 带着长输入到达，需要分块预填充（Prefill）。两者都通过容量检查。本轮还有 513 个 Token 的计算额度，B 能按合法块长处理 512 个 Token，其他资源充足。

| 时点 | 请求 A | 请求 B | 调度器与 Worker 的动作 |
| --- | --- | --- | --- |
| B 到达 | 在运行集合中 | 在等待队列中 | 先核对 A 的续算需求与增长预留，再评估 B 的首块 |
| 本轮组批 | Decode，1 个 Token | 获准进入运行集合，Prefill 512 个 Token | 下发同一个批次，每个请求分别标明阶段和范围 |
| 本轮完成 | 得到一个有效输出，可继续生成 | 仍有输入，保留已经计算的 512 个位置 | 分别确认进度，B 无需在非末块生成 Token |
| 后续某轮 | 达到停止条件，开始收尾 | 下一块已满足执行条件 | A 等待自己的回收确认，B 可继续计算 |

这里的 513 和 512 只用于说明计数。实际块长取决于[每轮预算](#round-token-budget)、[资源准入](#admission-proposal)和[混排规则](#mixed-batch)。请求留在运行集合中，也可能暂时没有进入本轮批次。

<a id="read-by-question"></a>

### 5.3 按问题查找详细规则

| 读者关心的问题 | 从哪里开始 |
| --- | --- |
| 请求为什么还在等待，何时会结束？ | [状态与阶段](#request-state) → [准入](#admission-budget) → [资源归还](#release-idempotency) |
| 本轮请求如何变成一次 GPU 前向？ | [线程分工](#coordinator-threads) → [批次消息](#ipc-execute-batch) → [模型接口](#executor-batch-io) → [采样](#sampling) |
| 新增模型需要实现什么？ | [模型分工](#model-version-isolation) → [执行器注册](#executor-selection) → [逐层执行](#hybrid-attention-execution) → [缓存进度](#hybrid-cache-progress) |
| 哪些操作能并发，哪些必须等待？ | [跨卡依赖](#fig-minimal-sync) → [调度重叠](#scheduling-overlap) → [故障影响范围](#lifecycle-stop-scope) |

[返回目录](#contents) · [下一章：GPU 工作进程管理](#inference-coordinator)

<a id="inference-coordinator"></a>

## 6 GPU 工作进程管理

**全项目共用一套 C++ 推理协调流程。** 每个副本在已有协调进程中运行自己的协调器实例，独立管理本组 GPU 工作进程。该设计沿用[调度器与协调器同进程](#request-scheduler)的决定。

[工作进程的创建、运行与销毁](#gpu-worker-lifecycle) · [公共协调器与模型适配层的分工](#coordinator-adapter) · [批次指令与逐层计算的边界](#coordinator-execution-scope) · [请求、模型和进程分别何时结束](#lifetime-scopes)

<a id="gpu-worker-lifecycle"></a>

### 6.1 工作进程的创建、运行与销毁

**全项目复用普通 TP 现有的 GPU 工作进程管理机制。** Qwen3.5 沿用按卡创建、运行监控和进程回收机制，新增模型无需在这些环节增加模型分支。

<a id="worker-local-load"></a>

**各卡具备本地加载条件后即可独立读取和准备权重，无需等待全部 Worker 初始化完成。** 例如，Worker 已取得读取本卡分片所需的配置和位置信息，就可以在其他卡仍在初始化时读取权重并校验布局，见 [TP-04M1](../../project/TODO.md#tp-04m1)。

通信组初始化仍须满足参与卡的通信依赖。若需要跨卡传输权重，须等相关通信通道及收发两端的资源就绪。协调进程在确认本 TP 组所有 Worker 加载成功、分片相互匹配、所需通信可用后，才对外提供推理服务。任何一张卡启动失败时，该组不得接单。

<a id="fig-worker-lifecycle"></a>

**图 4　TP4 各卡独立准备权重，协调进程确认全组就绪后接单**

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
    Serve -->|正常停服| Drain["停止接单，完成请求收尾<br/>确认相关设备访问结束"]
    Drain --> Unload["UnloadModel 卸载当前模型<br/>Worker 保留进程并回报结果"]
    Unload -->|卸载成功后继续停服| Stop["Shutdown<br/>协调进程通知全组关闭"]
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

常驻服务发生组级故障且协调进程仍在运行时，由协调进程按[第 19.1 节](#fig-worker-group-recovery)重建 Worker 组。若协调进程自身崩溃，由 Python 服务按[第 19.3 节](#fig-coordinator-recovery)重建整个故障副本。

<details>
<summary>迁移对照：现有普通 TP 的启动、监控与回收路径</summary>

**现有实现与迁移范围**　当前普通 TP [启动进程组 tp_generate.cpp:727](../../tools/src/tp_generate.cpp#L727)，等待全组初始化后才发起 Qwen3 权重加载，见 [qwen3_generation.cpp:56](../../src/distributed/qwen3_generation.cpp#L56)。图 4 展示的独立准备流程尚待实现。此次调整只涉及启动时序。

| 环节 | 现有实现 |
| --- | --- |
| 创建与初始化 | C++ 协调进程[按设备遍历 process_group.cpp:1033](../../src/distributed/process_group.cpp#L1033)，通过 [posix_spawn 创建工作进程 process_group.cpp:885](../../src/distributed/process_group.cpp#L885)。各工作进程[绑定 GPU tp_worker.cpp:80](../../tools/src/tp_worker.cpp#L80)，协调进程[等待全组初始化完成 process_group.cpp:1066](../../src/distributed/process_group.cpp#L1066) |
| 运行监控 | 协调进程[检查工作进程退出和心跳 process_group.cpp:962](../../src/distributed/process_group.cpp#L962)。工作进程[监控父进程及控制连接 tp_worker.cpp:700](../../tools/src/tp_worker.cpp#L700)，父进程消失或连接断开时自行退出 |
| 正常关闭 | 协调进程[通知全组关闭并回收子进程 process_group.cpp:1556](../../src/distributed/process_group.cpp#L1556)。工作进程[清理资源、应答并退出 tp_worker.cpp:955](../../tools/src/tp_worker.cpp#L955) |
| 异常回收 | 监测到工作进程异常退出或心跳失败时，[标记进程组失败 process_group.cpp:507](../../src/distributed/process_group.cpp#L507)，[尝试终止并限时回收整组工作进程 process_group.cpp:457](../../src/distributed/process_group.cpp#L457) |

Qwen3 普通 TP 的单次命令和常驻会话均从 [tp_generate.cpp:173](../../tools/src/tp_generate.cpp#L173) 进入公共协调流程。C++ 协调器在 [process_generation.cpp:308](../../src/distributed/process_generation.cpp#L308) 根据确认进度构造执行计划，在 [process_generation.cpp:595](../../src/distributed/process_generation.cpp#L595) 处理采样、回调、取消和收尾。Qwen3 的[兼容适配层 qwen3_generation.cpp:14](../../src/distributed/qwen3_generation.cpp#L14)将首轮计划映射到原有启动帧。Worker 在[分片识别后选择执行器 tp_worker.cpp:226](../../tools/src/tp_worker.cpp#L226)，通过[统一模型执行接口](#model-executor)完成请求初始化和未命中后缀的计算。Qwen3.5 稠密 TP1 保留独立初始化和分块执行。Qwen3 兼容路径仅支持单个活动请求，Qwen3.5 稠密 TP1 的[多请求调度](IMPLEMENTATION_PLAN.md#device-decode-token)另行验收。兼容路径验收见 [TP-04B18](../../project/TODO.md#tp-04b18)。

</details>

<a id="coordinator-adapter"></a>

### 6.2 公共协调器与模型适配层的分工

| 环节 | 公共协调器负责 | 适配层与工作进程负责 |
| --- | --- | --- |
| 加载与就绪 | 提供各卡加载信息，核对各卡能力、分片范围及通信状态，全组就绪后再接单 | 识别模型配置，选择本卡执行器，按[本卡加载条件](#worker-local-load)独立读取和准备权重，报告加载结果、能力和分片信息 |
| 执行与反馈 | 接收调度器的执行计划，[按任务下发指令](#coordinator-execution-scope)，仅在需要结果时等待相关 Worker，向调度器反馈进度和资源状态 | 通过[统一模型执行接口](#model-executor)推进本卡各层计算，直接参与必要的集合通信，管理模型特有状态 |
| 取消与故障 | 按[影响范围](#lifecycle-stop-scope)协调相关卡停止受影响的任务并清理，禁止使用部分结果推进请求。组状态不可信时回收进程组 | 等待在途访问结束，归还本地资源，报告清理结果或失败原因 |

例如恢复前缀时，Qwen3.5 执行器判断本卡哪些位置同时具备 KV、卷积历史和递归快照。同一 TP 组的 Worker [自行协商共同恢复位置](#fig-hybrid-common-position)，直接按协商结果恢复。协调器核对恢复结果并反馈给调度器，无需收集候选集合或下发恢复位置。

**验收边界**　见 [TP-04M](../../project/TODO.md#tp-04m)。在现有能力范围内，接入新模型只需提供模型适配和执行器，公共协调流程无需新增按模型名称选择的分支。旧消息的兼容转换可放在通信适配层。取消与故障处理的分工见[事件传递与中止协调](#stop-coordination)。

<a id="coordinator-execution-scope"></a>

### 6.3 批次指令与逐层计算的边界

**协调器按本轮推理任务下发计划，Worker 在进程内自行推进模型各层的计算。** 以一次 Decode 为例，每个参与的 Worker 收到本轮任务后，调用本卡模型执行器完成一次前向计算。交互过程见[图 20](#fig-decode-coordination)，验收范围见 [TP-04M2](../../project/TODO.md#tp-04m2)。

1. **协调器下发执行计划。** [调度器](#request-scheduler)决定本轮处理哪些请求和 Token，协调器向参与的 Worker 下发相应的 Prefill 或 Decode 任务。
2. **Worker 独立执行本卡任务。** 各卡按[本地资源和输入的就绪情况](#phase-resource-consistency)推进可以独立完成的计算。
3. **本卡模型执行器推进各层计算。** Worker 通过[统一模型执行接口](#model-executor)调用执行器，由执行器安排层内算子和层间依赖。进入下一层无需协调器再次发令。
4. **Worker 之间直接执行必要的集合通信。** 参与卡按约定顺序执行 AllReduce 等操作。模型中间张量无需经协调器转发，依赖通信结果的计算须等结果就绪。
5. **协调器按需等待相关 Worker 的结果。** 例如，[默认 GPU 采样](#sampling-placement)时，协调器仅在需要选出的 Token 时等待相应结果。使用完整分数做 CPU 参考验证时，协调器须收齐所需词表分片。各卡可以继续执行不依赖该结果的本地计算。
6. **禁止协调器在模型层之间额外设置同步屏障。** 禁止要求各卡每完成一层就上报并等待全组确认后才启动下一层。必要的数据依赖、取消和故障协调仍按对应流程处理。

<a id="fig-minimal-sync"></a>

**如何判断跨卡等待的范围？**

**图 5　TP2 中，只有依赖归约结果的计算需要等待该结果**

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
| [确定共同恢复位置](#readmission-sync) | 同一请求的参与 Worker 之间的协商结果 | 单卡可恢复的位置可能在其他卡上无效 | 各 Worker 得到相同的最大有效位置。确认无共同位置时从头计算 |
| [启用共同恢复的状态](#fig-common-restore) | 各参与卡在约定位置的恢复确认 | 混用不同位置的状态会破坏推理一致性 | 所有参与卡在同一位置恢复并校验成功 |
| [将请求 A 标为已结束](#nonblocking-cleanup) | A 在各参与卡上的资源状态和其余清理结果 | 仍有卡可能访问或持有 A 的资源 | 各卡均为 `UNALLOCATED` 或 `RELEASED`，且其余清理完成。独立任务无需等待 A 结束 |

上述解除条件适用于正常路径。通信中断或状态无法核实时，禁止将超时视为成功确认。资源安全性不明时按[异常回收规则](#resource-state-unknown)隔离，由[推理协调器](#stop-coordination)协调中止受影响的集合通信。

<a id="lifetime-scopes"></a>

### 6.4 请求、模型和进程分别何时结束

| 范围 | 正常结束时机 | 资源处理 |
| --- | --- | --- |
| 请求 | 生成完成或取消 | 解除本次请求的页引用，归还线性状态槽。常驻服务保留模型权重，空闲时也可继续接单。参考 [qwen3_layer.cu:1539](../../src/distributed/qwen3_layer.cu#L1539) |
| 模型 | 常驻会话关闭，或一次性推理任务完成 | 先清理执行器，再释放权重。现有流程见 [tp_generate.cpp:530](../../tools/src/tp_generate.cpp#L530)、[tp_generate.cpp:840](../../tools/src/tp_generate.cpp#L840) 和 [tp_worker.cpp:250](../../tools/src/tp_worker.cpp#L250) |
| 工作进程 | 协调器关闭进程组 | 确认模型已卸载，销毁通信资源并退出。参考 [tp_worker.cpp:146](../../tools/src/tp_worker.cpp#L146) |

正常停服依次结束请求、[卸载模型](#ipc-unload)、关闭进程组。强制终止时无法保证执行清理逻辑，验收需另查进程残留。首轮每个工作进程只服务一个模型，在线更新权重以及保留工作进程跨架构切换模型均留作可选扩展。

<a id="model-sleep"></a>

**模型休眠与唤醒（后续可选扩展）。** 是否支持临时释放显存、保留恢复所需的状态并唤醒同一模型，留给 [TP-04AI](../../project/TODO.md#tp-04ai) 单独讨论。首轮卸载协议不增加休眠参数。

[返回目录](#contents) · [下一章：请求生命周期管理](#request-lifecycle)

<a id="request-lifecycle"></a>

## 7 请求生命周期管理

**全项目共用一套请求生命周期管理框架，并将该模块与[请求调度器](#request-scheduler)、[推理协调器](#inference-coordinator)部署在每个副本现有的 C++ 推理协调进程中。** 三个模块保持独立职责，无需新增进程。框架复用和部署位置见 [TP-04R](../../project/TODO.md#tp-04r)。

[标识](#request-id) · [状态](#request-state) · [权限](#request-state-authority) · [主状态](#request-state-transitions) · [阶段](#execution-phase-transitions) · [结束原因](#finish-reason) · [回收状态](#resource-state-transitions) · [一致性](#state-consistency) · [取消](#cancel-interface) · [故障范围](#lifecycle-stop-scope) · [中止协调](#stop-coordination) · [收尾](#nonblocking-cleanup) · [销毁](#request-retention)

Python 服务进程负责客户端连接、请求提交、取消转发和结果返回。C++ 推理协调进程的[调度与控制线程](#coordinator-threads)通过生命周期管理模块统一管理本副本的请求状态。GPU 工作进程执行本卡计算并报告设备访问和资源使用情况。

<a id="request-lifecycle-design"></a>

**主状态描述请求走到了哪一步。** 一个正常请求从 `CREATED` 入队，经过 `WAITING` 和 `RUNNING`，进入 `FINISHING` 后清理资源，最终到达 `FINISHED`。运行期间可能正在处理提示词，也可能正在逐步生成。结束原因在进入收尾时确定，资源回收进度按卡记录。

| 需要判断的事 | 详细规则 |
| --- | --- |
| 这是谁的请求，谁能更新状态？ | [请求 ID](#request-id) · [状态修改权限](#request-state-authority) |
| 暂时没有入选本轮，是否要回到队列？ | [主状态](#request-state-transitions) · [正式抢占](#request-preemption) · [执行阶段](#execution-phase-transitions) |
| 何时停止输出，何时归还资源？ | [结束原因](#finish-reason) · [资源状态](#resource-state-transitions) · [一致性约束](#state-consistency) |
| 收尾期间收到取消或迟到的反馈怎么办？ | [事件协调](#stop-coordination) · [独立任务](#nonblocking-cleanup) · [回收记录](#request-retention) |

本章与[资源所有权和缓存管理](#resource-management)合起来覆盖原请求生命周期设计，由 [TP-04S](../../project/TODO.md#tp-04s) 跟踪。

<a id="request-id"></a>

### 7.1 外部请求 ID 与内部 UUID

**全项目采用外部请求 ID 和内部请求 ID 两层标识。** 所有模型遵循相同规则，见 [TP-04T](../../project/TODO.md#tp-04t)。

| 标识 | 谁生成、何时生成 | 用途与有效范围 |
| --- | --- | --- |
| 外部请求 ID（字符串） | 保留现有 HTTP 机制。客户端可通过 [X-Request-ID 指定 qwen3_process_server.py:802](../../tools/weaveinfer/qwen3_process_server.py#L802)，未提供时由[服务入口生成 qwen3_process_server.py:285](../../tools/weaveinfer/qwen3_process_server.py#L285) | 供客户端关联请求、响应和查询。请求排队或执行期间，服务入口[拒绝重复的外部 ID qwen3_process_server.py:293](../../tools/weaveinfer/qwen3_process_server.py#L293)。请求结束后允许复用 |
| 内部请求 ID（128 位 UUID v4） | 服务入口在请求通过校验后、选择副本和入队之前独立生成一次，客户端不能指定 | 从接收请求到资源回收完成，同一请求跨进程、跨副本沿用同一个 UUID。每次新提交都生成新 UUID，C++ 内部用固定 16 字节的二进制表示 |

<a id="fig-request-id"></a>

**图 6　复用外部 ID 时如何区分两次提交**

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

入口记录两个 ID 的对应关系。[普通 DP](IMPLEMENTATION_PLAN.md#dp-identity)在选择副本前固定本次提交的 UUID。调度器、协调器和各 GPU 工作进程沿用内部 UUID，关联排队、Prefill、每轮 Decode、取消、异常、资源回收和日志。

同一请求可以执行多轮 Decode，每轮的指令序号会变化，请求 UUID 保持不变。[会话 ID 和指令序号 process_protocol.h:53](../../src/distributed/process_protocol.h#L53)继续分别标识进程组会话和单次指令。同一请求的不同资源分配周期用[资源代次](#resource-generation)区分。GPU 资源槽位可复用，单独管理。两条链路按[第 10.3 节](#ipc-encoding)分别采用 JSON 和二进制编码，UUID 的具体字段表示留到[接口细化](#decision-history)集中确定。

**取消必须定位到一次具体提交。** 图 6 中，A 的迟到取消消息只能匹配 UUID A，不能取消 B。断连时核对原请求对象，主动取消存在复用歧义时须提供额外标识，详见[第 7.9 节](#cancel-interface)。

<a id="request-state"></a>

### 7.2 请求状态的四个维度

**全项目按四个维度独立记录请求状态。** 每个副本的 C++ 请求生命周期管理模块用[请求 ID](#request-id)关联公共请求对象（Request）。主状态、执行阶段和结束原因按请求记录，资源回收状态按请求和参与执行的 GPU Worker 分别记录。各模型通过 Worker 报告执行情况、资源使用和回收进度。见 [TP-04U](../../project/TODO.md#tp-04u)。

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

等待范围仅覆盖可能访问该请求待回收资源的任务，无需等整张 GPU 空闲。各卡回收进度不同的例子见[图 7](#fig-state-authority)，正常回收的两条路径见[图 12](#fig-resource-transitions)。

<a id="request-state-authority"></a>

### 7.3 状态修改权限

**只有本副本 C++ 推理协调进程中的请求生命周期管理模块可以修改公共请求状态。** 这项权限覆盖[请求主状态、执行阶段、结束原因和每个 GPU Worker 的资源回收状态](#request-state)，见 [TP-04V](../../project/TODO.md#tp-04v)。

其他模块通过事件或执行结果提供更新依据。调度器读取请求状态、报告调度决定，推理协调器汇总各卡的执行结果和异常。GPU Worker 和模型执行器维护本卡计算状态并报告资源使用和回收进度。即使与生命周期管理模块处于同一进程，调度器和协调器也不能直接改写公共请求对象中的状态。

<a id="fig-state-authority"></a>

**图 7　谁能修改公共请求状态**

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

确认取消后，请求进入 `FINISHING`，执行阶段立即失效。Worker 0 已停止访问，但仍持有资源。Worker 1 的异步拷贝仍在访问该请求的缓存，由该卡的 `DRAINING` 记录。两张卡都尚未归还资源。完整示例见[主状态与执行阶段的约束](#phase-validity)，取消事件的传递见[图 57](#fig-thread-events)。

<a id="request-state-transitions"></a>

### 7.4 主状态转换

**只允许下表中的七种主状态转换，未列出的转换一律禁止。** 请求对象创建时的初始状态为 `CREATED`。只有[请求生命周期管理模块](#request-state-authority)可以依据触发条件更新主状态，见 [TP-04Y](../../project/TODO.md#tp-04y)。

<a id="fig-transitions"></a>

**图 8　五种主状态与七条允许的转换**

正式抢占让请求回到等待队列，重新准入后可以继续运行。取消、异常和[容量超限拒绝](#kv-rejection-timing)都进入收尾流程。图中每条箭头对应下表的一条规则。

```mermaid
flowchart TD
    CREATED["CREATED<br/>已创建"] -->|正常入队| WAITING["WAITING<br/>等待调度"]
    WAITING -->|首次或再次准入| RUNNING["RUNNING<br/>执行中"]
    RUNNING -->|正式抢占| WAITING
    CREATED -->|入队前超限、取消或异常| FINISHING["FINISHING<br/>收尾中"]
    WAITING -->|复查超限、取消、超时或异常| FINISHING
    RUNNING -->|结束、取消、超时或异常| FINISHING
    FINISHING -->|清理与资源回收完成| FINISHED["FINISHED<br/>已结束"]
    style WAITING fill:#e5efff,stroke:#4172ae,color:#173a65
    style RUNNING fill:#e1f3ef,stroke:#28776a,color:#133e38
    style FINISHING fill:#fff1d6,stroke:#a96818,color:#603b09
```

| 当前状态 | 目标状态 | 触发条件 |
| --- | --- | --- |
| `CREATED` | `WAITING` | 请求正常入队 |
| `CREATED` | `FINISHING` | 入队前确认超限、取消或发生异常 |
| `WAITING` | `RUNNING` | 调度器准入，请求首次或再次获得执行资格 |
| `WAITING` | `FINISHING` | 排队期间容量上限变化后复查确认超限，或请求取消、超时、发生异常 |
| `RUNNING` | `WAITING` | 请求被[正式抢占](#request-preemption)，退出运行集合并重新排队 |
| `RUNNING` | `FINISHING` | 生成正常结束、取消、超时或发生异常 |
| `FINISHING` | `FINISHED` | 确认[所有参与卡均未分配或已归还资源](#resource-finish-gate)，且其他请求清理工作全部完成 |

所有结束路径都必须经过 `FINISHING`，禁止从 `RUNNING` 直接进入 `FINISHED`。进入收尾后不能重新排队或恢复执行。`FINISHED` 是终态，已结束的请求不可重新激活。

<a id="request-preemption"></a>

#### 7.4.1 正式抢占与重新准入

调度器报告抢占或重新准入的决定，请求生命周期管理模块按上表更新主状态。抢占前后的请求连续性由 [TP-04W](../../project/TODO.md#tp-04w) 跟踪。 重新准入时各卡的准备和等待条件见[第 7.8.3 节](#readmission-sync)。

| 场景 | 主状态 | 请求如何处理 |
| --- | --- | --- |
| [仅跳过本轮](#kv-running-delay) | 保持 `RUNNING` | 请求留在运行集合中，保留原执行阶段和继续推理所需的资源，本轮不参与计算 |
| 正式抢占 | `RUNNING → WAITING` | 退出运行集合，按[首次入队序号](#preemption-requeue)回到原副本的等待队列，执行阶段随即失效。保留原请求 ID、输入和已生成的 Token，抢占本身不结束请求 |
| 抢占后重新准入 | `WAITING → RUNNING` | 执行阶段重新生效。根据恢复情况重算或继续解码，已经返回给客户端的 Token 不重复发送 |

例如，请求已生成并返回 200 个 Token 后被抢占。即使恢复时需要重新计算这 200 个 Token，客户端接下来收到的仍应是第 201 个 Token。若抢占涉及归还资源，须先确认相关[在途任务已停止访问](#request-state)，仅凭 `WAITING` 无法判断资源是否可以复用。

<a id="preemption-policy"></a>

#### 7.4.2 调度器如何决定抢占

[进入抢占评估](#kv-progress)后，调度器按[第 8.6.4 节](#kv-preemption-trigger)判断能否安全抢占并让其他运行中请求继续执行。[第 8.6.4 节](#kv-preemption-selection)确定候选范围和抢占顺序。[第 8.6.4 节](#kv-preemption-count)规定按页缺口动态确定抢占数量。仅在正式抢占时报告主状态转换。抢占时需要保存哪些状态、重新准入后如何继续生成，另见[抢占后重新执行策略](#preemption-resume)。

<a id="execution-phase-transitions"></a>

### 7.5 执行阶段转换

**只有主状态为 `RUNNING` 的请求才有执行阶段。** [请求生命周期管理模块](#request-state-authority)在首次或再次准入后记录执行阶段。已准入但尚未开始预填充或解码时记为 `NONE`。一旦离开 `RUNNING`，执行阶段立即失效，表中用「—」表示不适用。见 [TP-04Z](../../project/TODO.md#tp-04z) 和[第 7.8.1 节](#phase-validity)。

<a id="fig-phase-transitions"></a>

**图 9　同一次 `RUNNING` 期间允许的执行阶段转换**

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

#### 7.5.1 抢占后默认重算（Recompute）

**WeaveInfer 进程后端首版默认采用重算。** 保留原请求和已经确定的 Token，重新准入时优先复用有效前缀，只对缺失的部分执行前向计算。重建历史时不重新采样、不重复发送已有输出。见 [TP-04X1](../../project/TODO.md#tp-04x1)。

1. **正式抢占。** 请求从 `RUNNING` 回到 `WAITING`，执行阶段失效。保留原 UUID、输入 Token、已确认的输出 Token、生成与发送进度、采样和停止状态。各 Worker 停止为该请求提交新计算，确认在途访问结束后归还本次抢占要释放的 GPU 资源。共享缓存保留其他有效引用。重新分配时按[资源代次规则](#resource-generation)区分新旧分配。
2. **重新匹配前缀。** 用原输入和已确认的输出组成历史序列。对 Qwen3.5，只有各参与卡的 KV Cache、卷积历史和递归状态都能恢复到同一位置，才可[共同启用](#readmission-sync)。选择满足请求边界的最长共同有效前缀。若恢复失败，先[安全清理](#model-cache-restore)，再尝试更短的有效前缀。没有可用前缀时从头计算。
3. **恢复计算。** 重新准入后从 `NONE` 进入 `PREFILL`，按[每轮预算](#round-token-counting)分块处理剩余位置，需要继续生成时再进入 `DECODE`。沿用[图 9](#fig-phase-transitions)的直接解码条件，只有推理状态完整、下一步输入 Token 和位置均正确时，才允许 `NONE → DECODE`。

<a id="fig-preemption-recompute"></a>

**图 9a　复用的前缀越长，恢复时需要计算的位置越少**

沿用[已返回 200 个 Token 的例子](#request-preemption)。假设原输入为 4096 个 Token，历史序列共 4296 个 Token。下图统计生成第 201 个输出前要处理的输入位置，包含最后一个已生成的 Token。[历史序列长度和缓存有效长度分别记录](#hybrid-cache-progress)。

```mermaid
flowchart TD
    History["重新准入同一请求<br/>保留 4096 个输入和 200 个输出"] --> Match["核对各卡共同有效的前缀"]
    Match -->|复用 4096 个位置| Full["处理 200 个位置"]
    Match -->|复用 2048 个位置| Partial["处理 2248 个位置"]
    Match -->|无可用前缀| Cold["处理 4296 个位置"]
    Full --> Next["继续采样并返回第 201 个输出 Token"]
    Partial --> Next
    Cold --> Next
    style Match fill:#e5efff,stroke:#4172ae,color:#173a65
    style Next fill:#e1f3ef,stroke:#28776a,color:#133e38
```

<a id="preemption-swap"></a>

**整请求换出换入（Swap）留作后续扩展。** 首版不要求在抢占时将整份推理状态备份到 CPU。重新匹配时仍可按[分层缓存规则](#kv-prefix-budget)回载已有前缀。是否增加整请求换出换入由 [TP-04X1a](../../project/TODO.md#tp-04x1a) 单独评估。抢占后按[首次入队序号](#preemption-requeue)重新排队。

<a id="fig-chunked-prefill"></a>

#### 7.5.2 分块预填充期间的执行阶段

**同一请求在一次 `RUNNING` 期间的预填充分块共用一个 `PREFILL` 阶段。** 每完成一个中间块，已处理的 Token 数增加，执行阶段保持不变。等待下一块期间无需切回 `NONE`。最后一块完成且需要继续生成时，才转入 `DECODE`。若请求因[正式抢占](#request-preemption)重新排队或进入收尾，执行阶段立即失效。

**图 10　四轮预填充只发生一次从 `PREFILL` 到 `DECODE` 的转换**

假设输入共 8192 个 Token，每轮处理 2048 个。图中数字仅用于说明阶段变化。实际块长受[分块配置和本轮预算](#chunked-prefill-policy)约束，块间还可以[安排其他请求](#fig-chunked-prefill-scheduling)。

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

### 7.6 结束原因的确定与修改

**请求进入 `FINISHING` 时确定结束原因，进入 `FINISHED` 时保留该原因。** 由[请求生命周期管理模块](#request-state-authority)在切换主状态时同步写入，见 [TP-04AA](../../project/TODO.md#tp-04aa)。 其他模块读取这两个字段时须满足[第 7.8.2 节的一致性约束](#finish-reason-consistency)。

在 `CREATED`、`WAITING` 和 `RUNNING` 期间，结束原因为 `NONE`。正式抢占只让请求重新排队，结束原因仍为 `NONE`。从这三种主状态中的任一种进入 `FINISHING` 时，都要明确记录触发收尾的原因。清理完成后沿用该值，见[解码时确认取消的示例](#cancel-during-decode)。

<a id="finish-reason-update"></a>

#### 7.6.1 结束原因写入后不可更改

**每个请求的结束原因只允许从 `NONE` 写入一次具体值。** 一经确定，禁止覆盖或重置。迟到的取消、超时、执行结果和清理异常均不能改变已记录的原因。见 [TP-04AA1](../../project/TODO.md#tp-04aa1)。

例如，GPU 异常导致请求停止生成时，写入 `ERROR`。若先确认取消并写入 `CANCELLED`，随后 GPU 在清理时发生异常，结束原因仍为 `CANCELLED`。清理故障按同一请求 ID 单独记录并上报，资源安全性无法确认时仍禁止复用。

<a id="finish-reason-priority"></a>

#### 7.6.2 首次写入前的事件优先级

**全项目共用同一套结束原因优先级。** 同时满足多个条件时，按下列顺序从左到右选择第一个有效原因。

**`ERROR` > `CANCELLED` > `TIMEOUT` > `EOS` > `STOP` > `LENGTH`**

模型执行器只报告事件和执行结果。C++ [请求生命周期管理模块](#request-state-authority)仅比较**同一请求在同一次裁决中已发现的有效结束条件**。`NONE` 表示尚未确定，不参与排序。只有一个候选时立即采用，无需等待其他事件。见 [TP-04AA2](../../project/TODO.md#tp-04aa2)。

`ERROR` 仅适用于独立发生的真实推理故障。取消操作引起的正常中止不计为 `ERROR`。原因一旦写入，即使后续收到优先级更高的事件，也要[保留原值](#finish-reason-update)，单独处理并上报故障。

<a id="fig-finish-reason"></a>

**图 11　请求生命周期管理模块如何确定唯一的结束原因**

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

### 7.7 资源回收状态转换

<a id="resource-normal"></a>

#### 7.7.1 正常回收

**正常回收允许五种转换，禁止三种直接转换。** 规则适用于同一请求在一个 GPU Worker 上的一次资源分配。各 Worker 报告本卡的资源使用和回收进度，由[请求生命周期管理模块](#request-state-authority)更新公共状态，见 [TP-04AB](../../project/TODO.md#tp-04ab)。

**可以跳过 `DRAINING`，但必须确认相关访问全部结束。** 停止提交新计算后，如果已确认此前的计算、异步拷贝和通信都不再访问待回收资源，可直接进入 `QUIESCENT`。此时请求仍持有资源，归还资源或解除相应引用后才进入 `RELEASED`。

<a id="fig-resource-transitions"></a>

**图 12　单个 GPU Worker 正常回收请求资源的两条路径**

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

#### 7.7.2 异常与状态核实

GPU Worker 崩溃、无响应、通信中断或资源操作结果无法确认时，[请求生命周期管理模块](#request-state-authority)将受影响请求在该 Worker 上的资源状态标记为 `UNKNOWN`。在状态查明前禁止复用相关资源，见 [TP-04AB1](../../project/TODO.md#tp-04ab1)。 此时请求主状态[进入或保持 `FINISHING`](#fig-unknown-finishing)。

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

**图 13　如何根据核实结果处理未知的资源状态**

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

例如，归还指令发出后通信中断，不能仅凭超时或通信恢复就判定资源已归还。若核实 Worker 已完成归还、只是确认消息丢失，可以直接记录 `RELEASED`，无需重复归还，见[图 80](#fig-release-retry)。若只确认访问已停止、请求仍持有资源，则先记录 `QUIESCENT`，再按[正常回收流程](#fig-resource-transitions)完成归还。

<a id="resource-generation"></a>

#### 7.7.3 抢占后重新分配与资源代次

**全项目统一使用资源代次（Resource Generation）。** 同一请求被抢占后，若归还原资源并重新分配，内部请求 ID 保持不变，资源代次递增。即使再次分到同一个 GPU 资源槽位，也能区分前后两次分配，见 [TP-04AB2](../../project/TODO.md#tp-04ab2)。

| 标识 | 用途 | 何时变化 |
| --- | --- | --- |
| [内部请求 ID](#request-id)（UUID） | 标识同一个请求 | 创建请求时生成，直到请求结束都不变 |
| 资源代次（Resource Generation） | 标识该请求的一次资源分配周期 | 首次分配时确定，归还后重新分配时递增 |
| 指令序号（Command ID） | 标识一次执行指令 | 每次发出新指令时更新 |

**只要沿用原资源，就沿用原代次。** 分块 Prefill、连续 Decode、跳过一轮调度，以及抢占后仍保留原资源，都不会改变代次。原分配进入 `RELEASED` 后，该周期结束。重新分配时，新一代从 `UNALLOCATED` 开始，分配成功后进入 `IN_USE`。

<a id="fig-resource-generation"></a>

**图 14　同一请求重新分配资源后，如何处理上一代迟到的归还确认**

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

**代次只用于识别分配周期。** 仍须按[正常回收规则](#fig-resource-transitions)确认相关访问已经结束。资源状态为 [`UNKNOWN`](#resource-state-unknown) 时，禁止通过增加代次复用尚未确认安全的资源。[抢占后重算](#preemption-resume)也遵守这项约束。

<a id="state-consistency"></a>

### 7.8 四个维度之间的一致性约束

<a id="phase-validity"></a>

#### 7.8.1 主状态与执行阶段

**执行阶段仅在 `RUNNING` 时有效**，见 [TP-04Z1](../../project/TODO.md#tp-04z1)。请求生命周期管理模块在更新主状态时同步更新阶段的有效性。「—」仅用于展示不适用，执行阶段仍只有三个取值。

| 请求主状态 | 有效的执行阶段 | 能否参与本轮模型计算 |
| --- | --- | --- |
| `CREATED` | — | 否，尚未入队 |
| `WAITING` | — | 否，须先准入 |
| `RUNNING` | `NONE`、`PREFILL`、`DECODE` | 由调度器选择。开始计算时进入或保持相应阶段 |
| `FINISHING` | — | 禁止提交新计算，按卡跟踪在途访问 |
| `FINISHED` | — | 否，请求已结束 |

例如，在[连续批处理](#continuous-batching)中，若本轮选中 A、B、C，仍在排队的 D 只出现在请求总览中，显示为 `WAITING / —`。另一个处于 `RUNNING` 的请求即使本轮未选中，也可保留原执行阶段。

<a id="finish-reason-consistency"></a>

#### 7.8.2 主状态与结束原因

[第 7.6 节](#finish-reason)规定如何选定结束原因。本节规定调度器、推理协调器等模块在同一次读取中可以看到哪些组合，见 [TP-04Z2](../../project/TODO.md#tp-04z2)。

1. **收尾前没有结束原因。** 在 `CREATED`、`WAITING` 和 `RUNNING` 时，结束原因必须为 `NONE`。正式抢占后重新排队也遵守这条规则。
2. **开始收尾后必须有具体原因。** 在 `FINISHING` 和 `FINISHED` 时，结束原因必须为非 `NONE` 的值。
3. **主状态与结束原因同步更新。** 从创建、等待或运行进入 `FINISHING` 时，[请求生命周期管理模块](#request-state-authority)将主状态变更和结束原因写入作为一次不可分割的逻辑操作。其他模块只能读到更新前或更新后的完整组合。
4. **结束原因只写一次。** 一旦确定，任何后续事件都不得覆盖或重置该值。转入 `FINISHED` 时沿用原值。
5. **收尾异常单独记录。** 按同一请求 ID 记录并上报清理故障，保留触发收尾的原始原因。

<a id="fig-finish-reason-consistency"></a>

**图 15　运行中确认取消时，其他模块能读到的主状态与结束原因**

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

多卡回收进度不同的示例见[图 7](#fig-state-authority)。

<a id="state-resource-consistency"></a>

#### 7.8.3 主状态与资源回收状态

**主状态与资源状态有 30 种组合。** [请求生命周期管理模块](#request-state-authority)按请求逐卡核对主状态与资源回收状态，见 [TP-04Z3](../../project/TODO.md#tp-04z3)。表中「有条件」的组合仅在下文指定的场景成立。即使组合合法，提交计算前仍须满足调度和资源安全条件。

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

**图 16　正式抢占后，保留原资源和归还资源的两条路径**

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

图 16 展示单卡的资源变化。多卡重新准入时，保留原资源的卡须确认可安全继续使用，归还原资源的卡须完成上一代回收。满足这些条件后，请求可以回到 `RUNNING`，无需等所有卡完成新一轮资源分配和状态恢复。

<a id="readmission-sync"></a>

**抢占后重新准入的跨卡等待规则**

**重新准入后，各 Worker 独立准备本卡资源，按实际数据依赖推进计算。** 协调器不得在本地计算前额外要求所有卡报告准备完成。需要恢复共同前缀时，先确定各卡都能恢复的位置，再由各卡独立恢复，最后确认全部成功后共同启用。见 [TP-04W1](../../project/TODO.md#tp-04w1) 和 [TP-04W2](../../project/TODO.md#tp-04w2)。

| 操作 | 是否需要等待其他卡 | 执行条件 |
| --- | --- | --- |
| 本卡申请显存 | 无需等待 | 本卡满足分配条件即可申请 |
| 本卡分配 KV Cache | 无需等待 | 按本卡资源预算分配，遵守[资源代次规则](#resource-generation) |
| 本卡回载缓存 | 无跨卡依赖时无需等待 | 恢复范围已确定，本卡可独立读取缓存 |
| 本卡恢复卷积历史和递归状态 | 无跨卡依赖时无需等待 | 各卡独立恢复到约定位置，并校验本卡状态 |
| 确定多卡共同恢复位置 | 需要 | 参与 Worker 直接协商，选取满足请求边界的最大共同位置，无需等待协调器返回位置 |
| 执行已满足依赖的本地计算 | 无需等待 | 本卡资源和输入已就绪，计算不依赖尚未启用的共同状态 |
| 启用共同恢复的状态 | 需要 | 所有参与卡确认在同一位置恢复成功后，才允许使用这份状态 |
| 执行依赖其他卡结果的计算 | 需要 | 等所需数据或集合通信结果就绪，其他独立任务可继续 |

**从头重算的例子。** 假设 TP4 已选定从头重算，四张卡同时开始准备资源，本地输入均已就绪。Worker 0、3 在第 10 毫秒就能开始本地计算，Worker 1 在第 15 毫秒开始。即使 Worker 2 到第 50 毫秒才准备好，前三张卡也只需在依赖它的结果时等待，见[图 19](#fig-worker-overlap)。时间仅用于说明执行顺序。

**恢复共同前缀的例子。** [图 109](#fig-common-restore)展示多卡位置协商与共同启用。某张卡提前完成回载，可以继续处理不依赖该前缀的工作。若有卡未确认成功，任何卡都不得使用这份共同状态。资源状态无法确认时，按[异常回收规则](#fig-unknown-finishing)处理。直接进入 `DECODE` 仍须满足[完整恢复条件](#execution-phase-transitions)。

<a id="fig-admission-resources"></a>

**图 17　单卡首次准入后分配资源，再开始预填充的示例**

```mermaid
flowchart TD
    Waiting["WAITING<br/>UNALLOCATED"] -->|首次准入| Admitted["RUNNING · NONE<br/>UNALLOCATED"]
    Admitted -->|资源分配成功| Allocated["RUNNING · NONE<br/>IN_USE"]
    Allocated -->|开始预填充| Prefill["RUNNING · PREFILL<br/>IN_USE"]
    Prefill -->|预填充完成，继续生成| Decode["RUNNING · DECODE<br/>IN_USE"]
    style Admitted fill:#fff1d6,stroke:#a96818,color:#603b09
    style Allocated fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中的 `NONE` 表示[已准入但尚未开始计算](#phase-validity)。多卡场景中，本卡分配与其他卡计算可以重叠，见[图 19](#fig-worker-overlap)。

<a id="fig-unknown-finishing"></a>

**图 18　任一卡的资源状态未知时，请求如何收尾**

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

首次进入收尾时，按[结束事件优先级](#finish-reason-priority)确定原因并[同步更新主状态](#finish-reason-consistency)。若请求已在收尾，保留原结束原因，单独记录故障。各卡如何从 `UNKNOWN` 恢复到已核实的资源状态见[图 13](#fig-resource-unknown)。

<a id="resource-finish-gate"></a>

**TP4 示例**　假设请求已进入 `FINISHING`，其他清理工作均已完成，只剩 Worker 2 持有该请求的资源。

| 时点 | Worker 0 | Worker 1 | Worker 2 | Worker 3 | 请求主状态 |
| --- | --- | --- | --- | --- | --- |
| Worker 2 仍有在途访问 | `RELEASED` | `RELEASED` | `DRAINING` | `RELEASED` | `FINISHING` |
| Worker 2 已停止访问，尚未归还 | `RELEASED` | `RELEASED` | `QUIESCENT` | `RELEASED` | `FINISHING` |
| Worker 2 确认归还 | `RELEASED` | `RELEASED` | `RELEASED` | `RELEASED` | `FINISHED` |

这项检查只决定该请求何时结束。各卡可以继续执行已满足条件的其他任务，见[图 24](#fig-request-cleanup)。

<a id="phase-resource-consistency"></a>

#### 7.8.4 执行阶段与资源回收状态

**各 GPU Worker 独立准备本卡资源，满足本地执行条件后即可开始计算。** 不在计算前额外设置要求所有卡就绪的全局同步屏障（Barrier）。仅在跨卡数据依赖、集合通信和故障协调等必要位置同步，见 [TP-04Z4](../../project/TODO.md#tp-04z4)。

[请求生命周期管理模块](#request-state-authority)为同一请求维护一个公共执行阶段，并按 Worker 记录资源回收状态。只有请求处于 `RUNNING` 时才适用下表。各卡按同一轮执行计划工作，分别检查本卡资源和输入是否就绪。某张卡仍在准备资源时，其他卡可以执行不依赖该卡结果的本地计算。

| 请求执行阶段 | 本卡 `UNALLOCATED` | 本卡 `IN_USE` |
| --- | --- | --- |
| `NONE` | 允许，已准入，尚未完成本卡分配 | 允许，已持有资源，请求尚未开始计算 |
| `PREFILL` | 有条件允许，请求已开始预填充，本卡仍在准备资源 | 允许，本卡所需资源和输入就绪后可执行预填充 |
| `DECODE` | 有条件允许，请求已进入解码阶段，本卡仍在准备资源 | 允许，本卡所需资源、解码上下文和输入就绪后可执行解码 |

**本卡资源未就绪时，禁止执行依赖这些资源的计算。** 表中「有条件允许」仅表示请求阶段与单卡准备进度可以不同。`IN_USE` 表示请求持有资源，Worker 仍须检查当前操作的数据依赖。各卡不得自行推进请求阶段或跳过[阶段转换条件](#execution-phase-transitions)。例如，抢占后直接进入 `DECODE` 仍须完整恢复推理状态。

<a id="fig-worker-overlap"></a>

**图 19　TP4 预填充期间，Worker 2 分配资源与其他三张卡的本地计算可以重叠**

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

**图 20　TP2 的一次 Decode 任务如何跨越多个模型层**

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

### 7.9 取消请求与目标定位

**保留[双层请求 ID](#request-id)，引擎内部始终按本次提交的 UUID 取消。** 客户端可指定外部 ID，省略时由 Python 服务入口自动生成。排队和执行期间拒绝重复的外部 ID，请求结束后仍可复用。每次提交由服务端独立生成内部 UUID，客户端无需自行生成 UUID。

| 取消入口 | 已确认的目标定位规则 | 现有普通 TP 服务行为 |
| --- | --- | --- |
| [普通聊天断连取消](../../project/TODO.md#tp-04s2) | 优先通过中断本次 HTTP 请求取消。Python 服务入口核对该 HTTP 请求绑定的原请求对象，使用该对象绑定的内部 UUID。即使外部 ID 已被新请求复用，也不得改用新请求的 UUID | [流式断连 qwen3_process_server.py:705](../../tools/weaveinfer/qwen3_process_server.py#L705)和[非流式断连 qwen3_process_server.py:817](../../tools/weaveinfer/qwen3_process_server.py#L817)均传入原请求对象，取消前[校验对象身份 qwen3_process_server.py:398](../../tools/weaveinfer/qwen3_process_server.py#L398) |
| [客户端主动取消](../../project/TODO.md#tp-04s3) | 必须唯一确定本次提交。外部 ID 存在复用歧义时，须额外提供能区分两次提交的标识。缺失、失配或无法确认目标时，不向引擎发送取消指令 | [现有 DELETE 接口 qwen3_process_server.py:764](../../tools/weaveinfer/qwen3_process_server.py#L764)核对提交标识，旧客户端仅凭已复用的外部 ID 取消时返回 409 |

确认目标后，Python 服务入口将取消事件与该 UUID 绑定。C++ 请求生命周期管理模块按[状态修改权限](#request-state-authority)和[结束原因裁决规则](#finish-reason-priority)处理。取消不代表 GPU 已停止访问或资源已归还，仍须遵循[请求收尾规则](#nonblocking-cleanup)。两条路径见[图 21](#fig-cancel-target)。

<a id="cancel-interface-details"></a>

#### 7.9.1 取消接口的兼容与反馈

**保留 `DELETE /v1/requests/{request_id}`，按单次提交异步取消。** Python 服务先核对目标，再将取消事件绑定到该次提交的内部 UUID。接口受理后返回 HTTP 202，无需等待 GPU 完成在途计算或归还资源。

- **旧客户端只传外部 ID。** 能唯一确定提交时沿用原入口。若外部 ID 已复用且无法区分目标，返回 409，提示补充本次提交的唯一标识。即使当前只有一个同名请求在运行，也不能据此认定它就是目标。见 [TP-04S3a](../../project/TODO.md#tp-04s3a)。
- **客户端携带唯一标识。** 服务入口核对该标识与外部 ID 是否指向同一次提交。查不到匹配记录时，禁止退回到只按外部 ID 查找当前请求。[HTTP 入口](IMPLEMENTATION_PLAN.md#http-cancellation)通过响应头 `X-Submission-ID` 返回本次 UUID。支持中间响应的客户端可在提交时设置 `X-Request-Receipt: 1`，在排队期间通过 HTTP 102 获得两个标识。主动取消时将提交标识放入同名请求头。见 [TP-04S3](../../project/TODO.md#tp-04s3)。

| 主动取消时的情况 | HTTP 响应 | 服务端处理 |
| --- | --- | --- |
| 已定位到排队中或执行中的请求，首次受理取消 | 202 已受理 | 向引擎提交一次取消事件，后台继续收尾。见 [TP-04S3b](../../project/TODO.md#tp-04s3b) |
| 同一提交的取消已受理，请求尚未结束 | 202 已受理 | 返回原受理结果，不重复中止或回收。见 [TP-04S3c](../../project/TODO.md#tp-04s3c) |
| 已定位到 `FINISHED` 的请求，仍有结束记录 | 200 已结束 | 保留原结束原因，不再提交取消。见 [TP-04S3d](../../project/TODO.md#tp-04s3d) |
| 找不到该次提交的记录 | 404 未找到 | 不发送取消事件。见 [TP-04S3e](../../project/TODO.md#tp-04s3e) |
| 仅凭外部 ID 无法区分多次提交 | 409 目标有歧义 | 要求提供唯一标识，不取消任何请求。见[图 21](#fig-cancel-target) |

**202 只确认服务已受理取消。** C++ 请求生命周期管理模块按[结束事件优先级](#finish-reason-priority)裁决。进入 `FINISHING` 后停止安排新计算，迟到的取消不得改写[已确定的结束原因](#finish-reason-update)。各 Worker 独立完成[在途任务和资源回收](#nonblocking-cleanup)，满足[结束条件](#resource-finish-gate)后才进入 `FINISHED`。

<a id="fig-cancel-target"></a>

**外部 ID 复用后如何避免误取消？**

**图 21　断连与主动取消如何定位原请求**

沿用[图 6](#fig-request-id)的例子，A 已结束，B 正在使用同一个外部 ID `chat-001`。即使当前只有 B 在运行，服务端也不能据此断定迟到的取消指令指向 B。

```mermaid
flowchart TD
    Late["A 的断连回调迟到"] --> Check["核对原请求对象<br/>原对象绑定 UUID A"]
    Check -->|A 已结束| Skip["不取消 B"]
    Explicit["主动取消 chat-001<br/>该 ID 已复用"] --> Match["核对本次提交的唯一标识"]
    Match -->|缺失且有歧义| Conflict["409 请提供唯一标识"]
    Match -->|无匹配记录| Missing["404 未找到该次提交"]
    Match -->|匹配 A 的结束记录| Done["200 A 已结束"]
    Conflict --> Skip
    Missing --> Skip
    Done --> Skip
    Match -->|明确指向 B| Accepted["首次受理 B 的取消"]
    Accepted --> Reply["202 已受理"]
    Accepted --> Cancel["向引擎提交取消事件<br/>目标为 UUID B"]
    Live["B 的连接中断"] --> Bound["核对 B 的原请求对象"]
    Bound -->|仍是 B| Cancel
    style Skip fill:#fff1d6,stroke:#a96818,color:#603b09
    style Cancel fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中各条路径是独立示例。HTTP 响应仅针对主动取消。断连时直接核对原请求对象，无需客户端再发一次取消。即使 A 的结束记录已清理，携带 A 的标识也不能取消 B。

<a id="lifecycle-stop-scope"></a>

### 7.10 故障影响范围最小化

**取消、超时和异常只应中止受影响的工作。** 按计算、通信和资源的实际依赖判断范围。下列六条原则与[最小必要同步原则](#minimal-sync)共同适用，见[图 22](#fig-fault-scope)。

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
| 单个 GPU Worker 崩溃 | 停止该 Worker 所属的受影响 TP 组，由存活的协调进程按[第 19.1 节](#worker-group-recovery)回收并尝试重建整组 | 其他健康的独立副本继续服务 |
| C++ 推理协调进程崩溃 | Python 服务按[第 19.3 节](#coordinator-recovery)隔离该副本，回收旧进程组并尝试重建整个副本 | 其他健康独立副本继续服务，不重发执行结果不明的请求 |
| NCCL 集合通信故障 | 协调中止受影响通信组的通信，停止使用不完整的结果 | 停止依赖故障通信组的任务，独立副本继续 |
| CUDA 上下文发生不可恢复的错误 | 隔离并重建受影响的进程组，重新[确认就绪](#worker-local-load)后才可接单 | 不重启其他健康的独立副本 |

取消 A 后，仍要处理 A 的资源回收确认。若随后发生独立的组级故障，应按组级范围处置，保留 A [已确定的结束原因](#finish-reason-update)，单独上报故障。每个请求仍须满足[请求结束条件](#resource-finish-gate)。

<a id="fig-fault-scope"></a>

**同批取消、批次故障和进程组故障的区别？**

**图 22　同一 TP 组处理 A、B、C 时，哪些任务可以继续**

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

<a id="stop-coordination"></a>

### 7.11 事件传递与中止协调

**请求生命周期管理模块统一裁决请求是否结束，推理协调器负责协调相关 GPU Worker 安全停止任务。** 各模块按[故障影响范围](#lifecycle-stop-scope)处理，见[图 23](#fig-stop-coordination)和 [TP-04S11](../../project/TODO.md#tp-04s11)。

| 事件 | 谁发现、向谁报告 |
| --- | --- |
| 用户主动取消或客户端断连 | Python 服务入口按[取消目标定位规则](#cancel-interface)核对原请求，向 C++ 请求生命周期管理模块转发带内部 UUID 的取消事件 |
| 请求超过时限 | 超时检测模块向请求生命周期管理模块报告目标请求超时 |
| GPU 计算、集合通信或本卡清理失败 | 仍能通信的 Worker 向推理协调器报告故障，协调器将故障及受影响的请求报告给生命周期管理模块 |
| GPU Worker 崩溃或失联 | 推理协调器通过[进程组监控](#gpu-worker-lifecycle)发现故障，直接报告给生命周期管理模块，无需等待失效 Worker 自行上报 |

**普通取消或请求超时。** 生命周期管理模块按[结束原因优先级](#finish-reason-priority)裁决。确认结束时，将请求转入 `FINISHING` 并写入原因，通知调度器和协调器。调度器不再选取该请求，协调器停止下发该请求的新计算，通知仍持有该请求资源或有相关排队、在途任务的 Worker 收尾。

各 Worker 按[第 12.4 节](#sampling-invalidated)撤销可安全跳过的排队任务，按本卡依赖安全完成在途工作，确认相关访问结束后独立归还资源并异步报告进度。普通取消无需强制中断每个 CUDA 算子，也不得额外设置全局同步屏障。若 A 和 B 共用健康的在途批次，各卡按原顺序完成必要的集合通信，保留 B 的有效结果，丢弃 A 的迟到生成结果。无关任务遵循[收尾期间继续执行的规则](#nonblocking-cleanup)。

**通信或进程组故障。** 协调器停止下发受影响的任务，协调仍可响应的参与方中止故障通信。生命周期管理模块逐请求裁决，已确定结束原因的请求保留原值，另行记录故障。各 Worker 报告实际清理结果，协调器逐卡异步转交。生命周期管理模块按请求、Worker 和[资源代次](#resource-generation)核对反馈，无法确认安全的资源按 [`UNKNOWN` 规则](#resource-state-unknown)隔离。

收到取消事件、设备停止访问和资源归还是三个不同的时点。只有满足[请求结束条件](#resource-finish-gate)，生命周期管理模块才能将请求转为 `FINISHED`。取消接口的 HTTP 响应见[第 7.9.1 节](#cancel-interface-details)，消息格式见[第 10.1.1 节](#ipc-message-format)，集合通信故障分工见[第 10.4 节](#ipc-collectives)。

<a id="fig-stop-coordination"></a>

**从收到事件到安全停止？**

**图 23　普通取消与通信故障的处理路径**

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
        W->>W: 跳过 A 可安全撤销的排队任务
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

图中的通知表示[职责与信息流向](#stop-coordination)，线程分工见[图 56](#fig-coordinator-threads)。若某个 Worker 已崩溃，协调器直接报告监控结果，缺失的反馈不能视为资源已归还。

<a id="nonblocking-cleanup"></a>

### 7.12 收尾期间继续处理独立任务

**请求 A 等待资源归还期间，调度器、协调器和 GPU Worker 应继续处理已满足执行条件的其他任务。** 只有 A 的结束判定需要收齐 A 的回收确认，见 [TP-04S1](../../project/TODO.md#tp-04s1)。

- **请求生命周期管理模块**异步接收各 Worker 的回收确认，按[内部请求 ID](#request-id)、Worker 和[资源代次](#resource-generation)核对并更新对应卡的资源状态。确认尚未收齐时，A 保持 `FINISHING`，模块继续处理其他事件。仅当所有参与卡均为 `UNALLOCATED` 或 `RELEASED` 且其余清理完成，才将 A 转为 `FINISHED`。
- **调度器和协调器**继续按资源预算和任务依赖调度、下发其他请求。不得把 A 进入 `FINISHED` 设为无关任务的启动条件。
- **GPU Worker**可以为已准入的请求 B 使用独立可用的资源，执行输入已就绪的本地计算。即使本卡仍在回收 A 的资源，只要没有资源冲突或数据依赖，也可以推进 B。禁止将 A 尚未安全归还的资源重新分配给 B。

<a id="fig-request-cleanup"></a>

**图 24　TP4 中请求 A 等待最后一张卡归还资源时，请求 B 可以继续执行**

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

图中假设 B 已获准执行，虚线表示 A 的回收确认。若 B 随后需要四卡 AllReduce，仍须遵守[集合通信顺序与数据依赖](#phase-resource-consistency)。若发生故障，则遵守[资源隔离及故障处理规则](#fig-unknown-finishing)。各卡的回收确认由[GPU Worker 通信线程](#coordinator-threads)转交调度与控制线程。

<a id="request-retention"></a>

### 7.13 请求对象销毁与回收记录保留

**请求对象和资源回收记录分别管理。** 请求对象可以先销毁，Worker 仍能凭本卡的轻量级记录处理重复归还指令，见[图 25](#fig-request-retention)。

| 对象 | 谁负责 | 何时清理 |
| --- | --- | --- |
| [公共请求对象](../../project/TODO.md#tp-04s16) | C++ 请求生命周期管理模块 | 请求已进入 [`FINISHED`](#resource-finish-gate)，结果或结束通知已移交，其他模块及在途回调均不再持有或访问该对象。三个条件同时满足后及时销毁，无需等回收记录过期 |
| [本卡已完成的回收记录](../../project/TODO.md#tp-04s17) | 各 GPU Worker 独立管理 | 有限期保留。保留期届满且记录不再用于处理在途归还或重试时，在后台异步清理，不阻塞推理，也不等待其他卡 |

回收记录只需保存核对归还操作所需的信息，包括内部请求 UUID、Worker、资源代次、具体使用权或引用、归还结果和时间。记录不持有完整请求对象，也不继续占用已归还的 KV 页。按[第 10.1.5 节](#ipc-timeout-retry)，保留期须覆盖整个重试窗口及在途消息处理时间，具体时长按[首版候选参数](#ipc-retry-candidates)验证。

**记录清理后仍须防止误回收。** Worker 收到迟到指令时，核对请求 UUID、资源代次和本卡当前持有关系。能确认指令已失效时拒绝执行，保留新使用者的资源。无法核实归还结果时，沿用[第 13.2 节](#release-idempotency)的不确定结果处理规则，禁止盲目归还或推定成功。保留期限只适用于已完成的记录，不能靠超时解除 [`UNKNOWN` 资源的隔离](#resource-state-unknown)。

<a id="fig-request-retention"></a>

**请求对象销毁后如何处理迟到的归还指令？**

**图 25　请求对象和本卡回收记录各自按条件清理**

沿用[图 79](#fig-resource-ownership)的独占页 P。协调进程核对所有参与卡的归还情况，各卡独立保留本次归还的记录。即使 A 的请求对象已销毁，本卡仍能判断迟到的指令能否操作 P。

```mermaid
flowchart TD
    Done["Worker 完成 A 在本卡的归还<br/>记录结果并上报"] -->|各卡均未分配或已归还，其他清理完成| Finished["协调进程中的请求 A 进入 FINISHED"]
    Finished --> Handoff["确认结果或结束通知已移交<br/>其他模块和回调均不再引用 A"]
    Handoff --> Destroy["销毁 A 的请求对象"]
    Done --> Keep["Worker 保留本卡回收记录<br/>覆盖重试窗口和在途消息处理时间"]
    Keep -->|期间收到同一次归还指令| Replay["核对记录，只重发确认"]
    Keep -->|保留期届满且记录不再被使用| Cleanup["本卡后台清理已完成的记录"]
    Cleanup -->|此后收到 A 的旧指令| Check["核对 UUID、资源代次和当前归属"]
    Check -->|确认 P 已分给 C| Reject["拒绝旧指令，C 继续使用 P"]
    Check -->|无法核实归还结果| Unknown["上报不确定结果，禁止盲目归还"]
    style Destroy fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Cleanup fill:#fff1d6,stroke:#a96818,color:#603b09
    style Reject fill:#e5efff,stroke:#4172ae,color:#173a65
```

[返回目录](#contents) · [下一章：请求调度与连续批处理](#request-scheduler)

<a id="request-scheduler"></a>

## 8 请求调度与连续批处理

**全项目共用一套 C++ 请求调度框架，每个副本独立维护队列和预算。** [请求生命周期管理模块](#request-state-authority)统一更新请求状态和执行进度。调度器决定本轮执行哪些请求、每个请求处理多少 Token。推理协调器[下发执行计划](#coordinator-execution-scope)，将执行结果和各卡资源变化反馈给调度器。

<a id="scheduler-modules"></a>

**请求调度器内部分为五个逻辑模块。** 各模块共用本副本 C++ 推理协调进程的[调度与控制线程](#coordinator-threads)，无需新增进程、线程或跨进程通信。

| 模块 | 主要职责 | 对应设计 |
| --- | --- | --- |
| 队列与策略管理 | 维护等待队列和运行集合，按 FCFS 或已启用的优先级策略给出候选顺序 | [8.2 队列与策略](#queue-policy) |
| 请求准入管理 | 入队前检查最低驻留需求是否超过副本上限。排队后按首个实际计算块判断本轮能否进入运行集合 | [8.7 容量检查](#kv-shortage-next) · [8.3 资源准入](#admission-budget) |
| 资源预算管理 | 统一核算并发名额、Token、各卡 KV 页和模型特有资源，向准入和组批提供同一份余量 | [8.3 共享预算](#scheduler-shared-budget) · [8.5 KV 页预算](#kv-page-budget) |
| 批次调度管理 | 从运行集合选出本轮请求，确定每个请求的计算范围，生成执行计划 | [8.1 连续批处理](#continuous-batching) · [8.4 分块预填充](#chunked-prefill) · [8.8 混排](#mixed-batch) |
| 资源不足处理 | 暂时缺页时先尝试缩块，再按需协调缓存淘汰或暂缓执行。运行集合整体无法推进时才评估抢占 | [8.6 缺页处理](#kv-page-shortage) |

<a id="fig-scheduler-modules"></a>

**图 25a　请求调度器的五个模块与共享预算**

```mermaid
flowchart TD
    subgraph Inputs["调度器的外部输入"]
        Startup["启动显存规划"]
        Coordinator["推理协调器"]
    end
    Startup -.->|副本上限| Budget["资源预算管理"]
    Coordinator -.->|各卡资源反馈| Budget
    Queue["队列与策略管理"] -->|等待顺序| Admit["请求准入管理"]
    Queue -->|运行集合| Batch["批次调度管理"]
    Budget -->|首块可用额度| Admit
    Budget -->|本轮可用额度| Batch
    Admit -->|暂时缺页| Shortage["资源不足处理"]
    Batch -->|暂时缺页| Shortage
    style Budget fill:#fff1d6,stroke:#a96818,color:#603b09
    style Admit fill:#e5efff,stroke:#4172ae,color:#173a65
    style Batch fill:#e1f3ef,stroke:#28776a,color:#133e38
```

虚线表示调度器的外部输入。[8.9 启动显存规划](#startup-memory-plan)提供预热验证过的上限。运行时，资源预算管理根据推理协调器转交的各卡反馈更新可用量。GPU Worker 负责本卡[物理页](#kv-page-allocation)和[模型特有资源](#model-resource-allocation)的实际分配与归还。

<a id="batching-and-threads"></a>
<a id="scheduling-decisions"></a>

每个副本默认采用[连续批处理](#continuous-batching)。新请求通过[入队检查](#kv-rejection-timing)后进入等待队列，默认按 [FCFS](#default-scheduling-policy) 准入，暂时[跳过](#head-of-line)时保留原排队顺序。已准入的请求即使本轮未入选也留在[运行集合](#request-queues)，保留已有进度，发生[正式抢占](#request-preemption)时才退回等待队列。长输入默认[分块预填充](#chunked-prefill-policy)。

| 关键决策 | 设计结论 | 以 A 正在解码、长请求 B 到达为例 |
| --- | --- | --- |
| [启动显存规划](#startup-memory-plan) | 已确认默认启用，启动时联合评估并预热 | A 和 B 共享本副本已验证的并发、Token 和缓存上限，调度器按本轮余量安排计算 |
| 资源准入 | 已确认 | [方案 C](#admission-proposal)先核算 A 本轮用量，再预留下一步增长所需的 KV 页，按 B 的首个实际分块评估准入。见[图 31](#fig-resource-admission) |
| [批次组织与混排](#mixed-batch) | 已确认混排、预算分配和[跨轮公平性规则](#running-fairness) | [方案 B 允许混排](#fig-mixed-batch)，[方案 A 优先安排普通 Decode](#mixed-batch-budget)。启动时[校验预算下限](#running-prefill-gap)，运行中的 Prefill 请求[轮转使用余量](#fig-prefill-rotation) |
| [进程内线程分工](#coordinator-threads) | 已确认三个核心工作线程 | [服务通信线程接收 B](#fig-thread-events)，调度与控制线程评估准入，GPU Worker 通信线程下发计划并异步接收各卡反馈 |
| [现有进程后端的五处等待](#batching-waits) | 五处处理方案均已确认 | A 生成期间[同一会话可提交 B](#session-concurrency)。调度器按[已有状态和预算准入](#multi-request-admission)。通信线程[独占 Worker 连接](#worker-connection-ownership)，[按就绪顺序接收应答](#worker-replies)。正常收尾时[逐卡确认该请求的资源归还](#request-kv-cleanup) |
| [调度与 GPU 计算的重叠](#scheduling-overlap) | 已确认可提前提交一轮 | GPU 为 A 解码时，CPU 可核算 A 续算和 B 首块的预算，复核后[提前提交计划](#fig-scheduling-overlap)。Worker 在执行 A 的下一步前确认真实 Token 和其他依赖已就绪 |

确认最低 KV 页需求超过副本上限时，服务[返回 HTTP 400 并提示缩短输入](#kv-rejection-next)。暂时缺页时继续按预算调度。全部调度事项见 [TP-04L](../../project/TODO.md#tp-04l)。

**迁移对照。** 进程后端的 HTTP 服务按[未结束请求总数](#entry-request-limit)限流，使用 [`--tp-max-inflight-requests` 配置上限，见 util.py:542](../../tools/weaveinfer/util.py#L542)。[入口检查 qwen3_process_server.py:295](../../tools/weaveinfer/qwen3_process_server.py#L295)通过后，支持并发协议的普通 TP 会话和[稠密普通 DP](IMPLEMENTATION_PLAN.md#dense-dp-batch)均可[直接转发 qwen3_process_server.py:568](../../tools/weaveinfer/qwen3_process_server.py#L568)。未迁移的旧会话和副本池保留原有等待队列与预约限制。Qwen3.5 稠密副本由本组 C++ 控制线程管理[等待队列](IMPLEMENTATION_PLAN.md#generation-queue)和批次。

<a id="continuous-batching"></a>

### 8.1 默认连续批处理

**WeaveInfer 默认使用连续批处理（Continuous Batching）。** 未显式指定调度模式时，公共调度器在每轮推理前根据请求状态和可用资源重新选择批次成员。已结束的请求退出计算批次，新请求满足准入条件后即可加入后续轮次，无需等待原批次全部结束。见[图 26](#fig-continuous-batching)和 [TP-04L4](../../project/TODO.md#tp-04l4)。

请求退出批次后，仍按[资源回收规则](#resource-finish-gate)确认资源可用性。新请求可以使用其他已就绪的资源。连续批处理允许批次成员逐轮变化。Prefill 和 Decode [共用每轮 Token 预算](#round-token-counting)，并允许[同批执行](#mixed-batch)。

<a id="fig-continuous-batching"></a>

**图 26　连续批处理中的请求加入与退出**

按[连续批处理规则](#continuous-batching)，假设同一副本的 A、B、C 正在解码，D 在等待队列中。A 结束后，B、C 仍在运行。只要资源和调度预算允许，D 就可以开始预填充。

```mermaid
flowchart TD
    Batch["本轮计算批次<br/>A、B、C"] --> Done["A 结束生成，退出计算批次"]
    Done --> Cleanup["A 独立收尾<br/>归还本次请求持有的资源"]
    Done --> Plan["调度器重新评估可用资源<br/>B、C 仍在运行"]
    Queue["D 等待准入"] --> Plan
    Plan -->|条件满足| Admit["D 获准执行 Prefill"]
    Plan -->|条件尚未满足| Wait["D 留在队列，后续轮次重新评估"]
    Admit -->|预填充完成，仍需生成| Decode["后续 Decode 批次示例<br/>B、C、D"]
    style Cleanup fill:#fff1d6,stroke:#a96818,color:#603b09
    style Admit fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Decode fill:#e5efff,stroke:#4172ae,color:#173a65
```

<a id="queue-policy"></a>

### 8.2 等待队列、运行集合与调度策略

<a id="request-queues"></a>

#### 8.2.1 请求队列设计

**每个推理副本只设一条推理等待队列，由该副本的 C++ 请求调度器维护。** 各模型共用调度框架。调度器独立维护本副本的运行集合，每轮从中选出计算批次。见[图 27](#fig-request-queues)和 [TP-04L5](../../project/TODO.md#tp-04l5)。

<a id="entry-queue-boundary"></a>

**入口限流与推理排队的分工**

1. **Python 服务决定是否接收新请求。** 校验接口参数和权限，执行入口限流。未通过时直接向客户端反馈，不提交给调度器。通过后准备输入并转发，无需等先前请求生成完毕。连接记录和通信缓冲仅供收发、取消及结果关联使用，不参与推理排序。见 [TP-04L5a](../../project/TODO.md#tp-04l5a)。
2. **C++ 调度器决定何时执行。** 新请求通过[副本容量检查](#kv-rejection-timing)后进入本副本的等待队列，由调度器分配[首次入队序号](#preemption-requeue)。若本轮并发名额已满或资源暂时不足，请求留在该队列。正式抢占后也直接回到该队列，无需再次通过 Python 入口。见 [TP-04L5b](../../project/TODO.md#tp-04l5b)。

例如 A 正在生成且占用最后一个运行名额。B 通过入口检查后，Python 立即向同一副本提交 B。只要容量检查通过，B 就可以在 A 结束前进入 C++ 等待队列。此时 B 的[取消或超时](#stop-coordination)仍按原请求 UUID 处理。协调进程故障时，已接收但尚未提交的请求沿用[故障恢复规则](#coordinator-recovery)。

<a id="entry-request-limit"></a>

**入口按已接收且尚未结束的推理请求总数限流。** 上限可配置，默认不限。每个 Python 服务进程统一统计发往其所有副本的请求，每次提交按[内部 UUID](#request-id)计一次。各副本仍独立检查[运行名额](#max-batch)、[每轮 Token 预算](#round-token-option)和资源容量。

- **接收新请求。** 校验通过后，入口将检查上限和占用名额作为一次原子操作，避免并发超额。达到上限时直接返回 HTTP 503，客户端可稍后重试。被拦截的请求不占名额，不提交给 C++。已有请求的取消等控制操作照常受理。见 [TP-04L5a1](../../project/TODO.md#tp-04l5a1)。
- **跟踪至结束。** 从准备输入、等待、运行到收尾，同一请求一直占一个名额。抢占后重新入队不重复计数。[取消获受理](#cancel-interface-details)时仍保留名额，确认[请求结束](#resource-finish-gate)后只归还一次。若提交前已确定失败，直接归还名额。协调进程故障时按[恢复规则](#coordinator-recovery)处理。见 [TP-04L5a2](../../project/TODO.md#tp-04l5a2)。
- **其他限制。** 客户端配额和每秒请求数（QPS）限流交给服务网关，超限返回 HTTP 429。入口按 Token 总量限流留作后续扩展。[单个请求超出 KV 容量上限](#kv-rejection-next)仍返回 HTTP 400。

例如，单副本最多同时运行 4 个请求，入口上限设为 12。已有 4 个运行、8 个等待时，第 13 个请求收到 HTTP 503。若其中一个请求进入收尾，副本可以让排队请求补位，入口总数仍为 12。待收尾完成，总数降至 11，入口才可再接收一个请求。

**副本内的调度对象**

| 调度器维护的对象 | 包含哪些请求 | 成员如何变化 |
| --- | --- | --- |
| 等待队列 | 主状态为 `WAITING` 的请求 | 通过[入队前容量检查](#kv-rejection-timing)的新请求和[正式抢占](#request-preemption)后的请求共用此队列。首次或再次准入时移入运行集合 |
| 运行集合 | 主状态为 `RUNNING` 的请求 | 仅跳过一轮时仍保留在集合中，执行阶段不变。正式抢占时退回等待队列，进入收尾时移出集合 |
| 本轮计算批次 | 运行集合中本轮选中执行的请求 | 每轮按执行计划重新构建。请求入选后仍属于运行集合，[并发名额](#max-batch)只计一次 |

调度器维护成员关系，向[请求生命周期管理模块](#request-state-authority)报告调度决定。只有该模块能修改公共请求状态。调度器通过[内部请求 UUID](#request-id)或进程内引用关联同一个公共请求对象，避免重复维护状态。进入 `FINISHING` 的请求退出调度，由生命周期管理模块继续跟踪清理进度，直至 `FINISHED`。

Prefill 和 Decode 通过[执行阶段](#execution-phase-transitions)区分，无需各建一条常驻队列。调度器可从同一运行集合选取不同阶段的请求组成[混合批次](#mixed-batch)。

<a id="fig-request-queues"></a>

**图 27　等待队列、运行集合与本轮计算批次**

按[第 8.2.1 节](#request-queues)和[暂缓调度原则](#kv-running-delay)，假设同一副本的 A、B、C 都处于普通解码阶段，D、E 尚未准入。A、B 可利用尾页继续计算，C、D、E 都因缺少新页而暂缓。图中实线表示入口处理和调度对象之间的转换，虚线表示本轮选择。

```mermaid
flowchart TD
    New["Python 服务<br/>校验后检查未结束请求总数"] -->|达到配置上限| Busy["HTTP 503<br/>不提交给调度器"]
    New -->|接收并计数后转发| Capacity["目标副本的 C++ 调度器<br/>检查 KV 容量上限"]
    Capacity -->|通过后入队| Wait["本副本唯一的推理等待队列 WAITING<br/>D、E"]
    Wait -->|首次或再次准入| Run["运行集合 RUNNING<br/>A、B、C"]
    Run -->|正式抢占后重新排队| Wait
    Wait -.->|本轮未准入| Queued["D、E 仍在等待队列<br/>不占并发名额"]
    Run -.->|本轮选中| Batch["A、B 各解码 1 步<br/>合计扣减 2 个计算 Token"]
    Run -.->|本轮跳过| Skip["C 仍占 1 个并发名额<br/>保留 DECODE 阶段和已有 KV 页"]
    Queued -.-> NoCharge["本轮未选中，不扣计算 Token 预算"]
    Skip -.-> NoCharge
    style Busy fill:#fde8e8,stroke:#b94a48,color:#752626
    style Wait fill:#fff1d6,stroke:#a96818,color:#603b09
    style Run fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Batch fill:#e5efff,stroke:#4172ae,color:#173a65
```

后续轮次中，C 满足条件时可直接入选。只有发生[正式抢占](#request-preemption)，C 才会从运行集合退回等待队列，原执行阶段随即失效。请求结束、取消或超时时的退出路径见[图 8](#fig-transitions)。

<a id="default-scheduling-policy"></a>

#### 8.2.2 默认按 FCFS 准入

**WeaveInfer 默认采用先到先服务（FCFS，First Come, First Served）。** 同一推理副本内，多个普通等待请求都满足准入条件时，调度器优先准入首次入队序号较小的请求。若有请求已获得[等待保护](#request-starvation)，先满足其准入或预留需求。见 [TP-04L6](../../project/TODO.md#tp-04l6)。

沿用[图 27](#fig-request-queues)的例子，假设 D 先于 E 入队，二者都能单独满足本轮资源预算，但只剩一个名额。即使 E 的输入更短，也先准入 D。下一轮有名额时，E 可以在 D 仍运行时加入批次。FCFS 约束准入顺序，允许请求按不同顺序完成。

<a id="preemption-requeue"></a>

**正式抢占后保留首次入队序号（方案 C）。** 每个推理副本的 C++ 请求调度器独立维护单调递增的排队序号。新请求通过[入队前检查](#kv-rejection-timing)、首次进入该副本的等待队列时分配一次。即使同一请求多次被抢占，调度器也沿用原序号，将它与当前等待请求一起排序。序号只在本副本内比较，请求身份仍由[内部 UUID](#request-id)确定。见 [TP-04L6a](../../project/TODO.md#tp-04l6a)。

默认 FCFS 按首次入队序号从小到大排列。[优先级模式](#request-priority)先比较优先级，优先级相同时再比较首次入队序号。两种模式均沿用[有限跳过](#head-of-line)、[等待保护](#request-starvation)和[重新准入的资源条件](#readmission-sync)。排在前面的请求仍须满足准入条件才能恢复执行。

<a id="fig-preemption-requeue"></a>

**图 27a　D 被抢占后按首次入队序号排回 C 与 E 之间**

假设同一副本采用 FCFS，A 正在运行，C、D、E 依次入队，尚未触发等待保护。C 暂时缺页，调度器先准入 D。后来 A 和 D 都无法推进，且满足[正式抢占条件](#kv-preemption-trigger)，抢占 D 可让 A 继续运行。

```mermaid
flowchart TD
    Initial["首次入队序号<br/>C(3) → D(4) → E(5)"] --> Skip["跳过 C，准入 D"]
    Skip --> Waiting["等待队列<br/>C → E"]
    Skip --> Running["运行集合<br/>A、D"]
    Running --> Preempt["正式抢占 D<br/>沿用序号 4"]
    Waiting --> Requeue["D 重新入队后<br/>C → D → E"]
    Preempt --> Requeue
    style Preempt fill:#fff1d6,stroke:#a96818,color:#603b09
    style Requeue fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中 D 比 C 先获得执行资格，C 的首次入队序号仍小于 D。若 C 仍缺页，调度器可以按有限跳过规则继续检查 D、E。[选择抢占对象](#kv-preemption-selection)时，FCFS 模式或优先级相同的候选请求仍按实际进入运行集合的先后比较，优先抢占最晚准入者。

<a id="request-priority"></a>

#### 8.2.3 请求优先级

**由部署者通过统一启动参数 `--scheduling-policy` 选择等待请求的准入顺序。** 默认使用 `fcfs`，显式选择 `priority` 时开启优先级调度，无需另设 `--enable-priority-scheduling` 开关。两种策略均沿用[连续批处理](#continuous-batching)和[每个副本的等待队列](#request-queues)。

| 服务启动参数（[单卡接入范围](IMPLEMENTATION_PLAN.md#admission-policy)） | 同一副本内满足准入条件的普通等待请求的排序 |
| --- | --- |
| 省略参数或指定 `--scheduling-policy fcfs` | 按[首次入队序号](#preemption-requeue)升序准入 |
| `--scheduling-policy priority` | 优先准入 `priority` 数值较小的请求，数值相同时按首次入队序号升序准入 |

启用优先级调度后，`-10` 优先于 `0`，`0` 优先于 `5`。高优先级请求到达时默认不触发抢占。只有满足[正式抢占的触发条件](#kv-preemption-trigger)后，调度器才按运行中请求的优先级[选择抢占对象](#kv-preemption-selection)。启动参数和准入顺序分别见 [TP-04L7a](../../project/TODO.md#tp-04l7a) 和 [TP-04L7c](../../project/TODO.md#tp-04l7c)。

<a id="priority-validation"></a>

**请求字段、授权与 HTTP 响应。** Python 服务层负责核验客户端身份、权限和请求参数。只有在 `priority` 模式下，获得授权的客户端才能指定非零整数优先级。省略字段和显式传入整数 `0` 等效，均无需额外的优先级权限。下表假设请求已通过服务的一般访问检查。

| 请求中的 `priority` | 调度模式 | 指定非零优先级的权限 | Python 服务层处理 |
| --- | --- | --- | --- |
| 省略 | 两种模式 | 无需 | 按普通请求处理，取 `0` |
| 整数 `0` | 两种模式 | 无需 | 按普通请求处理，保留 `0` |
| 类型非法，如字符串 `"-10"` | 两种模式 | 无关 | 返回 HTTP 400，说明字段必须为整数 |
| 非零整数 | `fcfs` | 无关 | 返回 HTTP 400，说明当前调度模式不支持非零优先级 |
| 非零整数 | `priority` | 无 | 返回 HTTP 403，说明客户端无权指定非零优先级 |
| 非零整数 | `priority` | 有 | 按客户端传入的整数提交请求 |

校验失败时，Python 服务直接返回错误，请求不进入 C++ 等待队列。校验通过后，C++ 请求调度器只使用已校验的整数和当前调度策略决定准入顺序。GPU Worker 无需感知客户端权限。字段传递、参数错误和权限不足分别见 [TP-04L7b](../../project/TODO.md#tp-04l7b)、[TP-04L7b1](../../project/TODO.md#tp-04l7b1) 和 [TP-04L7b2](../../project/TODO.md#tp-04l7b2)。

<a id="fig-request-priority"></a>

**图 28　FCFS 与优先级调度的准入顺序**

按[第 8.2.3 节](#request-priority)，D、E、F 依次进入同一副本的等待队列。FCFS 示例中三个请求均省略 `priority`。优先级示例中 D 省略该字段，E 和 F 均获授权并指定 `-10`。假设三个请求均满足准入条件且尚未触发等待保护，每轮只有一个新名额。

```mermaid
flowchart TD
    Queue["等待队列<br/>D → E → F"] --> FCFS["默认 fcfs<br/>按入队顺序"]
    Queue --> Priority["priority<br/>D 未指定，取 0<br/>E 和 F 均为 -10"]
    FCFS --> FirstD["第 1 轮准入 D"]
    FirstD --> SecondE["第 2 轮准入 E"]
    SecondE --> ThirdF["第 3 轮准入 F"]
    Priority --> FirstE["第 1 轮准入 E"]
    FirstE --> SecondF["第 2 轮准入 F"]
    SecondF --> ThirdD["第 3 轮准入 D"]
    style FCFS fill:#e5efff,stroke:#4172ae,color:#173a65
    style Priority fill:#e1f3ef,stroke:#28776a,color:#133e38
```

优先级模式下，E 和 F 都排在 D 前面。E 与 F 的优先级相同，E 先入队，因此先获准执行。图中只展示新请求的准入顺序，不要求前一个请求先完成。

<a id="head-of-line"></a>

#### 8.2.4 队首阻塞处理

**队首请求因资源暂时不足而无法准入时，每个副本的 C++ 请求调度器每轮默认最多向后检查 8 个等待请求。** 上限可配置，设为 `0` 时关闭有限跳过。该规则适用于 [FCFS](#default-scheduling-policy) 和[优先级调度](#request-priority)。见[图 29](#fig-head-of-line)。

1. **按当前策略检查。** 先扣除[等待保护](#request-starvation)需要预留的预算，再按[当前调度策略](#request-priority)检查普通等待请求。新请求与被抢占的请求共用同一排序规则。每准入一个请求，调度器用剩余资源和预算判断下一个请求能否准入。
2. **保留排队顺序。** 被跳过的请求保持 `WAITING`，不移到队尾。[下一轮调度时](#kv-reschedule)按原有排序规则重新检查。只有符合[准入条件](#state-resource-consistency)后才进入运行集合。
3. **按实际检查的请求数计数。** 从本轮首个因资源不足而受阻的请求之后开始计数。每检查一个后续请求计一次，无论是否准入。本轮中途准入请求不会重置计数。达到上限就停止向后检查，下一轮重新计数。队首未阻塞时，正常准入数量不受该上限限制。
4. **设为 `0` 时严格按队首准入。** 普通等待队列遇到资源不足的队首请求就停止本轮准入。已在运行集合中且满足执行条件的请求继续推进。[跨轮等待保护](#request-starvation)仍独立生效，保护对象的选择不受普通搜索范围限制。

[TP-04L8a](../../project/TODO.md#tp-04l8a) 跟踪跳过和下一轮复查，[TP-04L8b](../../project/TODO.md#tp-04l8b) 跟踪默认值及计数边界。首版默认值 8 的性能收益尚待实测，后续对比 [0、8、16、32 四种配置](../../project/TODO.md#tp-04l8c)。

<a id="fig-head-of-line"></a>

**图 29　队首资源不足时的有限跳过**

假设等待队列依次为 A、B、C，三者分别至少需要 8、2、2 个 KV 页。本轮只有 4 个可分配页，没有可安全回收的缓存页，其他准入条件均已满足。A 尚未触发等待保护，按[新请求延迟执行规则](#kv-new-request-delay)留在队首，保留累计等待时间，不占并发名额、计算 Token 预算或 KV 页。

```mermaid
flowchart TD
    Head["队首 A 需要 8 页<br/>当前可用 4 页"] --> Limit["A 留在队首<br/>按配置向后检查"]
    Limit -->|上限 0| Stop["不检查 B 和 C<br/>剩余 4 页"]
    Limit -->|上限 1| One["只检查并准入 B<br/>剩余 2 页"]
    Limit -->|默认上限 8| Both["依次准入 B 和 C<br/>剩余 0 页"]
    Stop --> Next["下一轮重新计数<br/>按原顺序复查 A"]
    One --> Next
    Both --> Next
    style Limit fill:#fff1d6,stroke:#a96818,color:#603b09
    style Both fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Next fill:#e5efff,stroke:#4172ae,color:#173a65
```

<a id="request-starvation"></a>

#### 8.2.5 防止请求饥饿

**默认启用等待保护，阈值为 5 秒，可配置。** 各副本的 C++ 公共调度器独立执行这套规则，适用于 FCFS 和优先级调度。[有限跳过](#head-of-line)限制每轮向后检查的请求数，等待保护通过逻辑预留防止同一请求跨轮反复被跳过。见[图 30](#fig-request-starvation)。

| 调度环节 | 已确认规则 |
| --- | --- |
| [容量检查](../../project/TODO.md#tp-04l9e) | 若已确定请求的最低资源需求超过该[副本最大可用容量](#kv-maximum-pages)，提前拒绝。若只是当前余量不足，允许继续排队。KV 页按[完成 Prefill 所需的最低驻留量](#kv-minimum-pages)核算 |
| [触发保护](../../project/TODO.md#tp-04l9a) | 请求累计等待时间达到阈值（默认 5 秒）时，进入保护候选范围。跳过本轮不重置计时，累计跳过次数不作为触发条件 |
| [选择保护对象](../../project/TODO.md#tp-04l9b) | 每个副本同时最多保护一个请求。保护名额空闲时，从达到阈值的等待请求中选择等待最久者，即使其原始优先级较低或位于普通搜索范围之外 |
| [逻辑预留](../../project/TODO.md#tp-04l9c) | 先保证运行中请求正常推进所需的资源及必要增长，再从可用预算中为受保护请求保留准入所需的额度。只限制竞争这部分额度的新请求，其他请求仍可使用独立资源和超出预留需求的余量 |
| [解除保护](../../project/TODO.md#tp-04l9d) | 满足准入条件后，受保护请求优先于普通等待请求获准执行，随即解除预留，避免重复计入预算。确认取消、超时或异常结束时立即解除保护和预留 |

受保护请求在准入前保持 `WAITING`，原始优先级不变。保护标记由调度器维护，公共状态仍由[请求生命周期管理模块](#request-state-authority)修改。逻辑预留只影响准入预算，无需提前分配显存、强制抢占运行中的请求或增加[跨卡同步屏障](#minimal-sync)。保护阈值只决定何时有资格获得保护。实际准入时间取决于资源何时满足需求，原有的[请求超时规则](#stop-coordination)仍然生效。

<a id="fig-request-starvation"></a>

**图 30　等待保护与逻辑预留**

沿用[图 29](#fig-head-of-line)的请求 A，采用默认阈值 5 秒。假设 A 达到阈值时，本副本的保护名额空闲，且 A 等待最久。A 准入需要 8 个 KV 页。下图中的可用页数已扣除运行中请求的必要开销，其他准入条件均满足。

```mermaid
flowchart TD
    Wait["A 等待不足 5 秒<br/>允许有限跳过"] --> Candidate["达到默认阈值 5 秒<br/>进入保护候选范围"]
    Candidate --> Protect["保护名额空闲<br/>A 等待最久，获选<br/>仍为 WAITING"]
    Protect --> Reserve["可用 4 页<br/>为 A 逻辑预留 4 页"]
    Reserve --> More["又有 2 页归还<br/>为 A 逻辑预留 6 页"]
    More --> Ready["可用页数达到 8 页<br/>满足准入条件"]
    Ready --> Admit["A 优先准入<br/>预留转为正常占用"]
    Protect -.->|取消、超时或异常结束| Stop["解除保护和预留<br/>A 进入收尾流程"]
    Admit --> Next["本副本可选出<br/>下一个保护对象"]
    Stop --> Next
    style Protect fill:#fff1d6,stroke:#a96818,color:#603b09
    style Reserve fill:#e5efff,stroke:#4172ae,color:#173a65
    style Admit fill:#e1f3ef,stroke:#28776a,color:#133e38
```

如果可用页数从 6 页直接增加到 10 页，A 只需 8 页。其他请求仍可使用剩余 2 页，前提是满足各自的准入条件。

<a id="admission-budget"></a>

### 8.3 请求准入与资源预算

<a id="scheduler-shared-budget"></a>

**准入和组批共用一套预算数据和计算规则。** 每个副本的[资源预算管理](#scheduler-modules)统一核算[并发名额](#max-batch)、[本轮 Token](#round-token-budget)、[各卡 KV 页](#kv-page-budget)和[模型特有资源](#model-resource-allocation)。批次调度管理先从运行集合中选择本轮续算的请求，这些请求无需重新准入。请求准入管理再根据剩余额度和[增长预留](#kv-growth-reservation)判断能否接纳等待请求。

**试算不扣额度，确定纳入计划后只计一次。** 新请求获准时，资源预算管理计入新增名额和首块用量。批次调度管理直接沿用该结果，后续候选使用更新后的余量。[提交前复核](#scheduling-overlap)若调整分块或移除任务，按新计划重新核算。已分配的物理资源仍须[确认归还](#release-idempotency)后才能复用。

例如，本轮上限为 2048 个 Token，先为运行中的 A 安排一步普通 Decode，剩余 2047 个 Token。假设新请求 B 的首个 Prefill 分块为 512 个 Token，其他资源充足。B 获准后占用一个并发名额，本轮余量降至 **1535** 个 Token。将 A 和 B 编入同一批次后，下一个候选仍可使用 **1535** 个 Token，B 的新增 KV 页和模型状态槽也只计一次。见 [TP-04L13e](../../project/TODO.md#tp-04l13e)。

<a id="admission-proposal"></a>

**准入原则与增长预留（方案 C）**

新请求通过[入队前容量检查](#kv-rejection-timing)后，请求准入管理按[图 31](#fig-resource-admission)判断它何时能从等待队列进入运行集合。以下规则适用于 WeaveInfer 进程后端的各模型。

1. **优先保障运行中的请求。** 先计入本轮已安排的计算和新增资源用量，再评估新请求。继续遵守[等待保护](#request-starvation)和[有限跳过](#head-of-line)规则。
2. **动态预留下一次计算所需的增量。** 按本轮计划完成后的预计进度，逐卡、逐层、逐池预留仍需增长的 KV 页。本轮未入选的请求按当前进度核算。预留只限制新请求可用的额度，不提前绑定物理页，见[方案 C 的计算示例](#kv-growth-reservation)。
3. **按新请求的首个实际分块评估准入。** [完整输入的最低驻留需求](#kv-minimum-pages)用于入队前的上限检查。调度器在准入时按首块实际计算量和[新增页需求](#kv-page-demand)记账。
4. **同时核对四类约束。** 并发名额、剩余 Token 预算、各卡 KV 页和模型特有资源须同时满足本轮计划。Qwen3.5 还须核对卷积历史和递归状态槽，见[图 33](#fig-round-token-constraints)。
5. **各卡独立分配，仅在必要时同步。** 调度器依据已上报的有效容量制定共同计划。Worker 独立准备本卡资源并检查本地依赖，遵循[最小必要同步原则](#minimal-sync)，不额外等待全组分配完成。
6. **确认资源归还后再恢复可用额度。** 已分配资源按卡确认归还，同一笔额度只恢复一次。无法确认的资源按[未知状态规则](#resource-state-unknown)隔离，见 [TP-04L16c](../../project/TODO.md#tp-04l16c)。

<a id="fig-resource-admission"></a>

**图 31　本轮用量、下一步预留与新请求准入**

[入队检查](#fig-kv-rejection-timing)通过后，新请求 B 在等待队列中。图中前两步都在调度器制定本轮计划时完成，计算预留量无需等待 GPU 执行完本轮任务。

```mermaid
flowchart TD
    Current["核算运行中请求本轮用量<br/>计入已安排的计算和新增页"] --> Growth["按预计进度预留下一步新增 KV 页<br/>仅扣减可供新请求使用的额度"]
    Growth --> Choose["按队列顺序和等待保护评估 B 的首块"]
    Choose --> Fit{"并发名额、Token 预算、各卡 KV 页<br/>和模型特有资源能否支持合法分块？"}
    Fit -->|暂不满足| Wait["B 留在等待队列<br/>保留原排队位置"]
    Fit -->|满足| Admit["B 进入运行集合<br/>计入计划用量"]
    Admit --> Local["各卡独立分配并检查本地依赖"]
    Local -->|本卡条件满足| Run["执行已满足依赖的计算"]
    Local -->|分配失败| Report["报告故障并协调受影响的任务"]
    Report --> Recover["按卡确认实际归还后恢复额度<br/>结果未知时隔离"]
    style Current fill:#e5efff,stroke:#4172ae,color:#173a65
    style Growth fill:#fff1d6,stroke:#a96818,color:#603b09
    style Admit fill:#e1f3ef,stroke:#28776a,color:#133e38
```

判断首块能否执行时，沿用[缩块与按需回收规则](#kv-prefill-shrink)。某卡可用资源不足时，其他卡的余量无法抵扣该卡缺口。各卡独立准备的执行时序见[图 19](#fig-worker-overlap)。

**B 何时开始？** 假设 A 正在解码，B 已在等待队列中。轮到 B 时，KV 页不足先[缩小分块](#kv-prefill-shrink)，其他条件满足且最小合法块仍放不下时才[评估淘汰](#kv-demand-eviction)。仍无法准入则保留 B 的排队位置，不占名额、不扣 Token。

满足条件后，调度器选取能执行的最大合法块长，并在评估下一个请求前扣除本次计划用量。生命周期模块根据准入决定将 B 从 `WAITING` 转为 `RUNNING`。未开始计算时阶段为 `NONE`，开始预填充后为 `PREFILL`。

**TP4 示例。** 这一轮只安排 B 做 Prefill。A 尾页已满，下次 Decode 每卡对应页池需要新增 1 页。B 输入 8192 个 Token，没有前缀命中，每页 128 个 Token，单块上限和本轮剩余预算均为 2048 个 Token。假设下表之外的资源充足，无其他预留，块长 1536 合法。

| 同一层对应的页池 | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
| --- | ---: | ---: | ---: | ---: |
| 当前空闲页 | 20 | 17 | 13 | 18 |
| 为 A 下一步预留 | 1 | 1 | 1 | 1 |
| 可供 B 使用 | 19 | 16 | 12 | 17 |

GPU 2 可供 B 使用的 12 页限制了共同块长。B 本轮先处理 **1536 个 Token**，剩余 6656 个留到后续轮次。调度器使用各卡已上报的有效容量估算，各卡[准入后独立分配](#phase-resource-consistency)，不增加计算前的全组等待。如果某卡缺少必需的状态槽，单靠缩短分块也不能准入。

**分配失败后何时恢复额度？** 调度器分别跟踪计划用量和实际占用。

| 情况 | 调度器如何处理 |
| --- | --- |
| 尚未正式准入，候选计划撤销 | 撤销计划中为 B 暂记的额度。B 仍在等待队列，无需回收 GPU 资源 |
| 准入后，某卡明确分配失败 | 协调器停止受影响的任务并协调相关卡。确认未分配的部分可撤销，已分配的页和状态槽按卡收到[安全归还确认](#release-idempotency)后再恢复。已提交的计算不得重复使用同一份 Token 预算 |
| 结果无法确认 | 按[资源状态未知规则](#state-resource-consistency)隔离相关资源，B 进入收尾，不因超时恢复额度。无依赖的任务继续 |

已准入的 B 沿用[既有状态转换](#request-state-transitions)。明确失败且符合[运行状态约束](#state-resource-consistency)时可保留运行资格，等待安全重试。只有正式抢占才能重新排队，无法继续时进入收尾。并发名额在 B 退出运行集合时才归还。额度恢复的验证范围见 [TP-04L16c](../../project/TODO.md#tp-04l16c)。

<a id="max-batch"></a>

#### 8.3.1 最大并发请求数

**复用现有 `--max_batch` 参数，限制每个推理副本同时处于 `RUNNING` 的请求数。** 各副本独立计数，同一请求在 TP 组内只占一个名额。见[图 32](#fig-max-batch)。

| 参数取值 | 进程后端的设计目标 |
| --- | --- |
| 省略参数或指定 `--max_batch -1` | 根据副本可用资源自动计算并发上限。与每轮 Token 上限、缓存容量一起[评估并预热](#startup-memory-plan)，见 [TP-04L10a](../../project/TODO.md#tp-04l10a) |
| 指定正整数 N | 每个副本最多同时运行 N 个请求。实际准入数量还受显存及其他资源预算限制，见 [TP-04L10b](../../project/TODO.md#tp-04l10b) |

C++ 公共调度器按[运行集合](#request-queues)统计已占用的名额。已获准执行但本轮未参与计算的请求仍然计入。`WAITING` 请求即使已获得[等待保护](#request-starvation)，也不计入运行数量。请求进入收尾后腾出并发名额，仍被占用的资源须按[回收规则](#resource-finish-gate)确认可用后才能复用。计数边界见 [TP-04L10c](../../project/TODO.md#tp-04l10c)。

**当前实现。** Python 已定义[启动参数 util.py:507](../../tools/weaveinfer/util.py#L507)。线程后端会[设置正整数上限 util.py:1185](../../tools/weaveinfer/util.py#L1185)，并分别检查[活动请求数 basellm.cpp:2263](../../src/models/basellm.cpp#L2263)和[批次大小 basellm.cpp:2401](../../src/models/basellm.cpp#L2401)。稠密 Qwen3.5 的进程入口已[单独校验批次与 Token 预算 process_tp.py:104](../../tools/weaveinfer/process_tp.py#L104)，其他未声明该能力的入口保留[兼容限制 process_tp.py:125](../../tools/weaveinfer/process_tp.py#L125)。启动规划和实机准入验收以[实施计划](IMPLEMENTATION_PLAN.md)为准。

<a id="fig-max-batch"></a>

**图 32　副本并发上限与本轮计算批次**

按[第 8.3.1 节](#max-batch)，假设某个副本的并发上限为 4。A、B、C、D 均为 `RUNNING`，E 正在等待。

```mermaid
flowchart TD
    Running["运行集合 A、B、C、D<br/>已占用 4 个名额"] --> Selected["本轮计算 A、B<br/>占用 2 个名额"]
    Running --> Skipped["本轮跳过 C、D<br/>仍占用 2 个名额"]
    Selected --> Full["4 个名额已满<br/>E 继续等待"]
    Skipped --> Full
    Full --> Finish["A 进入收尾<br/>运行集合剩 B、C、D"]
    Finish --> Budget["剩 1 个名额<br/>检查 E 所需的资源和本轮预算"]
    Budget -->|满足条件| Admit["准入 E<br/>运行集合为 B、C、D、E"]
    Budget -->|暂时不足| Wait["E 继续等待<br/>其余候选仍按调度规则检查"]
    style Full fill:#fff1d6,stroke:#a96818,color:#603b09
    style Admit fill:#e1f3ef,stroke:#28776a,color:#133e38
```

<a id="round-token-budget"></a>

#### 8.3.2 每轮 Token 预算

<a id="round-token-constraints"></a>

**默认启用每轮 Token 预算，每个推理副本独立维护。** C++ 公共请求调度器构建本轮执行计划时，同时检查[最大并发请求数](#max-batch)、本轮 Token 预算、KV Cache 可用容量和模型特有资源容量。计划必须同时满足这四项约束。见[图 33](#fig-round-token-constraints)。

每轮从该副本的 Token 上限开始分配，未用额度不结转。一次 TP 计算在副本内只计一次。例如某个 TP4 副本的上限为 4096 个 Token，本轮仅安排一个请求计算 1024 个 Token，四张卡合计扣减 1024 个 Token。剩余 3072 个 Token 的额度本轮结束时失效，下一轮仍从 4096 开始分配。跨轮保留的 KV 页和模型状态仍占用相应资源。

分别核对[副本独立计数](../../project/TODO.md#tp-04l13a)、[跨轮额度](../../project/TODO.md#tp-04l13b)、[TP 计数](../../project/TODO.md#tp-04l13c)和[执行计划的四类约束](../../project/TODO.md#tp-04l13d)。

<a id="fig-round-token-constraints"></a>

**图 33　调度器构建本轮执行计划的四类约束**

```mermaid
flowchart TD
    Scheduler["资源预算管理"] --> Batch["最大并发请求数<br/>max_batch"]
    Scheduler --> Tokens["每轮 Token 预算<br/>max_batched_tokens"]
    Scheduler --> KV["KV Cache 可用容量"]
    Scheduler --> State["模型特有资源容量"]
    Batch --> Plan["构建本轮执行计划"]
    Tokens --> Plan
    KV --> Plan
    State --> Plan
    Plan --> Coordinator["推理协调器"]
    Coordinator --> Workers["GPU Workers"]
    style Tokens fill:#fff1d6,stroke:#a96818,color:#603b09
    style Plan fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中展示[单个推理副本的调度约束](#round-token-constraints)。[并发上限与每轮 Token 上限分别配置](#round-token-option)，调度器还需检查本轮可用的 KV Cache 和模型特有资源。

<a id="round-token-option"></a>

**新增独立启动参数 `--max_batched_tokens`。** 该参数限制每个推理副本在一轮内为所有请求安排的 Token 总数。现有两个参数保留各自的含义。新参数尚未实现，见 [TP-04L14](../../project/TODO.md#tp-04l14)。

| 启动参数 | 限制对象 | 示例值与含义 |
| --- | --- | --- |
| [`--max_batch`（util.py:507）](../../tools/weaveinfer/util.py#L507) | 每个副本同时运行的请求数 | `8` 表示最多同时运行 8 个请求 |
| `--max_batched_tokens`（本次新增设计） | 每个副本每轮的 Token 总量 | `4096` 表示所有请求本轮合计最多计算 4096 个 Token |
| [`--chunked_prefill_size`（util.py:510）](../../tools/weaveinfer/util.py#L510) | 单个请求的 Prefill 分块上限 | `1024` 表示每块最多处理 1024 个 Token，实际块长由[公共调度器动态确定](#dynamic-prefill) |

按表中示例，假设副本仅有 4 个运行请求，其他资源充足。每个请求本轮处理 1024 个 Token，合计 4096 个。此时还剩 4 个并发名额，本轮 Token 预算已用完。

<a id="round-token-limit"></a>

**取值与计算时机。** 省略参数或指定 `--max_batched_tokens -1` 时，引擎启动时根据资源自动确定每轮 Token 上限。用户指定正整数时，该值作为上限。运行期间，调度器每轮在已确定的上限内重新分配预算，无需每轮重新评估整个模型的显存需求。见[图 34](#fig-round-token-limit)和 [TP-04L11](../../project/TODO.md#tp-04l11)。

每个副本启动时都要按[第 8.8 节](#running-prefill-gap)校验普通 Decode 与最小合法 Prefill 分块所需的预算下限。自动配置先求出实际值，再与显式配置一样按有效值校验。显式上限保持不变，无法满足时按[第 8.9 节](#startup-memory-options)报告配置冲突。

| 序号 | 讨论内容 | 结论或待确定的问题 |
| --- | --- | --- |
| 1 | 预算约束 | 已确认[默认启用，每个副本独立维护](#round-token-constraints)。未用额度不结转，TP 组内同一次计算只计一次 |
| 2 | 配置入口 | 已确认[新增独立参数 `--max_batched_tokens`](#round-token-option) |
| 3 | 默认值与自动计算 | 已确认 `-1` 自动计算、正整数指定上限。自动项按[硬件和使用场景选初值](#startup-batch-defaults)，经[资源校验和预热](#fig-startup-memory-plan)后生效 |
| 4 | Prefill 与 Decode | 已确认[共用一份预算及六类计数规则](#round-token-counting)。[MTP 按主模型验证位置计数，预测资源独立管理](#mtp-budget) |
| 5 | 预算不足 | 已确认[长输入默认分块、块间可重新调度、跨轮续算](#round-token-overflow)。采用[方案 A 动态缩小 Prefill 分块](#dynamic-prefill)，本轮无法安排合法分块时延后 |

<a id="fig-round-token-limit"></a>

**图 34　启动时确定上限与运行时逐轮分配**

[第 8.3.2 节](#round-token-limit)区分启动时确定的上限和每轮实际安排的 Token 数量。[普通 Decode](#running-prefill-gap) 和 [MTP](#mtp-startup-budget) 共用图中的启动校验。L 取该副本支持的各类请求所需最小合法 Prefill 块长的最大值。下图仅展示 Token 预算校验，完整的资源检查和预热流程见[图 55a](#fig-startup-memory-plan)。

```mermaid
flowchart TD
    Start["引擎启动"] --> Auto["默认值 -1<br/>根据资源自动计算"]
    Start --> Manual["用户指定正整数<br/>使用指定上限"]
    Auto --> Limit["取得有效的并发上限和每轮 Token 上限"]
    Manual --> Limit
    Limit --> Check{"每轮 Token 上限是否达到<br/>最大并发数 − 1 + L？"}
    Check -->|否| Conflict["配置不满足预算下限"]
    Check -->|是| Plan["优先保障基本解码和运行中 Prefill 续算<br/>按余量安排额外候选验证等任务"]
    Plan --> Execute["执行本轮计划"]
    Execute -->|下一轮沿用上限| Plan
    style Limit fill:#e5efff,stroke:#4172ae,color:#173a65
    style Plan fill:#e1f3ef,stroke:#28776a,color:#133e38
```

<a id="round-token-counting"></a>

**Prefill 和 Decode 共用同一副本的每轮 Token 预算。** C++ 公共调度器按本轮执行计划统计需要计算的 Token 数量，各请求的用量合计受同一个上限约束。见[图 35](#fig-round-token-counting)和 [TP-04L12a](../../project/TODO.md#tp-04l12a)。

| 计算类型 | 本轮计入预算的数量 | 验收项 |
| --- | --- | --- |
| 普通 Prefill | 本轮实际安排计算的输入 Token 数 | [TP-04L12b](../../project/TODO.md#tp-04l12b) |
| 分块 Prefill | 本轮安排的分块长度，尚未安排的部分留到对应轮次计入 | [TP-04L12c](../../project/TODO.md#tp-04l12c) |
| 普通 Decode | 通常每个请求每步计 1 个 Token | [TP-04L12d](../../project/TODO.md#tp-04l12d) |
| Prefix Cache 命中 | 完整复用且无需重算的 Token 不计入。仅计本轮仍需计算的部分 | [TP-04L12e](../../project/TODO.md#tp-04l12e) |
| 抢占后重算 | 本轮实际安排重算的 Token 计入，即使此前已计算过 | [TP-04L12f](../../project/TODO.md#tp-04l12f) |
| MTP | [按主模型实际验证的 K 个候选加 1 个基本解码位置计入](#mtp-budget)，预测网络的计算单独管理 | [TP-04L12g](../../project/TODO.md#tp-04l12g) |

前缀复用和抢占后重算决定本轮有哪些位置需要计算。同一位置已计入本轮 Prefill 时，无需再按重算重复扣减。

按[第 8.8 节](#mixed-batch)，调度器允许两种阶段同批执行，也可以只安排其中一种。两者竞争预算时，[普通 Decode 优先，Prefill 动态使用余量](#mixed-batch-budget)。相同数量的 Prefill 和 Decode Token 可能耗时不同，Token 上限只能约束计算规模，无法单独保证每轮延迟。

<a id="fig-round-token-counting"></a>

**图 35　Prefill 与 Decode 的共享预算计数示例**

假设某轮上限为 4096 个 Token，执行计划允许同时安排下图中的任务。A 的输入共 3072 个 Token，其中 1024 个可完整复用。B 本轮只处理一个分块。另外 32 个请求各执行一步普通 Decode。

```mermaid
flowchart TD
    A["A 的输入 3072<br/>完整复用前缀 1024"] --> Prefill["A 本轮 Prefill 计 2048"]
    B["B 的长输入<br/>本轮分块长度 2016"] --> Chunk["B 本轮 Prefill 计 2016"]
    C["32 个普通 Decode 请求<br/>各执行一步"] --> Decode["本轮 Decode 计 32"]
    Prefill --> Total["共用预算<br/>2048 + 2016 + 32 = 4096"]
    Chunk --> Total
    Decode --> Total
    style Total fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中仅演示[第 8.3.2 节的计数规则](#round-token-counting)。4096 是示例上限，图中的数字不规定阶段比例或执行顺序。

<a id="round-token-overflow"></a>

**WeaveInfer 进程后端默认启用分块 Prefill。** 当待计算的输入超过副本单轮 Token 上限时，调度器可以分多轮安排，按[本轮实际安排的分块长度](#round-token-counting)扣减预算。每块完成后允许[重新调度并跨轮续算](#chunked-prefill-policy)。

例如输入 10000 个 Token，未命中前缀缓存，每轮预算为 4096 个 Token。假设分块大小和其他资源允许每轮处理 4096 个 Token，且没有其他请求竞争，三轮分别处理 4096、4096、1808 个 Token。每轮都从上轮已完成的位置继续，第三轮处理完剩余输入。

<a id="chunked-prefill"></a>

### 8.4 分块预填充与跨轮续算

**分块预填充期间保持 `PREFILL`，普通分块边界不切换到 `NONE`。** 具体规则和逐轮示例见[第 7.5.2 节的图 10](#fig-chunked-prefill)，由 [TP-04L1](../../project/TODO.md#tp-04l1) 跟踪。

Qwen3.5 线程后端已能在一次调度内分块处理长输入，见[公共循环 basellm.cpp:2618](../../src/models/basellm.cpp#L2618)和[模型专用循环 qwen3_5.cpp:18068](../../src/models/qwen3_5.cpp#L18068)。现有 Qwen3 普通 TP 进程后端恢复缓存前缀后，[一次提交剩余输入 qwen3_layer.cu:1296](../../src/distributed/qwen3_layer.cu#L1296)。

<a id="chunked-prefill-policy"></a>

#### 分块调度规则

**WeaveInfer 进程后端对各模型默认启用分块 Prefill，由公共调度器统一调度。** Qwen3.5 迁移时优先复用线程后端已有的分块计算逻辑。单块上限与[每轮 Token 预算](#round-token-option)独立配置。分块之间允许调度其他请求，见[图 36](#fig-chunked-prefill-scheduling)。

| 环节 | 已确认的设计 | 跟踪项 |
| --- | --- | --- |
| 默认行为 | 长输入超过单轮上限时自动分块，无需用户额外开启。能一次完成的短输入可直接计算 | [TP-04L2a](../../project/TODO.md#tp-04l2a) |
| 分块大小 | 复用现有 [`--chunked_prefill_size`（util.py:510）](../../tools/weaveinfer/util.py#L510)。该参数指定单块上限，实际长度按[动态分块规则](#dynamic-prefill)确定 | [TP-04L2b](../../project/TODO.md#tp-04l2b) |
| 块间调度 | 一个分块完成后，调度器可以继续安排该请求，也可以先安排其他请求的 Decode。具体顺序由调度策略决定 | [TP-04L2](../../project/TODO.md#tp-04l2) |
| 跨轮续算 | 未被正式抢占的请求保留[已确认的计算进度](#hybrid-cache-progress)和 `PREFILL` 阶段。各 GPU Worker 从与该进度对应的 KV Cache、卷积历史和递归状态继续计算 | [TP-04L2c](../../project/TODO.md#tp-04l2c) |

块长按[最小合法分块与尾块规则](#prefill-chunk-limits)确定，多卡续算进度的记录方式仍待细化。块间调度允许不同轮次执行不同阶段。[第 8.8 节方案 B](#mixed-batch)也允许一个请求的 Prefill 分块与其他请求的 Decode 同批执行。

<a id="fig-chunked-prefill-scheduling"></a>

**图 36　分块之间重新调度与跨轮续算**

假设请求 A 有 8192 个输入 Token，每块处理 2048 个。请求 B 正在解码。下图展示一种合法顺序，调度器在 A 的前两块之间安排了 B 的一次 Decode。

```mermaid
flowchart TD
    A1["第 1 轮 · A 执行 Prefill<br/>第 1 至 2048 个 Token"] --> S["调度器重新选择请求<br/>A 已完成 2048 个 Token"]
    S --> B["第 2 轮 · B 执行 Decode<br/>A 保持 RUNNING 和 PREFILL"]
    B --> A2["第 3 轮 · A 继续 Prefill<br/>第 2049 至 4096 个 Token"]
    A2 --> A3["第 4 轮 · A 继续 Prefill<br/>第 4097 至 6144 个 Token"]
    A3 --> A4["第 5 轮 · A 完成 Prefill<br/>第 6145 至 8192 个 Token"]
    style S fill:#e5efff,stroke:#4172ae,color:#173a65
    style B fill:#e1f3ef,stroke:#28776a,color:#133e38
```

第 2 轮没有为 A 安排计算，A 的进度保持在 2048。第 3 轮从下一位置继续。对照[图 10](#fig-chunked-prefill)，两种顺序都符合[块间调度规则](#chunked-prefill-policy)，无需强制轮流执行。

<a id="dynamic-prefill"></a>

#### 如何缩小本轮分块

**按本轮剩余预算动态调整 Prefill 分块（方案 A）。** 全项目共用这一调度规则。模型执行器提供本模型的执行限制，C++ 公共请求调度器确定实际块长。配置的分块大小是单块上限，临时缩小分块不改变配置或副本的每轮 Token 上限。见[图 37](#fig-dynamic-prefill)。

1. **确定候选块长。** 取该请求剩余待计算的 Token 数、单块上限和副本本轮剩余 Token 预算中的最小值。
2. **安排可执行的分块。** 在候选长度内，结合可用资源、模型限制和[前缀快照边界](#model-cache-timing-rules)选择[最大合法块长](#prefill-chunk-limits)。按实际安排的长度扣减预算，分块完成后按实际完成量推进请求进度。见 [TP-04L2d](../../project/TODO.md#tp-04l2d)。
3. **本轮余量不足时延后。** 若预算已经用完，或剩余额度容不下当前请求的最小合法分块，本轮不为该请求扣减额度或推进进度，下一轮重新评估。普通轮次间等待沿用[原执行阶段](#fig-chunked-prefill)，尚未准入的请求保持 `WAITING`。见 [TP-04L2e](../../project/TODO.md#tp-04l2e)。

当 Token 预算允许执行最小合法分块，但 KV 页不足时，按[第 8.6.1 节](#kv-prefill-shrink)处理。

<a id="fig-dynamic-prefill"></a>

**图 37　根据剩余预算动态调整 Prefill 分块**

假设请求还有 8192 个 Token 需要计算，单块上限为 2048。副本本轮预算为 4096，其他请求已用 3584，剩余 512。下图假设资源充足，快照边界和模型限制允许处理这 512 个 Token。

```mermaid
flowchart TD
    Budget["本轮剩余额度<br/>4096 − 3584 = 512"] --> Candidate["候选块长<br/>min(8192, 2048, 512) = 512"]
    Candidate --> Run["本轮处理 512 个 Token<br/>请求还剩 7680 个"]
    Run --> Next["下一轮重新计算可用额度<br/>假设可用 4096 个 Token"]
    Next --> Continue["本次处理 2048 个 Token<br/>单块上限仍为 2048"]
    style Run fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Continue fill:#e5efff,stroke:#4172ae,color:#173a65
```

若本轮额度连最小合法分块也容纳不了，请求按[方案 A](#dynamic-prefill)延后，本轮仍有 8192 个 Token 待计算。图中的 512 仅表示示例中的剩余额度。

<a id="prefill-chunk-limits"></a>

#### 最小合法分块与尾块

**进程后端不设全项目统一的固定最小块长。普通文本在没有额外限制时，最小可执行 1 个 Token。** 模型执行器根据执行后端、缓存和并行方式确定最小长度、对齐边界及尾块限制，由 GPU Worker 在[加载时上报](#ipc-extensions)。C++ 公共请求调度器结合已完成位置和剩余输入选择块长。

- **中间块**执行后仍有输入待处理。调度器在候选长度内选择满足约束的最大块长，避免留下执行器无法处理的尾块。若仅要求结束位置对齐，按已完成位置加上本次块长检查。例如要求每 128 个位置对齐，已完成 96 个位置时，再处理 32 个即可到达边界。见 [TP-04L2f](../../project/TODO.md#tp-04l2f)。
- **尾块**一次处理完全部剩余输入。允许短于常规中间块的最小长度，仍须满足执行器对尾块的要求和本轮预算。只有 20 个有效 Token 时，按 20 个推进进度。若尾块暂时放不下，仍可尝试合法的中间块。见 [TP-04L2g](../../project/TODO.md#tp-04l2g)。
- **启动校验**取副本支持的各类请求中最小合法块长的最大值 `L`，用于检查[每轮 Token 预算下限](#running-prefill-gap)。运行时每个请求按自身限制选块，即使块长小于 `L` 也可执行。

<a id="fig-prefill-chunk-selection"></a>

**图 37a　按剩余输入和执行限制选择 Prefill 分块**

下图假设 KV 页及其他资源充足。若 KV 页不足，沿用[缩块与缓存淘汰规则](#kv-prefill-shrink)。

```mermaid
flowchart TD
    Budget["剩余输入、单块上限、本轮余量<br/>取三者最小值"] --> Select["C++ 调度器核对当前请求的合法块长"]
    Limits["模型执行器上报<br/>最小长度、对齐边界和尾块限制"] --> Select
    Select --> Tail{"能合法处理完全部剩余输入？"}
    Tail -->|能| Finish["执行尾块<br/>完成本次 Prefill"]
    Tail -->|不能| Middle{"候选长度内有合法中间块？"}
    Middle -->|有| Run["执行最大合法中间块<br/>保留进度，后续轮次续算"]
    Middle -->|本轮余量不足| Wait["本轮暂缓<br/>不扣预算，不推进进度"]
    style Finish fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Run fill:#e5efff,stroke:#4172ae,color:#173a65
    style Wait fill:#fff1d6,stroke:#a96818,color:#603b09
```

以下示例的单块上限均为 2048，起点已对齐，尾块允许按实际长度执行。表中的 128 仅用于演示一种执行限制。

| 剩余输入（Token） | 本轮余量（Token） | 中间块要求 | 本轮安排 |
| ---: | ---: | --- | --- |
| 1024 | 32 | 无额外限制 | 处理 32 个 |
| 1024 | 32 | 结束位置对齐到 128 的倍数 | 暂缓，本轮余量仍为 32 |
| 1024 | 300 | 结束位置对齐到 128 的倍数 | 处理 256 个，其他请求还可用 44 个 Token |
| 20 | 32 | 结束位置对齐到 128 的倍数 | 处理最后 20 个，完成 Prefill |

<a id="kv-page-budget"></a>

### 8.5 KV 页需求、分配与可用容量

<a id="kv-page-demand"></a>

#### 8.5.1 新增页需求

**在 WeaveInfer 进程后端实现 KV 页需求计算，优先复用现有计算逻辑。** 全项目共用这一计算规则，首先接入 Qwen3.5。各 GPU Worker 的公共缓存管理器按本卡页池核算需求。副本调度器的资源预算管理将需求和可用页数纳入[准入与组批共用的预算](#scheduler-shared-budget)。Worker 按[第 8.5.2 节](#kv-page-allocation)逐轮取得所需页。

对于普通追加式 KV Cache，按请求计算**本轮要新增多少页**。Prefill 使用[本轮实际安排的分块长度](#dynamic-prefill)，Decode 使用本轮实际追加的 Token 数。先用该请求独占可写尾页的剩余空间，无尾页或尾页已满时可写余量为 0。

```text
追加所需新页数 = 向上取整(max(0, 本轮追加 Token 数 − 尾页可写余量) / 每页 Token 数)
本轮新增页需求 = 追加所需新页数 + 回载时另需申请的 GPU 页数
```

- **按页池核算。** 每张卡分别检查各层实际使用的 K、V 页池。同一池内先逐请求取整，再汇总本轮需求。不同请求不能共用独占尾页的空位，其他页池的空闲页也不能抵扣本池缺口。见 [TP-04L15a](../../project/TODO.md#tp-04l15a)、[TP-04L15b](../../project/TODO.md#tp-04l15b) 和[图 38](#fig-kv-page-demand)。
- **区分复用和回载。** 本卡已驻留且可直接复用的[完整前缀页](#model-cache-storage)只增加只读引用，既不重复申请，也不提供可写余量。其他缓存层回载时，按恢复后的状态计算追加需求，回载另占的目标页只计一次。见 [TP-04L15c](../../project/TODO.md#tp-04l15c)。
- **随计划更新。** 若调度器缩小 Prefill 分块，按新块长重新计算本轮页需求。同一 TP 请求的[Token 预算只扣一次](#round-token-constraints)，每张参与卡仍要满足本卡各页池的需求。

例如每页可容纳 128 个 Token，输入 8192 个 Token，其中 4096 个已在本卡完整复用。本轮安排计算 2048 个 Token，每个相关页池复用 32 页，新增 16 页。尚未安排的 2048 个 Token 留到后续轮次计算需求。

**现有代码与复用范围**　线程端提供算法参考。新增页数的计算和验证均须走正式进程推理入口，不依赖线程调度循环。

| 现有基础 | 代码位置 | 进程端复用范围 |
| --- | --- | --- |
| 线程端计算新增 KV 页需求 | [basellm.cpp:1562](../../src/models/basellm.cpp#L1562) | 复用页数计算规则。现有公共循环按[当前输入长度 basellm.cpp:2267](../../src/models/basellm.cpp#L2267)检查，进程端以本轮计划追加量为准 |
| 线程端根据尾页使用情况计算已有 Token 数 | [basellm.cpp:1619](../../src/models/basellm.cpp#L1619) | 根据已有页数和尾页有效长度计算可写余量 |
| CUDA 追加时使用尾页空间 | [cudadevice.cpp:9510](../../src/devices/cuda/cudadevice.cpp#L9510) | 需求估算沿用先填可写尾页、再计算新增页数的规则 |
| 现有进程端恢复完整前缀页 | [qwen3_paged_cache.cuh:265](../../src/distributed/qwen3_paged_cache.cuh#L265) | 已在本卡直接复用的完整页不重复计入新增页需求 |

<a id="fig-kv-page-demand"></a>

**图 38　尾页余量与新增 KV 页数**

按[单个页池](#kv-page-demand)举例。请求已有 300 个 Token，每页容纳 128 个，前两页已满。下图三个分支都从相同的初始状态出发。

```mermaid
flowchart TD
    Tail["第 3 页已写入 44 个 Token<br/>还可写入 84 个"] --> A["追加 84 个<br/>刚好填满尾页"]
    Tail --> B["追加 85 个<br/>填满尾页后还剩 1 个"]
    Tail --> C["追加 213 个<br/>填满尾页后还剩 129 个"]
    A --> P0["新增 0 页"]
    B --> P1["新增 1 页"]
    C --> P2["新增 2 页"]
    style Tail fill:#e5efff,stroke:#4172ae,color:#173a65
```

<a id="kv-page-allocation"></a>

#### 8.5.2 按需分配与增长预留

**WeaveInfer 进程后端采用方案 B，Prefill 和 Decode 均按需逐轮分配 KV 页。** 每个副本的 C++ 公共调度器根据[本轮新增页需求](#kv-page-demand)核对预算。各 GPU Worker 的公共缓存管理器独立从本卡已有页池中取得本轮所需的页，复用请求仍持有的有效页。无需为整个输入和未来生成提前占齐页面，也无需每轮向 CUDA 重新申请物理显存。

- **Prefill** 按[动态分块](#dynamic-prefill)的实际长度补足页面。前一块已写入的 KV 继续保留，下一块从已完成的位置追加。见[图 39](#fig-kv-page-allocation)和 [TP-04L16](../../project/TODO.md#tp-04l16)。
- **Decode** 先使用本请求可写尾页的余量。尾页能容纳本轮追加量时无需新页，超过余量时只补足缺口。见 [TP-04L16a](../../project/TODO.md#tp-04l16a)。

<a id="fig-kv-page-allocation"></a>

**图 39　进程后端按需逐轮分配 KV 页**

按[方案 B](#kv-page-allocation)跟踪一个请求在单个页池中的实际占用。假设输入有 8192 个 Token，无前缀命中，每页 128 个 Token。每轮资源充足，调度器连续四轮各安排 2048 个 Token。

```mermaid
flowchart TD
    A["第 1 轮 Prefill<br/>新增 16 页，持有 16 页"] --> B["第 2 轮 Prefill<br/>新增 16 页，持有 32 页"]
    B --> C["第 3 轮 Prefill<br/>新增 16 页，持有 48 页"]
    C --> D["第 4 轮 Prefill<br/>新增 16 页，持有 64 页"]
    D --> E["继续 Decode，尾页已满<br/>追加 1 个 Token，新增 1 页"]
    E --> F["下一步 Decode，尾页还有 127 个空位<br/>追加 1 个 Token，新增 0 页"]
    style A fill:#e5efff,stroke:#4172ae,color:#173a65
    style F fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中只统计请求实际持有的页。[逻辑预留](#kv-growth-reservation)限制新请求可用的额度，不计入本请求已持有的页数。

<a id="kv-growth-reservation"></a>

##### 运行中请求的增长预留

**方案 C 只为下一次计算的缺口预留额度。** 调度器先核算本轮新增页需求，再依据本轮之后的独占可写尾页余量计算下一步的新增页数。调度器逐轮重算，计划、进度或可用资源发生变化时及时更新。需求消失时解除预留，转为实际占用时只记一次。见 [TP-04L16b](../../project/TODO.md#tp-04l16b)。

| 预留对象 | 目的和范围 |
| --- | --- |
| 运行中的普通 Decode 请求 | 若仍需解码，按下一步追加 1 个 Token 核算。尾页可写时预留 0 页，须跨页时预留 1 页 |
| 仍需分块 Prefill 的请求 | 按下一次[最小合法分块](#prefill-chunk-limits)计算缺口，计入可用尾页余量。只剩合法短尾块时按实际剩余输入核算 |
| 受等待保护的请求 | 从保障运行中请求后的余量中留出准入额度，防止普通新请求反复抢先使用。准入或结束时按[图 30](#fig-request-starvation)解除预留 |

例如每页容纳 128 个 Token。A 的尾页已写入 127 个，本轮再写 1 个，**本轮新增 0 页，下一步预留 1 页**。下一轮实际跨页时，这 1 页从预留转为占用。新尾页仍可写，再下一步预留 0 页。

若某页池扣除本轮计划后还剩 64 页，16 个普通 Decode 请求下一步都需要跨页，无其他预留时，普通新请求最多可使用 48 页。这里的 16 页来自逐请求求和。预留不足时仍允许能推进的运行中请求继续计算，后续缺页按[既有策略](#kv-page-shortage)处理。[PD 分离的 Decode 端增长预算](../pd_disaggregation/README.md#d-端容量准入与-decode-增长预算)保持独立配置。

<a id="kv-page-capacity"></a>

#### 8.5.3 可用容量

**WeaveInfer 进程后端同时统计立即可用容量和回收后可用容量。** 这两项动态指标用于本轮调度。判断副本能否承载请求时，另见[最大可用 KV 页容量](#kv-maximum-pages)。各 GPU Worker 的公共缓存管理器按本卡各层 K、V 页池分别统计，副本的 C++ 公共调度器将[本轮新增页需求](#kv-page-demand)与对应页池的容量逐一比较。见[图 40](#fig-kv-page-capacity)。

| 容量指标 | 每个页池的计算方式 | 调度用途 |
| --- | --- | --- |
| [立即可用容量](../../project/TODO.md#tp-04l17a) | 已归入空闲池、可直接分配的页数 | 判断当前能否按计划取页 |
| [回收后可用容量](../../project/TODO.md#tp-04l17b) | 立即可用容量 + 当前可安全淘汰并回收的缓存页数 | 估算回收缓存后能否补足缺口。这个数已经包含空闲页 |

- **按物理页去重。** 同一页被多个缓存条目引用时最多计一次。仅当相关条目均可淘汰、没有其他持有者占用且设备访问已结束时，才计入可回收页。运行中请求占用的页、在途计算或传输仍在访问的页、回收尚未完成的页以及[状态无法确认的页](#resource-state-unknown)均排除在两项容量之外。
- **确认回收后再分配。** 缓存页进入回收流程时，先从可回收页数中移除。缓存管理器按[安全回收条件](#prefix-cache-ownership)确认条目已淘汰、所有引用已解除、设备访问已结束。页面归入空闲池后才计入立即可用容量。见 [TP-04L17c](../../project/TODO.md#tp-04l17c)。
- **准入时考虑逻辑预留。** 调度器按[预留规则](#kv-growth-reservation)扣除该请求无权使用的额度，再判断可供它使用的容量。预留不改变物理页状态，转为实际占用时只扣一次。见 [TP-04L17d](../../project/TODO.md#tp-04l17d)。

<a id="fig-kv-page-capacity"></a>

**图 40　KV 页的立即可用容量与回收后可用容量**

假设一个页池有 1000 页，以下四类互不重叠。为单独说明[两项容量](#kv-page-capacity)，本例假设没有其他预留或并发占用变化。

```mermaid
flowchart TD
    Pool["本卡单个 KV 页池<br/>共 1000 页"] --> Busy["运行中请求占用<br/>600 页"]
    Pool --> Pending["尚未完成回收<br/>50 页"]
    Pool --> Free["完全空闲<br/>150 页"]
    Pool --> Cache["可安全淘汰并回收的前缀缓存<br/>200 页"]
    Busy --> Excluded["两项容量均不计入<br/>650 页"]
    Pending --> Excluded
    Free --> Now["立即可用容量<br/>150 页"]
    Now --> Potential["回收后可用容量<br/>150 + 200 = 350 页"]
    Cache --> Potential
    style Excluded fill:#f0f0f0,stroke:#888,color:#333
    style Now fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Potential fill:#fff1d6,stroke:#a96818,color:#603b09
```

若新请求本轮需要 180 页，当前还差 30 页。假设选取 30 个缓存页进行回收，且能观察到回收中的状态。

| 时点 | 空闲页 | 可安全回收的缓存页 | 回收中 | 立即可用容量 | 回收后可用容量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 选取前 | 150 | 200 | 50 | 150 | 350 |
| 30 页正在回收 | 150 | 170 | 80 | 150 | 320 |
| 这 30 页确认归还 | 180 | 170 | 50 | 180 | 350 |

只有最后一行的立即可用容量足以满足本轮需求。示例只说明容量变化，实际淘汰条件和回收量按[第 8.6.2 节](#kv-demand-eviction)确定。

<a id="kv-prefix-budget"></a>

#### 8.5.4 前缀命中与回载预算

**以下规则适用于 WeaveInfer 进程后端的所有模型。** 调度器按实际可恢复的前缀核算本轮计算量，各 GPU Worker 按本卡各层 K、V 页池核算新增物理页。相同长度的前缀在不同卡上可以有不同的回载需求，见[图 41](#fig-kv-prefix-budget)。

| 场景 | 本轮预算与资源处理 |
| --- | --- |
| [本卡 GPU 已有可直接复用的完整前缀页](../../project/TODO.md#tp-04l18a) | 请求取得已有页的只读使用权，缓存管理器增加引用计数。共享页不重复申请，也不作为可写尾页。后续 Token 按[追加需求](#kv-page-demand)另计 |
| [前缀需要从 CPU 或磁盘回载](../../project/TODO.md#tp-04l18b) | 只把回载另外需要申请的 GPU 目标页计入本轮新增需求，每个目标页计一次。已完整复用且无需重算的前缀不占[计算 Token 预算](#round-token-counting) |
| [请求引用了可回收的缓存页](../../project/TODO.md#tp-04l18c) | 取得引用时立即将对应物理页从[可回收页数](#kv-page-capacity)中移除，禁止淘汰。多个请求引用同一页只扣一次。最后一个请求解除引用后，仍须按[安全回收条件](#prefix-cache-ownership)重新判断 |
| [缓存失效或恢复失败](../../project/TODO.md#tp-04l18d) | 按[恢复规则](#model-cache-restore)安全解除本次新增的引用，清理本次恢复产生的私有状态。回退到更短的有效前缀，无可用前缀则从头计算。调度器按新的恢复位置和本轮分块重新核算 KV 页与 Token 预算，再判断准入 |

**职责划分**　沿用[缓存管理职责](#model-cache-roles)和[最小必要同步原则](#minimal-sync)。各卡独立管理本卡物理页，跨卡只协调共同恢复位置等必要依赖。

| 模块 | 职责 |
| --- | --- |
| C++ 公共请求调度器 | 资源预算管理根据实际复用长度、本轮追加量和各页池的可用容量核算 Token 与 KV 页预算。[请求准入管理和批次调度管理共用核算结果](#scheduler-shared-budget) |
| GPU Worker 的公共缓存管理器 | 管理本卡 KV 页及引用，执行回载，更新可回收容量并报告本卡页需求 |
| 模型执行器 | 校验模型特有状态能否完整恢复。Qwen3.5 需核对 KV、卷积历史和递归状态对应同一前缀位置 |
| 同一 TP 组的 GPU Worker | 按[缓存一致性规则](#model-cache-consistency)自行协商最大共同恢复位置，各自在本卡恢复并校验 |
| C++ 推理协调器 | 核对各卡的实际恢复长度和结果，将确认的复用长度与各卡资源需求反馈给调度器 |

<a id="fig-kv-prefix-budget"></a>

**图 41　前缀缓存命中后的 GPU 页预算**

按[第 8.5.4 节](#kv-prefix-budget)比较同一请求的两种缓存位置。输入 6144 个 Token，可完整恢复前 4096 个，本轮安排计算剩余 2048 个。以下只看本卡一个页池，每页 128 个 Token，无可写尾页余量。

```mermaid
flowchart TD
    Prefix["可恢复前缀 4096 个 Token<br/>对应 32 个完整 KV 页"] --> Local["本卡 KV 页池已有 32 页<br/>可直接用于推理"]
    Prefix --> Remote["前缀仅在 CPU 或磁盘<br/>需回载全部 32 页"]
    Local --> Share["取得 32 页只读使用权<br/>增加引用，新增 0 页"]
    Remote --> Load["为回载申请 GPU 目标页<br/>新增 32 页"]
    Share --> A["追加 2048 个 Token 需 16 页<br/>本轮共新增 16 页"]
    Load --> B["追加 2048 个 Token 需 16 页<br/>本轮共新增 48 页"]
    style A fill:#e1f3ef,stroke:#28776a,color:#133e38
    style B fill:#fff1d6,stroke:#a96818,color:#603b09
```

两条路径都只扣 2048 个计算 Token。左侧的 32 页仍占用显存。若它们原先全部可回收，取得引用时可回收页数减少 32，空闲页数保持不变。调度器据此检查剩余容量能否满足追加的 16 页。

<a id="kv-page-shortage"></a>

### 8.6 KV 页不足时的处理顺序

先区分两类短缺。如果请求的最低需求已经超过副本上限，按[入队检查](#kv-rejection-timing)处理。如果只缺本轮可用页，先看当前任务能否缩小，再看哪些缓存可安全淘汰。仍然不足时，优先让其他能运行的请求继续。仅当运行集合整体无法推进并满足触发条件时，才评估抢占。

<a id="kv-prefill-shrink"></a>

#### 8.6.1 缩小 Prefill 分块

**WeaveInfer 进程后端的 C++ 公共请求调度器在 KV 页不足时，先尝试缩小本轮 Prefill 分块。** 所有模型共用这套规则，模型执行器提供各自的执行限制。见[图 42](#fig-kv-prefill-shrink)。

1. **优先保留缓存。** 如果原计划所需的新增页超过该请求[立即可用的页数](#kv-page-capacity)，先尝试缩小分块。只要缩小后可以执行，就不为凑足原块长而淘汰缓存。
2. **同时检查各项约束。** 沿用[动态分块](#dynamic-prefill)的候选块长，考虑剩余输入、本轮剩余 Token 预算、单块上限和模型执行限制。扣除该请求无权使用的[预留额度](#kv-growth-reservation)后，逐卡逐池核对 KV 页容量。
3. **选取最大的合法分块。** 在候选长度以内，选取所有相关页池均能容纳且满足执行限制的最大块长。可淘汰但尚未回收的缓存页不计入本次可用页数。见 [TP-04L19a](../../project/TODO.md#tp-04l19a)。
4. **按新块长重算两项预算。** 只扣本轮实际安排计算的 Token，按[独占尾页余量和追加量](#kv-page-demand)重算新增页数。恢复位置不变时，[前缀回载所需的目标页](#kv-prefix-budget)仍须完整计入一次。缩小分块不会释放已占用的页。见 [TP-04L19b](../../project/TODO.md#tp-04l19b)。
5. **区分 KV 页不足与 Token 预算不足。** 当其他条件满足，但可用页连[当前请求的最小合法分块或短尾块](#prefill-chunk-limits)也容纳不了时，才进入[缓存淘汰评估](#kv-demand-eviction)。若本轮 Token 预算本身已不足，沿用[延后规则](#dynamic-prefill)。见 [TP-04L19c](../../project/TODO.md#tp-04l19c)。
6. **仅对 Prefill 缩块。** 普通 Decode 按[本步追加量](#kv-page-allocation)判断是否需要新页。若需要且页不足，跳过缩块步骤。见 [TP-04L19d](../../project/TODO.md#tp-04l19d)。

<a id="fig-kv-prefill-shrink"></a>

**图 42　KV 页不足时优先缩小 Prefill 分块**

按[第 8.6.1 节](#kv-prefill-shrink)，假设本轮 Token 预算及其他执行条件均允许推进，但该请求可用的空闲页不足以执行原计划。

```mermaid
flowchart TD
    Short["本轮计划所需的新增 KV 页超过可用空闲页"] --> Prefill["Prefill<br/>在可用页数内寻找最大合法分块"]
    Short --> Decode["普通 Decode<br/>本步需要新页，跳过缩块"]
    Prefill -->|能容纳合法分块| Fit["按实际块长重算 KV 页和 Token 预算"]
    Fit --> Run["执行缩小后的分块<br/>保留已有前缀缓存"]
    Prefill -->|最小合法分块也放不下| Assess["进入缓存淘汰评估<br/>核对最小执行需求与可回收容量"]
    Decode --> Assess
    style Run fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Assess fill:#fff1d6,stroke:#a96818,color:#603b09
```

以一个限制块长的页池为例。每页 128 个 Token，剩余输入至少 2048 个 Token，单块上限 2048，本轮剩余预算 4096。该请求可用的空闲页有 8 页，另有 20 页缓存可安全淘汰。假设无可写尾页、无需回载，且允许执行 1024 个 Token。

| 本轮计划 | 计算 Token 数 | 需要新增的页 | 还缺的页 |
| --- | ---: | ---: | ---: |
| 原计划 | 2048 | 16 | 8 |
| 缩小分块后 | 1024 | 8 | 0 |

本轮扣减 1024 个 Token，剩余预算为 3072 个 Token，保留 20 页缓存。下一轮根据当时的可用资源重新确定块长。

<a id="kv-demand-eviction"></a>

#### 8.6.2 按需淘汰缓存

**WeaveInfer 进程后端按需淘汰缓存，目标是补足请求本轮继续执行所需的最小页数。** 全项目共用以下规则。C++ 公共请求调度器核对执行计划，各 GPU Worker 的公共缓存管理器沿用[已有淘汰机制](#model-cache-eviction)选择本卡缓存条目。

1. **按需触发。** 只有本轮其他执行条件满足、该请求可用的空闲页不足时，才评估淘汰。仅因 Token 预算不足或新请求没有并发名额，不触发淘汰。见 [TP-04L20](../../project/TODO.md#tp-04l20)。
2. **按执行阶段确定最低需求。** Prefill 先[缩小分块](#kv-prefill-shrink)，仍缺页时按最小合法分块计算。普通 Decode 直接按本步追加量计算。两者均先考虑独占尾页可写余量，再将本次[前缀回载](#kv-prefix-budget)另需的 GPU 目标页计入一次。
3. **只补最低需求的缺口。** 每个页池按下式计算目标，不为恢复原块长或额外储备空闲页而扩大淘汰范围。若只能按完整缓存条目淘汰，允许实际回收量超过目标，尽量减少额外淘汰。见 [TP-04L20a](../../project/TODO.md#tp-04l20a) 和[图 43](#fig-kv-demand-eviction)。
4. **保护仍需使用的页。** 按物理页去重，排除本次计划复用的前缀页、仍有请求持有的页、计算或传输仍在访问的页、回收中的页和状态未知的页。仅选择满足[安全回收条件](#kv-page-capacity)的缓存条目。见 [TP-04L20b](../../project/TODO.md#tp-04l20b)。
5. **避免无效淘汰。** 调度器根据已掌握的逐池容量检查本轮计划。若已知任一必需页池即使回收全部安全候选页仍无法满足最低需求，本轮不为该请求淘汰缓存，转入[延迟执行评估](#kv-delay)。见 [TP-04L20c](../../project/TODO.md#tp-04l20c)。
6. **确认归还后再分配。** 只有缓存条目已淘汰、引用已解除、设备访问已结束且页面已归入空闲池，才能重新分配。执行前按[更新后的可用容量](#kv-page-capacity)复核预算，回收中的页不得提前计入。见 [TP-04L17c](../../project/TODO.md#tp-04l17c)。
7. **各卡独立回收。** 各 Worker 分别核算本卡各层 K、V 页池的缺口，仅在有缺口的池中按需回收。遵守[最小必要同步原则](#minimal-sync)，不为淘汰额外设置全组同步屏障。见 [TP-04L20d](../../project/TODO.md#tp-04l20d)。

```text
目标回收页数 = max(0, 本轮最小合法执行所需新增页数 − 当前可供该请求使用的空闲页数)
```

两项容量均按[逻辑预留规则](#kv-growth-reservation)扣除该请求无权使用的额度。只将[立即可用容量](#kv-page-capacity)用于计算缺口，回收后可用容量用于判断缺口能否补足。

<a id="fig-kv-demand-eviction"></a>

**图 43　按最小执行需求回收 KV 页**

按[第 8.6.2 节](#kv-demand-eviction)，假设某个页池的原计划需要新增 16 页，最小合法分块需要新增 4 页。当前有 3 个空闲页可用，另有 20 个缓存页可安全回收。若能单独回收 1 页，就只回收 1 页。确认归还后可分配 4 页，保留其余 19 个缓存页。

```mermaid
flowchart TD
    Need["Prefill 最小合法分块<br/>或普通 Decode 本步的新增页需求"] --> Count["计入必要回载页，逐池计算缺口"]
    Count -->|没有缺口| Ready["复核预算，满足条件后分配并执行"]
    Count -->|仍有缺口| Check["核对各必需页池的回收后可用容量"]
    Check -->|至少一池仍不足| Skip["本轮不为该请求淘汰缓存<br/>转入后续调度评估"]
    Check -->|可补足| Evict["有缺口的 Worker 按本卡缺口淘汰缓存"]
    Evict --> Confirm["确认安全归还，更新空闲页数"]
    Confirm --> Ready
    style Skip fill:#fff1d6,stroke:#a96818,color:#603b09
    style Ready fill:#e1f3ef,stroke:#28776a,color:#133e38
```

TP4 示例取各卡对应的一个页池，假设有缺口的池都能安全补足，其他池也满足需求。

| GPU Worker | 最低新增需求 | 可用空闲页 | 目标回收页数 |
| --- | ---: | ---: | ---: |
| Worker 0 | 4 | 8 | 0 |
| Worker 1 | 4 | 3 | 1 |
| Worker 2 | 4 | 10 | 0 |
| Worker 3 | 4 | 2 | 2 |

Worker 1 和 Worker 3 分别处理本卡的缺口。Worker 0 和 Worker 2 无需淘汰缓存，可继续执行已满足依赖的独立任务。

<a id="kv-delay"></a>

#### 8.6.3 延迟执行与重新调度

<a id="kv-new-request-delay"></a>

##### 新请求延迟执行

**WeaveInfer 进程后端的新请求因 KV 页暂时不足而无法准入时，继续留在原等待队列。** 各模型共用现有的[请求队列](#request-queues)和请求生命周期管理框架，不新增延迟队列或请求状态。

| 调度器检查项 | 新请求延后期间的规则 |
| --- | --- |
| 请求状态 | 主状态保持 `WAITING`，不进入运行集合。[执行阶段](#phase-validity)不适用，显示「—」。见 [TP-04L21a](../../project/TODO.md#tp-04l21a) |
| 排队顺序与等待时间 | 保留原排队顺序，按原入队时间累计等待时长。跳过本轮不移到队尾，也不重新计时 |
| 并发与资源预算 | 不占用[并发名额](#max-batch)，不扣减本轮计算 Token 预算，不提前分配 KV 物理页。见 [TP-04L21b](../../project/TODO.md#tp-04l21b) |
| 后续请求 | 沿用[有限跳过](#head-of-line)，在搜索上限内逐个检查后续请求，只准入满足条件的请求 |
| 等待保护 | 等待达到阈值后按[既有规则](#request-starvation)参与保护对象选择。被选中后可[逻辑预留](#kv-growth-reservation)准入额度，仍不提前绑定物理页 |

例如[图 29](#fig-head-of-line)中，A、B、C 分别至少需要 8、2、2 页。副本可容纳 A，但本轮只有 4 个可用空闲页，没有可安全回收的缓存页。若 A 尚未获得等待保护，搜索范围覆盖 B、C，其他条件也满足，则 B、C 可各用 2 页，A 仍在队首。A 获得保护后的额度处理见[图 30](#fig-request-starvation)。

<a id="kv-running-delay"></a>

##### 运行集合中请求的暂缓调度

**WeaveInfer 进程后端的 C++ 公共请求调度器对[尚未准入的新请求](#kv-new-request-delay)和已在运行集合中的请求复用同一套暂缓调度逻辑。** 若按前述缩块和淘汰规则处理后，KV 页仍暂时不足，调度器在构建本轮计算批次时跳过该请求。已提交的 GPU 计算继续正常完成。

1. **保持主状态和所属集合。** 新请求保持 `WAITING`，留在原等待队列。已准入请求保持 `RUNNING`，留在运行集合并继续占用[并发名额](#fig-max-batch)，无需重新参与 FCFS 排队。仅[正式抢占](#request-preemption)才使运行中请求退回等待队列。见 [TP-04L21c](../../project/TODO.md#tp-04l21c)。
2. **保持执行阶段和已有资源。** 新请求的[执行阶段](#phase-validity)仍不适用。已准入请求保留原有的 `NONE`、`PREFILL` 或 `DECODE`，保留继续推理所需的 KV 页使用权、模型特有状态、Token 序列、计算进度和采样状态。临时计算工作区按[工作区复用规则](#model-workspace)管理。见 [TP-04L21d](../../project/TODO.md#tp-04l21d)。
3. **跳过本轮计算。** 两类请求均不加入本轮计算批次，不扣减[本轮计算 Token 预算](#round-token-counting)，也不因这次跳过而推进计算进度。
4. **继续调度其他请求。** 其他满足执行条件的请求仍可入选，等待队列继续遵循[有限跳过](#head-of-line)和[等待保护](#request-starvation)。见[图 27](#fig-request-queues)和 [TP-04L21e](../../project/TODO.md#tp-04l21e)。
5. **复用现有状态与队列。** 用本轮批次的选择结果表示暂缓调度，不新增请求状态或专用等待队列。

例如普通 Decode 中，A、B 的尾页都还有可写空间，C 的尾页已满且暂时拿不到新页。本轮只安排 A、B 各计算 1 个 Token。三个请求仍占用 3 个并发名额，本轮只扣 2 个计算 Token。C 保持 `DECODE`，资源满足后可直接从原进度继续。

<a id="kv-reschedule"></a>

##### 重新调度时机

**WeaveInfer 进程后端的 C++ 公共请求调度器在正常调度期间逐轮复查，空闲时等待事件唤醒。** 每个推理副本独立执行，见[图 44](#fig-kv-reschedule)。

| 时机 | 调度器的处理 |
| --- | --- |
| [正常调度](../../project/TODO.md#tp-04l21f) | 每轮构建计算批次时，根据最新资源和本轮预算复查暂缓请求。等待队列仍按既定顺序和[有限跳过范围](#head-of-line)检查，运行集合中的请求可直接参与本轮选择 |
| [没有可执行任务](../../project/TODO.md#tp-04l21g) | 副本空闲时等待事件，避免 CPU 反复扫描。若运行集合非空且所有请求均因缺页无法推进，先[检查是否有任务能释放所需资源](#kv-progress) |
| [新请求、取消、计算完成或资源归还](../../project/TODO.md#tp-04l21h) | 通知调度器重新评估。按[生命周期规则](#stop-coordination)处理取消，计算完成时更新执行进度，只有[已确认归还的页](#kv-page-capacity)才重新计入空闲容量 |
| [请求时限到达](../../project/TODO.md#tp-04l21i1) | 即使没有通信事件也要处理超时，由[生命周期管理模块](#stop-coordination)裁决该请求的结束原因，其他请求继续调度 |
| [等待保护计时到期](../../project/TODO.md#tp-04l21i) | 即使没有新请求或资源归还，也唤醒空闲调度器，按[第 8.2.5 节](#request-starvation)更新保护候选资格、选择保护对象并核对逻辑预留 |

**重新调度决定何时复查，防饥饿机制决定谁获得等待保护。** 例如[图 30](#fig-request-starvation)中的 A 需要 8 页。计时到期时若只有 4 页，A 即使获选保护也仍在等待。资源归还后再次评估，满足全部准入条件时才能执行。

<a id="scheduler-wakeup"></a>

**每个副本独立使用 C++ 条件变量（`std::condition_variable`），结合事件通知和定时唤醒。** 只有[线程 2（调度与控制）](#coordinator-threads)在此条件变量上等待。两个通信线程仍可收发消息，GPU Worker 继续执行在途任务，无需新增跨卡同步屏障。

1. **先记录事件，再通知。** 线程 1 转交新请求和取消事件，线程 3 转交计算完成和资源归还确认。两者在同一把互斥锁保护下写入本副本的待处理事件，释放锁后通知线程 2。事件记录只用于线程间交接，推理排队仍由[本副本唯一的等待队列](#entry-queue-boundary)管理。
2. **等待前再次检查。** 没有可执行任务且允许等待时，线程 2 持同一把锁检查待处理事件和到期事项。若已有事件或计时已到，取出后解锁处理。否则通过条件变量原子地释放锁并进入等待。这样即使通知早于等待，线程 2 仍能看到已记录的事件。组批和下发计划时不持有这把锁。
3. **只等到最近的期限。** 从请求时限、[等待保护](#request-starvation)触发时间和[资源归还等待上限](#kv-progress)中选取最近的有效截止时间。没有期限时等待事件通知。新事件可提前唤醒线程，处理后重新计算截止时间。无关通知不能推迟原有期限。
4. **唤醒后复查。** 线程 2 重新持锁检查等待条件。若没有待处理事件且未到期，继续等待。否则处理事件和到期事项，按最新进度、可用资源和预算决定本轮能否执行。等待超时不能代替资源归还确认。

<a id="fig-kv-reschedule"></a>

**图 44　逐轮复查与空闲唤醒**

按[第 8.6.3 节](#kv-reschedule)，正常调度和事件唤醒共用同一套复查逻辑。唤醒后仍须检查执行条件。

```mermaid
flowchart TD
    Round["线程 2 处理待办事件和到期事项"] --> Check["按最新资源和预算复查<br/>沿用排队顺序与等待保护规则"]
    Check -->|有可执行任务| Plan["构建并提交本轮计算批次"]
    Plan -->|下一轮| Round
    Check -->|副本空闲| Ready{"持锁检查<br/>有事件或已到期？"}
    Check -->|运行中请求全部缺页| Blocked["按图 45 检查能否恢复执行"]
    Blocked -->|可限时等待归还| Ready
    Ready -->|是| Round
    Ready -->|否| Idle["线程 2 在条件变量上等待<br/>有期限时只等到最近的截止时间"]
    Idle -->|事件通知、计时到期或虚假唤醒| Ready
    style Check fill:#e5efff,stroke:#4172ae,color:#173a65
    style Idle fill:#fff1d6,stroke:#a96818,color:#603b09
    style Plan fill:#e1f3ef,stroke:#28776a,color:#133e38
```

<a id="kv-progress"></a>

##### 所有运行中请求均无法推进时的处理

**WeaveInfer 进程后端在所有运行中请求均因 KV 页不足而无法推进时，先判断等待能否让至少一个请求继续执行。** 没有请求时沿用[空闲唤醒规则](#kv-reschedule)。有请求可以计算时，继续调度这些请求。见[图 45](#fig-kv-progress)。

1. **按副本判断。** 每个副本的 C++ 公共请求调度器根据运行集合和各 Worker 已上报的页池容量，检查是否有请求能执行最小合法 Prefill 分块或下一步 Decode。只要一个请求能推进，就无需等待所有请求的资源同时满足。见 [TP-04L21j](../../project/TODO.md#tp-04l21j)。
2. **优先限时等待资源归还。** 如果已提交的任务完成或正在进行的回收能够补足至少一个请求在相关页池中的缺口，优先等待相应的完成或归还事件，并设置超时保护。收到事件后复核实际容量，只有[确认归还的页](#kv-page-capacity)才能重新分配。见 [TP-04L21k](../../project/TODO.md#tp-04l21k)。
3. **等待期间继续处理事件。** 新请求到达、取消、请求超时、等待保护计时到期及资源变化仍按[重新调度规则](#kv-reschedule)处理。满足条件的独立任务可以继续执行。见 [TP-04L21l](../../project/TODO.md#tp-04l21l)。
4. **必要时评估抢占。** 正常归还和[安全淘汰缓存](#kv-demand-eviction)能补足缺口时，确认回收结果后重新调度。两者都无法让任何请求继续时，进入[抢占评估](#preemption-policy)。评估本身不改变请求状态或释放资源，只有正式抢占才触发[重新排队](#request-preemption)。见 [TP-04L21m](../../project/TODO.md#tp-04l21m)。
5. **避免无限等待和空转。** 没有能补足缺口的归还来源时，不得仅等待未来的新请求或取消事件来解除阻塞。等待超时后复核受限页池和在途任务，不能反复等待同一项无进展的操作。超时本身不能证明资源已归还，结果无法确认时按[资源状态未知规则](#resource-state-unknown)处理。
6. **抢占也无法恢复执行时检查原因。** 核对请求最低需求是否超过[副本最大可用容量](#request-starvation)，并排查页池、Worker 或通信异常。暂时缺页不能直接判定为超出容量。见 [TP-04L21n](../../project/TODO.md#tp-04l21n)。
7. **不额外设置全局同步屏障。** 调度器只等待与缺口有关的 Worker 和资源确认。各卡继续独立回收资源和处理已满足依赖的任务，遵循[最小必要同步原则](#minimal-sync)。见 [TP-04AC](../../project/TODO.md#tp-04ac)。

本项确定进入抢占评估的条件。等待超时的具体时长尚未指定。何时正式抢占见[第 8.6.4 节](#kv-preemption-trigger)。

<a id="fig-kv-progress"></a>

**图 45　所有运行中请求均因缺页无法推进时的处理**

按[第 8.6.3 节](#kv-progress)，判断等待是否有用时，检查任务完成后能否在缺页的卡和页池中归还足够的页。其他池有空闲页不能抵扣本池的缺口。

```mermaid
flowchart TD
    Start["运行集合非空<br/>所有请求均因缺页无法推进"] --> Pending["检查在途任务和正在归还的页"]
    Pending -->|预计能补足至少一个请求的缺口| Wait["限时等待相关事件<br/>继续处理新请求、取消和超时"]
    Wait -->|收到事件或等待超时| Check["复核执行条件和实际可用页<br/>隔离结果未知的资源"]
    Check -->|已有任务可执行| Schedule["重新调度，见图 44"]
    Check -->|仍有归还来源且未超时| Pending
    Check -->|仍缺页且等待超时或无法补足| Cache["检查能安全回收的缓存"]
    Pending -->|没有足够的归还来源| Cache
    Cache -->|能补足| Evict["按需淘汰并确认归还"]
    Evict --> Schedule
    Cache -->|仍不能补足| Assess["评估抢占能否安全恢复执行<br/>见图 46"]
    Assess -->|可行且决定正式抢占| Release["按抢占规则处理<br/>安全回收并确认归还"]
    Release --> Schedule
    Assess -->|无法恢复执行| Diagnose["核对副本容量限制<br/>排查资源或进程异常"]
    style Schedule fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Wait fill:#fff1d6,stroke:#a96818,color:#603b09
    style Assess fill:#e5efff,stroke:#4172ae,color:#173a65
```

例如，某个 1000 页的页池中，A、B、C、D 各持有 300、300、200、200 个独占页，四个请求下一步 Decode 都需新增 1 页。当前没有可回收缓存，也没有能归还页面的在途任务。调度器应直接评估抢占，不能让四个请求互相等待。

假设评估后正式抢占 D，D 退回等待队列。若其 200 页全部确认归还且其他条件满足，A、B、C 各取 1 页即可继续解码。[图 47](#fig-kv-preemption-selection)说明默认 FCFS 模式下为什么优先抢占 D。

<a id="kv-preemption"></a>

#### 8.6.4 请求抢占

<a id="kv-preemption-trigger"></a>

##### 正式抢占的触发条件

**WeaveInfer 进程后端采用按需触发的被动抢占策略。** 各推理副本的 C++ 公共请求调度器独立决策，所有模型共用同一套规则。只要本副本还有运行中的请求能够推进，就继续调度，缺页的请求按[暂缓调度规则](#kv-running-delay)处理。

调度器仅在以下五个条件同时满足时正式抢占，见[图 46](#fig-kv-preemption-trigger)。

1. **运行集合非空。** 仅有等待请求时，没有可抢占的运行中请求。
2. **所有运行中请求均因 KV 页不足而无法推进。** 逐请求检查最小合法 Prefill 分块或下一步 Decode 所需的新增页。仅因本轮 Token 预算耗尽或并发名额已满，不触发抢占。
3. **常规手段无法恢复执行。** 对 Prefill 请求先尝试[缩小分块](#kv-prefill-shrink)。若[正常归还](#kv-progress)和[安全淘汰缓存](#kv-demand-eviction)仍无法让任何请求继续执行，才进入抢占评估。没有足够的归还来源时，跳过等待，直接检查可淘汰缓存。
4. **抢占能让至少一个其他运行中请求继续执行。** 按受限卡和页池核算预计可归还的物理页，逐一核对保留在运行集合中的请求。至少一个请求所需的所有页池都能补足缺口，抢占才有效。预计归还量须排除仍被其他请求引用的共享页。见 [TP-04X2](../../project/TODO.md#tp-04x2)。
5. **被抢占的请求能够安全暂停并在以后恢复。** 能够停止提交新计算，保留[重算所需的请求历史和采样进度](#preemption-resume)，并在相关访问结束后安全回收资源。即使原前缀已被淘汰，也能从头重建推理状态。见 [TP-04X2a](../../project/TODO.md#tp-04x2a)。

不设置固定的显存使用率阈值。新请求到达、排队或暂时无法准入均不触发抢占。即使启用[优先级调度](#request-priority)，高优先级请求到达时默认也只能按准入规则排队。见 [TP-04X2b](../../project/TODO.md#tp-04x2b)。

[进入评估](#kv-progress)时保持请求状态和资源不变。正式抢占后，[请求生命周期管理模块](#request-preemption)将主状态从 `RUNNING` 改为 `WAITING`，调度器将请求移出运行集合，按[原序号和当前调度策略](#preemption-requeue)排回原副本的等待队列。各 Worker 独立回收本卡资源，只有[确认归还](#kv-page-capacity)的页才能重新分配。若没有安全且有效的抢占方案，检查副本容量及资源、Worker 或通信异常。

<a id="fig-kv-preemption-trigger"></a>

**图 46　从抢占评估到正式抢占**

[图 45](#fig-kv-progress)说明何时进入评估。下图说明调度器在[正式抢占前](#kv-preemption-trigger)如何复核本副本的执行条件。

```mermaid
flowchart TD
    Check{"运行集合非空且所有运行中请求<br/>仍因 KV 页不足而无法推进？"}
    Check -->|否| Normal["不抢占，按当前条件重新调度"]
    Check -->|是| Regular{"缩小 Prefill 分块、正常归还或安全淘汰<br/>能让任一请求继续执行？"}
    Regular -->|能| Normal
    Regular -->|不能| Safe{"有可安全暂停并在以后恢复的请求？"}
    Safe -->|否| Diagnose["不抢占，核对副本容量和异常"]
    Safe -->|是| Select["按图 47 排序，按图 48 评估抢占数量"]
    Select --> Gain{"有方案能让至少一个<br/>剩余请求继续执行？"}
    Gain -->|否| Diagnose
    Gain -->|是| Decide["正式抢占<br/>被抢占的请求退回等待队列"]
    Decide --> Release["各卡独立回收资源<br/>确认归还后才能复用"]
    Release --> Run["复核可用容量，继续调度"]
    style Normal fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Decide fill:#fff1d6,stroke:#a96818,color:#603b09
```

沿用图 45 的例子。若 D 能安全暂停并恢复，且预计归还的 200 页足以让 A、B、C 继续解码，抢占 D 就具备执行条件。再看另一种情况。若副本中只有一个运行中请求且缺页，移出它也无法让其他运行中请求继续执行。即使等待队列中有更高优先级的请求，也不触发这次抢占。

<a id="kv-preemption-selection"></a>

##### 抢占对象的选择

**WeaveInfer 进程后端由各副本的 C++ 公共请求调度器先筛选候选请求，再按当前调度策略确定抢占顺序。** 所有模型共用这套规则，见[图 47](#fig-kv-preemption-selection)。

**候选范围。** 仅考虑本副本运行集合中能够安全暂停、后续能够恢复，且归还的 KV 页有助于补足当前受限页池缺口的请求。无法满足这些条件的请求不参与排序。最终方案仍须满足[正式抢占条件](#kv-preemption-trigger)，能让至少一个留在运行集合中的请求继续执行。见 [TP-04X3](../../project/TODO.md#tp-04x3)。

| 调度模式 | 优先抢占的候选请求 | 项目待办 |
| --- | --- | --- |
| 默认 [FCFS](#default-scheduling-policy) | 最晚进入运行集合的请求。按实际准入顺序比较，即使等待队列曾跳过某个请求，也以进入运行集合的先后为准 | [TP-04X3a](../../project/TODO.md#tp-04x3a) |
| [优先级模式](#request-priority) | 优先级最低的请求，即 `priority` 数值最大的请求 | [TP-04X3b](../../project/TODO.md#tp-04x3b) |
| 优先级模式下最低优先级相同 | 在这些同优先级候选中，优先抢占最晚进入运行集合的请求 | [TP-04X3c](../../project/TODO.md#tp-04x3c) |

新请求到达时，即使优先级更高，也不会因此触发抢占。调度器沿用上述顺序，根据[实际缺口确定抢占数量](#kv-preemption-count)。

<a id="fig-kv-preemption-selection"></a>

**图 47　FCFS 与优先级模式下的抢占对象**

沿用[图 45](#fig-kv-progress)的 1000 页示例。假设 A、B、C、D 依次进入运行集合，四个请求都符合[候选条件](#kv-preemption-selection)。表中的优先级仅用于优先级模式。

| 请求 | 准入顺序 | 优先级数值 | 独占 KV 页 |
| --- | ---: | ---: | ---: |
| A | 1 | 0 | 300 |
| B | 2 | 0 | 300 |
| C | 3 | 5 | 200 |
| D | 4 | 0 | 200 |

```mermaid
flowchart TD
    Eligible["本副本已进入抢占评估<br/>候选请求为 A、B、C、D"] --> Policy{"当前调度模式"}
    Policy -->|FCFS| Latest["按准入顺序从晚到早比较<br/>D、C、B、A"]
    Latest --> DChosen["优先抢占 D"]
    Policy -->|优先级| Lowest["C 的优先级数值最大，为 5<br/>其余请求均为 0"]
    Lowest --> CChosen["优先抢占 C"]
    style DChosen fill:#e1f3ef,stroke:#28776a,color:#133e38
    style CChosen fill:#e5efff,stroke:#4172ae,color:#173a65
```

若将 D 的优先级数值改为 5，C 和 D 就同为最低优先级。此时 D 晚于 C 进入运行集合，优先级模式也优先抢占 D。

<a id="kv-preemption-count"></a>

##### 抢占数量

**WeaveInfer 进程后端按 KV 页缺口动态确定抢占数量。** 每个副本的 C++ 公共请求调度器按既定顺序逐个评估候选请求。一旦预计能让至少一个剩余请求继续执行，就停止增加抢占对象。见[图 48](#fig-kv-preemption-count)。

1. **不设固定数量。** 每次根据当前运行集合、各请求的最低执行需求和可用页数重新评估。见 [TP-04X4](../../project/TODO.md#tp-04x4)。
2. **按顺序加入方案。** 每次将[候选顺序](#kv-preemption-selection)中的下一个请求加入拟抢占名单。评估期间不改变请求状态，也不释放资源。
3. **逐卡、逐池核算。** 根据整个名单估算各页池能归还的物理页数。同一物理页只计一次。若名单外的请求或缓存仍持有引用，或无法确认页面能安全归还，则不计入。见 [TP-04X4a](../../project/TODO.md#tp-04x4a)。
4. **首次满足条件就停止。** 每加入一个候选，就重新检查名单外各运行中请求的缺口。只要同一个请求在所有必需页池中的缺口都能补足，可以执行最小合法 Prefill 分块或下一步 Decode，就确定本次名单。无需让所有剩余请求同时恢复。见 [TP-04X4b](../../project/TODO.md#tp-04x4b)。
5. **先评估，后执行。** 仅对满足[正式抢占条件](#kv-preemption-trigger)的完整方案执行抢占。由[请求生命周期管理模块](#request-preemption)将名单中的请求移回等待队列。
6. **至少保留一个运行中请求。** 若仍无法恢复执行，且已用尽候选或再选一个就会清空运行集合，则放弃整个方案。保留原有请求和资源，按[无法推进时的处理规则](#kv-progress)排查容量限制及异常。见 [TP-04X4c](../../project/TODO.md#tp-04x4c)。
7. **确认归还后再分配。** 预计回收量仅用于选择方案。各 Worker 独立回收本卡资源，调度器根据[已确认归还的页](#kv-page-capacity)复核实际容量，再安排计算。见 [TP-04X4d](../../project/TODO.md#tp-04x4d)。

<a id="fig-kv-preemption-count"></a>

**图 48　按 KV 页缺口确定抢占数量**

按[第 8.6.4 节](#kv-preemption-count)，调度器只在方案确定后执行抢占。图中的循环只更新拟抢占名单和预计可回收页数。

```mermaid
flowchart TD
    Start["按图 47 排列候选请求<br/>拟抢占名单初始为空"] --> More{"还有候选，且加入后<br/>运行集合至少保留一个请求？"}
    More -->|否| Stop["放弃整个方案，不执行抢占<br/>核对副本容量和异常"]
    More -->|是| Add["按顺序将下一候选加入名单"]
    Add --> Pages["逐卡、逐池估算归还量<br/>共享物理页去重"]
    Pages --> Ready{"名单外是否有一个运行中请求<br/>能补足所有必需页池的缺口？"}
    Ready -->|否| More
    Ready -->|是| Commit["停止增加候选<br/>按完整名单正式抢占"]
    Commit --> Release["各卡独立回收，确认归还后<br/>复核实际可用页并重新调度"]
    style Stop fill:#fff1d6,stroke:#a96818,color:#603b09
    style Commit fill:#e1f3ef,stroke:#28776a,color:#133e38
```

假设本次只有一个页池缺页。A、B、C、D 依次准入，分别可归还 300、200、8、4 个独占页。默认 FCFS 下候选顺序为 D、C、B、A。假设其他执行条件都满足。

| 剩余请求的 KV 页缺口 | 先评估 D | 再评估 D 和 C | 最终抢占名单 |
| --- | --- | --- | --- |
| 至少一个剩余请求缺 1 页 | 预计归还 4 页，已足够 | 无需继续评估 | D，共 1 个请求 |
| 剩余请求执行最小合法 Prefill 分块各缺 10 页 | 预计归还 4 页，仍不足 | 预计共归还 4 + 8 = 12 页，已足够 | D、C，共 2 个请求 |

第二种场景中，12 页足够让 A 或 B 中的一个请求继续执行，调度器到此停止。即使 A、B 同时执行需要 20 页，也不再把 B 加入名单。

<a id="kv-shortage-next"></a>

### 8.7 入队前的容量检查与请求拒绝

沿用[提前拒绝原则](#request-starvation)。只有确定请求的最低需求超过副本最大可用容量时，才因容量不足提前拒绝。当前空闲页不足时，可以等待资源归还。见 [TP-04L9e](../../project/TODO.md#tp-04l9e)。

<a id="kv-minimum-pages"></a>

#### 8.7.1 请求的最低 KV 页需求

**WeaveInfer 进程后端以完成全部 Prefill 并获得首个输出 Token 所需的最低同时驻留 KV 页数，作为请求拒绝检查的需求依据。** 各副本的 C++ 公共请求调度器根据 Worker 报告的需求逐池检查。通过这项检查后，准入仍须满足本轮预算，实际按[逐轮分配规则](#kv-page-allocation)取得页面。该检查不保证请求能生成到指定的最大长度。

对于普通全注意力，若完整历史 KV 必须常驻 GPU，每个相关页池按下式计算。见[图 49](#fig-kv-minimum-pages)。

```text
最低驻留页数 = 向上取整(完整输入 Token 数 / 该页池每页可容纳的 Token 数)
```

| 核算对象 | 已确认规则 | 项目待办 |
| --- | --- | --- |
| 最大生成长度 | 不将最大生成量全部计入最低 KV 页需求。后续 Decode 按实际追加量取页 | [TP-04L22a](../../project/TODO.md#tp-04l22a) |
| 分块 Prefill | 计算完成整个输入所需的驻留峰值。分块大小影响[本轮新增页数](#kv-page-demand)，完整历史常驻时不会降低该峰值 | [TP-04L22b](../../project/TODO.md#tp-04l22b) |
| 前缀缓存 | 已驻留且可直接复用的[共享前缀页](#kv-prefix-budget)计入驻留需求，按物理页去重，不重复申请 | [TP-04L22c](../../project/TODO.md#tp-04l22c) |
| 滑动窗口或分层计算 | 仅在实际执行路径支持时，按其完成 Prefill 所需的最低同时驻留量计算。若 CPU 或磁盘缓存仍需完整回载，回载后的页仍计入 GPU 驻留需求 | [TP-04L22d](../../project/TODO.md#tp-04l22d) |
| 多卡与各层页池 | 各 GPU Worker 分别核算本卡各层 K、V 页池的需求。不同卡或不同页池的空闲页不能相互抵扣 | [TP-04L22e](../../project/TODO.md#tp-04l22e) |
| 模型特有状态 | Qwen3.5 全注意力层按 KV 页核算，线性注意力层的卷积历史和递归状态按[模型特有资源](#model-resource-allocation)单独核算 | [TP-04L22f](../../project/TODO.md#tp-04l22f) |
| 上下文长度 | 独立检查模型和执行入口的长度限制。即使 KV 页足够，也不能跳过长度校验 | [TP-04L22g](../../project/TODO.md#tp-04l22g) |

<a id="fig-kv-minimum-pages"></a>

**图 49　分块 Prefill 的最低 KV 页需求**

按[第 8.7.1 节](#kv-minimum-pages)，假设输入 8192 个 Token，每块 2048 个 Token，每页 128 个 Token，未命中前缀缓存。以下展示一个完整历史 KV 常驻 GPU 的全注意力页池。示例假设上下文长度允许该请求，当前 Qwen3 进程入口仍有独立的 [2048 Token 限制，见 qwen3_generation.cpp:23](../../src/distributed/qwen3_generation.cpp#L23)。

```mermaid
flowchart TD
    Input["输入 8192 个 Token<br/>每页 128 个 Token"] --> First["第一块 2048 个 Token<br/>新增 16 页，累计 16 页"]
    First --> Second["第二块 2048 个 Token<br/>新增 16 页，累计 32 页"]
    Second --> Third["第三块 2048 个 Token<br/>新增 16 页，累计 48 页"]
    Third --> Fourth["第四块 2048 个 Token<br/>新增 16 页，累计 64 页"]
    Fourth --> Sample["完成 Prefill，采样得到首个 Token<br/>最低驻留需求为 64 页"]
    Sample -->|仍需生成| Decode["Decode 按需追加 KV"]
    style Fourth fill:#fff1d6,stroke:#a96818,color:#603b09
    style Sample fill:#e1f3ef,stroke:#28776a,color:#133e38
```

本例每轮新增 16 页，完成 Prefill 需要同时驻留 64 页。若其中 4096 个输入 Token 已通过 GPU 前缀缓存复用，则已有 32 页，剩余输入共需新增 32 页，最低驻留需求仍为 64 页。

即使允许最多生成 32768 个 Token，也不按生成到上限时的 320 页做最低容量检查。普通自回归推理从最后一个输入位置的输出采样得到首个 Token。此时 64 页恰好写满，若继续解码，下一步写入该 Token 的 KV 时才需要第 65 页。

<a id="kv-maximum-pages"></a>

#### 8.7.2 副本最大可用 KV 页容量

**WeaveInfer 进程后端以当前模型、设备和部署配置下，单个请求在每个必需页池中最多能使用的页数作为容量上限。** 各副本独立维护这组上限。调度器将[最低驻留需求](#kv-minimum-pages)与对应上限比较，判断副本能否承载请求。

```text
每个页池的最大可用页数 = 实际初始化的页数 − 其中固定不可供请求使用的页数
```

1. **分开记录三种容量。** [立即可用容量和回收后可用容量](#kv-page-capacity)随请求和缓存占用变化。最大可用容量独立记录，不能直接用于本轮分配。见[图 50](#fig-kv-maximum-pages)和 [TP-04L23](../../project/TODO.md#tp-04l23)。
2. **固定不可用页只扣一次。** 若初始化时已排除固定保留页，直接使用扣除后的页数。CPU 或磁盘上的缓存不增加 GPU 页池上限。各卡按[启动时的缓存容量保障标准](#startup-cache-capacity)确定实际划给 KV 页池的容量。见 [TP-04L23a](../../project/TODO.md#tp-04l23a)。
3. **临时占用和逻辑预留不降低上限。** 运行中请求占用、可淘汰的前缀缓存、回收中的页，以及[增长和等待保护预留](#kv-growth-reservation)均不从上限中扣除。回收中的页须确认归还后才能复用。[状态未知](#resource-state-unknown)或故障涉及的页先隔离，不能据此认定请求永久超出容量。见 [TP-04L23b](../../project/TODO.md#tp-04l23b)。
4. **各卡独立上报。** 各 GPU Worker 在本卡模型加载和 KV 页池初始化后，按层分别计算 K、V 页池上限，上报给所在副本的 C++ 推理协调进程。见[图 51](#fig-kv-capacity-report)和 [TP-04L23c](../../project/TODO.md#tp-04l23c)。
5. **公共调度器逐池比较。** C++ 公共请求调度器保存各卡上报的容量，逐卡、逐层、逐池检查。不同页池之间不能抵扣。检查容量时直接使用已保存的有效上限，遵循[最小必要同步原则](#minimal-sync)，无需逐请求查询全部 Worker 或增加全局同步屏障。见 [TP-04L23d](../../project/TODO.md#tp-04l23d)。
6. **按容量变化更新。** 模型重新加载后按新页池重新建立记录。页池扩缩容或配置改变实际容量时，更新受影响的上限。普通请求分配、归还或缓存淘汰仅更新动态容量。见 [TP-04L23e](../../project/TODO.md#tp-04l23e)。
7. **等于上限时通过。** 所有必需页池的最低需求均小于或等于各自上限时，允许通过 KV 容量检查。任一必需页池的最低需求确定超过其上限时，才判定该副本无法承载。通过后仍须满足本轮准入条件及独立的上下文长度限制。见 [TP-04L23f](../../project/TODO.md#tp-04l23f)。

**TP4 示例。** 假设四张卡对应页池的上限依次为 1000、980、960、1000 页，其他必需页池均满足要求。仅当每页容纳的 Token 数及各卡的页需求相同时，才可用最小值 960 页表示这组页池的共同上限。每页 128 个 Token 时相当于 122880 个 Token 的 KV 存储空间。各卡均需 960 页时通过检查，均需 961 页时 Worker 2 的页池不足。若需求不同，则逐池比较。

<a id="fig-kv-maximum-pages"></a>

**图 50　同一页池的三种容量**

按[第 8.7.2 节](#kv-maximum-pages)，假设页池总页数包含 20 个固定不可用页，其余各类页面互不重叠。

```mermaid
flowchart TD
    Total["页池总计 1000 页"] --> Fixed["固定不可用 20 页"]
    Total --> Limit["最大可用容量<br/>1000 − 20 = 980 页"]
    Limit --> Active["运行中请求占用 600 页"]
    Limit --> Cache["可安全淘汰的前缀缓存 200 页"]
    Limit --> Free["立即可用容量<br/>空闲 180 页"]
    Cache --> After["回收后可用容量<br/>180 + 200 = 380 页"]
    Free --> After
    style Limit fill:#e1f3ef,stroke:#28776a,color:#133e38
    style After fill:#fff1d6,stroke:#a96818,color:#603b09
```

若一个请求在该池的最低驻留需求为 500 页，500 ≤ 980，能通过该池的容量上限检查。若本轮原计划新增 400 页，即使回收全部 200 个可淘汰页也只能提供 380 页。调度器仍须按[本轮缺页规则](#kv-page-shortage)处理，不能因此拒绝整个请求。

<a id="fig-kv-capacity-report"></a>

**图 51　KV 页容量上限的上报与使用**

```mermaid
flowchart TD
    Init["各 GPU Worker 独立初始化本卡 KV 页池"] --> Measure["逐层计算本卡 K、V 页池上限"]
    Change["模型重新加载或实际容量变化"] --> Measure
    Measure --> Report["Worker 上报本卡容量"]
    Report --> Save["C++ 公共请求调度器<br/>保存或更新本副本各页池上限"]
    Save --> Compare["逐卡逐池比较最低驻留需求与对应上限"]
    Request["请求的最低 KV 页需求，见图 49"] --> Compare
    Compare --> Within["所有必需页池均未超限<br/>通过容量上限检查"]
    Compare --> Over["有必需页池确定超限<br/>该副本无法承载"]
    style Save fill:#e5efff,stroke:#4172ae,color:#173a65
    style Within fill:#e1f3ef,stroke:#28776a,color:#133e38
```

上报发生在页池初始化或容量变化时。后续请求复用调度器保存的容量信息。[图 52](#fig-kv-rejection-timing)说明首次检查和复查的时机。

<a id="kv-rejection-timing"></a>

#### 8.7.3 拒绝检查时机

**WeaveInfer 进程后端在新请求进入目标副本的等待队列之前检查 KV 页容量上限。** 正常情况下每个请求只检查一次。排队期间上限发生变化时，复查受影响的等待请求。见[图 52](#fig-kv-rejection-timing)。

1. **由调度器检查。** 目标副本的 C++ 公共请求调度器使用[各 Worker 已上报的有效上限](#fig-kv-capacity-report)，逐卡、逐层、逐池比较[最低驻留需求](#kv-minimum-pages)。调度器报告判断结果，由[请求生命周期管理模块](#request-state-authority)更新公共状态。见 [TP-04L24](../../project/TODO.md#tp-04l24)。
2. **首次入队前完成检查。** 已取得实际输入 Token 数且已确定目标副本时，在 `CREATED` 阶段检查。通过后进入 `WAITING`。若确定超限，直接从 `CREATED` 进入 `FINISHING`，不入队、不占用运行名额，也不为该请求分配 GPU 页。见 [TP-04L24a](../../project/TODO.md#tp-04l24a)。
3. **上限不变时复用结果。** 正常排队、跨轮等待及空闲页数变化均不触发重复的上限检查。见 [TP-04L24b](../../project/TODO.md#tp-04l24b)。
4. **排队期间上限变化时复查。** 使用[更新后的副本容量](#kv-maximum-pages)重新检查受影响的请求。通过时保留原排队位置。确定超限时移出等待队列，从 `WAITING` 进入 `FINISHING`。见 [TP-04L24c](../../project/TODO.md#tp-04l24c)。
5. **每轮仍检查当前资源。** 构建执行计划时按[本轮新增页需求](#kv-page-demand)核对[当前可用容量](#kv-page-capacity)及其他调度预算。暂时缺页按[缺页处理策略](#kv-page-shortage)处理，无需逐轮向全部 Worker 查询容量上限。见 [TP-04L24d](../../project/TODO.md#tp-04l24d)。

两条拒绝路径均沿用[请求主状态转换](#fig-transitions)和[结束原因写入规则](#finish-reason-consistency)，清理完成后进入 `FINISHED`。

<a id="fig-kv-rejection-timing"></a>

**图 52　入队前检查与排队期间复查**

```mermaid
flowchart TD
    Created["CREATED<br/>已知实际输入 Token 数和目标副本"] --> Check{"入队前逐池检查<br/>最低需求是否超过有效上限？"}
    Check -->|确认超限| Finish["FINISHING<br/>进入收尾"]
    Check -->|均未超限| Waiting["WAITING<br/>进入等待队列"]
    Waiting -->|相关上限变化| Recheck{"按新上限复查<br/>是否超限？"}
    Recheck -->|确认超限，移出队列| Finish
    Recheck -->|仍满足，保留原位置| Waiting
    Waiting -->|每轮调度| Budget{"本轮资源和预算<br/>是否满足准入条件？"}
    Budget -->|暂不满足，继续等待| Waiting
    Budget -->|满足并获准执行| Running["RUNNING<br/>进入运行集合"]
    Finish -->|清理完成| Done["FINISHED"]
    style Check fill:#e5efff,stroke:#4172ae,color:#173a65
    style Recheck fill:#e5efff,stroke:#4172ae,color:#173a65
    style Finish fill:#fff1d6,stroke:#a96818,color:#603b09
    style Running fill:#e1f3ef,stroke:#28776a,color:#133e38
```

沿用[图 50](#fig-kv-maximum-pages)中上限为 980 页的页池，假设其他条件满足。最低需求为 1200 页的新请求在入队前就被拒绝，无需等到队首。最低需求为 960 页的请求可以入队。若排队时仅空闲页数减少，仍按本轮预算调度。若该池上限缩小至 950 页，则复查确认超限，移出队列并收尾。

<a id="process-context-limit"></a>

**单请求上下文与分块的边界（EP-14）**

普通 TP 与 Attention DP/EP 都按本次部署的有效上下文做请求检查。协调器读取文本配置的
`max_position_embeddings`，混合模型优先读取 `text_config`。允许缺省该字段的旧模型沿用
2048 个位置。模型自身必需的配置字段仍由加载器校验。启动时分别处理三种限制。

| 限制 | 确定方式 | 影响范围 |
| --- | --- | --- |
| 单请求上下文 | `--max-context-length` 或 `--max_context_length` 可指定正整数。省略时从模型上限开始，受位置范围和显式 KV 容量约束 | 输入长度加最大输出长度减一，最后一个输出无需再送入模型 |
| 每卡 KV 容量 | `--tokens` 以 Token 指定页池预算，物理容量按页向上取整。自动容量由启动预算与预热结果确定 | 每个必需池至少能容纳一条最长历史。共享池扩容不会提高单请求上限，尾页取整也不增加逻辑额度 |
| 分块与每轮计算量 | 支持分块的执行器默认每块至多 2048 个 Token，继续受本轮剩余预算及模型分块条件约束 | 只限制本轮工作量。旧版融合 Prefill 入口仍一次处理整段输入 |

统一执行器预热时显式上下文不可静默下调。自动配置遇到单请求历史容量不足时缩短上下文并重新加载。
一般容量不足先调整允许自动选择的单轮预算与并发，耗尽候选后再尝试缩短自动上下文。
每次缩短取原值的一半，最低重试到 128。仅请求槽不足不触发上下文缩短。显式值超出可用范围或缺少可信容量证据时启动失败。
普通 TP 以加载确认的共同可用容量为准，Attention DP/EP 另按请求归属卡核算。重建副本沿用已确认的上下文。

例如，输入 8192 个 Token，最多生成 2 个 Token，需支持 8193 个位置。每页 128 个位置时，
输入至少常驻 64 页，后续 Decode 需要第 65 页。分块上限和每轮可用预算均为 2048 且无命中、无其他竞争时，
Prefill 分四轮完成。调度器按实际进度逐轮申请页，保留[首次入队前的独立 KV 检查](#fig-kv-rejection-timing)。

进程协议保留 2²⁰ 个位置的防御上界，当前单帧仍受 1 MiB 限制。携带 Token、采样参数或追踪数据时还需检查实际消息大小。
部署上限不保证任意长度的输入都能通过单帧传送。实机长输入与回载验收见 [EP-14](../../project/TODO.md#ep-14)。

<a id="kv-rejection-next"></a>

#### 8.7.4 请求拒绝后的错误反馈

**只有确认某个必需页池的最低驻留需求超过该池上限时，才返回 HTTP 400 和统一错误码 `kv_cache_capacity_exceeded`。** [首次入队前检查和排队期间复查](#fig-kv-rejection-timing)使用同一错误格式。C++ 公共请求调度器提供拒绝原因、实际输入长度和本次检查的容量数据，Python 服务通过现有错误通道返回 JSON。见 [TP-04L25](../../project/TODO.md#tp-04l25)。

以[图 49](#fig-kv-minimum-pages)的完整历史常驻场景为例。每页容纳 128 个 Token，实际输入 8192 个 Token，完成 Prefill 至少需要同时驻留 64 页。若限制该请求的页池最多可供单个请求使用 48 页，其他限制均更宽松，则输入上限为 48 × 128 = 6144 个 Token。

```json
{
  "error": {
    "code": "kv_cache_capacity_exceeded",
    "message": "输入长度超过当前推理副本的 KV Cache 容量上限，请将输入缩短至 6144 个 Token 以内。",
    "input_tokens": 8192,
    "required_pages": 64,
    "max_available_pages": 48,
    "max_supported_input_tokens": 6144,
    "retryable": false
  }
}
```

- `input_tokens` 取套用模板并分词后的实际输入长度。`required_pages` 和 `max_available_pages` 分别取同一限制页池的[最低驻留需求](#kv-minimum-pages)和[单请求容量上限](#kv-maximum-pages)。各卡、各池的页数不能相加，当前空闲页数也不能替代上限。
- `max_supported_input_tokens` 按当前执行路径及各必需页池的限制确定。模型上下文长度仍单独校验。`retryable` 为 `false` 表示输入和部署配置不变时无需自动重试，客户端可缩短输入后重新提交。
- 最低需求等于上限时通过容量检查。若同一请求需要 64 页，页池上限为 100 页，即使当前仅空闲 20 页，也应按[缺页策略](#kv-page-shortage)分块执行或等待。暂时缺页、容量尚未确认或 Worker 故障均不得误报为此错误。

**迁移对照。** [稠密单卡的容量检查](IMPLEMENTATION_PLAN.md#kv-admission)复用启动时逐层确认的页池上限。C++ 在[首次入队前 process_generation.cpp:285](../../src/distributed/process_generation.cpp#L285)检查最低需求，Python [核对证据 qwen3_process_session.py:55](../../tools/weaveinfer/qwen3_process_session.py#L55)后交付错误。实际服务上下文更短时，提示中另列入口限制。动态容量复查与多卡准入仍待接入。

模型特有资源预算、多卡准入和分配失败后的额度恢复遵循[已确认的资源准入原则](#admission-proposal)。

<a id="mixed-batch"></a>

### 8.8 Prefill 与 Decode 混排

**调度器允许 Prefill 与 Decode 同批执行（方案 B）。** 当执行器支持该组合且满足[四类资源约束](#round-token-constraints)时，C++ 公共调度器可将不同请求的 Decode 步和 Prefill 分块编入同一份执行计划。每个请求独立维护执行阶段、计算进度和缓存状态。

混排沿用[动态分块](#dynamic-prefill)和[每轮 Token 计数规则](#round-token-counting)。协调器为同一 TP 组下发一致的请求顺序和分块范围，各卡遵守[最小必要同步原则](#minimal-sync)。若执行器不支持当前组合，或剩余资源不足以容纳合法分块，可按[块间调度规则](#fig-chunked-prefill-scheduling)分轮执行。未入选的运行中请求[保留原阶段和进度](#kv-running-delay)。

沿用[准入示例](#admission-proposal)。A 和 B 都已在运行集合中，A 需要解码一步，B 已处理 8192 个输入 Token 中的 1536 个。假设本轮预算为 2048，B 在 2048 位置需要[保存快照](#model-cache-timing-rules)，本块最多再算 512 个 Token，其他资源充足。两种安排见[图 53](#fig-mixed-batch)。

| 安排 | 本轮执行什么 | 下一轮开始时 |
| --- | --- | --- |
| 方案 B，同批混排 | A 解码 1 步，B 预填充 512 个 Token，合计使用 513 个 Token 的预算 | A 已推进 1 步，B 已处理 2048 个输入 Token |
| 分轮执行对照 | 本轮只安排 A 解码 1 步 | B 仍停在 1536，下轮可以单独处理这 512 个 Token |

**取舍。** 混排能让 B 更早推进，但较大的 Prefill 分块可能拉长 A 两次输出之间的时间。调度器可以动态缩小分块。实际收益需在相同负载下对比 A 的逐 Token 延迟、B 的首 Token 延迟和整体吞吐量。

<a id="fig-mixed-batch"></a>

**图 53　方案 B 同批混排与分轮执行对照**

```mermaid
flowchart TD
    Start["运行集合中有 A 和 B<br/>A 等待解码一步，B 距下一快照还差 512 个 Token"]
    Start --> Mixed["方案 B · 第 1 轮同批执行<br/>A 解码 1 步，B 预填充 512 个 Token"]
    Start --> Separate["分轮对照 · 第 1 轮<br/>A 解码 1 步，B 保留进度 1536"]
    Mixed --> Done["第 1 轮结束<br/>A 推进 1 步，B 到达 2048"]
    Separate --> Next["分轮对照 · 第 2 轮<br/>B 预填充 512 个 Token，A 保留进度"]
    Next --> Later["第 2 轮结束<br/>A 推进 1 步，B 到达 2048"]
    style Mixed fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Separate fill:#e5efff,stroke:#4172ae,color:#173a65
    style Next fill:#e5efff,stroke:#4172ae,color:#173a65
```

[第 8.8 节](#mixed-batch)示例中，两条路径完成相同的计算量。混排时先为 A 分配 1 个 Token，B 受快照位置限制再用 512 个，余下 1535 个可供本轮其他任务使用。分轮时两轮分别使用 1 和 512 个 Token。轮数不能直接换算成耗时。

<a id="mixed-batch-budget"></a>

#### 混排时分配计算预算

**普通 Decode 优先（方案 A），Prefill 动态使用剩余 Token 预算，两者不设固定比例。** 优先顺序只决定调度器如何分配额度。按[组批方案 B](#mixed-batch)，两类任务可以随同一份计划下发，无需等 Decode 完成后再提交 Prefill。

1. **先安排普通 Decode。** 调度器在[本轮资源约束](#round-token-constraints)内优先为可执行的普通 Decode 请求安排一步。按实际入选的请求计数，每个请求通常占用 1 个 Token。没有可执行的 Decode 时，Prefill 可使用本轮全部 Token 预算。
2. **用余量安排 Prefill。** 从本轮上限中扣除已安排的 Decode 用量，再按[动态分块规则](#dynamic-prefill)选择合法块长。每安排一个分块就扣减对应的 Token 数，继续用余量评估其他请求。
3. **余量不足时沿用暂缓规则。** 容不下某个请求的最小合法分块时，跳过该请求，不扣减该块预算，不推进其计算进度。其他满足条件的请求仍可入选。轮末余量不结转。

[图 54](#fig-mixed-batch-budget)以需求超过预算为例。A、B、C 各需一步普通 Decode，D 还需预填充 2048 个 Token。本轮上限为 2048，先分配 3 个 Token，D 最多可用 2045 个。若 2045 是合法块长且其他资源充足，D 本轮处理 2045 个，余下 3 个留待后续调度。

<a id="fig-mixed-batch-budget"></a>

**图 54　Decode 优先分配预算，Prefill 动态使用余量**

```mermaid
flowchart TD
    Budget["本轮预算 2048 个 Token<br/>四个请求共需 2051 个 Token"]
    Budget --> Decode["先给 A、B、C 各安排一步普通 Decode<br/>共用 3 个 Token"]
    Decode --> Prefill["D 的 Prefill 最多可用 2045 个 Token<br/>假设该块长合法且资源充足"]
    Prefill --> Plan["同一批次计划<br/>3 + 2045 = 2048 个 Token"]
    Plan --> Remaining["本轮完成后<br/>D 还有 3 个输入 Token 待计算"]
    style Decode fill:#e5efff,stroke:#4172ae,color:#173a65
    style Prefill fill:#fff1d6,stroke:#a96818,color:#603b09
    style Plan fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中箭头表示[调度器分配预算的顺序](#mixed-batch-budget)。2045 是本例中的余量，实际分块还受单块上限、快照位置、可用 KV 页和模型执行条件约束。

<a id="running-fairness"></a>

#### 跨轮分配与启动下限

**运行集合内的跨轮公平性。** 每个推理副本的 C++ 公共调度器继续[优先安排普通 Decode](#mixed-batch-budget)。

1. **启动时按最大并发数和最小合法分块校验每轮 Token 上限。** 预算须能容纳其余请求各执行一步普通 Decode 和一个请求执行最小合法 Prefill 分块，见[预算下限公式](#running-prefill-gap)。KV 页及模型特有资源仍须单独检查。
2. **优先续算已运行的分块 Prefill。** 分配完普通 Decode 预算后，先安排运行集合中能继续计算的 Prefill 分块，再用余量按[准入规则](#admission-proposal)评估新请求的首块。等待队列内部仍沿用既定顺序和[等待保护](#request-starvation)。
3. **多个运行中的 Prefill 请求轮转使用余量。** 各轮轮换优先考虑的请求，避免每轮都从同一个长请求开始。块长仍按[动态分块规则](#dynamic-prefill)确定，余量充足时同一轮可安排多个请求。未入选的请求保留进度，无需重新排队。见[图 55](#fig-prefill-rotation)。
4. **运行集合暂不增加等待计时器或跳过次数统计。** 按轮转顺序选择续算请求，无需等待计时或累计跳过次数达到阈值。等待队列原有的计时机制保持不变。

<a id="running-prefill-gap"></a>

**普通 Decode 场景的启动预算下限。** 将 Decode 后的余量持续不足问题与[最小合法 Prefill 分块](#dynamic-prefill)合并处理，纳入[启动参数校验](#fig-round-token-limit)。每个副本按每个普通 Decode 请求每步 1 个 Token 计算。

```text
max_batched_tokens >= max_batch - 1 + L
```

其中 `L` 是当前副本支持范围内，各请求所需最小合法分块长度的最大值，单位为 Token。一个运行名额用于 Prefill 时，最多还有 `max_batch - 1` 个普通 Decode 请求。优先为它们各安排一步后，剩余预算至少能容纳一个最小合法分块。若 `L = 1`，约束简化为 `max_batched_tokens >= max_batch`。

例如最大并发数为 8，`L = 2`。当 7 个请求都需要解码时，每轮上限为 8 只剩 1 个 Token，无法容纳第 8 个请求的最小分块。启动时要求上限至少为 9。若本轮只有 3 个普通 Decode 请求，上限为 9 时，Prefill 最多可使用剩余的 6 个 Token。

**运行时不固定预留 Token。** 继续按[Decode 优先和动态分块](#mixed-batch-budget)分配，多个续算请求按[轮转规则](#fig-prefill-rotation)使用余量，暂不增加额外的公平调度机制。该下限只保证 Token 预算，实际执行仍须满足[其他资源约束](#round-token-constraints)。[启用 MTP 时沿用同一下限](#mtp-startup-budget)，额外候选只使用保障基本解码和运行中 Prefill 续算后的余量。验证范围见 [TP-04L26c](../../project/TODO.md#tp-04l26c) 和 [TP-04L26f](../../project/TODO.md#tp-04l26f)。

**现有实现边界。** 普通 TP 已共用[生成计划 process_generation.cpp:308](../../src/distributed/process_generation.cpp#L308)。Qwen3 通过 [qwen3_generation.cpp:67](../../src/distributed/qwen3_generation.cpp#L67) 合并初始化与首次 Prefill，通过 [qwen3_generation.cpp:73](../../src/distributed/qwen3_generation.cpp#L73) 提交上一步选中的 Token。该路径仍只允许单个活动请求。混排能力、预算分配和跨轮公平性分别见 [TP-04L26](../../project/TODO.md#tp-04l26)、[TP-04L26a](../../project/TODO.md#tp-04l26a) 和 [TP-04L26b](../../project/TODO.md#tp-04l26b)。

<a id="fig-prefill-rotation"></a>

**图 55　运行中的 Prefill 请求轮转使用剩余预算**

假设副本最多并发 256 个请求，每轮预算为 2048 个 Token。128 个普通 Decode 请求每轮各执行一步。A、B 均已在运行集合中，各自还有足够长的输入，且每次都能合法处理 1920 个 Token。新请求 C 正在等待准入。

```mermaid
flowchart TD
    Start["每轮先安排 128 个普通 Decode<br/>剩余 2048 − 128 = 1920 个 Token"]
    Start --> First["第 1 轮先安排 A<br/>A 续算 1920，B 保留进度"]
    First --> Second["第 2 轮先安排 B<br/>B 续算 1920，A 保留进度"]
    Second --> Third["第 3 轮再从 A 开始<br/>A 续算 1920，B 保留进度"]
    style First fill:#e5efff,stroke:#4172ae,color:#173a65
    style Second fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Third fill:#e5efff,stroke:#4172ae,color:#173a65
```

按[跨轮公平性规则](#running-fairness)，这三轮的预算恰好用完，C 留在等待队列。若续算后还有余量，调度器可在同一轮评估 C 的首块，无需等 A、B 完成全部输入。

<a id="startup-memory-plan"></a>

### 8.9 启动显存规划与资源参数自动计算

**进程后端默认启用启动显存规划。** 各模型共用 C++ 规划流程。启动时，公共框架为每个推理副本联合确定并发上限、每轮 Token 上限和缓存容量。预热通过后，调度器按[本轮实际需求与资源余量](#admission-proposal)动态组批。见 [TP-04AE](../../project/TODO.md#tp-04ae)。

<a id="startup-memory-utilization"></a>

**每卡显存预算与安全预留。** 首版进程后端采用可手动调整的启动参数 `--gpu-memory-utilization`，默认值为 `0.90`。每个 GPU Worker 独立按本卡总显存计算引擎预算。权重、工作区、CUDA Graph 固定缓冲区、模型状态池和 KV 页池都计入同一预算。见 [TP-04AE6](../../project/TODO.md#tp-04ae6)。

```text
每卡引擎预算上限 = 本卡总显存 × 显存使用比例
预算外安全余量   = 本卡总显存 − 每卡引擎预算上限
```

以 24 GiB 显卡为例，默认预算上限为 21.6 GiB，预算外留出 2.4 GiB。若权重和其他常驻资源已占用 14 GiB，引擎预算还剩 7.6 GiB。安全余量已在计算上限时留出，后续不再扣减。该余量不会被引擎锁定，其他进程仍可能占用显存，因此还要核对本卡实际空闲量。

**当前实现。** Qwen3.5 稠密单卡与[普通 TP 进程](IMPLEMENTATION_PLAN.md#tp-gpu-utilization)已接入[显存使用比例配置](IMPLEMENTATION_PLAN.md#process-gpu-utilization)，正式入口同时接受 `--gpu-memory-utilization` 和原有 `--gpu_mem_ratio`。启动时先检查目标权重上限，预热后核算托管余额。多卡联合规划、预热峰值验证及自动调整仍分项跟踪。

<a id="startup-batch-defaults"></a>

**并发数与每轮 Token 预算的初始档位。** 首版进程后端对齐 vLLM V1 的在线服务和离线推理初始值。C++ 公共框架按 GPU 型号、单卡总显存和使用场景选档。仅为省略或设为 `-1` 的参数取表中初值，用户[显式指定的上限](#startup-memory-options)保持不变。

| 单卡总显存及设备条件 | 典型设备 | 并发上限初值（在线与离线） | 在线每轮 Token 初值 | 离线每轮 Token 初值 |
| --- | --- | ---: | ---: | ---: |
| ≥ 160 GiB | B200、B300 | 1024 | 16384 | 16384 |
| ≥ 70 GiB 且 < 160 GiB，排除 A100 和 GB10 | H100 80GB、H200 | 1024 | 8192 | 16384 |
| 其余设备 | 普通 24 GiB GPU、A100 80GB、GB10 | 256 | 2048 | 8192 |

选档使用扣除安全余量前的单卡总显存，TP 组内各卡的显存不相加。例如，4 张 24 GiB 卡组成的在线副本从 256 个请求、每轮 2048 个 Token 开始评估。硬件分档与入口取值依据见 vLLM V1 [arg_utils.py:3151](https://github.com/vllm-project/vllm/blob/424e88f0f5a071e36713381c4f0addf935f0bdf5/vllm/engine/arg_utils.py#L3151-L3199)，验收范围见 [TP-04AE8](../../project/TODO.md#tp-04ae8)。

**最终上限允许落在档位之间。** 例如，该副本按实际资源只能支持 100 个并发请求时，若每轮 2048 个 Token 仍可行，组合通过预热后即可采用 100 和 2048。运行时按本轮资源余量准入。单个请求的 [Prefill 分块上限](#round-token-option)仍独立配置。后续依据 WeaveInfer 自身的[性能实测](../../project/TODO.md#tp-04ae10)调整初始档位。

<a id="startup-cache-capacity"></a>

**启动时的缓存容量保障标准。** 每个推理副本的缓存至少要能容纳一个达到最大服务上下文长度的请求。该长度是本次部署承诺支持的输入和已生成 Token 的总长度上限，可以小于模型理论上限。模型执行器上报各池的布局约束和资源需求，C++ 公共框架按以下规则评估每组候选参数。

| 核算对象 | 启动时的处理 | 验收范围 |
| --- | --- | --- |
| KV 页池下限 | 各卡按实际执行路径，逐池计算一个请求达到最大服务上下文长度时所需的峰值驻留页数。用扣除固定不可用页后的[可用上限](#kv-maximum-pages)比较。无需按并发数倍增，也不提前为某个请求锁定页面 | [TP-04AE5a](../../project/TODO.md#tp-04ae5a) |
| 模型状态池 | 按候选并发上限和执行器上报的单请求需求核算各池，再计入必要的临时状态。以 Qwen3.5 为例，分别核算卷积历史和递归状态，计入实际执行路径需要的验证或回滚空间 | [TP-04AE5b](../../project/TODO.md#tp-04ae5b) |
| KV 页池实际容量 | 在本卡预算和实际空闲显存允许的范围内，扣除权重、工作区、Graph 缓冲区和模型状态等占用后，将剩余可用空间按整页分配给 KV 页池。首版不再把可用 KV 容量乘以 80% | [TP-04AE5c](../../project/TODO.md#tp-04ae5c) |

启动时核对副本能支持的最长上下文。运行时按[请求实际输入的最低驻留需求](#kv-minimum-pages)检查能否完成 Prefill 并得到首个输出，后续 Decode 按需追加。多个请求能否同时运行取决于[本轮准入条件](#admission-proposal)，无需为所有并发请求同时留足最大长度的 KV 页。

<a id="startup-parameter-selection"></a>

**每个副本采用首个满足全部约束且通过预热的参数组合。** C++ 推理协调器从[初始档位](#startup-batch-defaults)和用户指定的上限开始评估。初始组合通过就原样采用。容量不足时，按下文的顺序只调整自动项。一旦当前组合通过，立即结束选择，不再为比较性能而枚举、预热或评分其他组合。见 [TP-04AE5](../../project/TODO.md#tp-04ae5)。

<a id="fig-startup-memory-plan"></a>

**图 55a　从各卡显存评估到副本预热**

```mermaid
flowchart TD
    Device["GPU 型号与总显存<br/>在线或离线"] --> Initial["自动项按档取初值<br/>保留显式上限"]
    Initial --> Estimate["逐卡核算工作区<br/>图缓冲区和状态池"]
    Budget["每卡预算默认 90%<br/>核对实际空闲显存"] --> Estimate
    Estimate --> KV["余量分配给 KV<br/>逐池核对容量下限"]
    KV --> Select{"各卡均满足<br/>缓存和计算约束？"}
    Select -->|否| Retry{"能否只调整<br/>自动项再试？"}
    Select -->|是| Warm["各卡预热当前组合<br/>测量显存峰值"]
    Warm -->|通过| Ready["采用当前组合<br/>停止尝试其他组合"]
    Warm -->|确认容量不足| Retry
    Retry -->|能| Adjust["先调低每轮预算<br/>必要时降低并发"]
    Adjust --> Estimate
    Retry -->|不能| Fail["启动失败<br/>报告原因和建议"]
    Warm -->|其他故障| Fail
    style Ready fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Fail fill:#fff1d6,stroke:#a96818,color:#603b09
```

**如何评估同一组参数**

1. **各卡独立核算。** GPU Worker 通过[本卡显存管理器](#unified-gpu-memory-manager)核对引擎已用预算和实际空闲显存。新增分配必须同时满足剩余预算和实际空闲量。模型执行器提供本卡工作区、CUDA Graph 固定缓冲区和模型特有状态的需求，公共框架复用同一套规划流程。
2. **联合评估候选组合。** 同时检查[缓存容量下限](#startup-cache-capacity)和[启动预算下限](#running-prefill-gap) `max_batched_tokens >= max_batch - 1 + L`，其中 `L` 取副本支持的各类请求所需[最小合法分块长度](#prefill-chunk-limits)的最大值。显存不足时，优先调低自动计算的每轮 Token 上限，缩小计算工作区。若仍不足，或降低每轮计算量无法缓解状态池等资源短缺，再调低自动计算的并发上限。跳过显式指定的项，每次调整后重新核算两项下限。见 [TP-04AE9](../../project/TODO.md#tp-04ae9)。
3. **按副本核对。** C++ 推理协调器核对同一 TP 组内所有参与卡能否支持当前组合。逐卡、逐池校验[缓存容量](#kv-maximum-pages)，保留各卡实际容量。各副本独立规划，正常推理无需为此逐轮查询全组，沿用[最小必要同步原则](#minimal-sync)。
4. **实际预热。** 按选定的执行模式实测模型和计算资源的显存占用峰值，检查峰值时能否在预算内保留计划中的缓存容量。已计入峰值的资源只算一次。只有确认容量不足且还有更小的自动配置可选时，才调整自动项，重新评估并预热。其他故障按原始原因报告。预热通过后才启用该组合，运行时仍逐轮检查可用资源。

以同一张 24 GiB 显卡运行**离线推理**为例。假设用户指定并发上限为 32，每轮 Token 上限自动计算，实际空闲显存充足。下表用 7.6 GiB 的剩余预算对比初值和调低计算量后的候选值，显存用量均为示例。

| 最大并发数 | 每轮 Token 上限 | 工作区及 Graph 缓冲区 | 模型状态池 | 剩余可供 KV 页池使用 |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 8192 | 3 GiB | 2 GiB | 2.6 GiB |
| 32 | 4096 | 2 GiB | 2 GiB | 3.6 GiB |

假设最大服务上下文长度为 32768 个 Token，全注意力层保留完整历史，每页容纳 128 个 Token。每个必需页池至少要有 `32768 ÷ 128 = 256` 个可用页。若本卡所有全注意力层的 K、V 页池各增加一页合计占 12 MiB，且无固定不可用页，则本卡 KV 下限为 `256 × 12 MiB = 3 GiB`。分块 Prefill 降低了单轮工作区需求，完整历史的驻留页数保持不变。

第一组仅剩 2.6 GiB，容量不足。第二组剩余 3.6 GiB，若各项检查和预热均通过，副本就采用并发 32、每轮 4096 个 Token。即使每轮 2048 个 Token 也能满足约束，启动时也无需再试。超过 3 GiB 的可用整页仍可供其他请求使用。

<a id="startup-memory-options"></a>

**并发上限和每轮 Token 上限的自动计算与显式配置**

| 用户配置 | 启动时的处理 |
| --- | --- |
| 两项均省略或为 `-1` | 联合计算并发上限和每轮 Token 上限 |
| 仅指定 `--max_batch` 为正整数 | 保持并发上限，计算每轮 Token 上限 |
| 仅指定 `--max_batched_tokens` 为正整数 | 保持每轮 Token 上限，计算并发上限 |
| 两项均指定正整数 | 保持两个上限，核对资源容量与预算下限并预热 |

显式配置无法满足时，启动报错，指出冲突参数、资源限制和建议调整值，禁止静默下调。例如并发上限为 8、`L = 2` 时，若用户同时指定每轮上限为 8，应提示该配置至少需要 9 个 Token。实际可用上限还受显存限制。

**后续独立优化。** 首版预热用于验证资源预算。后续可分别评估[按实测峰值调整安全余量](../../project/TODO.md#tp-04ae7)和[根据吞吐量、首 Token 延迟及逐 Token 延迟自动选择参数组合](../../project/TODO.md#tp-04ae11)。

[返回目录](#contents) · [下一章：协调进程内部的线程设计](#coordinator-threading)

<a id="coordinator-threading"></a>

## 9 协调进程内部的线程设计

每个副本用三个核心线程分别负责服务通信、调度与控制、Worker 通信。通信线程传递事件，调度与控制线程据此更新状态、编排下一轮。GPU 正在计算时，新的请求和取消消息仍可到达。

[三个核心工作线程](#coordinator-threads) · [现有五处等待与处理方案](#batching-waits) · [调度与 GPU 计算的重叠](#scheduling-overlap)

<a id="coordinator-threads"></a>

### 9.1 三个核心工作线程

**WeaveInfer 进程后端的每个 C++ 推理协调进程设置三个核心工作线程。** 各模型共用[图 56](#fig-coordinator-threads)的分工。TP1、TP2、TP4 和不同请求并发量都沿用这三个线程，GPU 计算继续采用[一卡一进程](#one-worker-per-gpu)。验证范围见 [TP-04L27](../../project/TODO.md#tp-04l27)。

| 核心工作线程 | C++ 模块与职责 | 与其他线程的交互 |
| --- | --- | --- |
| 1. [服务通信线程](../../project/TODO.md#tp-04l27a) | 与 Python 服务进程通信，接收新请求和取消指令，返回流式 Token、结束信息和错误 | 将请求和取消事件交给线程 2，向 Python 转发线程 2 提交的结果 |
| 2. [调度与控制线程](../../project/TODO.md#tp-04l27b) | 请求生命周期管理模块、调度器和协调器控制逻辑共用此线程。维护等待队列与运行集合，核算资源预算，组织批次，汇总反馈并处理异常 | 接收线程 1 和 3 的事件，向线程 3 提交执行计划和收尾指令，向线程 1 提交响应 |
| 3. [GPU Worker 通信线程](../../project/TODO.md#tp-04l27c) | [独占本副本所有 Worker 控制连接](#worker-connection-ownership)，通过非阻塞 I/O 收发心跳、状态查询和计算指令，接收资源分配与归还确认，监测 Worker 异常 | 将各卡反馈交给线程 2。单卡应答较慢时，继续处理其他连接上已到达的消息 |

**线程间通过消息传递交互。** 只有线程 2 中的[请求生命周期管理模块](#request-state-authority)可以修改公共请求状态。调度器和协调器控制逻辑即使与它共用线程，也须通过该模块处理状态变更。两个通信线程只传递事件和结果，按[条件变量唤醒机制](#scheduler-wakeup)通知线程 2。各卡仍独立管理本卡资源，跨卡依赖遵循[最小必要同步原则](#minimal-sync)。

例如[图 57](#fig-thread-events)，GPU 正在为 A 解码时，线程 1 可以接收新请求 B 和取消 C 的指令。线程 2 对 B 做入队检查，并按[中止协调规则](#stop-coordination)处理 C。收到取消事件、设备停止访问和资源归还仍须分别确认。B 何时参与计算由[准入条件](#admission-proposal)决定。

<a id="fig-coordinator-threads"></a>

**图 56　C++ 推理协调进程的三个核心工作线程**

```mermaid
flowchart TD
    API["Python 服务进程"]
    subgraph Engine["C++ 推理协调进程"]
        Service["线程 1　服务通信"]
        Control["线程 2　调度与控制<br/>请求生命周期管理、请求调度、协调器控制逻辑"]
        WorkerIO["线程 3　GPU Worker 通信<br/>非阻塞 I/O"]
        Service <-->|请求、取消事件与响应| Control
        Control <-->|执行计划、收尾指令与各卡反馈| WorkerIO
    end
    API <-->|请求、取消指令与生成结果| Service
    WorkerIO <--> W0["GPU Worker 0"]
    WorkerIO <--> W1["GPU Worker 1"]
    WorkerIO <--> W2["GPU Worker 2"]
    WorkerIO <--> W3["GPU Worker 3"]
    style Service fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Control fill:#fff1d6,stroke:#a96818,color:#603b09
    style WorkerIO fill:#e5efff,stroke:#4172ae,color:#173a65
```

图中以[单副本 TP4](#fig-processes)为例。线程 3 管理四个独立工作进程的连接。切换为 TP1 时，只需管理一个连接，协调进程内的[线程分工](#coordinator-threads)保持不变。

<a id="fig-thread-events"></a>

**图 57　GPU 计算期间接收新请求和取消事件**

```mermaid
sequenceDiagram
    participant P as Python 服务
    participant S as 线程 1 服务通信
    participant D as 线程 2 调度与控制
    participant W as 线程 3 Worker 通信
    participant G as GPU Workers
    D->>W: 提交本轮计划
    W->>G: 下发计算指令
    activate G
    Note over G: A 正在解码
    P->>S: 提交 B
    S->>D: 新请求 B
    D->>D: B 通过入队检查，进入等待队列
    P->>S: 取消 C
    S->>D: 转交 C 的取消事件
    D->>D: 生命周期模块确认取消，C 进入 FINISHING
    D->>W: 通知持有 C 资源的 Worker 收尾
    W->>G: 转发 C 的收尾指令
    D->>D: 检查 B 的准入条件，复核请求和预算
    opt B 获准且允许混排
        D->>W: 提交 A 的输入映射和 B 的首块计划
        W->>G: 提前下发下一轮混合批次
    end
    G->>G: 将 A 的真实 Token 保存在设备端
    G-->>W: 异步回报 A 的采样结果
    deactivate G
    W-->>D: 转交 A 的结果
```

本例中 C 已持有资源。图中只画到发出收尾指令，各卡后续分别上报回收进度，见[图 24](#fig-request-cleanup)。B 的准入只能使用已确认可用的资源。图中时序用于说明[三个线程的职责](#coordinator-threads)。提前提交后，Worker 按[图 63](#fig-scheduling-overlap)检查执行条件，无需等待线程 2 收到 A 的结果。

<a id="batching-waits"></a>

### 9.2 现有五处等待与处理方案

**连续批处理需要调整五处等待。** [TP-04L3](../../project/TODO.md#tp-04l3) 跟踪实施与验收。下表对照当前 Qwen3 普通 TP 进程后端和采用[三线程分工](#coordinator-threads)后的公共设计。

| 环节 | 当前行为 | 进程后端的设计决定 |
| --- | --- | --- |
| 1. 请求准入 | 常驻生成复用协调器记录。借用已加载的组或 PD 操作后，[qwen3_generation.cpp:27](../../src/distributed/qwen3_generation.cpp#L27) 才核对是否存在其他活动请求 | 已确认[取消正常准入前的全组同步状态查询](#multi-request-admission)，允许多个请求在同一副本内运行 |
| 2. Worker 应答 | 协调器向各卡[下发指令 process_group.cpp:553](../../src/distributed/process_group.cpp#L553)，多卡事务[按连接就绪情况接收 process_group.cpp:585](../../src/distributed/process_group.cpp#L585)，仍需整组完成才交付 | 已确认[允许跨 Worker 乱序接收](#worker-replies)，独立事件立即转交，依赖多卡的结果收齐所需应答后再汇总 |
| 3. 进程组加锁 | Prefill、Decode 在[持有进程组锁 process_group.cpp:609](../../src/distributed/process_group.cpp#L609)期间[发送指令并等待应答 process_group.cpp:617](../../src/distributed/process_group.cpp#L617) | 已确认[由通信线程独占连接](#worker-connection-ownership)，取消覆盖计算和通信等待的大锁，保留共享数据与进程生命周期的必要同步 |
| 4. 请求收尾 | [qwen3_generation.cpp:80](../../src/distributed/qwen3_generation.cpp#L80) 保存全组收尾回执，[tp_generate.cpp:79](../../tools/src/tp_generate.cpp#L79) 用同一份状态生成 KV 和 Graph 报告 | 已确认[取消正常收尾的额外全组同步 KV 查询](#request-kv-cleanup)，保留逐卡异步归还确认和按需诊断 |
| 5. 常驻会话 | [独立服务线程 tp_service_io.h:235](../../tools/src/tp_service_io.h#L235)持续收发，稠密单卡控制线程在[计算步之间 process_generation.cpp:390](../../src/distributed/process_generation.cpp#L390)处理新提交与取消，当前一个运行名额 | 已确认[同一会话并发收发](#session-concurrency)。A 生成期间 Python 可提交 B，调度器须能在 A 结束前处理 B 的入队和准入 |

评审时按[最小必要同步原则](#minimal-sync)逐项说明等待对象、原因和解除条件，并核对[协调器与 Worker 的执行约定](#coordinator-execution-scope)和[请求收尾期间继续处理独立任务的约定](#nonblocking-cleanup)。

<a id="multi-request-admission"></a>

#### 9.2.1 多请求准入与本卡安全检查

**WeaveInfer 公共进程后端取消执行器的“唯一活动请求”限制。** 同一推理副本允许多个请求同时运行。实际并发数由 C++ 调度器按[并发上限](#max-batch)和可用资源决定。上限设为 1 时仍走同一套多请求管理流程。见[图 58](#fig-multi-request-admission)。

当前 Qwen3 普通 TP 执行器[只保存一份活动请求状态 qwen3_layer.cu:236](../../src/distributed/qwen3_layer.cu#L236)，[已有活动请求时拒绝再次开始 qwen3_layer.cu:1259](../../src/distributed/qwen3_layer.cu#L1259)。迁移时需同时调整调度器的准入依据和 Worker 的请求管理方式。

1. **取消正常准入前的全组同步状态查询。** B 进入候选批次前，协调器无需逐次询问所有 Worker 是否空闲。A 仍在解码也允许评估 B。见 [TP-04L3a](../../project/TODO.md#tp-04l3a)。
2. **C++ 调度器依据已维护的状态和预算决定准入。** 在[调度与控制线程](#coordinator-threads)中，根据请求状态、各卡已上报的有效容量、已占用和已预留的额度，核对并发名额、Token 预算、KV 页及模型特有资源。按[首个实际分块](#admission-proposal)评估 B，暂时无法准入时保留其排队位置。
3. **每个 Worker 按请求独立维护本卡执行上下文。** 按[内部请求 UUID](#request-id)区分 A 和 B 的计算进度、KV 页引用和模型特有状态。解码或结束 A 时只操作 A 的上下文。只读前缀仍可按[缓存所有权规则](#prefix-cache-ownership)共享。见 [TP-04L3b](../../project/TODO.md#tp-04l3b)。
4. **保留本卡资源安全和重复请求检查。** Worker 核对目标请求与[资源代次](#resource-generation)，防止同一请求重复创建或覆盖已有上下文。合法的分块续算和抢占后恢复沿用原请求身份。仅在本卡资源和依赖满足时执行相关计算。见 [TP-04L3c](../../project/TODO.md#tp-04l3c)。
5. **保留按需状态查询。** 协调器可为异常恢复、状态核对和运行诊断查询相关 Worker。查询范围由待核实的问题决定。见 [TP-04L3d](../../project/TODO.md#tp-04l3d)。
6. **隔离未经确认的资源。** 分配或归还结果[无法确认](#resource-state-unknown)时，相关资源不得计入可用额度。依赖它们的任务须等到安全性得到确认，其他已满足条件的独立任务可继续。见 [TP-04AB1](../../project/TODO.md#tp-04ab1)。

<a id="fig-multi-request-admission"></a>

**图 58　A 正在解码时，同一副本如何准入 B**

假设 B 已通过入队检查。调度器使用已有的请求状态和各卡资源记录，直接评估 B 的首个实际分块。

```mermaid
flowchart TD
    Start["A 正在解码，B 在等待队列中"] --> Budget["C++ 调度器核算 A 的用量和增长预留<br/>排除未确认可用的资源"]
    Budget --> Check{"B 的首块能否满足并发名额、<br/>Token、KV 页和模型特有资源约束？"}
    Check -->|暂时不足| Wait["B 保持原排队位置<br/>A 可继续执行"]
    Check -->|满足| Admit["B 加入运行集合<br/>协调器下发执行计划"]
    Admit --> Worker["各 Worker 独立核对 B 的身份与本卡资源"]
    Worker -->|检查通过| Context["本卡保留 A 的上下文<br/>为 B 创建独立上下文"]
    Worker -->|发现重复或资源不安全| Stop["阻止冲突操作并反馈<br/>保留已有上下文"]
    style Budget fill:#e5efff,stroke:#4172ae,color:#173a65
    style Context fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Stop fill:#fff1d6,stroke:#a96818,color:#603b09
```

当[并发上限](#max-batch)为 1 且 A 仍在运行时，B 暂无名额。上限为 2 且资源充足时，A、B 可以同时运行。两种配置都遵循[同一套准入规则](#multi-request-admission)。各卡的本地检查无需新增全组同步，跨卡计算仍须满足[数据依赖和集合通信顺序](#phase-resource-consistency)。

<a id="worker-replies"></a>

#### 9.2.2 Worker 应答接收与汇总

**WeaveInfer 进程后端允许乱序接收，按数据依赖决定何时使用结果。** 这一规则适用于同一副本内不同 Worker 的应答。见[图 59](#fig-worker-replies)。

1. **取消按 Worker 编号依次接收的限制。** Worker 0 尚未回复时，协调器可以先读取 Worker 1 已到达的应答。
2. **由独立的 GPU Worker 通信线程统一管理连接。** 每个副本沿用[线程 3](#coordinator-threads)，负责与本副本所有 Worker 收发消息。见 [TP-04L27c](../../project/TODO.md#tp-04l27c)。
3. **采用非阻塞 I/O。** 某条连接只收到部分消息时，继续处理其他就绪连接。收到完整消息并校验后再交付。见 [TP-04L3e](../../project/TODO.md#tp-04l3e)。
4. **按标识匹配应答。** 按[第 10.1.4 节应答关联规则](#ipc-reply-correlation)核对来源、所属指令和请求。迟到或重复的消息不能替代尚未收到的应答。见 [TP-04L3f](../../project/TODO.md#tp-04l3f)。
5. **独立应答立即转交。** 通信线程将本卡资源确认、状态报告和异常通知及时交给调度与控制线程。公共请求状态仍由[生命周期管理模块](#request-state-authority)更新。见 [TP-04L3g](../../project/TODO.md#tp-04l3g)。
6. **存在跨卡依赖时，收齐该操作所需的有效应答后再汇总。** 等待仅限依赖这些结果的操作。缺失或失败的分片不得当作有效结果，故障按[影响范围](#lifecycle-stop-scope)处理。见 [TP-04L3h](../../project/TODO.md#tp-04l3h)。
7. **保持计算语义、集合通信顺序和结果拼接顺序。** 各卡继续遵守[执行计划与集合通信顺序](#coordinator-execution-scope)。例如需要完整词表时，按分片对应的词表位置拼接，禁止按到达顺序追加。见 [TP-04L3i](../../project/TODO.md#tp-04l3i)。

| 操作 | 可立即处理的部分 | 何时可以继续 |
| --- | --- | --- |
| 资源归还 | 按请求、Worker 和代次记录本卡确认 | 本卡已安全归还的额度可按规则恢复。请求最终结束仍须满足[全部相关卡的收尾条件](#resource-finish-gate) |
| CPU 参考采样 | 逐片核对范围和归属 | 所需词表分片全部有效且覆盖完整后，才能使用完整分数。[默认 GPU 采样](#sampling-placement)由 Worker 在设备端处理分数 |
| Worker 故障 | 立即上报并处理受影响的任务 | 缺少确认的资源按[未知状态](#resource-state-unknown)隔离，无依赖的任务可继续 |

<a id="fig-worker-replies"></a>

**图 59　Worker 应答乱序接收与按需汇总**

```mermaid
flowchart TD
    Input["通信线程从各就绪连接读取消息"] --> Match["校验完整消息<br/>按指令、Worker 及相关请求匹配"]
    Match -->|有效应答| Dispatch["转交调度与控制线程"]
    Dispatch --> Local["本卡归还确认<br/>立即核对并记录该卡进度"]
    Dispatch --> Shard["CPU 参考路径的词表分片<br/>按分片位置保存"]
    Shard --> Ready{"本次计算需要的分片<br/>是否已全部收齐并通过校验？"}
    Ready -->|否| Wait["仅等待缺少的分片<br/>继续处理其他独立消息"]
    Ready -->|是| Merge["按词表位置汇总完整结果"]
    style Local fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Wait fill:#fff1d6,stroke:#a96818,color:#603b09
    style Merge fill:#e5efff,stroke:#4172ae,color:#173a65
```

**TP4 时间示例。** 从同一时刻起算，Worker 0、1、2、3 的完整应答分别在 100、20、30、40 ms 就绪。按[第 2 处规则](#worker-replies)，通信线程可以依次处理 1、2、3、0 的应答。若本次计算需要全部四份结果，忽略读取和校验开销，两种接收方式都要到 100 ms 才能收齐。乱序接收让先到的消息能提前处理，实际性能收益仍需测量。

<a id="worker-connection-ownership"></a>

#### 9.2.3 进程组通信与加锁范围

**由 GPU Worker 通信线程独占本副本的 Worker 控制连接，取消覆盖整个计算及通信等待过程的进程组互斥锁。** 这项约定适用于 C++ 协调进程与 GPU Worker 之间的通信。Python 服务连接和 Worker 之间的集合通信沿用原有分工。见[图 60](#fig-worker-connection-ownership)。

当前进程组[分别保护启停和连接操作 process_group.cpp:397](../../src/distributed/process_group.cpp#L397)。计算指令[持锁等待应答 process_group.cpp:617](../../src/distributed/process_group.cpp#L617)时，监控线程也需要[取得同一把锁 process_group.cpp:946](../../src/distributed/process_group.cpp#L946)才能[发送心跳 process_group.cpp:964](../../src/distributed/process_group.cpp#L964)。迁移时按以下五条规则处理。

1. **通信线程独占连接。** 协调进程中只有[线程 3](#coordinator-threads)可以读写本副本所有 Worker 的控制连接。见 [TP-04L3j](../../project/TODO.md#tp-04l3j)。
2. **其他线程通过消息提交通信任务。** 调度与控制线程提交执行计划、查询或收尾任务，通过返回的事件取得结果，不直接读取 Worker 应答。
3. **心跳、状态查询和计算指令统一收发。** 通信线程按[第 2 处规则](#worker-replies)匹配和分发应答，保持执行计划和集合通信要求的顺序。
4. **计算和通信等待期间不持续持有进程组通信锁。** 等待某个 Worker 的计算结果时，通信线程仍可处理其他就绪连接上的消息。依赖该结果的操作须等到有效应答到达。见 [TP-04L3k](../../project/TODO.md#tp-04l3k)。
5. **共享数据和进程生命周期保留必要同步。** 线程间交接消息时保护共享数据。进程组启动、停止和故障清理时，协调连接的使用与关闭，防止重复回收或访问已关闭的连接。见 [TP-04L3l](../../project/TODO.md#tp-04l3l) 和 [TP-04L3m](../../project/TODO.md#tp-04l3m)。

<a id="fig-worker-connection-ownership"></a>

**图 60　GPU Worker 控制连接与同步保护范围**

```mermaid
flowchart TD
    Control["线程 2 · 调度与控制"] -->|提交任务| Handoff["线程间消息交接<br/>保护共享数据"]
    Handoff -->|转交任务| IO["线程 3 · GPU Worker 通信<br/>独占连接，统一收发心跳、查询和计算指令"]
    IO -->|返回匹配的事件| Handoff
    Handoff -->|交付结果| Control
    Life["进程组启动、停止与故障清理"] -.->|协调连接使用与关闭| IO
    IO <-->|Decode 应答尚未到达| W0["Worker 0"]
    IO <-->|可继续接收心跳应答| W1["Worker 1"]
    style IO fill:#e5efff,stroke:#4172ae,color:#173a65
    style Handoff fill:#fff1d6,stroke:#a96818,color:#603b09
    style Life fill:#fff1d6,stroke:#a96818,color:#603b09
```

按[第 3 处规则](#worker-connection-ownership)，Worker 0 的 Decode 尚未完成时，线程 3 可以先处理 Worker 1 已到达的心跳应答。若本轮计算需要 Worker 0 的结果，线程 2 仍须等到该结果就绪才能完成汇总。

<a id="request-kv-cleanup"></a>

#### 9.2.4 请求收尾与全组 KV 查询

**WeaveInfer 进程后端取消正常请求结束后的额外全组同步 KV 查询。** 判断 A 能否结束时，只核对 A 在各参与卡上的资源归还情况和其余清理工作。B 可以继续持有自己的 KV，公共缓存也可以保留可复用的前缀。见[图 61](#fig-request-kv-cleanup)。

当前普通 TP 通过 [process_generation.cpp:241](../../src/distributed/process_generation.cpp#L241) 提交一次收尾。进程组在 [process_group.cpp:669](../../src/distributed/process_group.cpp#L669) 接收并校验各卡状态，Qwen3 适配层保留这份回执。[tp_generate.cpp:180](../../tools/src/tp_generate.cpp#L180) 用它核对请求占用和生成 Graph 报告，正常生成结束后不再追加两次全组查询。启动诊断、外部 PD 操作、显式清理与卸载后仍按需查询。等待整组收尾应答期间，当前会话尚不能处理下一次生成。见 [TP-04L3n](../../project/TODO.md#tp-04l3n)。

1. **按请求独立回收。** 各 Worker 确认相关设备访问结束后，归还 A 的独占资源使用权，解除 A 对[共享前缀](#prefix-cache-ownership)的引用。B 的引用和独占页保持有效。见 [TP-04L3o](../../project/TODO.md#tp-04l3o)。
2. **逐卡异步确认。** 通信线程转交回收事件，生命周期管理模块按[请求 UUID、Worker 和资源代次](#release-idempotency)核对。只有 A 的所有参与卡均为 `UNALLOCATED` 或 `RELEASED` 且其余清理完成，A 才能[进入 `FINISHED`](#resource-finish-gate)。
3. **其他请求独立推进。** 等待确认期间 A 保持 `FINISHING`。B 的资源和计算依赖满足时[继续执行](#nonblocking-cleanup)，不得复用 A 尚未安全归还的资源。见 [TP-04S1](../../project/TODO.md#tp-04s1)。
4. **保留[按需只读查询](#ipc-query-state)。** 异常恢复、运行诊断和内存泄漏检查时，可查询相关 Worker。需要核对全组时，各卡独立应答。归还结果[无法确认](#resource-state-unknown)时隔离对应资源，禁止凭超时认定已归还。见 [TP-04L3d](../../project/TODO.md#tp-04l3d) 和 [TP-04L3p](../../project/TODO.md#tp-04l3p)。

<a id="fig-request-kv-cleanup"></a>

**图 61　A 收尾时保留 B 的 KV 和共享前缀**

```mermaid
flowchart TD
    Batch["同一副本内 A、B 共享只读前缀<br/>各自持有独占 KV 页"]
    Batch --> A["A 停止生成，进入 FINISHING"]
    Batch --> B["B 保留独占页和共享前缀引用"]
    A --> Free["各 Worker 确认 A 的设备访问已结束<br/>归还 A 的独占资源，解除 A 的引用"]
    Free --> Ack["逐卡异步报告 A 的回收结果<br/>按请求、Worker 和资源代次核对"]
    Ack --> Ready{"A 的所有参与卡均未分配或已归还<br/>且其他清理已完成？"}
    Ready -->|是| Done["A 进入 FINISHED<br/>无需额外全组 KV 查询"]
    Ready -->|否| Wait["A 保持 FINISHING<br/>等待缺少的确认或清理完成"]
    Wait -->|收到进度更新| Ready
    B --> Decode["资源和依赖满足时继续 Decode<br/>无需等待 A 结束"]
    style Done fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Decode fill:#e5efff,stroke:#4172ae,color:#173a65
    style Wait fill:#fff1d6,stroke:#a96818,color:#603b09
```

按[第 4 处规则](#request-kv-cleanup)，如果保留同一前缀的两个请求中只有 A 结束，请求侧对该前缀的引用从 2 份减为 1 份。B 仍可读取这个前缀。检查 A 是否泄漏时，应核对 A 是否仍持有引用，不能要求该前缀从显存中消失。

<a id="session-concurrency"></a>

#### 9.2.5 常驻会话并发收发

**同一推理副本内，A 的生成过程不得阻塞 B 的提交、接收和调度。** B 通过入队检查后，即使本轮资源不足也能进入等待队列。何时加入计算批次由调度器决定。见[图 62](#fig-session-concurrency)。

普通 TP 常驻会话协商并发能力后，Python 在[提交生成请求 qwen3_process_session.py:744](../../tools/weaveinfer/qwen3_process_session.py#L744)后释放提交锁，由[连接读线程 tp_session_io.py:107](../../tools/weaveinfer/tp_session_io.py#L107)按序号和 UUID 分发应答。C++ [服务线程接收命令 tp_service_io.h:148](../../tools/src/tp_service_io.h#L148)，取消事件可独立到达。[HTTP 入口 qwen3_process_server.py:568](../../tools/weaveinfer/qwen3_process_server.py#L568)可直接转发新请求。Qwen3.5 稠密单卡由[控制线程 tp_generation_queue.h:244](../../tools/src/tp_generation_queue.h#L244)处理已到达的生成和取消事件，按[首次入队序号 process_generation.cpp:497](../../src/distributed/process_generation.cpp#L497)选择队首。兼容协议仍逐次执行。详见[步间交接范围](IMPLEMENTATION_PLAN.md#generation-queue)。

1. **保留常驻进程和模型权重。** 同一副本复用已启动的 C++ 协调进程、GPU Worker 和已加载权重。普通请求结束时只[回收该请求的资源](#request-kv-cleanup)。见 [TP-04L3q](../../project/TODO.md#tp-04l3q)。
2. **Python 会话允许连续提交。** Python 等待或转发 A 的结果期间，仍可向同一副本提交 B。取消覆盖整次生成的互斥锁，保留消息读写和共享数据所需的同步保护。见 [TP-04L3r](../../project/TODO.md#tp-04l3r)。
3. **C++ 服务通信线程持续接收。** [线程 1](#coordinator-threads)接收 B 后将事件交给线程 2，继续收发其他请求和响应，无需等待 A 结束。见 [TP-04L27a](../../project/TODO.md#tp-04l27a)。
4. **分开处理接收、调度和执行。** 线程 2 负责[入队检查](#kv-rejection-timing)、准入和组批，线程 3 向 GPU Worker 下发执行计划并接收结果。接收 B 不会打断 A 的在途计算。见 [TP-04L27b](../../project/TODO.md#tp-04l27b) 和 [TP-04L27c](../../project/TODO.md#tp-04l27c)。
5. **按请求返回结果。** 用[内部请求 UUID](#request-id)关联流式 Token、最终结果和错误。Python 将事件转给对应的调用方。不同请求的事件可以交错到达，每个请求内部保持 Token 顺序。结果消息沿用 [JSON 编码](#ipc-encoding)。见 [TP-04L3s](../../project/TODO.md#tp-04l3s)。
6. **同一副本允许多个运行中请求。** 调度器按[并发名额和资源预算](#admission-proposal)决定 B 何时加入[运行集合](#request-queues)。有名额且资源充足时，A 尚未结束即可安排 B。名额已满时，B 留在等待队列。见 [TP-04L4](../../project/TODO.md#tp-04l4)。

<a id="fig-session-concurrency"></a>

**图 62　同一常驻会话中提交 B 并分别返回 A、B 的结果**

示例中 A、B 使用同一推理副本。A 先提交，B 生成的内容较短，先返回最终结果。图中 A、B 分别代表两个内部请求 UUID，省略 Worker 执行和逐卡资源归还过程。

```mermaid
sequenceDiagram
    participant A as 调用方 A
    participant B as 调用方 B
    participant P as Python 服务
    participant S as C++ 服务通信
    participant D as C++ 调度与控制
    Note over A,D: A 正在解码，模型保持常驻
    B->>P: 提交 B
    P->>S: 通过同一会话提交 B
    S->>D: 转交 B
    D->>D: B 通过入队检查，进入等待队列
    D-->>S: A 的第 k 个 Token
    S-->>P: A 的第 k 个 Token
    P-->>A: 返回 A 的第 k 个 Token
    Note over D: 后续调度轮次，B 满足准入条件
    D->>D: A 继续 Decode，B 加入运行集合并开始 Prefill
    D-->>S: B 的首个 Token
    S-->>P: B 的首个 Token
    P-->>B: 返回 B 的首个 Token
    D-->>S: B 的最终结果
    S-->>P: B 的最终结果
    P-->>B: 完成 B 的响应
    D-->>S: A 的后续 Token
    S-->>P: A 的后续 Token
    P-->>A: 继续返回 A 的 Token
```

若只有一个并发名额且 A 仍占用它，B 也可在 A 生成期间提交并通过入队检查，但须等到有可用名额才能获准执行。B 的提交和接收见[常驻会话并发收发](#session-concurrency)，候选计划的准备与复核见[图 63](#fig-scheduling-overlap)。

<a id="scheduling-overlap"></a>

### 9.3 调度与 GPU 计算的重叠

**允许[提前提交一轮](#sampling-async)（方案 B）。** 沿用候选计划准备和提交前复核，将真实 Token 的就绪检查放到 Worker 执行前。C++ 协调进程复用[三个核心工作线程](#coordinator-threads)。流程见[图 63](#fig-scheduling-overlap)，验证范围见 [TP-04L28](../../project/TODO.md#tp-04l28)。

| 时机 | 可以做什么 | 必须遵守的条件 |
| --- | --- | --- |
| 第 N 轮计算期间 | 线程 1 接收新请求和取消事件。线程 2 组织第 N+1 轮候选批次，标明各续算请求的输入来源。线程 3 异步收发 Worker 消息 | 计划只记录预期工作量和依赖。提前排队不推进请求的实际计算进度 |
| 提交第 N+1 轮前 | 线程 2 按最新已知事件复核请求资格、[输入映射](#fig-decode-mapping)和[并发、Token、KV 页及模型特有资源预算](#admission-proposal)。复核通过后，由线程 3 向 Worker 提交计划 | 可引用尚在生成的设备端结果。已知失效的任务先移除，重排或调整分块后重新核算。没有可执行任务时沿用[重新调度规则](#kv-reschedule) |
| 执行第 N+1 轮前 | Worker 检查任务仍有效、输入属于目标请求和对应生成步、真实 Token 已就绪、本卡资源可用。按映射组装实际输入，满足相应依赖后启动计算 | 仅等待有依赖的操作。保持[集合通信顺序与本卡安全检查](#coordinator-execution-scope)，不额外等待协调器收到本轮 Token 或再次发令 |

**计划和执行条件发生变化时**

- **请求结束或取消。** 提交前已知 A 结束或取消时，从候选计划移除 A。提交后才发现任务失效时，按[第 12.4 节](#sampling-invalidated)处理已排队的任务、在途计算和迟到结果。见 [TP-04L28a](../../project/TODO.md#tp-04l28a)。
- **资源变化。** A 退出运行集合后可以腾出并发名额，仍在回收的 KV 页须等到[对应卡确认归还](#release-idempotency)后才能复用。若 B 的首块装不下，按既定规则[缩小分块](#kv-prefill-shrink)或暂缓准入。见 [TP-04L28b](../../project/TODO.md#tp-04l28b)。
- **Worker 故障。** 停止下发依赖故障进程组的计划，隔离状态未知的资源，按[故障影响范围](#lifecycle-stop-scope)处理。独立健康副本仍可推进。见 [TP-04L28c](../../project/TODO.md#tp-04l28c)。

**性能评估。** 后续在相同负载下对照串行准备、仅提前准备和提前提交一轮，比较 GPU 空闲间隔、排队时间、首 Token 延迟、逐 Token 延迟和吞吐量，计入复核、重排及通信成本。实际收益尚未测量，见 [TP-04L28d](../../project/TODO.md#tp-04l28d)。

是否提供关闭连续批处理的开关留待接口设计时确认。[调度策略参数](#request-priority)决定等待请求的准入顺序，也决定满足抢占条件后[选择抢占对象的顺序](#kv-preemption-selection)。

<a id="fig-scheduling-overlap"></a>

**图 63　CPU 提前提交一轮，Worker 满足依赖后执行**

以请求 A 连续解码为例。第 N+1 轮计划可以先到达 Worker，真实输入由第 N 轮采样提供。

```mermaid
flowchart TD
    Start["第 N 轮开始"] --> GPU["Worker 执行 A 的 Decode"]
    Start --> Prep["CPU 组织第 N+1 轮批次<br/>准备 A 的输入映射"]
    Prep --> Review{"请求、映射和预算<br/>通过提交前复核？"}
    Review -->|是| Send["提前提交一轮<br/>第 N+1 轮计划在 Worker 排队"]
    Review -->|否| Revise["撤销失效安排，重新核算"]
    Revise -->|有可执行任务| Review
    Revise -->|暂无可执行任务| Wait["按重新调度规则处理"]
    GPU --> Result["GPU 采样<br/>保留第 N 轮真实 Token"]
    Result -.->|异步回传| Report["协调器接收第 N 轮结果"]
    Result --> Check["Worker 核对任务有效性和输入来源<br/>检查本卡资源及跨卡依赖"]
    Send --> Check
    Check -->|依赖满足| Run["在设备端组装输入<br/>执行第 N+1 轮 Decode"]
    Check -->|任务失效| Stop["按失效任务规则处理"]
    style GPU fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Send fill:#e5efff,stroke:#4172ae,color:#173a65
    style Run fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Check fill:#fff1d6,stroke:#a96818,color:#603b09
```

虚线表示异步回传。Worker 等待实际依赖期间，其他独立任务可继续推进。若提交前已知 A 结束，可移除 A 并重新评估 B 的首块，仍在回收的页不得提前复用。若提交后才发现任务失效，处理细节见[第 12.4 节](#sampling-invalidated)。

[返回目录](#contents) · [下一章：进程通信与集合通信](#ipc-protocol)

<a id="ipc-protocol"></a>

## 10 进程通信与集合通信

**进程通信协议由所有模型共用。** 各模型复用进程间传递请求、指令、执行结果和错误的协议。GPU 工作进程通过[统一模型执行接口](#model-executor)调用具体模型。协议解耦由 [TP-04P](../../project/TODO.md#tp-04p) 跟踪。

[公共指令集与消息格式](#ipc-commands) · [模型特殊能力的扩展](#ipc-extensions) · [两条通信链路的编码格式](#ipc-encoding) · [GPU 集合通信的管理边界](#ipc-collectives)

<a id="ipc-design"></a>

两条进程通信链路由 [TP-04Q](../../project/TODO.md#tp-04q) 统一跟踪。

阅读协议时先区分**消息**与**设备数据**。协调器发送跨进程指令，Worker 在本地按[模型执行接口](#model-executor)调用执行器。模型层需要交换的张量通过[集合通信](#ipc-collectives)直接在参与卡之间传递。

<a id="ipc-commands"></a>

### 10.1 公共指令集与消息格式

**WeaveInfer 进程后端由 C++ 推理协调器通过以下七条公共指令向 GPU Worker 下发模型和请求操作。** 各模型共用指令名和操作含义。左栏列出[现有 Qwen3 指令 process_protocol.h:25](../../src/distributed/process_protocol.h#L25)，中栏为迁移目标，见 [TP-04Q1](../../project/TODO.md#tp-04q1)。

| 现有指令 | 公共指令 | GPU Worker 收到后执行的操作 |
| --- | --- | --- |
| `LoadQwen3` | `LoadModel` | 加载本卡模型权重，准备执行环境 |
| `BeginQwen3Request` | `BeginRequest` | 为已准入的请求创建独立的执行上下文 |
| `PrefillQwen3`、`DecodeQwen3` | [`ExecuteBatch`](#ipc-execute-batch) | 执行本轮批次计划，可包含多个请求的 Prefill 分块和 Decode 步 |
| `EndQwen3Request` | `EndRequest` | 停止该请求的后续提交，按[回收规则](#model-release-feedback)清理本卡资源并反馈进度 |
| `QueryQwen3Request` | [`QueryState`](#ipc-query-state) | 按指定范围只读报告本卡运行情况、请求进度或资源占用 |
| `ClearQwen3Prefix` | `ClearCache` | 清理指定范围的缓存，保护仍在使用的资源 |
| `UnloadQwen3` | [`UnloadModel`](#ipc-unload) | 确认相关访问结束后卸载当前模型，保留 Worker 进程 |

**指令与函数分开定义。** 本章约定跨进程传递的操作。Worker 收到指令后，在本进程内通过[第 11 章统一模型执行接口](#model-executor)调用相应函数。两者可以同名，也可以由一条指令调用多个函数。请求上下文由 `BeginRequest` 建立，首次及后续 Prefill 的计算范围均由 `ExecuteBatch` 指定，避免重复执行首块。

沿用[第 8.8 节的混排示例](#mixed-batch)，协调器在同一条 `ExecuteBatch` 中安排 A 解码一步、B 预填充 512 个 Token。各卡按同一请求顺序和分块范围执行，分别维护 A、B 的进度。见[图 65](#fig-ipc-execute-batch)。

<a id="ipc-message-format"></a>

#### 10.1.1 公共消息头

**C++ 协调器与 GPU Worker 之间的消息采用统一的六字段消息头，全项目所有模型共用。** 沿用[现有发送格式 process_group.cpp:217](../../src/distributed/process_group.cpp#L217)中的字段含义，迁移验证见 [TP-04Q2](../../project/TODO.md#tp-04q2)。字段类型、字节长度和内存布局按[详细设计安排](#development-and-validation)集中确定。

| 公共字段 | 含义 |
| --- | --- |
| 协议标识（Magic） | 识别本协议的消息 |
| 协议版本（Version） | 检查收发双方的协议兼容性 |
| 消息类型（Kind） | 区分具体指令、应答和错误等消息 |
| 消息体长度（Payload Length） | 确定本条消息头之后需要读取的消息体字节数 |
| 会话 ID（Session ID） | 标识本次进程组会话，区分重启前后的消息 |
| 指令序号（Sequence） | 在会话内标识一次指令，关联相应的应答 |

**请求信息按条目放入消息体。** 同一批次的各请求共用指令序号，各自的记录携带[内部请求 UUID](#request-id)，涉及生成时记录生成步，涉及资源时记录[资源代次](#resource-generation)。例如 A 解码一步、B 继续预填充时，两者的进度可以不同，见[图 64](#fig-ipc-header)。

**协调器通过已校验的独立连接识别 Worker。** 沿用[启动时的身份校验 process_group.cpp:1040](../../src/distributed/process_group.cpp#L1040)，按当前会话中接收消息的连接确定来源 Rank，公共消息头不另设 Worker 编号。处理[乱序应答](#worker-replies)时仍须核对来源。

<a id="fig-ipc-header"></a>

**图 64　一条批次指令共用一个消息头，每个请求各有一条记录**

```mermaid
flowchart TD
    Message["发给一张卡的 ExecuteBatch 消息"]
    Message --> Header["公共消息头<br/>协议标识、协议版本、消息类型 ExecuteBatch<br/>消息体长度、会话 ID、指令序号 100"]
    Message --> Body["消息体<br/>本轮请求列表，依次为 A、B"]
    Body --> A["UUID-A · DECODE · 资源代次 2<br/>位置 1024，计算 1 个 Token<br/>读取 GPU 上第 9 个输出 Token<br/>生成第 10 个输出 Token"]
    Body --> B["UUID-B · PREFILL · 资源代次 1<br/>位置 1536，计算 512 个 Token<br/>读取原始输入分块<br/>本块不生成输出"]
    style Header fill:#fff1d6,stroke:#a96818,color:#603b09
    style Body fill:#e1f3ef,stroke:#28776a,color:#133e38
```

沿用[图 65](#fig-ipc-execute-batch)的例子。100 标识这次批次指令。下一轮即使仍有 A 和 B，指令序号也会变化，两个请求各自的 UUID 保持不变。[六项下发信息](#ipc-execute-batch)属于消息体，两个请求共用一个[公共消息头](#ipc-message-format)。

<a id="ipc-payload"></a>

#### 10.1.2 消息体设计原则

本节适用于 WeaveInfer 进程后端的 C++ 推理协调器与 GPU Worker。具体字段名称、数据类型、可省略条件和字节布局留到[详细设计阶段](#development-and-validation)集中确定。

1. **各模型共用消息体定义。** 公共协议描述操作和数据含义，模型特有的计算与状态由[模型执行器](#model-executor)处理。
2. **每条指令单独定义消息体。** 各指令共用[消息头](#ipc-message-format)，分别约定需要下发和返回的内容。允许指令使用空消息体。
3. **请求初始化时传递固定参数。** 协调器在 `BeginRequest` 中传递本次请求的固定采样参数等信息，后续批次复用已建立的上下文，避免逐轮重发。
4. **一条批次指令支持多请求混排。** [`ExecuteBatch`](#ipc-execute-batch) 可同时安排不同请求的 Prefill 分块和 Decode 步，每个请求独立描述计算任务。
5. **优先引用 GPU 已持有的数据。** 通过标识或[位置映射](#fig-decode-mapping)引用设备端数据。Worker 核对归属和可用性后读取，避免将采样 Token 传回 CPU 再下发。
6. **各 Worker 独立反馈必要信息。** 各卡分别报告执行进度、必要的资源变化和异常。[普通 TP](#tp-sampling) 的 GPU 采样结果仅由组内 Rank 0 按请求和生成步异步回报一次。

<a id="ipc-payload-roles"></a>

#### 10.1.3 七条指令的下发与应答职责

| 公共指令 | C++ 推理协调器下发 | GPU Worker 反馈 |
| --- | --- | --- |
| `LoadModel` | 模型路径、模型类型、并行配置、资源限制和运行参数 | 加载结果、本卡资源容量和[当前支持的模型能力](#ipc-extensions) |
| `BeginRequest` | 内部请求 UUID、资源代次、输入 Token 或其引用、[固定采样参数](IMPLEMENTATION_PLAN.md#sampling-begin-frame)及[缓存恢复信息](#model-cache-restore) | 请求上下文创建结果、实际恢复进度和资源使用情况 |
| [`ExecuteBatch`](#ipc-execute-batch) | 本轮请求列表，以及各请求的执行阶段、计算范围、输入来源、生成步和资源代次 | [逐请求执行进度、采样结果、必要的资源变化和异常](#ipc-batch-reply) |
| `EndRequest` | 内部请求 UUID、资源代次和已确定的结束原因 | 本卡[回收完成、进行中或失败](#model-release-feedback)。未完成时异步反馈后续进度，失败时说明原因 |
| [`QueryState`](#ipc-query-state) | 选定 Worker 后指定查询对象和范围 | 按范围只读报告本卡运行情况、请求进度和资源占用 |
| `ClearCache` | 缓存类型和清理范围 | 清理结果和实际回收情况，保护仍在使用的资源 |
| [`UnloadModel`](#ipc-unload) | 空消息体，卸载当前模型 | 返回卸载结果，失败时说明原因。卸载成功后保留 Worker 进程 |

表中列出各指令需要表达的信息。执行进度、资源变化和采样结果可按[已有的应答处理规则](#worker-replies)独立反馈，无需为凑齐一条应答而等待其他卡。协议核对见 [TP-04Q6](../../project/TODO.md#tp-04q6)。

<a id="ipc-execute-batch"></a>

##### 一条指令如何描述两个请求

**WeaveInfer 进程后端各模型共用 `ExecuteBatch`，由 C++ 推理协调器在一条指令中下发本轮批次计划。** 消息体按执行顺序列出请求，每条请求记录独立描述本轮任务。下表沿用[图 65](#fig-ipc-execute-batch)的混合批次，消息结构见[图 64](#fig-ipc-header)，验证范围见 [TP-04Q5](../../project/TODO.md#tp-04q5)。

| 下发信息 | 含义 | 请求 A | 请求 B |
| --- | --- | --- | --- |
| 本轮请求列表 | 按顺序列出参与本轮计算的[内部请求 UUID](#request-id) | 第 1 项，UUID-A | 第 2 项，UUID-B |
| 执行阶段 | 本轮对该请求执行的计算 | `DECODE` | `PREFILL` |
| 计算范围 | 本轮输入的起始位置和 Token 数量，示例从 0 编号 | 从位置 1024 开始，计算 1 个 Token | 从位置 1536 开始，计算 512 个 Token |
| 输入来源 | Worker 从哪里取得本轮计算所需的 Token | GPU 上保留的 A 的第 9 个输出 Token | B 的原始输入中位置 1536 至 2047 的 Token |
| 生成步 | 涉及生成时，标明本次要产生该请求的第几个输出 Token | 生成第 10 个输出 Token | 本块只处理输入，不生成输出 |
| 资源代次 | 标识该请求[本次资源分配周期](#resource-generation)，防止旧任务访问重新分配的资源 | 第 2 代 | 第 1 代 |

示例中 A 的提示词有 1016 个 Token，已生成 9 个。第 9 个输出 Token 位于 1024，Worker 用它计算第 10 个输出 Token。B 已处理 8192 个输入 Token 中的 1536 个，本轮处理后进度达到 2048。两项合计占用 513 个 Token 的预算。

[提前提交](#sampling-async)时，协调器可以先标明输入来源。Worker 按请求和生成步找到对应的 GPU 采样结果，确认真实 Token 已就绪、资源代次仍匹配后再执行。

<a id="fig-ipc-execute-batch"></a>

**图 65　一条 ExecuteBatch 指令如何安排两个请求**

```mermaid
flowchart TD
    subgraph Coordinator["C++ 推理协调进程"]
        A["请求 A<br/>Decode 1 步"] --> Plan["调度器组批<br/>本轮共计 513 个 Token"]
        B["请求 B<br/>Prefill 512 个 Token"] --> Plan
        Plan --> Command["协调器下发 ExecuteBatch<br/>同一条指令包含 A 和 B"]
    end
    subgraph Worker["GPU Worker，以其中一卡为例"]
        Receive["解析本轮批次计划，准备本卡输入"] --> Execute["调用本卡执行器的 ExecuteBatch 接口<br/>执行混合批次"]
        Execute --> ResultA["A 解码推进 1 步"]
        Execute --> ResultB["B 已处理的输入 Token<br/>从 1536 增至 2048"]
    end
    Command -->|进程间通信| Receive
    style Command fill:#fff1d6,stroke:#a96818,color:#603b09
    style Execute fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中 A、B 均已有执行上下文。橙色框是[公共指令](#ipc-commands)，绿色框是 Worker 内部的执行过程。两个结果框表示同一批次中各请求的进度变化。消息头与请求记录的关系见[图 64](#fig-ipc-header)。

<a id="ipc-batch-reply"></a>

##### 逐请求反馈实际进度

**批次执行反馈。** 沿用上表的普通 TP 示例，各 Worker 独立反馈 A、B 的实际执行进度及本卡必要的资源变化和异常。A 成功生成第 10 个输出 Token 时，仅 Rank 0 向协调器异步回报该结果。B 的输入进度从 1536 增至 2048，本块没有采样结果。见[图 66](#fig-ipc-batch-reply)和 [TP-04Q7](../../project/TODO.md#tp-04q7)。

两条[普通 TP 采样路径](#tp-sampling)沿用相同的回报分工。收到 Rank 0 的 Token 不能代替其他卡的资源归还确认。任务失效时，按[第 12.4 节](#sampling-invalidated)丢弃失效的生成结果，仍处理资源确认和故障报告。

<a id="fig-ipc-batch-reply"></a>

**图 66　普通 TP 混合批次中各卡独立反馈，Rank 0 异步回报采样结果**

```mermaid
flowchart TD
    Plan["ExecuteBatch<br/>A 解码一步，B 预填充 512 个 Token"]
    Plan --> R0["Rank 0 执行本卡任务"]
    Plan --> Others["其余 Rank 分别执行本卡任务"]
    R0 --> Token["仅 Rank 0 异步回报<br/>A 的第 10 个输出 Token"]
    R0 --> Local["Rank 0 的执行进度<br/>必要的资源变化和异常"]
    Others --> Reports["其余各卡独立报告执行进度<br/>必要的资源变化和异常"]
    Token --> Coordinator["C++ 协调器逐条接收<br/>按请求和数据依赖处理"]
    Local --> Coordinator
    Reports --> Coordinator
    style Token fill:#fff1d6,stroke:#a96818,color:#603b09
    style Coordinator fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中箭头表示[信息来源](#ipc-batch-reply)。协调器可先处理已经到达的独立反馈。B 本轮只推进输入进度，协调器无需等待 B 的采样结果。

<a id="ipc-query-state"></a>

##### 按需查询状态

**保留 `QueryState`，仅在异常恢复、状态核对和运行诊断时按需查询。** [正常准入](#multi-request-admission)、批次执行和[请求收尾](#request-kv-cleanup)沿用协调器已维护的状态和 Worker 异步反馈，无需主动查询。见 [TP-04Q4](../../project/TODO.md#tp-04q4)。

| 操作 | 查询范围与约束 |
| --- | --- |
| 协调器选择查询对象 | 通过[已校验的连接](#ipc-message-format)向指定 Worker 发送查询。消息体说明查询范围，查询指定请求时携带内部请求 UUID，核对资源时携带对应的资源代次 |
| Worker 返回本卡信息 | 只报告所查范围内的运行情况、请求执行进度或资源占用。查询不修改请求状态、不推进计算、不解除资源引用 |
| 协调器核对应答 | [逐卡处理应答](#worker-replies)，不额外引入全组同步等待。公共请求状态仍由[请求生命周期管理模块](#request-state-authority)统一更新 |

例如，TP4 中只有 Worker 2 对请求 A 的资源归还结果存疑时，协调器只向 Worker 2 查询 A。若仍无法确认归还，[隔离状态未知的资源](#resource-state-unknown)，其他满足执行条件的请求继续推进。见[图 67](#fig-ipc-query-state)。

<a id="fig-ipc-query-state"></a>

**图 67　TP4 中按需查询 Worker 2 上的请求 A**

```mermaid
flowchart TD
    Ack["A 正在收尾<br/>Worker 0、1、3 已确认归还"]
    Ack --> Check["仅 Worker 2 的归还结果需要核实"]
    Check --> Query["协调器只向 Worker 2 发送 QueryState<br/>指定 A 的 UUID 和资源代次"]
    Query --> Read["Worker 2 只读报告本卡记录"]
    Read --> Verify["生命周期管理模块核对 A 的回收进度"]
    Ack --> B["B 的资源和依赖已满足<br/>继续计算，无需等待查询结果"]
    style Query fill:#fff1d6,stroke:#a96818,color:#603b09
    style B fill:#e1f3ef,stroke:#28776a,color:#133e38
```

只有需要核实时才发起[查询](#ipc-query-state)。A 仍须满足[请求结束条件](#resource-finish-gate)，查询超时或缺少记录都不能证明资源已归还。

<a id="ipc-unload"></a>

##### 卸载模型的前置条件

**保留独立的模型卸载指令 `UnloadModel`，全项目共用。** 首轮每个 Worker 同时只服务一个模型，卸载目标就是当前模型。见 [TP-04Q3](../../project/TODO.md#tp-04q3)。

| 消息 | 内容 |
| --- | --- |
| 协调器下发卸载指令 | 只发[公共消息头](#ipc-message-format)，消息体长度为 0，省略目标模型和卸载要求 |
| Worker 卸载成功 | 返回成功应答，保留 Worker 进程 |
| Worker 卸载失败 | 返回失败应答并附带原因 |

协调器停止为当前模型接单，完成请求收尾。各 Worker 确认相关计算、通信和缓冲区访问结束后，清理本卡执行器、模型工作区和权重。正常停服时，协调器再单独发送 `Shutdown` 关闭进程组，见[图 4](#fig-worker-lifecycle)。[模型休眠与唤醒](#model-sleep)留作独立扩展。

现有 Qwen3 进程后端已采用[空消息体卸载请求 process_group.cpp:1239](../../src/distributed/process_group.cpp#L1239)，Worker 分别处理[卸载模型 tp_worker.cpp:918](../../tools/src/tp_worker.cpp#L918)和[关闭进程 tp_worker.cpp:955](../../tools/src/tp_worker.cpp#L955)。迁移时沿用这一分工，将卸载操作接入公共协议。

<a id="ipc-reply-correlation"></a>

#### 10.1.4 应答关联

**C++ 推理协调器复用已有的六种关联信息，按以下八条规则处理 GPU Worker 的应答。** 同一条指令可以收到多张卡、多个请求的反馈。协调器按反馈内容逐项核对，无需新增标识或全组同步等待。见[图 68](#fig-ipc-reply-correlation)和 [TP-04L3f](../../project/TODO.md#tp-04l3f)。

1. **定位原指令。** 应答的[公共消息头](#ipc-message-format)携带原指令的会话 ID 和指令序号。即使序号相同，旧会话的应答也不能用于当前会话。
2. **核对来源 Worker。** 通过已校验的通信连接识别来源 Rank，确认该 Worker 参与了对应操作。
3. **核对请求。** 涉及具体请求时，按[内部请求 UUID](#request-id)匹配原指令中的请求记录。同批次内的请求共用指令序号，批次重排后仍按 UUID 识别。
4. **核对生成步。** 涉及生成结果时，核对该请求对应的生成步。普通 TP 的采样结果沿用[仅由 Rank 0 回报](#ipc-batch-reply)的约定。
5. **核对资源代次。** 涉及资源操作时，按请求、Worker 和[资源代次](#resource-generation)核对分配记录。旧代次的回收确认不能释放新代次的资源。
6. **允许乱序接收。** [独立反馈及时转交](#worker-replies)，有数据依赖的操作只等待所需的有效结果。接收顺序不改变计算和集合通信顺序。
7. **防止重复生效。** 同一结果只处理一次。迟到但仍有效的反馈按原操作处理，[失效的生成结果](#sampling-invalidated)不得推进请求。仍须独立核对资源确认和故障报告。
8. **记录无法匹配的应答。** 协调器记录异常，不得据此更新请求状态、确认资源已归还或补足其他 Worker 缺失的应答。公共请求状态仍由[请求生命周期管理模块](#request-state-authority)统一更新。

例如，指令 100 同时安排 A 解码和 B 预填充。即使先收到指令 102 的查询结果，随后到达的 A 第 10 步采样结果仍可有效。若该结果重复送达，不能再次输出 Token。同属指令 100 的 B 的预填充进度仍须单独处理。

<a id="fig-ipc-reply-correlation"></a>

**图 68　同一会话内，乱序应答按原指令和请求分别处理**

```mermaid
sequenceDiagram
    participant C as C++ 推理协调器
    participant W0 as Worker 0
    participant W2 as Worker 2
    C->>W0: 100 执行批次 A、B
    C->>W2: 100 执行批次 A、B
    C->>W2: 101 结束请求 C
    C->>W2: 102 按需查询请求 D
    W2-->>C: 102 D 的本卡状态
    W2-->>C: 101 C 在本卡的回收确认
    W0-->>C: 100 A 第 10 步的采样结果
    W0-->>C: 100 A 第 10 步的相同结果再次到达
    Note over C: 已处理该结果，不重复输出
    W2-->>C: 100 B 的预填充进度达到 2048
    Note over C: B 的进度独立处理
```

图中只展示部分连接和消息。协调器按[应答关联规则](#ipc-reply-correlation)核对各条反馈。Worker 2 对 C 的确认只覆盖本卡对应的资源代次，其他参与卡仍须分别确认。

<a id="ipc-follow-up"></a>
<a id="ipc-timeout-retry"></a>

#### 10.1.5 超时与重试

指令超时只表示协调器在规定时间内未收到有效应答，不能据此断定 Worker 未执行指令、执行失败或已释放资源。用户请求本身的时限由[请求生命周期管理模块](#stop-coordination)处理，收尾期间的通信超时不得改写[已确定的结束原因](#finish-reason-update)。

1. **全项目共用。** C++ 推理协调器统一跟踪各 Worker 的指令发送、应答和截止时间，各模型复用相同规则。
2. **按指令类型配置超时。** 模型加载、批次计算和资源回收等操作可分别设置等待时限。
3. **仅在安全时自动重试。** 按下表判断能否重发。结果不明且不能安全重发时，优先按需核实状态。见 [TP-04Q8](../../project/TODO.md#tp-04q8)。
4. **只重试缺少确认的 Worker。** 原会话和连接仍可用时，为重试分配新的指令序号，保持原操作对象不变。已经确认的卡无需再次参与。
5. **同时限制次数和总等待时间。** 从首次发送起计时。重发或收到进度反馈均不延长总时限。确认完成后立即停止重试。见 [TP-04Q9](../../project/TODO.md#tp-04q9)。
6. **保留足够长的回收记录。** 各卡[已完成的回收记录](#request-retention)须覆盖整个重试窗口及在途消息处理时间。保留期届满且记录不再被使用时，才可在本卡后台清理。
7. **不增加全组同步等待。** 协调器异步跟踪缺失的确认，其余满足依赖的请求和本卡独立任务继续推进。
8. **按实际影响范围恢复。** 达到总等待上限，或最后一次重试也超时，按[故障影响范围](#lifecycle-stop-scope)处置。发现 Worker 崩溃或连接损坏时立即进入故障恢复。无法核实安全性的资源保持 [`UNKNOWN` 并隔离](#resource-state-unknown)，独立健康副本继续服务。

| 公共指令 | 超时后自动重试 | 处理依据 |
| --- | --- | --- |
| `LoadModel` | 默认禁止 | 先核实加载状态，避免重复加载权重和分配显存 |
| `BeginRequest` | 默认禁止 | 先核实上下文是否已建立，避免重复创建 |
| `ExecuteBatch` | 禁止盲目重发 | 批次可能已推进，重复执行可能重复写入 KV 或破坏集合通信顺序，禁止只向缺少应答的卡补发计算 |
| `EndRequest` | 允许幂等重试 | 沿用[同一次资源归还记录](#release-idempotency)，不重复释放资源或扣减引用 |
| `QueryState` | 允许有限重试 | [查询只读](#ipc-query-state)，仅向仍需核实的 Worker 重发 |
| `ClearCache` | 默认禁止 | 缓存内容和引用可能已经变化，先核对实际清理范围 |
| `UnloadModel` | 默认禁止 | 先核实模型是否已卸载，避免重复释放模型资源 |

**资源归还示例。** TP4 中仅 Worker 2 的归还确认缺失时，若结果无法核实，生命周期管理模块将该卡对应资源记为 `UNKNOWN`，请求 A 保持 `FINISHING`。协调器只向 Worker 2 重发 `EndRequest`。新旧指令按[应答关联规则](#ipc-reply-correlation)分别匹配，按同一请求 UUID、Worker、资源代次和具体使用权或引用核对同一次归还。先后收到两次有效确认也只记一次。见[图 80](#fig-release-retry)。

若 Worker 明确反馈[回收进行中](#model-release-feedback)，协调器继续异步跟踪，不重复下发。Worker 已完成回收且记录可核实时，只补发确认。只有所有参与卡都满足[请求结束条件](#resource-finish-gate)且其他清理完成后，A 才能进入 `FINISHED`。

<a id="ipc-retry-candidates"></a>

**资源归还的首版候选参数。** 下表仅用于实施和测试评估，尚未确定为默认值。其他指令的时限独立配置。

| 参数 | 候选值 |
| --- | ---: |
| 首次应答超时 | 10 秒 |
| 最大重试次数（不含首次发送） | 2 次 |
| 两次重试之间的间隔 | 10 秒 |
| 从首次发送起的总等待上限 | 30 秒 |
| 本卡已完成回收记录的保留时间 | 60 秒 |

按这组候选值，若连接正常且始终无有效应答，第 0 秒首次发送，第 10 秒和第 20 秒分别重试，第 30 秒停止等待并进入故障恢复。[记录清理](#fig-request-retention)仍须满足第 6 条，不能单凭时间到期解除资源隔离。

<a id="ipc-extensions"></a>

### 10.2 模型特殊能力的扩展

**WeaveInfer 进程后端优先采用方案 A，在现有消息体中增加可选字段。保留方案 B，允许为独立操作新增公共指令。** 具体选择见[图 69](#fig-ipc-extensions)。

1. **保持[七条公共指令](#ipc-commands)的基本职责稳定。** 支持新功能时，已有请求继续沿用原有操作语义。
2. **额外参数优先用可选字段传递。** 在负责该操作的指令中携带扩展信息，未使用该功能的请求无需携带这些字段。
3. **独立操作才考虑新增公共指令。** 只有功能具有独立执行流程和生命周期、需要协调器单独下发和跟踪时，才评估新增指令。
4. **按功能定义扩展。** 多模态、MTP 等功能由支持它们的模型共用，避免为每个模型分别定义同一功能的字段或指令。
5. **加载时报告能力。** 各 GPU Worker 在 [`LoadModel` 应答](#ipc-payload-roles)中向 C++ 推理协调器报告当前模型和运行配置支持的能力。见 [TP-04Q11](../../project/TODO.md#tp-04q11)。
6. **缺少必要能力时明确报错。** 协调器依据上报信息核对请求要求。接收端若不支持必要能力，须明确返回错误，禁止静默忽略。例如，不能丢弃图片后仅按文字生成回答。见 [TP-04Q12](../../project/TODO.md#tp-04q12)。
7. **模型内部计算留在执行器中。** [模型执行器](#model-executor)能独立完成的计算和状态维护无需增加协议字段或指令。

例如，图文请求可在 `BeginRequest` 中附带图片引用及其在输入中的位置，纯文本请求沿用原消息体。Qwen3.5 执行器能在本卡完成的混合注意力计算、卷积历史和递归状态更新，继续由执行器处理。扩展边界见 [TP-04Q10](../../project/TODO.md#tp-04q10)。

多模态的具体流程和协议扩展留到对应功能设计时确定。[第 18.1 节](#mtp-architecture)确认 MTP 优先扩展现有 `ExecuteBatch`，按[第 18.2 节](#mtp-verification)区分计划预测数量、实际验证位置和有效输出。具体字段留到协议实现时确定。

<a id="fig-ipc-extensions"></a>

**图 69　模型特殊能力如何接入公共协议**

```mermaid
flowchart TD
    Feature["模型新增一项能力"] --> Local{"执行器能否利用已有输入<br/>在本地独立完成？"}
    Local -->|能| Internal["执行器内部处理<br/>公共协议保持不变"]
    Local -->|不能| Independent{"是否有独立的执行流程和生命周期<br/>需要协调器单独下发和跟踪？"}
    Independent -->|否| Fields["方案 A · 优先采用<br/>在现有指令中增加可选字段"]
    Independent -->|是| Command["方案 B · 按需评估<br/>新增按功能定义的公共指令"]
    style Fields fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Command fill:#fff1d6,stroke:#a96818,color:#603b09
```

图中展示[协议设计时的选择](#ipc-extensions)。运行时，字段可选表示不使用该能力的请求可以省略字段。若请求依赖该能力，接收端必须支持它或明确报错。

<a id="ipc-encoding"></a>

### 10.3 两条通信链路的编码格式

**WeaveInfer 进程后端优先沿用现有编码方案。** 一次生成请求可能跨越多轮计算。协调器每轮都要向各卡下发 Prefill、Decode 执行计划并接收反馈，因此第二条链路对编解码开销更敏感。见[图 70](#fig-ipc-encoding)。

| 通信链路 | 编码格式 | 传递的内容 | 验证范围 |
| --- | --- | --- | --- |
| Python 服务 ↔ C++ 推理协调器 | JSON | 生成请求、流式结果、最终结果和错误 | [TP-04Q13](../../project/TODO.md#tp-04q13) |
| C++ 推理协调器 ↔ GPU Worker | 二进制 | [公共消息头](#ipc-message-format)、各指令的[消息体和应答](#ipc-payload-roles) | [TP-04Q14](../../project/TODO.md#tp-04q14) |

1. **按链路选择编码。** 两条链路可以分别调整编码方式，互不要求采用相同格式。
2. **编码与模型解耦。** 各模型复用所在链路的编解码逻辑，特殊能力遵循[第 10.2 节](#ipc-extensions)的扩展规则。
3. **消息语义与编码分离。** 协议定义操作含义、请求归属和应答规则，编解码层负责在消息与字节之间转换。跨链路传递同一请求时保持[内部 UUID](#request-id)一致。
4. **大规模数据优先传引用。** 可通过共享内存、数据引用或[位置映射](#fig-decode-mapping)访问已有数据时，避免逐轮重复序列化。例如，下一轮 Decode 可引用 GPU 已持有的采样结果。见 [TP-04Q15](../../project/TODO.md#tp-04q15)。
5. **保留第一条链路改用二进制编码的能力。** 后续可根据性能测试评估是否替换 JSON，保持请求和结果的业务语义不变。

Python 常驻会话协商并发能力后使用[长度前缀和 UTF-8 JSON 发送请求 tp_session_io.py:43](../../tools/weaveinfer/tp_session_io.py#L43)，并[读取 JSON 应答 tp_session_io.py:107](../../tools/weaveinfer/tp_session_io.py#L107)。[取消帧 tp_session_io.py:62](../../tools/weaveinfer/tp_session_io.py#L62)携带原命令序号和请求 UUID，旧版保留[独立取消数据报 qwen3_process_session.py:165](../../tools/weaveinfer/qwen3_process_session.py#L165)。对外的 DELETE 入口及响应见[取消接口设计](#cancel-interface-details)。协调器与 Worker 通过二进制消息头和消息体[发送 process_group.cpp:217](../../src/distributed/process_group.cpp#L217)及[接收 process_group.cpp:249](../../src/distributed/process_group.cpp#L249)消息。

<a id="fig-ipc-encoding"></a>

**图 70　两条通信链路的编码格式**

```mermaid
flowchart TD
    Service["Python 服务进程"]
    Coordinator["C++ 推理协调进程<br/>按轮组织批次，按请求返回结果"]
    Worker["GPU Worker<br/>执行本卡任务"]
    Service -->|JSON · 生成请求| Coordinator
    Coordinator -->|JSON · 流式结果、最终结果或错误| Service
    Coordinator -->|二进制 · 每轮批次计划| Worker
    Worker -->|二进制 · 执行进度、结果或异常| Coordinator
    style Service fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Coordinator fill:#fff1d6,stroke:#a96818,color:#603b09
```

图中以一个 Worker 为例。Python 提交一次生成请求后，协调器可以连续下发多轮[批次计划](#ipc-execute-batch)。各卡按[批次反馈规则](#fig-ipc-batch-reply)回报，协调器将结果按请求交给 Python 服务。

<a id="ipc-collectives"></a>

### 10.4 GPU 集合通信的管理边界

**WeaveInfer 进程后端的 GPU 集合通信模块独立于进程控制协议，全项目共用。** 协调器负责组织通信组的创建、销毁和故障处理。模型执行器决定何时需要通信，各 GPU Worker 调用本卡的公共通信模块完成数据交换。见[图 71](#fig-ipc-collectives)。

| 管理事项 | 职责与边界 | 验证范围 |
| --- | --- | --- |
| 公共通信模块 | 各模型共用 Worker 内的通信模块，由该模块调用 NCCL、Custom AllReduce 等。模型层间的中间张量在参与卡之间直接传递，无需通过[进程控制协议](#ipc-encoding)交给协调器转发 | [TP-04Q16](../../project/TODO.md#tp-04q16) |
| 通信组初始化与销毁 | C++ 推理协调器确定参与成员并组织建组，各 Worker 分别初始化本卡通信资源。正常销毁时，协调器停止下发依赖该组的新任务，各 Worker 确认相关在途访问结束后释放本卡通信资源 | [初始化](../../project/TODO.md#tp-04q17)、[正常销毁](../../project/TODO.md#tp-04q18) |
| 前缀恢复位置协商 | 参与同一请求的 Worker 通过公共通信模块直接协商[最大共同恢复位置](#fig-hybrid-common-position)。候选位置留在 TP 组内，协调器接收恢复结果 | [TP-04I](../../project/TODO.md#tp-04i) |
| 模型计算期间的集合通信 | 模型执行器按各层计算依赖调用公共通信模块。各参与卡按约定顺序执行集合通信，使用结果前确认数据就绪。协调器按批次下发计划，禁止逐层发令或额外设置全组同步屏障 | [TP-04M2](../../project/TODO.md#tp-04m2) |
| 集合通信异常 | 仍可通信的 Worker 上报故障，协调器组织受影响的参与方中止故障通信，停止依赖该组的任务并通知请求生命周期管理模块。禁止使用不完整的结果，健康的独立副本继续服务 | [故障中止](../../project/TODO.md#tp-04s8)、[事件传递](../../project/TODO.md#tp-04s11) |

**同步只限于实际依赖。** 按[启动约定](#worker-local-load)，建组期间各卡可先准备本地权重，所需通信可用且全组加载就绪后再接单。按[图 20](#fig-decode-coordination)，一次 Decode 中即使多层需要 AllReduce，依赖归约结果的计算只等该结果就绪，无需等待协调器放行。发生故障时按[中止协调规则](#stop-coordination)处理，无法确认安全的资源继续隔离。

<a id="fig-ipc-collectives"></a>

**图 71　通信组管理与卡间集合通信**

```mermaid
flowchart TD
    C["C++ 推理协调器<br/>组织建组、销毁与故障处理"]
    subgraph W0["GPU Worker 0"]
        E0["模型执行器 0"] -->|按计算依赖调用| G0["本卡公共通信模块"]
    end
    subgraph W1["GPU Worker 1"]
        E1["模型执行器 1"] -->|按计算依赖调用| G1["本卡公共通信模块"]
    end
    C <-->|控制指令与状态反馈| W0
    C <-->|控制指令与状态反馈| W1
    G0 <-->|AllReduce · 卡间直接交换数据| G1
    style C fill:#fff1d6,stroke:#a96818,color:#603b09
    classDef comm fill:#e1f3ef,stroke:#28776a,color:#133e38
    class G0,G1 comm
```

以 TP2 为例，两个绿色框表示同一公共通信模块在各 Worker 内的实例。协调器通过控制消息组织通信组，两张卡直接完成归约。若归约失败，Worker 向协调器报告故障，受影响的任务按[图 23](#fig-stop-coordination)中止。

[返回目录](#contents) · [下一章：统一模型执行接口](#model-executor)

<a id="model-executor"></a>

## 11 统一模型执行接口

GPU 工作进程在加载时选择对应的 C++ 执行器，此后通过公共接口调用。各架构版本的稠密模型和 MoE 模型按[模型实现边界](#model-version-isolation)独立维护层计算、权重布局和缓存管理逻辑。

[七个模型执行接口与职责](#executor-roles) · [执行器的注册、选择与创建](#executor-selection) · [批次执行的输入、输出与异常反馈](#executor-batch-io) · [参数、返回值与错误码](#executor-signatures)

<a id="executor-roles"></a>

### 11.1 七个模型执行接口与职责

**保留七个公共接口，调整其中两个。** `BeginRequest` 只初始化请求上下文并按需恢复缓存。`ExecuteBatch` 取代原来的单步 `Decode` 接口，统一执行首次及后续 Prefill 分块、Decode 和[混合批次](#mixed-batch)。其余五个接口职责不变。见 [TP-04B](../../project/TODO.md#tp-04b)。

[第 10.1 节](#ipc-commands)规定协调器发给 Worker 的跨进程指令。本节规定 Worker 在本进程内调用的 C++ 接口。Worker 解析批次指令并[准备本卡输入](#sampling-async)，执行器按计划完成前向计算。模型内部可以分别实现 Prefill 和 Decode，也可以融合计算。

<a id="fig-executor"></a>

**图 72　从公共指令到下一个 Token**

图中以两个版本的稠密模型和负责回报的 Worker 为例。两种模型共用[同一个 GPU 采样模块](#sampling-placement)，加载时选定其中一个执行器。普通 TP 的跨卡数据流见[图 76](#fig-tp-sampling)。

```mermaid
flowchart TD
    Coordinator["C++ 推理协调器<br/>管理每个请求的采样参数"]
    subgraph Worker["GPU 工作进程"]
        Begin["BeginRequest<br/>初始化请求上下文，按需恢复缓存"]
        Begin --> Context["本卡请求上下文与已恢复进度"]
        Prepare["按本轮计划准备实际输入"]
        Context -->|复用已有状态| Prepare
        Prepare --> Batch["ExecuteBatch<br/>Prefill、Decode 或混合批次"]
        Batch -->|已加载 Qwen3| Q3["Qwen3 执行器"]
        Batch -->|已加载 Qwen3.5| Q35["Qwen3.5 执行器"]
        Q3 --> Scores["需要采样的位置对应的设备端词表分数"]
        Q35 --> Scores
        Scores --> Sampling["公共 GPU 采样模块"]
        Params["请求采样参数与随机数状态"] --> Sampling
        Sampling --> Token["下一个 Token ID"]
    end
    Coordinator -->|请求初始化指令| Begin
    Coordinator -->|每轮批次指令| Prepare
    Coordinator -->|初始化时传入采样参数| Params
    Token -.->|Rank 0 异步回报| Report["C++ 推理协调器接收结果"]
    classDef shared fill:#e5efff,stroke:#4172ae,color:#173a65
    class Begin,Batch,Sampling shared
```

以分块 Prefill 为例，`BeginRequest` 初始化一次，后续各轮复用同一请求上下文。每轮 `ExecuteBatch` 只计算计划指定的范围。中间分块只推进输入进度，最后一块完成且需要生成时，公共采样模块选出第一个 Token。下一轮 `ExecuteBatch` 可用这个 Token 执行 Decode，也可同时处理其他请求的 Prefill 分块。见[图 65](#fig-ipc-execute-batch)。

下表按普通 TP 文本推理说明各项职责。默认路径中，执行器将本卡词表分片交给设备端采样模块。CPU 参考路径沿用完整分数回传。首次接入可复用[现有协议 process_protocol.h:25](../../src/distributed/process_protocol.h#L25)中语义相同的操作。新增模型标识或能力字段时同步更新两端版本与校验。

| 操作 | 输入 | 每卡执行器负责 |
| --- | --- | --- |
| 加载模型 `LoadModel` | 模型目录、资源上限及运行选项 | 核对模型与选项，建立本地权重和工作区。各卡模型类型、层计划和词表总长一致，分片范围互相匹配后才对外就绪 |
| 初始化请求 `BeginRequest` | 请求标识、资源代次、输入 Token 或其引用、位置起点、容量及缓存恢复信息 | [检查重复请求与本卡资源安全](#multi-request-admission)，创建独立上下文，按需[恢复缓存](#model-cache-restore)并报告实际恢复进度。此处不执行 Prefill、Decode 或采样。见 [TP-04B1](../../project/TODO.md#tp-04b1) |
| 执行批次 `ExecuteBatch` | [本轮计划](#ipc-execute-batch)中各请求的执行阶段、计算范围及 Worker 准备的本卡输入张量 | 按计划执行纯 Prefill、纯 Decode 或混合批次，逐请求推进实际计算进度，仅对需要采样的位置提供词表分片。任何卡失败时禁止用不完整的结果采样。见 [TP-04B2](../../project/TODO.md#tp-04b2) |
| [结束请求 `EndRequest`](#model-release-notification) | 内部请求 UUID、资源代次、请求结束原因 | 停止为该请求提交新计算，立即[反馈回收完成、进行中或失败](#model-release-feedback)。确认相关设备访问结束后才能撤销未提交的缓存记录、归还资源。未完成时由 Worker 后续检查，失败时报告原因并按[影响范围](#lifecycle-stop-scope)处理 |
| [查询状态 `QueryState`](#ipc-query-state) | 查询范围 | 按需只读报告请求有效长度、缓存占用及资源使用情况，用于[异常恢复、状态核对和运行诊断](#multi-request-admission) |
| 清理缓存 `ClearCache` | 要清理的前缀范围 | 使对应的 KV 与线性快照一起失效，保留活动请求仍在使用的资源 |
| [卸载模型 `UnloadModel`](#ipc-unload) | 当前执行器已绑定的模型，无需额外参数 | 确认请求和在途访问结束，释放模型持有的状态、工作区及权重 |

**Qwen3 兼容入口。** 旧协议的一条启动指令在 Worker 内分为[准备请求 qwen3_compat.h:93](../../src/distributed/qwen3_compat.h#L93)和[提交未命中后缀 qwen3_compat.h:100](../../src/distributed/qwen3_compat.h#L100)。回载取消仍保留可回收的上下文，禁止提交后缀。后续单步解码和无状态诊断同样进入[批次执行 qwen3_executor.cpp:127](../../src/distributed/qwen3_executor.cpp#L127)。诊断使用独立指令键，不读写活动请求的 KV 或生成进度。该兼容入口仍采用单活动请求，连续批处理另行接入。

<a id="executor-selection"></a>

### 11.2 执行器的注册、选择与创建

**WeaveInfer 进程后端采用 C++ 注册表与工厂模式。** 注册表记录每种模型对应的创建函数。工厂按类型查表并调用该函数，返回实现[七项公共操作](#executor-roles)的本卡执行器。见[图 73](#fig-executor-selection)。

1. **全项目共用一套注册机制。** 各 Worker 在本进程内查询注册表，进程之间只需传递模型类型等加载信息。
2. **按架构版本和模型类型独立注册。** 同一版本的稠密模型和 MoE 模型在各自的适配代码中分别登记专用执行器的创建函数。同版本、同类型且仅参数规模不同的模型可共用该函数，见[图 2](#fig-model-isolation)。部署者无需逐次手动注册。见 [TP-04B3](../../project/TODO.md#tp-04b3)。
3. **加载时按类型选择。** GPU Worker 根据 [`LoadModel` 指令](#ipc-payload-roles)中的模型类型选择对应的创建函数。后续批次直接使用已选定的执行器。
4. **每卡独立创建实例。** 例如，普通 TP4 加载 Qwen3.5 时，四个 Worker 选择同一种执行器，各自创建一个实例，管理本卡权重分片和模型状态。见 [TP-04B4](../../project/TODO.md#tp-04b4)。
5. **实例随模型加载和卸载。** Worker 在加载时创建执行器，在请求与在途访问安全结束后执行[模型卸载](#ipc-unload)，释放模型资源并销毁实例。Worker 进程保留。见 [TP-04B5](../../project/TODO.md#tp-04b5)。
6. **请求复用实例，执行上下文相互独立。** 同一 Worker 上的请求 A 和 B 共用执行器，各自维护位置、缓存引用和模型特有状态。结束 A 时保留执行器和 B 的上下文。见 [TP-04L3b](../../project/TODO.md#tp-04l3b)。
7. **未注册的模型明确报错。** 找不到创建函数时，Worker 报告加载失败及对应模型类型，该组不得报告就绪或接受请求。见 [TP-04B6](../../project/TODO.md#tp-04b6)。
8. **公共流程保持模型无关。** 在已有公共能力范围内，新增模型只需提供适配、执行器和注册信息，调度器、协调器及 Worker 主流程无需新增模型专属判断。见 [TP-04M](../../project/TODO.md#tp-04m)。

**普通 TP 的执行器选择。** Qwen3 的[工厂注册 qwen3_executor.cpp:273](../../src/distributed/qwen3_executor.cpp#L273)只接受稠密分片。兼容入口在[加载模型时创建执行器 tp_worker.cpp:201](../../tools/src/tp_worker.cpp#L201)，底层[本卡层实例 qwen3_executor.cpp:34](../../src/distributed/qwen3_executor.cpp#L34)仍按需建立。诊断与 PD 操作沿用同一份本卡权重及页池。卸载时[先结束活动请求 qwen3_compat.h:156](../../src/distributed/qwen3_compat.h#L156)，再[清理层实例和权重 qwen3_executor.cpp:254](../../src/distributed/qwen3_executor.cpp#L254)。Qwen2 MoE 不注册为稠密 Qwen3。

<a id="fig-executor-selection"></a>

**图 73　执行器的选择、创建与复用**

```mermaid
flowchart TD
    Load["协调器下发 LoadModel<br/>携带模型类型和加载配置"]
    subgraph Worker["一个 GPU Worker 内部"]
        Lookup["C++ 工厂按模型类型查询注册表"]
        Lookup -->|已注册| Create["调用对应创建函数<br/>创建本卡执行器并加载模型"]
        Lookup -->|未注册| Error["返回加载错误<br/>说明不支持的模型类型"]
        Create -->|加载成功| Instance["当前模型的执行器实例"]
        Instance -->|请求 A| A["A 的独立执行上下文"]
        Instance -->|请求 B| B["B 的独立执行上下文"]
        Instance -->|卸载模型且在途访问已结束| Release["释放模型资源并销毁实例<br/>保留 Worker 进程"]
    end
    Load --> Lookup
    style Lookup fill:#fff1d6,stroke:#a96818,color:#603b09
    style Instance fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中展示[单个 Worker 对执行器和请求上下文的管理](#executor-selection)。TP4 的四个 Worker 各自执行相同的选择和创建流程。请求结束时仅回收该请求持有的资源，其他请求继续使用同一个本卡实例。

<a id="executor-registry-comparison"></a>

<details>
<summary>对照 vLLM V1、SGLang 和 DeepInfer 的公开实现</summary>

下表对照模型加载路径。三者的注册表都能按架构名查找 Python 模型类，运行器持有加载后的模型。WeaveInfer 注册的是 C++ 执行器的创建函数，执行器还承担本卡请求上下文管理和资源回收职责。

| 引擎 | 如何注册和选择 | 如何创建和复用 |
| --- | --- | --- |
| vLLM V1 | 内置架构映射到模块和类，支持外部注册及延迟导入。见 [registry.py:204](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/model_executor/models/registry.py#L204-L207)、[registry.py:1317](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/model_executor/models/registry.py#L1317-L1330)、[registry.py:1689](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/model_executor/models/registry.py#L1689-L1697) | 按配置解析模型类并构造实例，GPU 运行器保存模型供后续前向调用。见 [utils.py:304](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/model_executor/model_loader/utils.py#L304-L310)、[utils.py:86](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/model_executor/model_loader/utils.py#L86-L105)、[model_runner.py:428](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/worker/gpu/model_runner.py#L428-L431)、[model_runner.py:2226](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/worker/gpu/model_runner.py#L2226) |
| SGLang | 扫描模型包，收集模型模块声明的 `EntryClass`，按架构名解析。见 [registry.py:130](https://github.com/sgl-project/sglang/blob/8690b269f23fa9c1b4689d534b17920ce8894053/python/sglang/srt/models/registry.py#L130-L171)、[registry.py:105](https://github.com/sgl-project/sglang/blob/8690b269f23fa9c1b4689d534b17920ce8894053/python/sglang/srt/models/registry.py#L105-L126) | 加载器实例化选中的类，运行器持有加载后的模型。见 [loader.py:385](https://github.com/sgl-project/sglang/blob/8690b269f23fa9c1b4689d534b17920ce8894053/python/sglang/srt/model_loader/loader.py#L385-L401)、[model_runner.py:1808](https://github.com/sgl-project/sglang/blob/8690b269f23fa9c1b4689d534b17920ce8894053/python/sglang/srt/model_executor/model_runner.py#L1808-L1823) |
| DeepInfer（公开离线版，见 [README.md:3](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md#L3)） | 显式维护架构名到模块和类的映射，按需导入，未命中时报错。见 [`__init__.py:14`](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/models/__init__.py#L14-L28)、[model_loader.py:48](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/model_loader.py#L48-L55) | 调用选中模型类的加载方法，运行器保存并调用该模型。见 [model_loader.py:76](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/model_executor/model_loader.py#L76-L91)、[model_runner.py:103](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L103-L105)、[model_runner.py:339](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/deepinfer/worker/model_runner.py#L339) |
| WeaveInfer（本节设计） | 各模型登记 C++ 创建函数，Worker 按加载指令中的模型类型查询，未注册时明确报错 | [每卡创建一个执行器](#fig-executor-selection)，跨请求复用，卸载时销毁。跨进程指令与 Worker 内的公共接口分别定义 |

未匹配到原生模型时，vLLM 的自动模式和 SGLang 在满足条件时还可以尝试 Transformers 实现，见 [registry.py:1599](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/model_executor/models/registry.py#L1599-L1615) 和 [utils.py:238](https://github.com/sgl-project/sglang/blob/8690b269f23fa9c1b4689d534b17920ce8894053/python/sglang/srt/model_loader/utils.py#L238-L246)。WeaveInfer 本次确认的处理方式是明确返回未注册错误。

</details>

<a id="executor-batch-io"></a>

### 11.3 批次执行的输入、输出与异常反馈

通信协议规定[协调器如何下发批次计划](#ipc-execute-batch)。本节规定 GPU Worker 收到计划后，在本进程内如何调用 C++ 模型执行器。见[图 74](#fig-executor-batch-io)。

1. **全项目共用批次输入与输出接口。** 各模型通过 `ExecuteBatch` 接收本轮任务，每项输入、进度和结果都能对应到原请求及其[资源代次](#resource-generation)。
2. **同一入口支持三类批次。** 纯 Prefill、纯 Decode 和[混合批次](#mixed-batch)沿用相同的逐请求描述。执行阶段、起始位置、计算长度及是否需要采样分别指定。见 [TP-04B2](../../project/TODO.md#tp-04b2)。
3. **Worker 准备本卡输入，执行器负责前向计算。** Worker 按计划顺序核对请求 UUID、资源代次和输入来源，准备实际 Token 张量、位置、KV 页映射、请求上下文引用和需要输出 Logits 的位置。[提前提交](#sampling-async)的 Decode 任务须等本卡真实 Token 就绪后再使用。见 [TP-04B7](../../project/TODO.md#tp-04b7)。
4. **执行器管理模型特有状态。** 例如，Qwen3.5 执行器按请求维护卷积历史和递归状态。公共接口引用对应的上下文，Worker 无需解析这些状态的内部布局。
5. **默认在 GPU 上交接 Logits。** 执行器只为需要采样的位置提供本卡词表分片。[公共 GPU 采样模块](#tp-sampling)按既定 TP 路径取得完整有效的分数后选出 Token。中间 Prefill 分块只推进输入进度，最后一块需要开始生成时才提供相应分数。见 [TP-04B8](../../project/TODO.md#tp-04b8)。
6. **逐请求反馈实际进度。** 执行器向 Worker 报告已确认完成的计算范围、必要的资源变化及执行结果。任务提交时不能把计划长度记为已完成。Worker 按[批次反馈规则](#ipc-batch-reply)分别上报进度和采样结果。见 [TP-04B9](../../project/TODO.md#tp-04b9)。
7. **按实际影响范围报告异常。** 执行器说明失败原因、受影响的请求、批次或通信组，以及哪些结果仍可信。Worker 将异常交给公共框架[协调处理](#stop-coordination)，禁止用缺失分片或不可信的结果采样。见 [TP-04B10](../../project/TODO.md#tp-04b10)。

**混合批次示例。** 在[图 65](#fig-ipc-execute-batch)的 A、B 基础上增加请求 C。本轮共计算 514 个 Token，只有 A 和 C 各需要一次采样。

| 请求 | Worker 提供的本轮输入（位置从 0 开始） | 执行器成功完成后反馈的进度 | 交给公共采样模块的输出 |
| --- | --- | --- | --- |
| A · Decode | 位置 1024，输入 A 的第 9 个输出 Token | 完成 1 个 Token 的前向计算 | A 的本卡词表分片，用于生成第 10 个 Token |
| B · Prefill | 原始输入位置 1536～2047，共 512 个 Token | 已处理输入从 1536 增至 2048，全部输入共 8192 个 Token | 本块无需采样 |
| C · Decode | 位置 2048，输入 C 上一轮采样的 Token | 完成 1 个 Token 的前向计算 | C 的本卡词表分片，用于生成下一个 Token |

**异常示例。** 若 B 的递归状态缺失且确认只影响 B，执行器报告 B 的故障，A、C 已确认有效的结果可以保留。若共享计算失败导致整批结果不可信，整批结果都不得使用。若集合通信失败，协调器组织受影响的组中止相关任务。各卡遵守[原有通信顺序和故障隔离规则](#lifecycle-stop-scope)，不得自行跳过集合通信。

<a id="fig-executor-batch-io"></a>

**图 74　批次输入、输出及异常反馈**

```mermaid
flowchart TD
    Plan["协调器下发一轮计划<br/>A、C 解码，B 分块预填充"]
    subgraph Local["GPU Worker 进程内"]
        Input["Worker 核对请求和资源代次<br/>准备 Token、位置、页映射与上下文"]
        Input --> Forward["调用 ExecuteBatch<br/>模型执行器完成本卡前向计算"]
        Forward --> Progress["逐请求确认计算进度和资源变化<br/>A、C 各 1 个 Token，B 处理 512 个"]
        Forward --> Scores["只提供 A、C 的本卡 Logits"]
        Scores -->|按 TP 路径取得完整有效的分数| Sample["公共 GPU 采样模块<br/>分别为 A、C 选出 Token"]
        Forward -->|发生异常| Failure["报告失败原因及影响范围<br/>停用不可信的结果"]
    end
    Plan --> Input
    Progress -->|各卡独立反馈| Report["C++ 协调器按请求处理反馈"]
    Sample -->|普通 TP 仅由 Rank 0 异步回报| Report
    Failure -->|受影响的 Worker 上报| Report
    style Forward fill:#fff1d6,stroke:#a96818,color:#603b09
    style Sample fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Failure fill:#fee2e2,stroke:#b91c1c,color:#7f1d1d
```

图中进度和采样分支展示[三个请求执行成功的情况](#executor-batch-io)。异常分支只上报受影响的工作，禁止将提交记录当作完成凭据。跨进程反馈见[图 66](#fig-ipc-batch-reply)。

<a id="executor-signatures"></a>

### 11.4 参数、返回值与错误码

WeaveInfer 进程后端各模型共用 C++17 抽象基类和七个公共接口，每项操作采用独立的参数与结果结构。统一请求标识、资源代次和 17 个公共错误码。请求初始化、批次执行和请求回收支持异步完成，GPU 数据优先通过引用和位置映射交接。模型执行器管理模型特有状态，公共框架负责协调与请求生命周期。实现和验收见 [TP-04B](../../project/TODO.md#tp-04b)。

[工厂](#executor-selection)按模型类型创建本卡执行器，GPU Worker 独占该实例。创建时绑定本卡设备、流、公共缓存管理器与通信模块，执行器借用这些对象，使用期不超过 Worker 的相应服务。每次调用都在本进程内完成。跨进程字段由[第 10 章](#ipc-design)单独编码，严禁传输本地指针、对象或完成句柄。

<a id="fig-executor-completion"></a>

**图 75　批次提交、前向完成与缓冲区复用**

```mermaid
sequenceDiagram
    participant C as C++ 协调器
    participant W as GPU Worker
    participant E as 本卡模型执行器
    participant G as GPU
    C->>W: 下发第 N 轮计划
    W->>E: ExecuteBatch
    E->>G: 提交本轮前向计算
    E-->>W: 提交成功，交付分数引用与完成句柄
    Note over W,G: 提交成功时，实际计算进度不变
    par 第 N 轮计算
        G->>G: 执行本卡前向及必要的集合通信
    and 准备下一轮
        C->>C: 组织第 N+1 轮候选计划并复核
        C->>W: 提前提交一轮，等待本卡执行条件满足
    end
    Note over W,G: 前向完成，采样和通信仍可能读取分数
    par GPU 按设备端依赖继续执行
        G->>G: 按既定 TP 路径使用完整有效的分数采样
        Note over G: 分数最后一次访问结束后，分数缓冲区可复用
        G->>G: 真实 Token 就绪且任务有效后执行下一轮
    and Worker 异步处理结果
        G-->>W: 前向完成事件
        W->>W: 通过完成句柄核对逐请求结果
        W-->>C: 各卡分别回报实际进度
        G-->>W: 采样结果就绪
        W-->>C: 仅 Rank 0 回报有效的采样结果
    end
    Note over W,G: 下一轮读取和回传都完成后，本轮 Token 缓冲区可复用
```

图中展示[成功提交的混合批次](#executor-batch-example)。各缓冲区按自己的最后一次访问决定复用时机。例如，前向已完成时，采样仍可能读取 Logits。采样完成后，下一轮输入和异步回传还可能读取生成的 Token。Worker 分别跟踪这些访问，无需等待无关请求或整张卡空闲。故障时按[错误影响范围](#executor-errors)处理，禁止使用无效结果。

#### 七个接口与返回约定

```cpp
/** GPU Worker 持有的本卡模型执行器。各请求分别保存上下文，模型卸载后销毁实例。 */
class IModelExecutor {
public:
    virtual ~IModelExecutor() = default;

    virtual Result<ModelInfo> LoadModel(const LoadParams& params) = 0;
    virtual Completion<BeginInfo> BeginRequest(BeginParams params) = 0;
    virtual Result<BatchSubmission> ExecuteBatch(BatchInput input) = 0;
    virtual Completion<ReleaseInfo> EndRequest(EndParams params) = 0;
    virtual Result<StateSnapshot> QueryState(const StateQuery& query) const = 0;
    virtual Result<ClearInfo> ClearCache(const ClearParams& params) = 0;
    virtual Result<Done> UnloadModel() = 0;
};
```

- **直接返回 `Result<T>`。** 用 `std::variant<T, ExecutorError>` 表达成功值或错误。成功且没有数据时使用空类型 `Done`。调用方只读取当前分支。同步调用仅确定本卡该项操作的结果。
- **允许异步完成 `Completion<T>`。** Worker 持有本次操作的完成句柄，调用句柄的 `TryTake()` 非阻塞取得 `std::optional<Result<T>>`。空值表示仍在进行，成功值或错误表示操作结束。立即完成或失败时，第一次检查即可取到结果。最终结果只消费一次，随后移除该句柄。Worker 在本卡事件循环中跟踪未完成项，没有新请求时也检查本地完成事件，无需新增线程或反复下发指令。
- **批次分两步返回。** `ExecuteBatch` 先返回提交结果。接受时得到 `BatchSubmission`，其中的 `completion` 单独报告前向计算结果。提交前拒绝才直接返回错误。只要已有任务在途，就要保留跟踪记录，通过完成句柄反馈后续故障，直到相关访问结束或资源已被隔离。见[批次示例](#executor-batch-example)、[图 75](#fig-executor-completion)和 [TP-04B11](../../project/TODO.md#tp-04b11)。
- **参数生命周期。** 同步参数按只读引用传入。异步参数按值移交描述信息和资源引用，可移动，避免复制整段 Token 或 KV。调用后仍需读取的内容由接收方持有有效引用，禁止保留对调用方临时对象的借用。释放句柄、收到取消或调用返回均不能证明设备访问已停止。

<a id="executor-data"></a>

#### 参数和结果

以下按普通 TP 文本生成定义公共字段。每项都使用具名结构，按[能力扩展规则](#ipc-extensions)添加可选数据。错误统一见[错误表](#executor-errors)。

| 接口 | 输入结构与主要字段 | 成功时返回的内容 |
| --- | --- | --- |
| `LoadModel` | `LoadParams` 含模型目录、模型类型、并行配置、资源上限、运行选项和必需能力。核对本卡 Rank、模型类型与工厂选择一致 | `ModelInfo` 含实际模型类型、层计划标识、全局词表长度、本卡词表范围、各资源池容量和已启用能力。协调器核对全组就绪后接单 |
| `BeginRequest` | `BeginParams` 含请求键、输入 Token 引用、位置起点、逻辑容量及可选前缀恢复计划。固定采样参数由 Worker 留给公共采样模块 | `BeginInfo` 含请求键、本地上下文引用、实际恢复的 Token 数和资源占用。未命中返回 0。初始化不运行前向或采样 |
| `ExecuteBatch` | `BatchInput` 含有序任务列表、设备端输入和位置、页映射及就绪依赖，字段见下表 | `BatchSubmission` 含可选的本卡分数引用和 `Completion<BatchReport>`。最终按请求报告进度、资源变化与错误 |
| `EndRequest` | `EndParams` 含请求键和[已确定的结束原因](#finish-reason)。[正式抢占](#request-preemption)保留请求，不以结束请求代替释放某次分配 | `ReleaseInfo` 含请求键、已归还的模型独占使用权和已解除的共享引用。Worker 另核对公共资源，再报告整卡回收结果 |
| `QueryState` | `StateQuery` 指定模型、请求或资源范围。查请求携带 UUID，核对某次分配时再指定代次 | `StateSnapshot` 仅含所查范围内的本卡运行状态、已确认进度与资源占用。读取快照不改变状态，不用于正常路径轮询 |
| `ClearCache` | `ClearParams` 含缓存类型和目标前缀范围，显式指定全部或所选范围 | `ClearInfo` 分别报告失效条目数、实际回收页数和仍受保护页数。关联的 KV 与模型快照一起失效，正在使用的页继续受保护 |
| `UnloadModel` | 无参数，卸载当前绑定模型。仍有请求、在途访问或未解除的资源依赖时返回 `BUSY`，保留实例 | `Done` 表示本卡卸载成功。Worker 随后销毁实例，保留进程、公共通信组和设备服务 |

**请求键与关联。** `RequestKey` 由 `std::array<uint8_t, 16> uuid` 和 `uint64_t generation` 组成。前者沿用[内部 UUID](#request-id)，后者标识[本次资源分配](#resource-generation)。Worker 在提交记录中保留会话、指令序号和本卡 Rank，按[应答关联规则](#ipc-reply-correlation)映射回原指令。请求键、批内行号和 GPU 槽位各有用途，禁止互相替代。

**恢复与回收。** 多卡初始化时，Worker 先[协商共同恢复位置](#fig-hybrid-common-position)，按[共同恢复规则](#model-cache-restore)完成本卡恢复，成功应答只报告实际恢复长度和相关状态，不携带候选集合。部分失败须确认回滚后再用更短的前缀或重算。结束请求时，Worker 按[幂等回收记录](#release-idempotency)合并重复通知，进行中跟踪原操作，已完成则重发记录的结果。找不到记录不能推定已回收。资源归还期间的故障单独报告，保留原结束原因。

<details>
<summary>展开查看非批次接口的 C++ 字段定义</summary>

| 结构 | 字段 | 含义与约束 |
| --- | --- | --- |
| `LoadParams` | `std::string modelDir, modelType`、`ParallelConfig parallel`、`ResourceLimits limits`、`RuntimeOptions options`、`FeatureSet required` | 并行配置描述本卡 Rank 和组大小。资源上限按池区分页数、槽位数和字节数。运行选项描述精度、缓存及执行模式，必需能力缺失时报错 |
| `ModelInfo` | `std::string modelType, layerPlanId`、`uint32_t vocabSize, vocabBegin, vocabCount`、`ResourceLimits capacity`、`FeatureSet enabled` | 本卡有效词表范围为 `[vocabBegin, vocabBegin + vocabCount)`。上报实际可用容量与已启用能力 |
| `BeginParams` | `RequestKey key`、`TokenBufferRef input`、`uint32_t positionBegin, capacityTokens`、`std::optional<RestorePlan> restore` | 输入引用保留有效 Token 数与存储使用权。逻辑容量以 Token 计，按轮分配物理页。恢复计划指定目标前缀长度和缓存引用 |
| `BeginInfo` | `RequestKey key`、`ContextRef context`、`uint32_t restoredTokens`、`ResourceUsage usage` | 本地上下文由执行器管理，实际恢复长度不超过目标和输入长度 |
| `EndParams` | `RequestKey key`、`FinishReason reason` | 只接受生命周期模块已确定的非 `NONE` 原因 |
| `ReleaseInfo` | `RequestKey key`、`std::vector<ResourceRef> returned, detached` | 分别对应本次归还的独占使用权和解除的共享引用。引用按所属池及分配记录识别，不能只看物理地址 |
| `StateQuery` | `QueryScope scope`、`std::optional<RequestId> uuid`、`std::optional<uint64_t> generation` | `RequestId` 沿用 16 字节 UUID。查本卡概况可省略请求，指定代次须同时指定 UUID |
| `StateSnapshot` | `ModelStatus model`、`std::optional<RequestProgress> request`、`std::optional<ResourceUsage> usage` | 请求快照携带实际请求键和本卡已确认的 Token 数，未查询的部分留空 |
| `ClearParams` | `CacheKind kind`、`std::variant<PrefixRange, AllPrefixes, LayerPrefixes> scope` | 前缀选择明确给出缓存命名空间及目标前缀。兼容入口支持指定本卡层号。空的选择范围不能隐式扩大成全部 |
| `ClearInfo` | `uint64_t invalidatedEntries, reclaimedPages, protectedPages` | 失效条目与实际回收页分别计数，物理页去重。执行器只报自己管理的部分，Worker 与公共缓存管理器核对后再反馈 |

</details>

<a id="executor-batch-example"></a>

#### 同一批输入如何对应到每个请求

| 结构 | 字段与类型 | 约束 |
| --- | --- | --- |
| `BatchInput` | 有序 `std::vector<BatchItem> items`，设备端 `uint32_t` 数组 `tokens[T]`、`positions[T]`，就绪事件 | `T` 等于各项计算长度之和。位置按请求独立计算。Worker 在使用前核对设备端输入已就绪，不传占位 Token |
| `BatchItem` | `RequestKey key`、上下文引用、KV 页映射引用、阶段、`uint32_t offset, count, start`、可选 `uint64_t sampleStep` | 阶段取 Prefill 或 Decode。`offset` 是批内偏移，`start` 是请求内起始位置。`count > 0`，分段不重叠且覆盖全部输入。普通生成时有 `sampleStep` 表示取本段末位置分数，生成步从 1 开始 |
| `BatchSubmission` | `std::optional<LogitsView> logits`、`Completion<BatchReport> completion` | 全批无需采样时省略分数。接收提交后可建立 GPU 依赖，实际进度只依据完成结果更新 |
| `LogitsView` | 本卡设备缓冲区引用、数据类型、形状 `[S, V_local]`、行跨度、有效词表起点及长度、逐行请求键与生成步、就绪事件 | `S` 是需要采样的位置数，`V_local` 是本卡分片物理宽度。首版采用 FP32，排除填充列。分数留在 GPU，按[普通 TP 采样路径](#tp-sampling)交给公共采样模块 |
| `BatchReport` | 按原任务顺序返回每项的请求键及 `Result<ItemProgress>` | `ItemProgress` 含实际完成的起点、长度、必要的资源变化和可选分数行号。请求级失败保留对应错误，整批不可用时完成句柄返回批次或组级错误 |

Token 位置从 0 开始，范围使用左闭右开区间。偏移与长度相加先用 64 位检查越界，再转换为本卡支持的类型。资源用量按资源池记录页数、槽位数或字节数，变化只计已确认的分配或归还。上下文引用只在本卡当前模型实例及对应请求代次内有效。

**沿用[图 74](#fig-executor-batch-io)的三个请求。** 一次提交 514 个输入位置，只生成两行本卡分数。

| 任务 | 批内输入范围 | 请求内位置 | 提交成功时 | 前向完成且结果有效时 |
| --- | --- | --- | --- | --- |
| A · Decode | `[0, 1)` | 1024 | 进度不变 | 完成 1 个位置，分数第 0 行用于生成 A 的第 10 个 Token |
| B · Prefill | `[1, 513)` | 1536～2047 | 进度不变 | 输入进度从 1536 增至 2048，无分数行 |
| C · Decode | `[513, 514)` | 2048 | 进度不变 | 完成 1 个位置，分数第 1 行用于生成 C 的下一个 Token |

C 是批内第 3 个请求，对应第 2 行分数。采样模块按行映射核对请求键及生成步。GPU 可按流或事件依赖衔接前向、采样和下一轮输入。就绪事件只表示写入结束，使用分数前还须确认所需分片完整、有效。无法保证有效性时，暂停依赖该结果的采样，禁止单卡自行删行。无需等待协调器回传 Token，亦不为每轮新增全组屏障。**前向完成只确认计算进度，生成进度另按有效采样结果确认。**

Worker 跟踪输入、分数及其所有消费者的最后一次访问。前向结束后，采样或通信仍可能读取分数，相关缓冲区须继续保留。若 A 在提交后取消，按[失效任务规则](#sampling-invalidated)丢弃 A 的无效输出，保留 B、C 的有效结果和必要的清理记录。确认访问结束后才允许复用。

<a id="executor-errors"></a>

#### 公共错误码与处置

各模型共用 `ExecutorError`。用 `code` 区分原因，`scope` 表示影响范围（本次操作、请求、批次、Worker 或通信组），`message` 提供诊断说明。涉及请求时附请求键，涉及设备或通信时保留底层错误码及能确认的资源变化。Worker 补充调用来源。处理逻辑依据错误码和范围，禁止解析错误文本做决策。以下名称用于本地接口，跨进程数值编码由通信层映射。 见 [TP-04B12](../../project/TODO.md#tp-04b12)。

| 错误码 | 典型条件 | Worker 与公共框架的处理 |
| --- | --- | --- |
| `INVALID_ARGUMENT`、`UNSUPPORTED` | 范围越界、必要能力缺失 | 拒绝无效操作，指出字段或能力，不静默降级 |
| `MODEL_NOT_REGISTERED`、`LOAD_FAILED`、`NOT_READY` | 工厂未找到类型、加载出错、模型尚未就绪 | 失败的组不接单。加载失败时清理本次新增资源 |
| `REQUEST_EXISTS`、`REQUEST_NOT_FOUND`、`GENERATION_MISMATCH` | 重复初始化、找不到请求、旧代次操作 | 不覆盖上下文，不触碰新代次。回收记录能证明旧操作已完成时按原记录应答 |
| `BUSY`、`RESOURCE_EXHAUSTED` | 卸载条件未满足、当前页或工作区不足 | 保留仍在使用的资源。对确认未执行的任务重新评估资源，实际已提交的任务不得盲目重发 |
| `RESTORE_FAILED`、`INVALID_STATE` | 恢复失败或模型状态与计划位置不符 | 停用错误状态，报告可确认的恢复进度，安全回滚后再决定如何恢复 |
| `COMPUTE_FAILED`、`COLLECTIVE_FAILED` | 算子或集合通信失败 | 按实际范围停用相关输出。不能确认可独立恢复时扩大到受影响的批次、Worker 或通信组，禁止单卡擅自改变通信顺序 |
| `RELEASE_FAILED`、`RESOURCE_UNKNOWN` | 清理明确失败或无法确定资源归属 | 不确认归还。无法核实安全性的资源按 [`UNKNOWN`](#resource-state-unknown) 隔离 |
| `INTERNAL_ERROR` | 未分类的内部异常 | 在执行器边界记录并转换错误，状态不可信时停止相关工作并交由故障恢复处理 |

**返回示例。** 请求 A 因取消进入收尾。Worker 调用 `EndRequest` 后第一次检查为空，表示仍在回收，独立请求 B 可以继续。随后取到 `ReleaseInfo`，Worker 再核对 A 的公共资源。若取到 `RELEASE_FAILED`，则上报清理异常，A 原来的结束原因仍是 `CANCELLED`。等待完成、普通取消与指令超时各有对应语义，不合并为执行错误。

**与前面各项的边界。** 仅当故障已隔离且其他结果可独立验证时保留这些结果。若 TP 各卡不能安全执行同一布局，沿用[中止协调](#stop-coordination)，不使用残缺分片。超时按[第 10.1.5 节](#ipc-timeout-retry)处理，不能凭错误码自动重放批次。公共请求状态仍由[生命周期管理模块](#request-state-authority)更新。

**迁移参考。** 现有 Qwen3 执行器把后缀计算放在[请求初始化 qwen3_layer.h:82](../../include/distributed/qwen3_layer.h#L82)，另有[单步解码 qwen3_layer.h:94](../../include/distributed/qwen3_layer.h#L94)和[同步收尾 qwen3_layer.h:97](../../include/distributed/qwen3_layer.h#L97)。迁移时先按[第 11.1 节](#executor-roles)分开初始化和计算，再核对实际完成时点与资源生命周期。

[返回目录](#contents) · [下一章：公共采样框架](#sampling)

<a id="sampling"></a>

## 12 公共采样框架

**采样与具体模型解耦，全项目共用一套采样模块。** 模型执行器提供词表分数（Logits），公共采样模块按统一规则选出下一个 Token ID。贪心选择、温度、Top-K 和 Top-P 的语义由公共模块定义。各请求独立维护采样参数和随机数状态，模型特有的候选限制由适配层提供。见 [TP-04N](../../project/TODO.md#tp-04n)。

[采样执行位置](#sampling-placement) · [普通 TP 多卡采样与结果同步](#tp-sampling) · [设备端 Token 映射与提前提交](#sampling-async) · [失效任务及结果处理](#sampling-invalidated)

普通 TP 需要统一下一步的输入 Token。通过一致性验证时，各卡可分别采样。无法保证一致时，由 Rank 0 采样并广播。两种方式都允许下一轮直接使用设备端的结果。

[C++ 公共采样模块](../../src/distributed/process_sampling.cpp)负责参数检查与 CPU 参考计算。Qwen3 普通 TP、MoE 和两条 PD 路径共用分数处理规则。Qwen3 和 Qwen2 MoE 普通 TP 的单请求生成已按全组加载能力接入[设备采样和结果槽](IMPLEMENTATION_PLAN.md#compat-device-sampling)，待编译及实机验证。普通 TP 的主机采样和稠密 PD 已接入[请求级抽样序列](IMPLEMENTATION_PLAN.md#sampling-request-stream)。各兼容入口保留原有随机流，相同种子在不同随机数引擎下可能产生不同样本。Qwen3.5 稠密 TP1 由 [Worker 在 GPU 上完成贪心或随机采样](IMPLEMENTATION_PLAN.md#sampling-device-random)。正温度请求的抽样序列在 Worker 内按请求维护，设备根据本步随机数选择 Token。只有显式开启采样诊断才用相同分数和抽样值做 [CPU 对照](IMPLEMENTATION_PLAN.md#sampling-cpu-reference)。

<a id="sampling-placement"></a>

### 12.1 采样执行位置

**WeaveInfer 进程后端默认在 GPU Worker 内执行 GPU 采样。** 各模型共用同一套采样模块。C++ 协调器管理每个请求的采样参数，接收采样结果。GPU Worker 在设备端根据模型输出选出下一个 Token，见[图 72](#fig-executor)和 [TP-04O](../../project/TODO.md#tp-04o)。保留 [CPU 采样](../../project/TODO.md#tp-04oa)作为参考验证路径。

<a id="tp-sampling"></a>

### 12.2 普通 TP 多卡采样与结果同步

**同一请求、同一普通生成步，所有参与卡用于续算的 Token ID 必须完全相同。** 普通 TP 默认采用各卡一致性采样，保留 Rank 0 采样并广播的备选路径。Rank 0 指当前 TP 组内的第 0 号 Worker。路径选择见[图 76](#fig-tp-sampling)，一致性验证见 [TP-04Ob](../../project/TODO.md#tp-04ob)。

1. **各卡分别执行 GPU 采样。** 已验证能保证一致的路径中，每张卡为同一请求选出相同的 Token，采样后无需再广播 Token 或增加全组确认。
2. **按全词表计算。** [LM Head 按词表切分](#vocab-layout)。默认路径通过 AllGather 收齐本步各卡的 Logits，按全局 Token ID 排列，排除填充项。各卡基于相同的完整分数执行 Top-K、Top-P 等操作。见 [TP-04Ob1](../../project/TODO.md#tp-04ob1)。
3. **全项目共用确定性采样规则。** 同一请求的温度、候选限制、已生成历史和重复惩罚等保持一致。各卡使用相同的计算、候选排序和同分处理规则。
4. **每个请求独立维护随机数状态。** 各卡按相同的请求级种子、生成步和步内抽样序号取得相同随机数。批次中的行号、其他请求的加入或退出不改变抽样序列，暂缓调度和提前排队不消耗抽样次数。见 [TP-04Ob2](../../project/TODO.md#tp-04ob2)。
5. **仅 Rank 0 异步回报采样结果。** 两条 GPU 路径均由 Rank 0 按请求和生成步向 C++ 协调器回报一次。各卡仍独立报告故障和资源回收进度。见 [TP-04O2a](../../project/TODO.md#tp-04o2a)。
6. **各卡直接使用设备端 Token。** 本卡取得有效 Token 且[执行依赖](#scheduling-overlap)满足后，通过[请求映射](#fig-decode-mapping)组装下一轮 Decode 输入，无需等待协调器接收或回传 Token。
7. **备选路径由 Rank 0 采样并广播。** Rank 0 取得完整词表分数后在 GPU 上采样一次，通过组内集合通信广播 Token ID。其他卡使用收到的结果，不再自行抽样。依赖该 Token 的计算须等本卡结果就绪。见 [TP-04Ob3](../../project/TODO.md#tp-04ob3)。
8. **执行前统一选择路径。** 未经一致性验证或无法保证各卡一致时，整个 TP 组采用备选路径。各卡按一致的顺序参与集合通信，不允许单卡自行切换路径。

**一致性与生成准确性分别核对。** 同一次 TP 执行中，各卡 Token ID 有差异就不能用分歧结果继续解码，按[故障影响范围](#lifecycle-stop-scope)处理。跨卡一致性检查只接受完全相同的 ID。与外部基准的生成准确性对照仍沿用[项目三级规则](#model-validation)。

<a id="fig-tp-sampling"></a>

**图 76　普通 TP 的各卡一致性采样与 Rank 0 广播**

沿用[图 94](#fig-vocab-layout)的 TP4 示例，假设本步选中 Token 7。下图的判断表示按执行路径已有的验证结论选择方案，无需每步跨卡比对 Token。

```mermaid
flowchart TD
    Plan{"当前执行路径已验证<br/>且能保证各卡一致？"}
    Plan -->|是，默认路径| Gather["AllGather 汇总分片<br/>各卡取得相同的完整 Logits"]
    Gather --> Local["各卡按相同参数、历史和随机数采样<br/>各自得到 Token 7"]
    Plan -->|否，备选路径| Full["Rank 0 取得完整 Logits"]
    Full --> Single["仅 Rank 0 在 GPU 上采样<br/>选出 Token 7"]
    Single --> Broadcast["Rank 0 向组内广播 Token 7"]
    Local --> Next["各卡使用本卡设备端 Token 7<br/>依赖满足后继续 Decode"]
    Broadcast --> Next
    Local -.->|仅 Rank 0| Report["异步回报 C++ 协调器"]
    Single -.-> Report
    style Local fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Single fill:#fff1d6,stroke:#a96818,color:#603b09
    style Report fill:#e5efff,stroke:#4172ae,color:#173a65
```

实线表示下一步计算的数据依赖，虚线表示结果回报。默认路径省去采样后的广播，各卡会重复执行采样。两条路径的实际开销由[采样性能评估](../../project/TODO.md#tp-04oc)分别测量。

<a id="sampling-payload"></a>

#### 每轮回传给协调器的数据量示例

Qwen3 普通 TP 兼容路径中，[Worker 将本卡分片编码为 FP32 分数 tp_worker.cpp:489](../../tools/src/tp_worker.cpp#L489)，[协调器汇总完整词表 process_group.cpp:627](../../src/distributed/process_group.cpp#L627)后在 CPU 上采样。默认 GPU 采样方案让分数留在设备端，普通生成只需向协调器报告选中的 Token 和必要的控制信息。

假设词表有 150,000 项，每个请求本轮采样一次。下表只统计 Worker 到协调器的结果数据。CPU 路径按每个词表分数 4 字节计算，GPU 路径假设每个请求只回报一次 32 位 Token ID。采用十进制单位，1 KB 为 1,000 B，1 MB 为 1,000,000 B。

| 本轮采样请求数 | CPU 采样，回传完整 FP32 分数 | GPU 采样，仅回传选中的 Token ID |
| --- | --- | --- |
| 1 | 150,000 × 4 B = 600,000 B = 600 KB | 1 × 4 B = 4 B |
| 32 | 32 × 600,000 B = 19,200,000 B = 19.2 MB | 32 × 4 B = 128 B |

示例词表大小和批量仅用于估算。TP 各卡的不同词表分片合计一份完整词表。两条 GPU 路径均只计 Rank 0 的一次回报。表中未计入协议头、请求标识、额外候选分数或组内的 Logits 汇总与 Token 广播。实际通信量、延迟与吞吐量由 [TP-04Oc](../../project/TODO.md#tp-04oc) 单独评估。

<a id="sampling-async"></a>

### 12.3 设备端 Token 映射与提前提交

**WeaveInfer 全项目的进程后端采用方案 B。** 第 N 轮仍在计算或采样时，CPU 可将第 N+1 轮计划提交给 GPU Worker 排队。Worker 在设备端取得真实 Token 并满足执行条件后即可继续 Decode。结果同时异步回传，下一步计算无需等待 Token 经 CPU 往返。见[图 63](#fig-scheduling-overlap)。

1. **CPU 组织批次。** C++ 调度器选择请求、核算预算、确定批次顺序和各请求的输入来源。
2. **GPU Worker 准备实际输入。** Worker 管理本卡请求状态，在设备端组装模型所需的输入张量，再调用模型执行器完成前向计算。
3. **GPU 保留采样结果。** 公共采样模块将每个请求选中的 Token 保留在设备端，直到依赖它的读取和回传安全结束。
4. **通过请求映射取得上一轮 Token。** [设备端映射](../../project/TODO.md#tp-04o1)用结果位置表示待定输入。Worker 按请求及生成步核对映射，禁止将占位值当作真实 Token 或沿用其他请求的结果。见[图 77](#fig-decode-mapping)。
5. **最多提前提交一轮。** [提前提交规则](../../project/TODO.md#tp-04o2)允许第 N 轮执行期间提交第 N+1 轮。待第 N+1 轮开始执行，才可提前提交第 N+2 轮。
6. **满足依赖后执行。** 协调器和 Worker 分别按[提交前与执行前的规则](#scheduling-overlap)复核。Worker 只执行已下发且仍有效的任务，不能自行增加解码步数。
7. **异步回传采样结果。** C++ 协调器按请求和生成步接收结果，交由[生命周期管理模块](#request-state-authority)更新公共状态。执行计划、实际计算进度和已返回的输出分别跟踪。见 [TP-04O2a](../../project/TODO.md#tp-04o2a)。
8. **遵循[最小必要同步原则](#minimal-sync)。** 各参与卡使用同一采样结果，按既定顺序参与必要的集合通信。独立任务无需等待其他卡或 CPU 收到结果。

协调器通过[二进制批次指令](#ipc-encoding)下发请求映射，具体字段布局留到[接口细化](#decision-history)集中确定。普通 TP 按[第 12.2 节](#tp-sampling)取得设备端 Token 并由 Rank 0 异步回报。

<a id="fig-decode-mapping"></a>

**图 77　批次重排后按请求映射组装 Decode 输入**

第 N 轮请求顺序为 A、B、C，第 N+1 轮暂缓 B，按 C、A 排列。协调器可以在采样完成前确定映射 `[2, 0]`。示例中的 0、1、2 是本轮设备端结果的位置。

```mermaid
flowchart TD
    CPU["CPU 确定下一轮顺序<br/>C、A"] --> Map["提交输入映射<br/>C 取位置 2，A 取位置 0"]
    GPU["第 N 轮 GPU 采样"] --> Buffer["设备端结果缓冲区<br/>位置 0 存 A 的 101，位置 1 存 B 的 205，位置 2 存 C 的 308"]
    Map --> Read["Worker 按请求和生成步核对来源<br/>结果就绪后按映射读取"]
    Buffer --> Read
    Read --> Input["第 N+1 轮 Decode 输入<br/>C 使用 308，A 使用 101"]
    style Map fill:#e5efff,stroke:#4172ae,color:#173a65
    style Input fill:#e1f3ef,stroke:#28776a,color:#133e38
```

映射 `[2, 0]` 只描述读取位置。送入模型的是 `[308, 101]`。B 本轮未被选中，仍按[暂缓调度规则](#kv-running-delay)保留进度及续算所需的 Token。

<a id="sampling-invalidated"></a>

### 12.4 失效任务及结果处理

**提前提交的任务沿用公共请求生命周期管理框架。** Worker 在执行前检查任务有效性，协调器在接收结果时复核，不新增请求状态。第 N 轮生成 EOS、命中停止条件或达到长度上限时，保留第 N 轮的有效结果，该请求第 N+1 轮及后续的续算任务均失效。取消、超时和故障沿用[事件传递与中止协调](#stop-coordination)和[故障影响范围](#lifecycle-stop-scope)。

请求生命周期管理模块统一裁决结束事件，进入 `FINISHING` 时[一次写入结束原因](#finish-reason-update)。调度器停止选择该请求，协调器停止下发其后续计算，并通知仍持有该请求资源或有相关排队、在途任务的 Worker。按[内部请求 UUID](#request-id)和生成步识别失效任务，涉及资源时另核对[资源代次](#resource-generation)。

| 发现任务失效时 | 进程后端的处理规则 | 验证范围 |
| --- | --- | --- |
| 已提交，尚可安全撤销 | Worker 撤销或跳过该请求的续算，保留同批有效请求及其输入映射。TP 各卡不得单方面改变批次布局或集合通信顺序 | [TP-04O3](../../project/TODO.md#tp-04o3) |
| 计算或通信已在进行，或共享批次已无法单独撤销 | 进程组健康时，按原顺序安全完成必要的在途计算和通信，保留其他请求的有效结果。通信组故障时协调中止受影响的工作 | [TP-04O3a](../../project/TODO.md#tp-04o3a) |
| 计算已完成，结果待处理或迟到 | 丢弃失效的生成结果，不返回客户端、不推进生成进度、不作为后续 Decode 输入、不覆盖结束原因。仍处理故障报告和资源归还确认 | [TP-04O3b](../../project/TODO.md#tp-04o3b) |

**资源回收独立确认。** 各卡确认排队任务不会再访问相关资源、在途计算与通信及缓冲区读写均已结束后，按[幂等回收规则](#release-idempotency)归还使用权或解除引用。无法确认安全的资源按 [`UNKNOWN`](#resource-state-unknown) 隔离。无关任务无需等待该请求收尾。见[图 78](#fig-sampling-invalidated)。

<a id="fig-sampling-invalidated"></a>

**图 78　提前提交后 A 的续算失效，B 继续执行**

假设 A 和 B 所在的 TP 组健康。第 10 轮仍在执行时，协调器已经提交两者的第 11 轮计划。随后 A 被取消，B 仍需继续生成。

```mermaid
flowchart TD
    Plan["已提交第 11 轮计划<br/>包含 A 和 B"] --> Cancel["确认取消 A<br/>停止为 A 下发新计算"]
    Cancel --> Check{"第 11 轮进行到哪一步？"}
    Check -->|仍可安全撤销| Skip["跳过 A 的续算<br/>保留 B 的输入映射"]
    Check -->|已无法单独撤销| InFlight["各卡按原顺序完成<br/>必要的计算和集合通信"]
    Check -->|结果已产生| Filter["丢弃 A 的失效结果<br/>保留 B 的有效结果"]
    InFlight --> Filter
    Skip --> Continue["B 继续生成"]
    Filter --> Continue
    Skip --> Cleanup["各卡确认 A 的相关访问结束<br/>独立归还资源并上报"]
    Filter --> Cleanup
    style Cancel fill:#fff1d6,stroke:#a96818,color:#603b09
    style Continue fill:#e1f3ef,stroke:#28776a,color:#133e38
```

B 继续生成与 A 的资源回收可以并行。若 A 在第 10 轮正常生成 EOS，则保留该步的结束判定，失效的是第 11 轮续算。进程组故障时按[图 22](#fig-fault-scope)确定中止范围。

[返回目录](#contents) · [下一章：公共缓存与资源管理](#resource-management)

<a id="resource-management"></a>

## 13 公共缓存与资源管理

先确定谁持有资源，再决定何时允许复用。请求结束时归还独占资源的使用权、解除共享引用。缓存管理器可以继续持有可复用的前缀，模型实例也可以保留权重和工作区。物理资源由各 Worker 在本卡确认安全后回收。

[所有权](#resource-ownership) · [归还确认](#release-idempotency) · [分配](#model-resource-allocation) · [公共显存管理器](#unified-gpu-memory-manager) · [回收](#model-resource-release) · [前缀缓存](#model-state-caching) · [工作区](#model-workspace) · [固定缓冲区](#graph-buffers)

<a id="resource-ownership"></a>

### 13.1 所有权与使用权

回收时要区分请求持有的使用权、共享引用和底层物理资源。以[图 79](#fig-resource-ownership)为例，请求 A 结束后，B 仍可使用同一份前缀缓存。

1. **每项资源有且只有一个最终回收责任主体。** 持有者负责交还使用权或解除引用，资源所有者负责判断何时可以复用或销毁底层资源。
2. **资源所有权与使用权分离。** 请求取得某个 KV 页的独占使用权后，其他请求不得覆盖该页。请求不能自行释放内存池的物理显存。
3. **请求结束时归还独占资源使用权，解除共享资源引用。** 只解除本次请求持有的引用，保留其他请求的引用。最后一个请求解除引用后，缓存管理器仍可按缓存策略保留该页。
4. **模型常驻资源不得随普通请求结束而销毁。** 例如，模型权重随模型卸载释放。同一常驻模型可继续处理后续请求。
5. **公共资源由公共管理器管理，模型特有资源由模型执行器管理。** 例如，公共缓存管理器管理 KV 页池，Qwen3.5 执行器管理卷积历史和递归状态。执行器使用公共池提供的存储时，只归还相应使用权。
6. **各 GPU Worker 独立管理本卡物理资源。** 本卡的管理器和执行器执行回收操作。[请求生命周期管理模块](#request-state-authority)按卡核对反馈、更新公共状态，无需各卡同时归还。
7. **归还前确认相关设备访问已结束、引用关系有效，并防止重复归还。** 按[请求 UUID、Worker 和资源代次](#resource-generation)核对本次分配及其持有的具体资源。同一份使用权或引用只归还一次。迟到或重复的消息不得让同一页重复入池、重复扣减引用或影响新一代分配。

**归还确认的含义。** 只有 A 在本卡本次分配中的所有独占使用权都已交还、共享引用都已解除，才能将其资源状态记为 [`RELEASED`](#resource-state-transitions)。其他请求或缓存管理器仍可持有同一物理页。无法确认安全时按 [`UNKNOWN`](#resource-state-unknown) 处理。

<a id="fig-resource-ownership"></a>

**请求结束后，哪些资源可以复用？**

**图 79　A 归还独占 KV 页并解除共享前缀引用，B 继续使用共享页**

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

<a id="release-idempotency"></a>

### 13.2 归还确认与重复回收防护

**全项目统一采用幂等资源回收机制。** 同一份独占使用权或共享引用只能归还一次。指令可以重试，确认可以重发，重试不能导致页面重复入池或共享引用重复扣减。见 [TP-04S15](../../project/TODO.md#tp-04s15)。

**各 GPU Worker 独立维护本卡回收记录。** 按内部请求 UUID、Worker、[资源代次](#resource-generation)和具体使用权或引用识别归还对象。[重试](#ipc-timeout-retry)使用新的指令序号匹配应答，仍须核对同一份回收记录。下表描述本卡处理方式，沿用已有的[六种资源状态](#request-state)。

| 本卡核对结果 | 收到归还指令时的处理 |
| --- | --- |
| 确认仍由该请求持有，尚未回收 | 只启动一次回收。按[正常回收流程](#resource-state-transitions)确认相关设备访问结束，再归还独占使用权或解除共享引用 |
| 正在回收 | 继续原回收操作，不重复启动，也不提前报告成功。完成后反馈结果 |
| 已经归还，记录可核实 | 直接返回本次分配的已归还确认，不再操作资源 |
| 指令对应旧代次 | 不触碰新代次的资源。旧代次的应答不能用于确认新代次已归还 |
| 记录缺失或结果无法核实 | 无法确认时上报不确定结果，按 [`UNKNOWN` 规则](#resource-state-unknown)隔离相关资源，禁止盲目重做或推定成功 |

**协调器异步跟踪各卡确认。** 协调器核对应答与指令的对应关系，逐卡转交结果。[请求生命周期管理模块](#request-state-authority)核对请求、Worker 和代次，只有该卡本次分配的全部使用权和引用都已归还，才记录 `RELEASED`。同一卡的重复确认只算一次，不能代替其他卡的确认。无需额外设置跨卡同步屏障，[其他独立任务可以继续](#nonblocking-cleanup)。

若确认丢失导致归还结果不明，生命周期管理模块将对应卡的资源状态记为 `UNKNOWN`。待核实本卡已完成归还，可按[异常转换规则](#resource-state-unknown)转入 `RELEASED`。请求仍须满足[结束条件](#resource-finish-gate)才能进入 `FINISHED`。重试时序见[图 80](#fig-release-retry)。

<a id="fig-release-retry"></a>

**确认消息丢失后如何避免重复归还？**

**图 80　Worker 2 重发归还确认，B 的共享引用保持不变**

沿用[图 79](#fig-resource-ownership)的例子。假设 TP4 中其余三卡已确认，Worker 2 只剩 A 对共享页 S 的一份引用需要解除。第一次确认丢失，但 Worker 2 仍保留本次分配的回收记录。

```mermaid
sequenceDiagram
    participant L as 请求生命周期管理
    participant C as 推理协调器
    participant W as Worker 2
    participant M as 本卡缓存管理器
    C->>W: 指令 100，归还 A 第 1 代资源
    W->>W: 核对持有关系，确认 A 的设备访问已结束
    W->>M: 解除 A 对 S 的引用
    M-->>W: 请求引用数从 2 降为 1
    W->>W: 记录 A 第 1 代已归还
    W--xC: 归还确认丢失
    C-->>L: 等待超时，无法确认 Worker 2 的归还结果
    L->>L: 该卡记录为 UNKNOWN，A 保持 FINISHING
    C->>W: 指令 101，仅向 Worker 2 重试 A 第 1 代的归还
    W->>W: 核对记录，确认已完成
    Note over W,M: 不再扣减引用，B 仍持有 S
    W-->>C: 应答 101，补发 A 第 1 代的归还确认
    C-->>L: 转交已核对的 Worker 2 应答
    L->>L: 核对 UUID、Worker 和代次，记录 RELEASED
```

图中 `UNKNOWN` 表示生命周期管理模块当时无法确认 A 在 Worker 2 上的归还结果。若重试时仍无法核实，继续隔离相关资源，不能将超时或记录缺失当作已归还。若原指令 100 的有效确认迟到，按[第 10.1.5 节](#ipc-timeout-retry)核对同一份归还记录，不能重复恢复可用额度。

<a id="model-resource-allocation"></a>

### 13.3 模型特有资源的分配与失败回滚

Qwen3.5 进程后端保留各专用资源池，按需接入[本卡公共显存管理器](#unified-gpu-memory-manager)。职责划分见[图 81](#fig-model-resource-allocation)，分配和失败回滚分别由 [TP-04S18](../../project/TODO.md#tp-04s18) 和 [TP-04S19](../../project/TODO.md#tp-04s19) 跟踪。

1. **模型执行器负责模型特有资源的分配。** 各 GPU Worker 内的执行器根据本卡模型分片和请求需要，确定资源类型、大小及布局。
2. **公共资源由对应的公共管理器分配。** 例如，公共缓存管理器分配 KV 页，执行器按[资源所有权约定](#resource-ownership)取得使用权。
3. **执行器可以直接申请本卡显存，优先复用现有专用资源池。** 请求需要卷积历史或递归状态时，优先从本卡对应的状态池取得可用槽位。
4. **各卡独立分配并判断本卡执行条件。** 本卡资源就绪后即可推进满足依赖的计算，不增加分配完成后的全组同步屏障。跨卡数据依赖、集合通信和故障协调遵循[最小必要同步原则](#minimal-sync)。
5. **公共框架只需了解资源需求、可用容量和分配结果。** 模型执行器负责解释具体状态的形状和存储布局，调度器和协调器无需解析这些细节。Qwen3.5 的[三类缓存布局](#hybrid-cache-layout)见[三类状态的显存布局](#hybrid-cache-layout)。
6. **分配失败时，执行器负责安全回滚并报告结果。** 执行器及时报告失败，只撤销本次新增的分配，按[幂等回收规则](#release-idempotency)确认设备访问已结束后再归还，并反馈回滚结果。无法核实时按 [`UNKNOWN` 规则](#resource-state-unknown)隔离，协调器按[故障影响范围](#lifecycle-stop-scope)组织处理。

| 资源 | 本卡分配责任主体 | 分配方式 |
| --- | --- | --- |
| 模型权重 | 模型执行器 | 加载模型时分配，常驻期间保留 |
| KV Cache | 公共缓存管理器 | 复用现有分页管理机制 |
| 卷积历史 | Qwen3.5 执行器 | 从卷积历史专用池分配槽位 |
| 递归状态 | Qwen3.5 执行器 | 从递归状态专用池分配槽位 |
| 模型计算工作区 | 模型执行器 | 按需扩展，按[第 13.6 节](#model-workspace)隔离并发读写，确认此前的设备访问结束后才可覆盖 |
| CUDA Graph 固定缓冲区 | 模型执行器 | 按捕获需求分配，保持回放所需地址稳定。复用、重新分配和释放遵循[第 13.7 节](#graph-buffers) |

<a id="fig-model-resource-allocation"></a>

**各卡如何分配 Qwen3.5 请求资源？**

**图 81　TP2 中公共缓存管理器和模型执行器分别在本卡分配资源**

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

<a id="unified-gpu-memory-manager"></a>

#### 13.3.1 公共显存管理器与专用资源池

**全项目共用一套 C++ 显存管理模块，每个 GPU Worker 独立持有本卡实例。** 管理器提供显存申请、释放、用量统计和预算管理接口。各卡独立处理本卡分配，无需等待其他卡。首版保留现有直接分配路径，暂不强制所有分配经过同一分配器，也不建立覆盖全部资源的统一物理显存池。见 [TP-04AD](../../project/TODO.md#tp-04ad)。

<a id="fig-worker-memory-manager"></a>

**图 81a　本卡显存管理器与资源所有者的分工**

```mermaid
flowchart TD
    Worker["GPU Worker"] --> Cache["公共缓存管理器"]
    Worker --> Model["Qwen3.5 执行器"]
    Cache --> Pages["KV Cache 页池"]
    Cache --> Index["前缀索引<br/>只读快照引用"]
    Model --> States["卷积历史池<br/>递归状态池"]
    Model --> Buffers["权重与工作区<br/>CUDA Graph<br/>固定缓冲区"]
    Pages -.-> Manager["公共显存管理器<br/>申请与释放<br/>统计与预算"]
    States -.-> Manager
    Buffers -.-> Manager
    Manager --> Memory["本卡 GPU 显存"]
    style Cache fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Model fill:#fff1d6,stroke:#a96818,color:#603b09
    style Manager fill:#e5efff,stroke:#4172ae,color:#173a65
```

虚线表示各类资源可按需使用公共显存接口。**资源所有者仍决定何时可以复用或释放存储。** 公共缓存管理器分配 KV 页，管理前缀索引、只读快照引用和淘汰。模型执行器负责本卡模型特有资源的布局与生命周期，包括更新请求的可写卷积历史和递归状态，以及[生成、校验和恢复前缀快照](#model-cache-roles)。

例如，请求结束时，执行器将递归状态槽位归还给本卡专用池。若池仍保留这块显存，空闲槽位会增加，本卡已分配的物理显存量保持不变。只有池实际释放底层存储后，才相应扣减显存用量。这些统计用于[启动时联合评估并发上限、每轮 Token 预算与缓存容量](#startup-memory-plan)。

<a id="hybrid-cache-pool"></a>

**混合注意力统一缓存池留作后续独立优化。** 参考 SGLang 的思路，评估能否让全注意力 KV 页和线性注意力状态按负载动态共享缓存容量。评估范围限于这两类缓存，首版继续使用独立的 KV 页池、卷积历史池和递归状态池。见 [TP-04AD4](../../project/TODO.md#tp-04ad4)。

<a id="model-resource-release"></a>

### 13.4 模型特有资源的回收

<a id="model-release-notification"></a>

#### 13.4.1 回收通知

**GPU Worker 通过统一模型执行接口 `EndRequest` 通知本卡执行器回收模型特有资源。** 见[图 82](#fig-model-release-notification)和 [TP-04S20](../../project/TODO.md#tp-04s20)。

1. **协调器通知相关 Worker。** 请求进入 `FINISHING` 后，推理协调器按[中止协调约定](#stop-coordination)向仍持有该请求资源或有相关排队、在途任务的 Worker 发送结束请求指令。
2. **Worker 在进程内直接调用执行器。** Worker 调用本卡 C++ 模型执行器的 [`EndRequest`](#model-executor)，传入[内部请求 UUID](#request-id)、[资源代次](#resource-generation)和已确定的结束原因。这一步无需额外引入进程通信、消息队列或独立线程。
3. **执行器按本次分配处理。** 执行器核对请求及资源代次，按[幂等回收规则](#release-idempotency)处理本卡模型特有资源。重复通知不得重复归还，旧代次通知不得影响新分配。

发出通知只表示已要求执行器收尾。相关设备访问结束后才能归还资源，不能仅凭调用 `EndRequest` 将本卡状态记为 `RELEASED`。回收结果见[第 13.4.2 节](#model-release-feedback)。

<a id="fig-model-release-notification"></a>

**GPU Worker 如何通知本卡执行器收尾？**

**图 82　请求 A 的结束指令与进程内回收通知**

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

<a id="model-release-feedback"></a>

#### 13.4.2 回收结果反馈

**执行器立即返回当前结果，尚未完成的回收异步推进。** Worker 调用 [`EndRequest`](#model-release-notification) 时，执行器无需等待在途 GPU 任务结束。以下三种结果描述本次回收操作的进展，公共请求仍沿用[六种资源状态](#request-state)。见 [TP-04S21](../../project/TODO.md#tp-04s21)。

| 执行器返回的结果 | 判断依据 | GPU Worker 如何处理 |
| --- | --- | --- |
| 回收完成 | 已确认该请求的相关设备访问结束，执行器已归还该请求的使用权、解除其引用 | 记录该请求的模型特有资源已回收，再核对本卡其他资源的归还情况 |
| 回收进行中 | 仍有设备访问，或访问已结束但归还操作尚未完成 | 保留本次回收记录，后续检查进度。继续保护尚未归还的资源，不重复启动回收 |
| 回收失败 | 检测到清理异常，执行器同时返回失败原因 | 向协调器报告原因，按[故障影响范围](#lifecycle-stop-scope)处理。无法核实资源安全时按 [`UNKNOWN` 规则](#resource-state-unknown)隔离 |

**Worker 负责跟踪本卡未完成的回收。** 按内部请求 UUID、Worker 和资源代次关联[原回收记录](#release-idempotency)，在处理其他任务的同时继续检查，直至获得完成或失败结果。无需新增专用回收线程，也不能阻塞[已满足执行条件的独立任务](#nonblocking-cleanup)。见[图 83](#fig-model-release-feedback)和 [TP-04S22](../../project/TODO.md#tp-04s22)。

**执行器完成回收后，Worker 还要核对公共资源。** 例如，卷积历史和递归状态槽位均已归还，但请求仍持有 KV 页引用，此时本卡尚未完成回收。只有该请求在本卡本次分配中的全部使用权均已归还、引用均已解除，Worker 才能报告该请求在本卡回收完成。协调器异步转交结果，由[请求生命周期管理模块](#request-state-authority)核对并更新公共状态。

<a id="fig-model-release-feedback"></a>

**Worker 如何跟踪未完成的回收？**

**图 83　执行器立即反馈，Worker 继续处理独立任务并检查回收进度**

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

沿用[图 82](#fig-model-release-notification)的例子。A 的递归状态仍在被读取时，执行器立即返回「回收进行中」。若 B 使用独立槽位且已满足执行条件，Worker 可继续处理 B。即使没有新请求到达，Worker 也要继续检查 A 的回收进度。

<a id="prefix-cache-ownership"></a>

#### 13.4.3 前缀快照的使用权与引用

**请求结束时只解除自身对缓存资源的占用，已保存的前缀快照可以继续供后续请求复用。** 沿用[资源所有权原则](#resource-ownership)。[图 84](#fig-prefix-cache-ownership)展示请求 A 结束后，请求 B 仍可读取同一份快照的过程。

1. **请求和缓存分别管理生命周期。** 请求进入收尾时，无需同时淘汰它创建或命中的前缀快照。
2. **缓存管理器独立持有已保存的快照。** 快照的保留不依赖原请求对象继续存在。尚未提交的缓存记录按[结束请求接口](#model-executor)处理。
3. **请求只归还自己的使用权、解除自己的引用。** 本卡确认该请求的相关设备访问结束后，按[幂等回收规则](#release-idempotency)处理。缓存管理器和其他请求的引用保持有效。
4. **共享前缀快照保持只读。** Qwen3.5 在同一前缀位置保存的 KV、卷积历史和递归状态应保持一致。任何请求继续生成时，只能更新自己的可写状态，不能覆盖共享快照。
5. **请求结束无需等待快照淘汰。** 各参与卡上该请求的资源均为 `UNALLOCATED` 或 `RELEASED`，且其余清理已完成后，请求可按[结束条件](#resource-finish-gate)进入 `FINISHED`。其他持有者仍可继续使用快照。
6. **底层存储须满足三个条件才能回收。** 缓存条目已淘汰、所有持有者均已解除引用、相关设备访问已全部结束。三个条件缺一不可。各 Worker 独立核对本卡存储，无法确认安全时按[异常回收规则](#resource-state-unknown)隔离。

分别核对[请求结束与快照保留](../../project/TODO.md#tp-04s23)、[共享快照只读](../../project/TODO.md#tp-04s24)和[底层存储回收条件](../../project/TODO.md#tp-04s25)。

<a id="fig-prefix-cache-ownership"></a>

**请求结束后，前缀快照还能保留多久？**

**图 84　请求 A 结束、请求 B 继续读取和快照存储回收**

假设 A 和 B 的前 4096 个 Token 相同。缓存管理器已保存这一位置的快照，A 和 B 都持有引用。图中展示一次可能的先后顺序，4096 仅为示例。

```mermaid
flowchart TD
    Shared["只读前缀快照<br/>缓存管理器、A 和 B 分别持有引用"] --> Release["A 的相关设备访问结束<br/>只解除 A 的引用"]
    Release -->|各卡均满足结束条件，其他清理完成| Finished["A 进入 FINISHED"]
    Release --> Keep["缓存管理器和 B 仍持有快照<br/>B 继续读取，写入自己的状态"]
    Keep --> Evict["缓存管理器淘汰条目并解除自身引用<br/>B 仍持有引用，存储继续保留"]
    Evict --> Index["更新本卡索引<br/>核对受影响的前缀位置"]
    Index -->|仍有完整有效副本| Hit["后续请求仍可命中该位置"]
    Index -->|无法完整恢复| Miss["后续请求不得命中该位置"]
    Evict --> Check["本卡检查快照存储的回收条件"]
    Check -->|仍有引用或设备访问| Hold["保护底层存储，禁止复用"]
    Hold -->|引用或访问情况变化| Check
    Check -->|已淘汰、无引用且设备访问结束| Free["允许回收本卡的快照存储"]
    style Finished fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Keep fill:#e5efff,stroke:#4172ae,color:#173a65
    style Hold fill:#fff1d6,stroke:#a96818,color:#603b09
```

例如，按[第 13.5.6 节](#model-cache-eviction)淘汰 GPU 上的快照后，若 CPU 上仍有可回载的有效副本且对应 KV 完整，新请求仍可命中 4096 位置。若缓存管理器已无可用副本，B 仍可凭已有引用继续读取，新请求则不能命中该位置。

如果 B 先解除引用，缓存管理器仍可保留快照，供后续请求命中。即使所有请求都已结束，也不能据此回收仍由缓存管理器持有的存储。

<a id="model-state-caching"></a>

### 13.5 前缀缓存与模型状态快照

公共缓存管理器保存索引和引用，模型执行器解释状态。缓存方案由 [TP-04S26](../../project/TODO.md#tp-04s26) 跟踪。沿用[独立持有与共享快照只读](#prefix-cache-ownership)的规则。

| 待办 | 设计内容 | 进程后端的设计决定 |
| --- | --- | --- |
| [TP-04S26A](../../project/TODO.md#tp-04s26a) | [缓存管理职责](#model-cache-roles) | 公共缓存管理器负责[KV 页、前缀缓存和缓存淘汰](#fig-cache-manager-functions)，模型执行器解释快照内容，Worker 自行协商共同恢复位置，协调器核对恢复结果 |
| [TP-04S26B](../../project/TODO.md#tp-04s26b) | [缓存保存方式](#model-cache-storage) | 已确认完整 KV 页共享引用，卷积历史和递归状态分别复制快照 |
| [TP-04S26C](../../project/TODO.md#tp-04s26c) | [缓存保存时机](#model-cache-timing) | 已确认显式按 Token 配置时，预填充和解码沿用同一间隔，预填充结束时不补存。新部署推荐 2048 个 Token，兼容按页配置 |
| [TP-04S26D](../../project/TODO.md#tp-04s26d) | [缓存一致性](#model-cache-consistency) | 已确认只复用所有参与卡都能完整恢复的同一前缀。校验失败时回退到更短的有效前缀，无可用前缀则从头计算 |
| [TP-04S26E](../../project/TODO.md#tp-04s26e) | [缓存恢复机制](#model-cache-restore) | 已确认部分恢复失败时，先安全清理本次恢复产生的状态，再回退或重算 |
| [TP-04S26F](../../project/TODO.md#tp-04s26f) | [缓存淘汰机制](#model-cache-eviction) | 已确认各卡独立淘汰并更新本卡索引。仍可完整恢复的位置允许命中，失效位置禁止命中 |

<a id="thread-prefix-cache-review"></a>

**Qwen3.5 线程后端现状**

全注意力层复用完整 KV 页，线性注意力层在特定位置复制卷积历史和递归状态。两类数据的保存、恢复和淘汰方式不同，见[图 85](#fig-thread-prefix-cache)。

<details>
<summary>查看线程后端的六项缓存行为与代码依据</summary>

| 环节 | 当前线程后端的处理 |
| --- | --- |
| 管理职责 | 公共请求上下文调用模型的[额外状态保存入口 basellm.cpp:643](../../src/models/basellm.cpp#L643)，再按条件[登记 KV 前缀 basellm.cpp:716](../../src/models/basellm.cpp#L716)。Qwen3.5 在[按模型实例索引的快照表 qwen3_5.cpp:7272](../../src/models/qwen3_5.cpp#L7272)中管理线性状态，启用分层缓存时可[提交备份 qwen3_5.cpp:3837](../../src/models/qwen3_5.cpp#L3837) |
| 保存方式 | KV 只[登记完整页 fastllm.cpp:5876](../../src/fastllm.cpp#L5876)，命中时[取得页引用 fastllm.cpp:5857](../../src/fastllm.cpp#L5857)。Qwen3.5 [逐层保存两份状态 qwen3_5.cpp:7237](../../src/models/qwen3_5.cpp#L7237)，[保存时复制张量 qwen3_5.cpp:3747](../../src/models/qwen3_5.cpp#L3747)，[恢复时复制到请求 qwen3_5.cpp:3988](../../src/models/qwen3_5.cpp#L3988) |
| 保存时机 | [公共循环 basellm.cpp:2746](../../src/models/basellm.cpp#L2746)和模型专用循环的[长输入分块 qwen3_5.cpp:18158](../../src/models/qwen3_5.cpp#L18158)、[采样后处理 qwen3_5.cpp:18483](../../src/models/qwen3_5.cpp#L18483)均有记录入口。实际保存前还需校验[有效长度、页对齐、是否重复及快照间隔 qwen3_5.cpp:7202](../../src/models/qwen3_5.cpp#L7202) |
| 一致性 | 公共循环先算[各 KV 层的共同覆盖范围 basellm.cpp:2018](../../src/models/basellm.cpp#L2018)，再用[模型查询结果缩短命中长度 basellm.cpp:2047](../../src/models/basellm.cpp#L2047)。模型核对[前缀内容、位置和 MTP 所需的后继 Token qwen3_5.cpp:4082](../../src/models/qwen3_5.cpp#L4082)，还可[查询分层快照 qwen3_5.cpp:7348](../../src/models/qwen3_5.cpp#L7348) |
| 恢复 | 模型[按指定位置查找 qwen3_5.cpp:7364](../../src/models/qwen3_5.cpp#L7364)，[逐层校验并恢复两份状态 qwen3_5.cpp:7380](../../src/models/qwen3_5.cpp#L7380)。公共循环[全部恢复成功后才跳过已命中的输入，失败则清理并重新预填充 basellm.cpp:2222](../../src/models/basellm.cpp#L2222)。模型专用循环也有[独立的恢复调用 qwen3_5.cpp:16961](../../src/models/qwen3_5.cpp#L16961)和[失败后重新初始化 qwen3_5.cpp:17668](../../src/models/qwen3_5.cpp#L17668) |
| 淘汰 | 公共页管理器在需要空闲页时[选择无引用的前缀叶子页 fastllm.cpp:6115](../../src/fastllm.cpp#L6115)。Qwen3.5 分别限制[单请求快照数 qwen3_5.cpp:7293](../../src/models/qwen3_5.cpp#L7293)和[模型快照总数 qwen3_5.cpp:7321](../../src/models/qwen3_5.cpp#L7321)，[淘汰时处理分层写回 qwen3_5.cpp:3858](../../src/models/qwen3_5.cpp#L3858) |

</details>

<a id="fig-thread-prefix-cache"></a>

**为什么 KV 命中长度还要经过模型校验？**

**图 85　现有线程后端公共循环如何确定 Qwen3.5 的可复用前缀**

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

<a id="model-cache-roles"></a>

#### 13.5.1 缓存管理职责

**每个 GPU Worker 的公共缓存管理器承担三类职责。** 前缀索引的登记和查询归入前缀缓存管理，无需单设前缀索引管理器。保留现有 C++ 类结构和对外接口，优先复用已有的 KV 页管理和前缀树实现。

<a id="fig-cache-manager-functions"></a>

**图 85a　公共缓存管理器的三类职责**

```mermaid
flowchart TD
    Cache["公共缓存管理器"] --> Pages["KV 页管理"]
    Cache --> Prefix["前缀缓存管理"]
    Cache --> Eviction["缓存淘汰管理"]
    Pages --> Allocate["页分配与归还"]
    Pages --> References["引用计数"]
    Prefix --> Index["索引登记与查询"]
    Prefix --> Reuse["缓存复用"]
    Prefix --> Snapshots["快照持有与引用"]
    Eviction --> Candidates["淘汰候选选择"]
    Eviction --> Reclaim["安全回收"]
    style Cache fill:#e1f3ef,stroke:#28776a,color:#133e38
```

| 职责 | 本卡如何处理 |
| --- | --- |
| [KV 页管理](#kv-page-allocation) | 按需分配和归还 KV 页，维护每页的引用计数。请求结束时解除该请求的引用，其他请求仍可使用共享页 |
| [前缀缓存管理](#model-cache-storage) | 在前缀索引中登记 Token 前缀对应的完整 KV 页和只读快照，按新请求的输入查找可复用的前缀。管理器独立持有已保存的快照，原请求结束后快照仍可保留 |
| [缓存淘汰管理](#model-cache-eviction) | [按需选择淘汰候选](#kv-demand-eviction)，淘汰时更新前缀索引。只有条目已淘汰、所有引用已解除且设备访问已结束，才能[回收底层存储](#prefix-cache-ownership) |

**各 Worker 在本卡校验缓存，在 TP 组内自行协商共同恢复位置。** 推理协调器核对各卡恢复结果。见[图 86](#fig-cache-roles)和 [TP-04S26A](../../project/TODO.md#tp-04s26a)。

| 模块 | 已确认的职责 |
| --- | --- |
| 本卡公共缓存管理器 | 查询前缀索引，向模型执行器提供本卡 KV 覆盖范围和对应的快照引用，维护复用期间的页和快照引用 |
| 本卡 Qwen3.5 模型执行器 | 生成、保存、校验和恢复卷积历史与递归状态。结合本卡 KV 覆盖范围和模型状态完整性，判断哪些位置可恢复。按需校验 MTP 状态 |
| Worker 内的公共通信模块 | 在参与同一请求的 Worker 间[协商共同恢复位置](#fig-hybrid-common-position)。各卡保留本地模型状态，直接使用协商结果 |
| C++ 推理协调器 | 发起请求初始化，核对各卡在同一位置的恢复结果，反馈进度和资源占用，处理异常。无需转发候选集合或决定恢复位置 |

例如，某卡的公共缓存管理器查到 KV 覆盖前 4096 个 Token，执行器确认对应输入最近一份完整的线性状态快照在 3072。本卡最多可复用前 3072 个 Token。只有其他参与卡也能恢复到 3072 且请求允许时，各 Worker 才能选用该位置。

<a id="fig-cache-roles"></a>

**图 86　前缀缓存的本卡校验、组内协商与结果反馈**

```mermaid
flowchart TD
    Coordinator["C++ 推理协调器"] -->|通知各 Worker 初始化请求| Cache["公共缓存管理器<br/>查询本卡前缀索引"]
    Cache -->|KV 覆盖范围与快照引用| Executor["Qwen3.5 执行器<br/>校验本卡模型状态"]
    Executor -->|本卡可恢复位置| Comm["本卡公共通信模块"]
    Comm <-->|协商共同恢复位置| Peers["同组其他 Worker<br/>公共通信模块"]
    Comm -->|选定位置| Restore["各 Worker<br/>在本卡恢复并校验"]
    Restore -->|实际恢复长度、资源占用或错误| Check["C++ 推理协调器<br/>核对各卡结果"]
    style Cache fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Executor fill:#fff1d6,stroke:#a96818,color:#603b09
```

图中以一张卡为例。保存时，执行器生成与前缀对应的快照，公共缓存管理器登记并持有快照。复用时，执行器校验本卡候选位置，Worker 间完成协商后各自在选定位置恢复，再向协调器反馈实际结果。

<a id="model-cache-storage"></a>

#### 13.5.2 保存方式

**Qwen3.5 进程后端沿用[线程后端的保存与恢复方式](#thread-prefix-cache-review)。** 完整 KV 页可直接共享，卷积历史和递归状态会随生成更新，因此保存时复制快照，恢复时复制到请求自己的可写状态。见[图 87](#fig-model-cache-storage)和 [TP-04S26B](../../project/TODO.md#tp-04s26b)。

| 缓存类型 | 保存前缀时 | 后续请求命中时 |
| --- | --- | --- |
| KV Cache 完整页 | 公共缓存管理器只登记完整页，排除末尾尚未写满的页 | 本卡 GPU 上已有的完整页通过增加引用计数复用，保留页内容不变 |
| 卷积历史 | 模型执行器将各线性层在该前缀位置的卷积历史复制到独立快照 | 将快照中的卷积历史复制到新请求，由新请求独立更新 |
| 递归状态 | 模型执行器将各线性层在同一位置的递归状态复制到独立快照 | 将快照中的递归状态复制到新请求，后续递推不修改原快照 |

公共缓存管理器按[职责划分](#model-cache-roles)持有已保存的快照。共享引用适用于 GPU 上已驻留的完整 KV 页，从其他缓存层回载时仍可能需要搬运数据。请求结束时沿用[使用权与引用规则](#prefix-cache-ownership)。

<a id="fig-model-cache-storage"></a>

**请求 B 如何复用请求 A 保存的前缀？**

**图 87　完整 KV 页共享引用，卷积历史和递归状态分别复制**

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

<a id="model-cache-cow"></a>

**后续优化议题（待讨论）。** 是否对卷积历史或递归状态采用写时复制（Copy-on-Write），由 [TP-04S26B1](../../project/TODO.md#tp-04s26b1) 单独跟踪。当前迁移沿用独立复制快照的方式。

<a id="model-cache-timing"></a>

#### 13.5.3 保存时机

**优先按已计算的 Token 数描述和配置快照间隔，保留按 KV 页数配置的兼容入口。Qwen3.5 混合注意力模型按实际 KV 页长校验，间隔必须为整页。** 见[图 88](#fig-snapshot-interval)和 [TP-04S26C](../../project/TODO.md#tp-04s26c)。

间隔沿输入和生成的 Token 序列计数。模型层数决定一份快照包含哪些状态。每到一个保存位置，模型执行器复制[各线性注意力层的卷积历史和递归状态](#model-cache-storage)，并与同一位置的完整 KV 页配合使用。正常计算仍持续更新 KV。是否把快照备份到 CPU 由[分层缓存的写入范围和策略](../kv_hierarchical_cache/kv_hierarchical_cache.md#write-scope)单独决定。

**线程后端的两种现有行为。** [间隔参数互斥 hicache.py:61](../../tools/weaveinfer/hicache.py#L61)。显式指定 Token 数时，[按实际页长校验 qwen3_5.cpp:7188](../../src/models/qwen3_5.cpp#L7188)，从第一份快照起就检查间隔倍数。省略 Token 参数时，沿用[页数配置，默认 16 页 qwen3_5.cpp:3666](../../src/models/qwen3_5.cpp#L3666)。此时[第一份快照可不在间隔倍数上 qwen3_5.cpp:7217](../../src/models/qwen3_5.cpp#L7217)，仍须满足[完整页和状态有效性要求 qwen3_5.cpp:7202](../../src/models/qwen3_5.cpp#L7202)。

<a id="model-cache-timing-rules"></a>

**快照保存规则。** 前三项适用于已启用前缀缓存且显式指定间隔为 `N` 个 Token 的请求，沿用[现有快照生成规则](../kv_hierarchical_cache/kv_hierarchical_cache.md#snapshot-interval)。

| 待办 | 设计内容 | 已确认的规则 |
| --- | --- | --- |
| [TP-04S26C1](../../project/TODO.md#tp-04s26c1) | Prefill 定期保存 | 在已计算前缀长度达到 `N`、`2N`、`3N` 等位置时保存。分块和命中前缀后继续按原序列位置计数。若一块会跨过保存位置，沿用[分块上限 hicache.h:48](../../include/hicache.h#L48)，在该位置取得真实状态后继续计算 |
| [TP-04S26C2](../../project/TODO.md#tp-04s26c2) | Prefill 结束 | 默认不额外保存。输入长度恰好为间隔的整数倍时只保存一次。短于一个间隔的输入可能没有可复用快照，长输入末段可能需要重算 |
| [TP-04S26C3](../../project/TODO.md#tp-04s26c3) | Decode 定期保存 | 延续 Prefill 的累计计数，按相同间隔保存，方便下一轮对话复用生成内容。只计入[已完成 KV 计算的 Token qwen3_5.cpp:18483](../../src/models/qwen3_5.cpp#L18483)。启用 MTP 时还需核对[后继 Token qwen3_5.cpp:7208](../../src/models/qwen3_5.cpp#L7208)和[对应的 MTP 状态 qwen3_5.cpp:7249](../../src/models/qwen3_5.cpp#L7249) |
| [TP-04S26C4](../../project/TODO.md#tp-04s26c4) | 间隔配置与默认值 | 新部署推荐显式设置 `--prefix-cache-snapshot-interval-tokens 2048`。未指定 Token 间隔时沿用[按页配置和首次快照规则](../../project/TODO.md#kv-14)，页数也未指定时默认 16 页。2048 是初始推荐值，进程后端的性能仍需验证 |

以[图 89](#fig-snapshot-timing)为例，每页 128 个 Token，显式间隔为 2048 个 Token。Prefill 结束时已算完 4608 个 Token，虽然写满了 36 页，但距离上次保存仅过了 512 个 Token。Decode 再算 1536 个 Token 就到达下一个保存位置 6144。

<a id="fig-snapshot-interval"></a>

**图 88　相同 Token 间隔在不同 KV 页长下对应的页数**

[第 13.5.3 节](#model-cache-timing)推荐新部署显式配置 2048 个 Token。若沿用默认的 16 页，页长为 128 时对应 2048 个 Token，页长为 16 时对应 256 个 Token。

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

**图 89　从 Prefill 到 Decode 按累计已计算的 Token 数保存快照**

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

<a id="model-cache-consistency"></a>

#### 13.5.4 缓存一致性

**宁可重新计算，也不使用不一致的缓存。** 见 [TP-04S26D](../../project/TODO.md#tp-04s26d)。

各 GPU Worker 独立核对模型、影响缓存内容的配置和输入 Token 前缀。只有快照保存完成、所有相关层的状态完整有效，且 KV Cache、卷积历史和递归状态能恢复到同一 Token 位置，才允许复用该位置的缓存。

多卡时，参与 Worker [自行协商最大共同恢复位置](#fig-hybrid-common-position)，按[图 109](#fig-common-restore)确认各卡恢复成功后共同启用。遵循[最小必要同步原则](#minimal-sync)，不额外引入全局同步屏障。恢复校验失败时先[清理](#model-cache-restore)，再由各 Worker 协商更短的共同有效前缀。确认没有可用前缀时从头计算。

<a id="model-cache-restore"></a>

#### 13.5.5 恢复与失败回退

**恢复失败后，先安全清理本次恢复产生的状态，再回退或重算。** 禁止使用部分恢复的状态继续推理。 见 [TP-04S26E](../../project/TODO.md#tp-04s26e)。

命中前缀后，按[图 87](#fig-model-cache-storage)复用完整 KV 页，将卷积历史和递归状态复制到请求自己的可写空间。多卡按[图 109](#fig-common-restore)共同启用。任一卡恢复失败，各卡按[资源使用权与引用规则](#prefix-cache-ownership)安全解除本次新增的引用，清理本次恢复的请求私有状态，保留原有共享缓存。清理完成后，按[一致性原则](#model-cache-consistency)尝试更短的有效前缀，无可用前缀则从头计算。

<a id="model-cache-eviction"></a>

#### 13.5.6 淘汰机制

**沿用现有缓存淘汰机制。各 GPU Worker 独立淘汰本卡缓存，无需跨卡同步淘汰。** 见 [TP-04S26F](../../project/TODO.md#tp-04s26f)。

KV 页或线性状态快照被淘汰时，本卡公共缓存管理器及时更新索引，模型执行器按[一致性原则](#model-cache-consistency)核对受影响的前缀位置。若仍有有效副本可供完整恢复，该位置仍可命中。若缺少必要的 KV 页、卷积历史或递归状态，后续查询不得命中该位置。多卡恢复时，各 Worker 按[图 109](#fig-common-restore)用更新后的候选集合协商共同恢复位置。

[图 84](#fig-prefix-cache-ownership)展示淘汰对新查询和已有引用的影响。已持有的引用继续有效。只有条目已淘汰、所有引用均已解除且相关设备访问已结束，本卡才能[回收底层存储](#prefix-cache-ownership)。

<a id="model-workspace"></a>

### 13.6 模型工作区的并发复用

工作区由各卡的模型执行器管理。见[图 90](#fig-model-workspace)和 [TP-04S27](../../project/TODO.md#tp-04s27)。工作区用于存放一次计算的临时数据。连续批处理（Continuous Batching）中，同一批次的多个请求可以共用该次批量计算的工作区，各请求需要跨轮保留的状态仍独立管理。

1. 各 GPU Worker 独立管理本卡工作区。
2. 本卡模型执行器负责申请、复用和释放工作区。
3. 串行执行的任务可以复用同一块存储。
4. 并发任务若可能读写冲突，必须使用互不重叠的存储区域。
5. 只有确认此前对相应区域的 GPU 访问全部结束，后续任务才能覆盖该区域。仅提交完计算或收到取消通知都不足以确认访问结束。
6. 执行器按实际并发计算需求扩展工作区，无需为每个请求永久预留一份。
7. 工作区复用遵循[最小必要同步原则](#minimal-sync)，不额外引入跨卡同步屏障。

<a id="fig-model-workspace"></a>

**图 90　同一张 GPU 上的批内共享、并发隔离和串行复用**

按[第 13.6 节](#model-workspace)，请求 A、B 合成一个批次，任务 C 与该批次并发执行。两项计算都要写入临时数据，执行器为它们分配互不重叠的区域。图中的两个区域仅为示例。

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

<a id="graph-buffers"></a>

### 13.7 CUDA Graph 固定缓冲区的生命周期

固定缓冲区的使用边界见[图 91](#fig-graph-buffers)和 [TP-04S28](../../project/TODO.md#tp-04s28)。固定缓冲区用于存放回放所需的输入、位置和中间计算结果等数据。固定的是图依赖的显存地址，每轮回放可以更新数据内容。

1. 各 GPU Worker 内的模型执行器独立管理本卡固定缓冲区。
2. 普通请求结束时，保留仍供后续回放使用的缓冲区，按[资源所有权规则](#resource-ownership)只解除本次请求的占用。
3. 图有效期间，保持其依赖的显存地址稳定。覆盖同一区域前，确认此前的相关 GPU 访问已结束。
4. 并发回放若存在读写冲突，按[工作区复用规则](#model-workspace)使用互不重叠的存储区域。
5. 需要重新分配时，先停止提交依赖旧地址的新回放，确认相关在途访问结束，使依赖旧地址的图失效，再重新分配缓冲区并捕获新图。
6. 销毁图或卸载模型时，只有确认缓冲区已无其他使用者且相关在途访问全部结束，执行器才能释放该缓冲区。

捕获和回放条件见[第 17.1 节](#graph-capture-replay)，动态批次匹配与填充位置的隔离见[第 17.2 节](#graph-batch-selection)。同一 TP 组按[第 17.3 节](#graph-tp-execution)统一选择执行模式。

<a id="fig-graph-buffers"></a>

**图 91　CUDA Graph 固定缓冲区的保留、重新分配与释放**

按[第 13.7 节](#graph-buffers)，请求 A 结束后，若请求 B 可复用同一张图，执行器在 A 对缓冲区的访问结束后写入 B 的数据，继续使用原地址回放。销毁一张图时，其他图仍在使用的缓冲区必须保留。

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

[返回目录](#contents) · [下一章：Qwen3.5 模型架构](#hybrid-attention)

<a id="hybrid-attention"></a>

## 14 Qwen3.5 模型架构

Qwen3.5 的执行器先读取文本配置，确定每一层使用全注意力还是线性注意力。全注意力层追加 KV，线性注意力层更新卷积历史与递归状态。两类层按配置交替或连续出现，保留原有层序。

[模型配置解析](#model-config-parsing) · [混合注意力的逐层执行计划](#hybrid-attention-execution)

| 计划 | 生成时机 | 决定的内容 |
| --- | --- | --- |
| 模型层执行计划 | 每个 Worker 加载模型实例时 | 本卡有哪些层，每层使用什么权重与计算路径 |
| 批次执行计划 | 调度器组织本轮计算时 | 哪些请求参与、计算哪些位置、哪些位置需要采样 |

以下先看配置如何决定计算，再看[各卡如何取得权重](#vocab-layout)，最后看[三类状态如何共同记录请求进度](#hybrid-state)。

<a id="model-config-parsing"></a>

### 14.1 模型配置解析

**进程后端复用现有配置读取能力，在加载模型时由 C++ 解析模型结构。** 各 GPU Worker 按[第 11.2 节](#executor-selection)选择本卡执行器。解析结果随模型实例跨请求复用，公共调度器和协调器无需了解具体模型的层结构。见[图 92](#fig-model-config-parsing)和 [TP-04C1](../../project/TODO.md#tp-04c1)。

| 模块 | 加载时的职责 |
| --- | --- |
| 公共配置加载模块（C++） | 读取模型目录中的 `config.json`，检查文件格式和通用参数，向模型适配器提供配置内容 |
| Qwen3.5 模型适配器（C++） | 独立解析外层配置与嵌套的文本配置，提取词表大小、隐藏维度、层数、注意力头数、逐层注意力类型和 RoPE 参数，识别权重名称前缀及输入输出权重绑定关系 |
| 本卡模型执行器（C++） | 按层类型核对权重名称、形状和精度，结合 TP 规模和本卡 Rank 生成加载计划，确定本卡需要读取的张量及范围 |
| 公共推理协调器（C++） | 下发公共加载信息，核对各卡返回的能力、分片范围和就绪状态，按[既有规则](#worker-local-load)决定何时接单 |

**解析结果如何使用。** 同一模型可以包含全注意力层和线性注意力层。解析出的层类型和顺序也用于生成[第 14.2 节的逐层执行计划](#hybrid-attention-execution)。执行器根据每层的类型选择对应的权重清单，防止把线性注意力层按全注意力层加载。配置与实际权重不匹配时，Worker 报告加载错误，该组不得接单。Python 服务沿用相同的文本词表和 EOS 规则校验请求。实际权重加载由 [TP-04C](../../project/TODO.md#tp-04c) 单独验收。

<a id="fig-model-config-parsing"></a>

**图 92　从模型配置到本卡权重加载计划**

```mermaid
flowchart TD
    Coord["公共推理协调器下发加载信息"] --> Read["GPU Worker 调用公共配置加载模块<br/>读取 config.json 并校验通用参数"]
    Read --> Adapt["Qwen3.5 模型适配器<br/>解析文本参数和每层注意力类型"]
    Adapt --> Full["全注意力层<br/>核对 Q、K、V 和输出投影等权重"]
    Adapt --> Linear["线性注意力层<br/>核对投影、卷积及递归相关权重"]
    Full --> Plan["本卡模型执行器<br/>按 TP 规模和本卡 Rank 生成加载计划"]
    Linear --> Plan
    Plan --> Check{"线性注意力的 TP 规模<br/>及各卡分片是否合法？"}
    Check -->|是| Load["本卡按计划加载权重"]
    Check -->|否| Reject["拒绝加载并报告<br/>TP 规模、K 头数和失败原因"]
    Load --> Report["Worker 向协调器报告加载结果和分片范围"]
```

同一个 Worker 按[第 14.1 节](#model-config-parsing)分别核对两类注意力层的权重，根据模型配置和分片计划在本地完成[第 15.3 节检查](#linear-attention-tp-limit)。各卡独立准备，协调器在对外接单前核对整组就绪情况。

<a id="hybrid-attention-execution"></a>

### 14.2 混合注意力的逐层执行计划

**Qwen3.5 进程后端在模型加载时生成完整的逐层执行计划，后续各轮推理直接复用。** 逐层执行计划决定模型各层按什么顺序、用哪种注意力计算。协调器下发的[本轮批次计划](#executor-batch-io)决定本轮处理哪些请求、哪些 Token 及哪些位置需要采样。见[图 93](#fig-hybrid-attention-execution)。

1. **加载时确定每层类型。** 模型适配器按[第 14.1 节](#model-config-parsing)解析配置，执行器按[第 15.8 节](#weight-validation)逐层校验对应权重。配置与权重不匹配时报告加载失败。
2. **每个模型实例生成一次逐层执行计划。** 各 GPU Worker 内的 C++ 模型执行器按层记录注意力类型及对应的本卡权重。后续请求和批次复用该计划，无需在每轮前向时查找权重名称来判断层类型。见 [TP-04D1](../../project/TODO.md#tp-04d1)。
3. **严格按配置顺序执行。** 本层输出交给下一层。执行器不硬编码全注意力层出现的间隔，也不按注意力类型重排模型层。
4. **Prefill 和 Decode 沿用相同层序。** 每个 Prefill 分块和每个 Decode 步都按同一计划执行。两阶段可分别选用适合输入形状的优化算子。见 [TP-04D2](../../project/TODO.md#tp-04d2)。
5. **各卡自行推进。** Worker 收到批次计划后，由本卡执行器安排层内算子和层间依赖。各卡直接完成必要的集合通信，协调器不逐层发令或增加层间屏障。沿用[协调器与 Worker 的职责划分](#coordinator-execution-scope)。
6. **稠密模型和 MoE 模型独立实现。** 两套执行器分别优先移植适用的 Qwen3.5 线程后端计算逻辑，复用通用 GPU 算子，各自维护层计划和前向流程。见[模型实现边界](#model-version-isolation)。

<a id="fig-hybrid-attention-execution"></a>

**图 93　加载时生成逐层执行计划，推理时按层执行**

```mermaid
flowchart TD
    Config["加载模型<br/>解析各层类型并校验权重"] -->|校验通过| Plan["本卡模型执行器保存逐层执行计划"]
    Batch["协调器下发本轮批次计划"] --> Input["Worker 准备本轮输入"]
    Input --> Embed["模型执行器执行 Embedding"]
    Embed --> Layer["按层序读取当前层的注意力类型"]
    Plan -->|跨批次复用| Layer
    Layer -->|全注意力层| Full["全注意力计算<br/>追加本层 KV"]
    Layer -->|线性注意力层| Linear["线性注意力计算<br/>更新本层卷积历史和递归状态"]
    Full --> Rest["完成本层剩余计算"]
    Linear --> Rest
    Rest -->|还有下一层| Layer
    Rest -->|已完成最后一层| Output["按批次要求反馈进度<br/>仅为需要采样的位置提供词表分数"]
    style Plan fill:#fff1d6,stroke:#a96818,color:#603b09
    style Full fill:#dbeafe,stroke:#366dbe,color:#163a67
    style Linear fill:#e1f3ef,stroke:#28776a,color:#133e38
```

例如，若配置的前四层依次为线性、线性、线性、全注意力，处理首个 Prefill 分块、后续分块和单步 Decode 时都依次执行这四层，再继续后面的层。图中省略了归一化、残差连接、前馈网络和输出投影等细节。

**移植参考。** 现有线程后端在[逐层循环 qwen3_5.cpp:9607](../../src/models/qwen3_5.cpp#L9607)中[查找权重名称 qwen3_5.cpp:9614](../../src/models/qwen3_5.cpp#L9614-L9615)，分别进入[全注意力计算 qwen3_5.cpp:9621](../../src/models/qwen3_5.cpp#L9621)和[线性注意力计算 qwen3_5.cpp:9678](../../src/models/qwen3_5.cpp#L9678)。进程后端将层类型的判定提前到加载阶段。

[返回目录](#contents) · [下一章：Qwen3.5 权重加载与多卡切分](#vocab-layout)

<a id="vocab-layout"></a>

## 15 Qwen3.5 权重加载与多卡切分

本章的设计与验收对象是 **Qwen3.5 进程后端**。现有 Qwen3 进程后端和 Qwen3.5 线程后端的代码仅供迁移对照。按[模型独立实现原则](#model-version-isolation)，通用能力由公共模块提供，Qwen3.5 稠密模型和 MoE 模型分别维护各自的专有逻辑。Qwen3.5 进程后端的实现和验收进度见 [TP 主表](../../project/TODO.md#tp-checklist)。

[Embedding](#embedding-layout) · [全注意力](#full-attention-layout) · [线性注意力](#linear-attention-layout) · [MLP](#mlp-layout) · [归一化](#normalization-layout) · [权重绑定](#lm-head-layout) · [加载](#weight-loading) · [校验](#weight-validation) · [DP/EP](#parallel-weight-layout)

先根据模型配置、并行组和本卡编号确定分片范围。输入与输出按词表行划分，注意力和 MLP 按层内计算划分。加载器据此读取权重，协调器只在接单前核对必要的组内一致性。

**WeaveInfer 进程后端的普通 TP 继续沿词表维度切分输出层 LM Head。** 权重矩阵每一行对应一个候选 Token。各卡保留所负责行的全部隐藏维度，使用相同的末位置隐藏向量计算各自范围的 Logits。各卡的有效行合起来完整覆盖词表，同一行只分配一次。见[图 94](#fig-vocab-layout)和 [TP-04AF](../../project/TODO.md#tp-04af)。

现有 Qwen3 进程后端按 [qwen3_shard_loader.cpp:132](../../src/distributed/qwen3_shard_loader.cpp#L132) 确定词表范围，在 [qwen3_shard_loader.cpp:194](../../src/distributed/qwen3_shard_loader.cpp#L194) 加载对应的输出层权重行，在 [qwen3_layer.cu:956](../../src/distributed/qwen3_layer.cu#L956-L959) 计算本卡分数。Qwen3.5 进程端沿用这一布局，具体采样与同步方式由[第 12.1 节](#sampling-placement)确定。

<a id="fig-vocab-layout"></a>

**图 94　普通 TP4 按词表切分 LM Head**

假设词表有 12 个候选 Token。各卡拿到相同的末位置隐藏向量，分别计算 3 个候选的分数。

```mermaid
flowchart TD
    H["各卡相同的末位置隐藏向量"] --> W0["GPU 0<br/>权重行 0～2"]
    H --> W1["GPU 1<br/>权重行 3～5"]
    H --> W2["GPU 2<br/>权重行 6～8"]
    H --> W3["GPU 3<br/>权重行 9～11"]
    W0 --> L0["Token 0～2 的分数"]
    W1 --> L1["Token 3～5 的分数"]
    W2 --> L2["Token 6～8 的分数"]
    W3 --> L3["Token 9～11 的分数"]
```

图中分配的是输出词表的候选范围，输入序列长度和注意力头数均不决定这些行号。各卡如何利用分数选出同一个 Token，见[图 76](#fig-tp-sampling)。

<a id="embedding-layout"></a>

### 15.1 普通 TP 的输入 Embedding 布局

**普通 TP 按词表行切分输入 Embedding（方案 B）。**每张 GPU 只加载自己负责的 Token 行，每行保留完整的隐藏维度。各卡的有效区间合起来覆盖整个词表，每个合法 Token ID 恰好属于一张卡。见 [TP-04AG](../../project/TODO.md#tp-04ag)。

**查表示例。** 沿用[图 76](#fig-tp-sampling)选出的 Token 7。下一轮 Decode 时，四张卡都使用全局 ID 7，只有持有词表行 6～8 的 GPU 2 从本地第 1 行取出完整向量，其余卡在该位置填零。按既有 [TP-01 查表与合并方案](IMPLEMENTATION_CHECKLIST.md#tp-01)，组内通过 AllReduce SUM 合并各位置的向量，供每张卡的后续计算使用。见[图 95](#fig-embedding-layout)。

**显存与通信。** 词表均分且忽略填充时，TP4 每张卡持有原输入表四分之一的权重。实际峰值显存还受缓冲区和权重共享方式影响。查表后的通信开销及端到端性能由 [TP-03](../../project/TODO.md#tp-03) 单独测量。

**适用范围。** 现有 Qwen3 进程后端仍[在各卡完整加载输入表 qwen3_shard_loader.cpp:189](../../src/distributed/qwen3_shard_loader.cpp#L189)，可用作布局对照。普通 TP 的权重绑定、不均分和填充规则见[第 15.6 节](#lm-head-layout)。普通 DP 按副本内的 TP 规模切分词表，Attention DP/EP 在 TP=1 时各卡完整加载词表，见[第 15.9 节](#parallel-weight-layout)。

<a id="fig-embedding-layout"></a>

**图 95　普通 TP4 的输入 Embedding 查表**

沿用[图 94](#fig-vocab-layout)的 12 行词表示例。全局 Token ID 与本地行号都从 0 开始。

```mermaid
flowchart TD
    Input["四张卡收到相同的 Token ID 7"]
    Input --> G0["GPU 0 持有行 0～2<br/>输出零向量"]
    Input --> G1["GPU 1 持有行 3～5<br/>输出零向量"]
    Input --> G2["GPU 2 持有行 6～8<br/>读取本地行 7 − 6 = 1"]
    Input --> G3["GPU 3 持有行 9～11<br/>输出零向量"]
    G0 --> Sum["TP 组 AllReduce SUM"]
    G1 --> Sum
    G2 -->|Token 7 的完整向量| Sum
    G3 --> Sum
    Sum --> Result["四张卡都得到 Token 7 的完整输入向量"]
    style G2 fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中只合并本轮输入位置的查表结果，词表权重始终留在各卡。多个 Token 同批查表时，各卡保持相同的位置顺序，按位置合并。见[第 15.1 节](#embedding-layout)。

<a id="full-attention-layout"></a>

### 15.2 全注意力层权重切分

**Qwen3.5 进程后端的普通 TP 按注意力头分工，由 Qwen3.5 执行器独立维护切分规则。** 各卡输入相同的隐藏向量，独立计算本卡负责的注意力头，再合并输出投影的结果。见[图 96](#fig-full-attention-layout)。

**本卡加载计划。** [模型执行器](#model-config-parsing)按下表确定各卡的权重范围。矩阵形状按 `[输出维度, 输入维度]` 表示。分片验证见 [TP-04C2](../../project/TODO.md#tp-04c2)。

| 权重 | 切分方式 | 各卡负责的范围 |
| --- | --- | --- |
| Q 投影 | 按输出行切分 | 每个 Q 头完整分配给一张卡，所有卡合计覆盖全部 Q 头 |
| 注意力门控 | 随 Q 头切分 | 每个头的门控权重与对应的 Q 权重放在同一张卡 |
| K、V 投影 | 按输出行切分 | 各卡保留本卡 Q 头依赖的完整 K、V 头，同组 Q 头共用对应的 KV 头 |
| O 投影 | 按输入列切分 | 只取本卡 Q 头产生的注意力输出对应的列，保留全部输出行。门控不会增加 O 的输入列数 |

**卡数超过 KV 头数时允许按需复制。** 例如，4 个 Q 头共享 2 个 KV 头，采用 TP4 时，每张卡负责 1 个 Q 头。GPU 0、1 分别负责 Q0、Q1，各自加载 KV0。GPU 2、3 分别负责 Q2、Q3，各自加载 KV1。各卡只计算自己负责的 Q 头对输出的贡献，复制 KV 头不会重复累加相同的贡献。

**输出合并。** 每张卡用本地注意力结果和 O 分片算出完整隐藏维度的部分和。TP 组直接执行 AllReduce SUM，依赖完整输出的计算在组内各卡的贡献合并完成后继续。遵循[最小必要同步原则](#minimal-sync)，协调器不额外设置逐层屏障。合并结果由 [TP-04C2a](../../project/TODO.md#tp-04c2a) 单独验收。

**移植参考。** 现有 Qwen3 进程后端提供[按 KV 头分组与必要复制 qwen3_shard_loader.cpp:144](../../src/distributed/qwen3_shard_loader.cpp#L144-L159)、[QKV 行切分 qwen3_shard_loader.cpp:217](../../src/distributed/qwen3_shard_loader.cpp#L217-L228)、[O 列切分 qwen3_shard_loader.cpp:231](../../src/distributed/qwen3_shard_loader.cpp#L231-L233)和[输出求和 qwen3_layer.cu:853](../../src/distributed/qwen3_layer.cu#L853)。Qwen3.5 的门控布局参考线程后端的[门控与 Q 头分配 qwen3_5.cpp:2407](../../src/models/qwen3_5.cpp#L2407)和[O 分片映射 qwen3_5.cpp:2451](../../src/models/qwen3_5.cpp#L2451)。

<a id="fig-full-attention-layout"></a>

**图 96　TP2 全注意力头分工与输出合并**

用 4 个 Q 头、2 个 KV 头举例。每组 2 个 Q 头共用 1 个 K 头和 1 个 V 头。

```mermaid
flowchart TD
    X["两张卡持有相同的输入隐藏向量"]
    X --> A["GPU 0 使用本卡分片<br/>Q0、Q1 及对应门控，K0、V0"]
    X --> B["GPU 1 使用本卡分片<br/>Q2、Q3 及对应门控，K1、V1"]
    A --> C["计算头 0、1 的注意力并应用门控"]
    B --> D["计算头 2、3 的注意力并应用门控"]
    C --> E["用 O 中对应头 0、1 的列<br/>计算部分和 Y0"]
    D --> F["用 O 中对应头 2、3 的列<br/>计算部分和 Y1"]
    E --> Sum["TP 组 AllReduce SUM<br/>Y = Y0 + Y1"]
    F --> Sum
    Sum --> G["GPU 0 获得完整输出 Y"]
    Sum --> H["GPU 1 获得完整输出 Y"]
    style Sum fill:#fff0cb,stroke:#a27200,color:#5e4200
```

若每个头的维度为 d，GPU 0 使用 O 的前 2d 列，GPU 1 使用后 2d 列。两张卡都计算所有输出行，因此可以逐元素相加。见[第 15.2 节](#full-attention-layout)。

<a id="linear-attention-layout"></a>

### 15.3 线性注意力层权重切分

**Qwen3.5 进程后端的普通 TP 以线性注意力的 K 头为单位分工。** 当组内 GPU 数量不超过 K 头数时，优先沿用 Qwen3.5 线程后端的切分规则，由各 GPU Worker 内的 C++ 模型执行器生成本卡加载计划。一个 K 头及其关联的 Q、V 头由同一张卡负责。见[图 97](#fig-linear-attention-layout)。

**本卡加载计划。** 矩阵按 `[输出维度, 输入维度]` 表示。每张卡从同一份头分配结果推导各类权重的范围，分片验证见 [TP-04C3](../../project/TODO.md#tp-04c3)。

| 权重 | 本卡加载范围 | 现有线程后端的参考位置 |
| --- | --- | --- |
| K、Q 投影 | 先分配完整的 K 头，再取对应 Q 头的权重行，保持 Q、K 的头编号一致 | [K 头分配 qwen3_5.cpp:2464](../../src/models/qwen3_5.cpp#L2464)、[Q、K 行范围 qwen3_5.cpp:2517](../../src/models/qwen3_5.cpp#L2517) |
| V 投影及门控 | 根据每个 K 头关联的 V 头数确定本卡 V 头范围，按相同顺序取 V 投影和对应的门控参数 | [V 头分配 qwen3_5.cpp:2482](../../src/models/qwen3_5.cpp#L2482)、[V 与门控行范围 qwen3_5.cpp:2519](../../src/models/qwen3_5.cpp#L2519) |
| 一维卷积 | 按本卡 Q、K、V 对应的通道切分，每个通道保留完整卷积核 | [卷积通道映射 qwen3_5.cpp:2586](../../src/models/qwen3_5.cpp#L2586) |
| 递归更新参数 | 按本卡 V 头范围切分，逐头对应 | [递归参数分配 qwen3_5.cpp:12174](../../src/models/qwen3_5.cpp#L12174) |
| 输出归一化 | 每张卡完整复制各头共用的归一化权重 | [归一化权重复制 qwen3_5.cpp:12127](../../src/models/qwen3_5.cpp#L12127) |
| 输出投影 | 按本卡 V 头对应的输入列切分，保留全部输出行 | [输出列映射 qwen3_5.cpp:2594](../../src/models/qwen3_5.cpp#L2594) |

**本地计算与输出合并。** 各卡独立计算本卡投影、卷积、递归更新、归一化和门控，再用本卡输出投影分片求出部分和。TP 组通过 AllReduce SUM 合并各卡贡献，依赖完整输出的计算在求和完成后继续。遵循[最小必要同步原则](#minimal-sync)，协调器不增加逐层屏障。合并结果由 [TP-04C3a](../../project/TODO.md#tp-04c3a) 单独验收。

<a id="linear-attention-tp-limit"></a>

**首版 TP 规模与分片检查。** Qwen3.5 进程后端沿用[线程后端的卡数上限 qwen3_5.cpp:2469](../../src/models/qwen3_5.cpp#L2469)。在[解析模型配置](#model-config-parsing)后、加载权重前，C++ 模型执行器按当前 TP 组的卡数和每层的线性注意力 K 头数检查分片计划。见[图 92](#fig-model-config-parsing)和 [TP-04C3b](../../project/TODO.md#tp-04c3b)。

1. **组内卡数不得超过 K 头数。** 首版不复制线性注意力 K 头。[第 15.2 节](#full-attention-layout)允许按需复制全注意力 KV 头的规则保持不变。
2. **逐卡核对分片。** 每张卡至少分到一个完整 K 头，所有卡的 K 头范围合计覆盖该层全部 K 头且互不重叠。对应的 Q、V 头及相关权重须能按上表分配到同一卡。
3. **超限或分片无效时拒绝加载。** Worker 通过[公共错误接口](#executor-errors)报告 TP 规模、该层 K 头数和失败原因，组内不接单。例如，某层只有 2 个 K 头时，TP4 无法给每张卡分配一个独立的完整 K 头。TP2 通过卡数检查后，仍需核对实际分片。

<a id="linear-attention-large-tp"></a>

**后续优化。** 将支持 TP 规模超过线性注意力 K 头数的方案交由 [TP-04C3c](../../project/TODO.md#tp-04c3c) 单独评估，具体切分方式待讨论。

<a id="fig-linear-attention-layout"></a>

**图 97　TP2 线性注意力按 K 头分组与输出合并**

用 2 个 Q 头、2 个 K 头、4 个 V 头举例。每个 K 头对应 1 个 Q 头和 2 个 V 头。

```mermaid
flowchart TD
    X["两张卡持有相同的输入隐藏向量"]
    X --> A["GPU 0 负责 K0 组<br/>Q0、K0、V0、V1 及对应门控"]
    X --> B["GPU 1 负责 K1 组<br/>Q1、K1、V2、V3 及对应门控"]
    A --> C["对 Q0、K0、V0、V1 做卷积<br/>更新 V0、V1 的递归状态"]
    B --> D["对 Q1、K1、V2、V3 做卷积<br/>更新 V2、V3 的递归状态"]
    C --> E["归一化与门控<br/>用 V0、V1 对应的输出投影列计算 Y0"]
    D --> F["归一化与门控<br/>用 V2、V3 对应的输出投影列计算 Y1"]
    E --> Sum["TP 组 AllReduce SUM<br/>Y = Y0 + Y1"]
    F --> Sum
    Sum --> G["GPU 0 获得完整输出 Y"]
    Sum --> H["GPU 1 获得完整输出 Y"]
    style Sum fill:#fff0cb,stroke:#a27200,color:#5e4200
```

图中两张卡各自维护本组的卷积历史和递归状态。跨卡求和只合并输出投影的部分和。见[第 15.3 节](#linear-attention-layout)。

<a id="mlp-layout"></a>

### 15.4 稠密 MLP 层权重切分

**Qwen3.5 进程后端的普通 TP 按 MLP 中间通道分工。** 各 GPU Worker 内的 Qwen3.5 执行器独立制定本卡切分计划。每个中间通道只分给一张卡，所有卡合计覆盖全部通道。通道 i 对应的 Gate 第 i 行、Up 第 i 行和 Down 第 i 列必须放在同一卡，并保持相同的本地通道顺序。见[图 98](#fig-mlp-layout)和 [TP-04C4](../../project/TODO.md#tp-04c4)。

**本卡加载计划。** 矩阵按 `[输出维度, 输入维度]` 表示。以 [Qwen3.5-4B 配置 config.json:16–18](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json#L16-L18)为例，隐藏维度为 2560，中间维度为 9216，TP2 均分时每卡负责 4608 个中间通道。

| 投影 | 完整权重形状 | 本卡加载范围 | TP2 均分时每卡形状 |
| --- | --- | --- | --- |
| Gate | 9216 × 2560 | 取本卡通道对应的输出行，保留全部输入列 | 4608 × 2560 |
| Up | 9216 × 2560 | 取与 Gate 相同的输出行，保留全部输入列 | 4608 × 2560 |
| Down | 2560 × 9216 | 取本卡通道对应的输入列，保留全部输出行 | 2560 × 4608 |

**本地计算与融合。** 支持将本卡 Gate、Up 权重合并存储并融合计算。各卡使用相同的输入隐藏向量，逐通道计算 `SiLU(Gate(x)) × Up(x)`，再用本卡 Down 分片计算部分和。融合前后保持通道配对和数值语义一致。见 [TP-04C4a](../../project/TODO.md#tp-04c4a)。

**输出合并。** 每张卡的部分和都覆盖完整隐藏维度。TP 组通过一次 AllReduce SUM 将各卡的部分和逐元素相加，依赖完整输出的计算在求和完成后继续。各卡无需交换中间激活，协调器遵循[最小必要同步原则](#minimal-sync)，不增加逐层屏障。见 [TP-04C4b](../../project/TODO.md#tp-04c4b)。

**移植参考。** 参考 Qwen3 进程后端的[权重分片 qwen3_shard_loader.cpp:267](../../src/distributed/qwen3_shard_loader.cpp#L267-L275)和[本地计算与求和 qwen3_layer.cu:864](../../src/distributed/qwen3_layer.cu#L864-L871)，以及 Qwen3.5 线程后端的[配对切分 qwen3_5.cpp:12224](../../src/models/qwen3_5.cpp#L12224-L12242)和[融合计算 qwen3_5.cpp:11370](../../src/models/qwen3_5.cpp#L11370-L11393)。

**适用范围。** 本项仅覆盖稠密 MLP。Qwen3.5 MoE 在 Attention DP/EP 下的专家分配与 Token 路由见[第 15.9 节](#parallel-weight-layout)。

<a id="fig-mlp-layout"></a>

**图 98　TP2 稠密 MLP 按中间通道切分与输出合并**

以 Qwen3.5-4B 的一个 Token 为例。通道编号从 0 开始，两张卡各自持有本卡 Gate、Up 和 Down 的对应分片。

```mermaid
flowchart TD
    X["两张卡持有相同的 2560 维输入"]
    X --> A["GPU 0 使用 Gate、Up 的第 0～4607 行"]
    X --> B["GPU 1 使用 Gate、Up 的第 4608～9215 行"]
    A --> C["Gate 经 SiLU 后与 Up 逐元素相乘<br/>得到前 4608 个中间通道"]
    B --> D["Gate 经 SiLU 后与 Up 逐元素相乘<br/>得到后 4608 个中间通道"]
    C --> E["使用 Down 的第 0～4607 列<br/>计算 2560 维部分和 Y0"]
    D --> F["使用 Down 的第 4608～9215 列<br/>计算 2560 维部分和 Y1"]
    E --> Sum["TP 组 AllReduce SUM<br/>Y = Y0 + Y1"]
    F --> Sum
    Sum --> G["GPU 0 获得完整的 2560 维输出"]
    Sum --> H["GPU 1 获得完整的 2560 维输出"]
    style Sum fill:#fff0cb,stroke:#a27200,color:#5e4200
```

以通道 4608 为例，GPU 1 用 Gate 和 Up 的第 4608 行算出该通道的值，再把它乘到 Down 的第 4608 列上，得到该通道对全部 2560 个输出分量的贡献。见[第 15.4 节](#mlp-layout)。

<a id="normalization-layout"></a>

### 15.5 归一化层权重布局

**Qwen3.5 进程后端在普通 TP 下，各 GPU Worker 完整持有每一组归一化权重，独立执行本卡归一化。** 模型加载时，每张卡各保存一份对应的权重向量，跨请求复用。按头归一化时，各卡只处理本卡负责的头。见[图 99](#fig-normalization-layout)和 [TP-04C5](../../project/TODO.md#tp-04c5)。

| 归一化位置 | 每张卡持有的权重 | 本卡计算范围 |
| --- | --- | --- |
| 注意力前 | 该层完整的隐藏维度向量 | 每个输入 Token 的完整隐藏向量 |
| MLP 前 | 该层完整的隐藏维度向量 | 注意力输出与残差相加后的完整隐藏向量 |
| [全注意力 Q、K](#full-attention-layout) | Q、K 各自的完整单头权重向量 | 分别对本卡的 Q 头和 K 头逐头归一化 |
| [线性注意力输出](#linear-attention-layout) | 各 V 头共用的完整单头权重向量 | 本卡负责的 V 头输出 |
| LM Head 前 | 最终归一化的完整隐藏维度向量 | 需要计算 Logits 的位置对应的完整隐藏向量 |

**同步边界。** 当输入依赖上游投影的跨卡求和时，先满足该数据依赖。输入就绪后，各卡直接使用本地权重计算，归一化本身不增加跨卡通信或同步屏障。见[最小必要同步原则](#minimal-sync)、[本卡计算验证](../../project/TODO.md#tp-04c5a)和[同步边界验证](../../project/TODO.md#tp-04c5b)。

**复用与移植。** Qwen3.5 执行器确定各组权重的布局，调用公共加载模块。布局参考 Qwen3.5 线程后端对[层内两组权重 qwen3_5.cpp:12075](../../src/models/qwen3_5.cpp#L12075-L12076)、[Q、K 权重 qwen3_5.cpp:12089](../../src/models/qwen3_5.cpp#L12089-L12090)、[线性注意力输出权重 qwen3_5.cpp:12127](../../src/models/qwen3_5.cpp#L12127)和[最终归一化权重 qwen3_5.cpp:12059](../../src/models/qwen3_5.cpp#L12059)的复制方式。GPU 端优先复用符合 Qwen3.5 数值语义的 CUDA C++ 算子，参考 Qwen3 进程后端的[隐藏向量归一化 qwen3_layer.cu:863](../../src/distributed/qwen3_layer.cu#L863)和[逐头归一化 qwen3_layer.cu:837](../../src/distributed/qwen3_layer.cu#L837-L838)。

<a id="fig-normalization-layout"></a>

**图 99　TP2 两张卡独立执行 MLP 前的归一化**

沿用[图 98](#fig-mlp-layout)的 Qwen3.5-4B 示例。两张卡上同一个 Token 的完整隐藏向量已就绪。若这一层的归一化权重以 FP16 存储，每张卡保存 2560 个数，占 5120 字节（5 KiB）。

```mermaid
flowchart TD
    subgraph G0["GPU 0"]
        X0["完整的 2560 维输入"] --> R0["本卡 RMSNorm"]
        W0["完整的 2560 维权重"] --> R0
        R0 --> M0["用归一化后的完整向量<br/>计算 MLP 通道 0～4607"]
    end
    subgraph G1["GPU 1"]
        X1["完整的 2560 维输入"] --> R1["本卡 RMSNorm"]
        W1["完整的 2560 维权重"] --> R1
        R1 --> M1["用归一化后的完整向量<br/>计算 MLP 通道 4608～9215"]
    end
    style R0 fill:#e1f3ef,stroke:#28776a,color:#133e38
    style R1 fill:#e1f3ef,stroke:#28776a,color:#133e38
```

两张卡在归一化时无需交换数据。后续 Down 投影产生的部分和仍按[第 15.4 节](#mlp-layout)合并。其他归一化位置的计算范围见[第 15.5 节](#normalization-layout)。

<a id="lm-head-layout"></a>

### 15.6 输入 Embedding 与 LM Head 的绑定及词表边界

**Qwen3.5 进程后端在普通 TP 下为[输入 Embedding](#embedding-layout) 和 [LM Head](#vocab-layout) 使用相同的词表分片范围。** 同一个合法 Token ID 在输入查表和输出投影时归同一张卡负责。各卡的有效行合计覆盖整个词表，互不重叠。

**本卡存储。** C++ 模型执行器根据[模型配置解析结果](#model-config-parsing)和本卡加载布局决定是否共享显存。见[图 100](#fig-tied-vocab)和 [TP-04C6](../../project/TODO.md#tp-04c6)。

| 模型配置与本卡布局 | 加载与使用方式 |
| --- | --- |
| 明确绑定，查表与投影可直接读取相同的数据类型和存储布局 | 每卡只保存一份权重分片，两个操作共同读取，卸载时只释放一次 |
| 明确绑定，两个操作要求的存储布局不兼容 | 保持同一组权重值，按各自布局准备，避免将不兼容的存储直接共用 |
| 未绑定 | 分别加载和管理输入、输出权重，即使形状相同也保持独立 |

**词表边界。** 当词表大小不能被 TP 卡数整除时，允许各卡持有不同数量的有效行。每张卡分别记录有效词表起点、有效行数和实际存储行数。计算或通信需要对齐时允许填充，填充行没有合法 Token ID。

- [输入查表](IMPLEMENTATION_CHECKLIST.md#tp-01)只按有效区间匹配。合法 ID 落在其他卡时，本卡贡献零向量。越界 ID 不能读取填充行。
- [输出采样](#tp-sampling)按各卡有效区间恢复全局 Token ID，排除所有填充分数后再筛选候选和采样。见 [TP-04Ob1](../../project/TODO.md#tp-04ob1)。

例如，1001 个 Token 分给 4 张卡时，可将有效区间依次划为 0～250、251～500、501～750、751～1000。若每卡存储 251 行，后三张卡各有 1 行填充，采样仍只有 1001 个有效候选。该示例只说明[有效行与填充行的区别](../../project/TODO.md#tp-04c6a)，具体对齐大小取决于计算和通信要求。

<a id="fig-tied-vocab"></a>

**图 100　TP2 输入与输出共用本卡词表分片**

假设模型绑定了输入输出权重，两种操作的存储布局兼容。词表有 7 个 Token，每卡按 4 行存储。箭头表示操作读取本卡权重。

```mermaid
flowchart TD
    subgraph G0["GPU 0"]
        E0["Embedding 查表"] --> W0["本卡一份权重<br/>有效 ID 0～3"]
        L0["LM Head 投影"] --> W0
    end
    subgraph G1["GPU 1"]
        E1["Embedding 查表"] --> W1["本卡一份权重<br/>有效 ID 4～6，另有 1 行填充"]
        L1["LM Head 投影"] --> W1
    end
    style W0 fill:#e1f3ef,stroke:#28776a,color:#133e38
    style W1 fill:#e1f3ef,stroke:#28776a,color:#133e38
```

本地行号从 0 开始。GPU 1 查找 Token 6 和计算 Token 6 的分数时，都读取本地第 2 行。第 3 行是填充行，不能用来查找 Token 7，也不能生成候选 Token 7。见[第 15.6 节](#lm-head-layout)。

<a id="weight-loading"></a>

### 15.7 权重文件读取与加载

**WeaveInfer 进程后端共用一套权重加载框架（方案 B）。**各 GPU Worker 在自己的进程内按需读取本卡分片，无需将完整模型读入每个进程，也无需协调器中转权重。见[图 101](#fig-weight-loading)和 [TP-04C7](../../project/TODO.md#tp-04c7)。

| 模块 | 加载时的职责 |
| --- | --- |
| C++ 推理协调器 | 通过[公共加载指令](#ipc-payload-roles)下发模型路径、模型类型、并行配置和资源限制，接收各卡加载结果，核对整组就绪条件 |
| Worker 内的 C++ 模型执行器 | 根据[模型配置](#model-config-parsing)、权重元数据、TP 规模和本卡 Rank，确定所需张量、分片范围、复制或共享关系、目标精度和布局转换规则 |
| Worker 内的公共权重加载模块 | 用 C++ 解析 safetensors 单文件或多文件索引及文件头，核对读取范围和显存预算，按计划读取、转换和整理数据，通过 CUDA 运行时复制到本卡显存 |

**读取范围。** 多文件索引用于定位张量所在的文件，文件头给出形状、精度和字节位置。本卡加载计划决定实际读取哪些数据。以[第 15.4 节的 TP2 稠密 MLP](#mlp-layout)为例，两个 Worker 可以从同一个文件读取不同的行和列。

| 权重 | GPU 0 读取范围 | GPU 1 读取范围 |
| --- | --- | --- |
| Gate、Up | 各自的第 0～4607 行 | 各自的第 4608～9215 行 |
| Down | 每行的第 0～4607 列 | 每行的第 4608～9215 列 |
| MLP 前归一化 | 完整向量 | 完整向量 |

各卡按[第 15.5 节](#normalization-layout)完整读取归一化权重，按[第 15.6 节](#lm-head-layout)处理绑定的词表分片。分片读取范围由 [TP-04C7a](../../project/TODO.md#tp-04c7a) 验证。

**启动与接单。** 各卡具备本地加载条件后立即独立推进，读取、转换和复制过程中不增加全组屏障。涉及跨卡传输时遵守实际通信依赖。协调器确认所有参与卡加载成功、分片匹配且所需通信可用后，该 TP 组才接单。启动时序沿用[图 4](#fig-worker-lifecycle)和 [TP-04M1](../../project/TODO.md#tp-04m1)。完整性校验与加载失败处理见[第 15.8 节](#weight-validation)。

**复用与适配。** Qwen3 和 Qwen3.5 的执行器独立制定分片和布局规则。公共 C++ 模块负责通用文件读取、转换与复制。[实施计划第 4.5 节](IMPLEMENTATION_PLAN.md#qwen35-weight-loading)说明当前接入边界与验收入口。

- [文件索引 checkpoint_index.h:143](../../src/distributed/checkpoint_index.h#L143)校验张量类型和文件区间。[分片读取 weight_loading.cpp:61](../../src/distributed/weight_loading.cpp#L61)只取本卡计划指定的数据。[容量检查 weight_transfer.cpp:56](../../src/distributed/weight_transfer.cpp#L56)和[分块转换与复制 weight_transfer.cpp:79](../../src/distributed/weight_transfer.cpp#L79)由两个执行器共用。
- [并行读取 weight_loading.cpp:126](../../src/distributed/weight_loading.cpp#L126)按目标分配任务。已有 [LOAD-01](../../project/TODO.md#load-01) 仅覆盖单卡进程后端，Qwen3.5 各卡的并发读取正确性由 [TP-04C7b](../../project/TODO.md#tp-04c7b) 单独验证。
- [Qwen3.5 本卡布局 qwen35_checkpoint.cpp:178](../../src/distributed/qwen35_checkpoint.cpp#L178)将[第 15.3 节](#linear-attention-layout)的本卡 Q、K、V 通道映射到三维卷积权重。每个通道保留完整的卷积核，见 [TP-04C7c](../../project/TODO.md#tp-04c7c)。

<a id="fig-weight-loading"></a>

**图 101　各 GPU Worker 按本卡计划独立加载权重**

图中展开一个 Worker 的内部流程。各 Worker 可以在不同时间开始读取和完成加载。图中的循环表示遍历本卡计划，彼此独立的读取任务可以由多个线程并发执行。

```mermaid
flowchart TD
    C["协调器下发加载指令"]
    subgraph Worker["每个 GPU Worker 独立执行"]
        Meta["读取配置、文件索引和张量元数据"] --> Plan["模型执行器制定本卡计划<br/>分片范围、目标布局和转换规则"]
        Plan --> Check["公共加载模块核对读取范围和显存预算"]
        Check --> Read["按计划读取本卡所需数据"]
        Read --> Convert["按需转换精度、整理布局"]
        Convert --> Copy["复制到本卡显存"]
        Copy --> More{"还有待加载的权重？"}
        More -->|有| Read
        More -->|无| Done["确认本卡加载完成并上报"]
    end
    C --> Meta
    Done --> Group["协调器核对各卡加载结果、分片和通信条件"]
    Group -->|整组就绪| Serve["接受请求，复用已加载权重"]
    style Plan fill:#ffe0ac,stroke:#ac5c00,color:#512d00
    style Read fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Serve fill:#e5efff,stroke:#4172ae,color:#173a65
```

[图 92](#fig-model-config-parsing)说明如何生成本卡加载计划，[图 4](#fig-worker-lifecycle)说明各卡初始化和通信组就绪的时序。任一卡加载失败时，该组不得接单。见[第 15.7 节](#weight-loading)。

<a id="weight-validation"></a>

### 15.8 权重完整性校验与加载异常

**Qwen3.5 进程后端优先复用现有进程框架的通用校验和异常处理逻辑。** 各 GPU Worker 在[本卡加载流程](#weight-loading)中独立校验，不增加逐层同步。协调器在接单前核对整组分片。禁止使用缺失、错误或未经确认的权重执行推理。见[图 102](#fig-weight-validation)。

| 责任模块 | 检查时机与范围 | 验证项 |
| --- | --- | --- |
| 公共权重加载模块（C++） | 读取时检查文件是否缺失或截断、索引和数据区间是否有效、数据类型是否受支持。分配前核对本卡可用显存，分配及复制时检查实际结果 | [TP-04C8](../../project/TODO.md#tp-04c8) |
| Qwen3.5 模型执行器（C++） | 根据模型配置和层类型核对必需权重的名称、形状、精度、切分范围和目标布局。线性注意力还要核对三维卷积核及其通道与本卡头分配的对应关系 | [TP-04C8a](../../project/TODO.md#tp-04c8a) |
| 推理协调器（C++） | 将各卡上报的实际分片范围与计划对照，检查遗漏、越界和非预期重复。允许计划内的[全注意力 KV 头复制](#full-attention-layout)和[归一化权重复制](#normalization-layout) | [TP-04C8b](../../project/TODO.md#tp-04c8b) |

例如，[TP2 稠密 MLP](#mlp-layout) 的 Gate 权重有 9216 行。即使两卡都成功加载了 4608 行，若两卡读取的都是第 0～4607 行，第 4608～9215 行就会缺失。协调器必须判定整组加载失败。

**加载失败时的处理**

1. **阻止接单。** 任一卡校验或加载失败，或协调器发现分片不一致，本次 TP 组加载即告失败。已成功加载的卡也不得用这次的权重提供服务。
2. **报告原始错误。** 通过[公共错误接口](#executor-errors)报告失败原因和影响范围，按场景附上 GPU 编号、权重名称、预期值与实际值。显存不足时报告所需和可用字节数，分片错误时报告预期与实际区间。见 [TP-04C8c](../../project/TODO.md#tp-04c8c)。
3. **安全清理。** 协调器通知组内各 Worker 停止提交新的加载任务。各卡确认相关读取、复制和设备访问已结束后，释放本次加载新增的资源。共享存储只释放一次，无法确认安全的资源按[异常回收规则](#resource-state-unknown)隔离。见 [TP-04C8d](../../project/TODO.md#tp-04c8d)。

<a id="fig-weight-validation"></a>

**图 102　Qwen3.5 多卡权重校验与失败清理**

```mermaid
flowchart TD
    Local["各 GPU Worker 独立校验并加载本卡权重"] -->|任一卡失败| Fail
    Local -->|各卡均成功| Group{"协调器核对各卡分片<br/>与加载计划一致？"}
    Group -->|是| Ready["确认通信可用、整组就绪后接单"]
    Group -->|否| Fail["本次 TP 组加载失败<br/>禁止接单并报告原因"]
    Fail --> Stop["组内各卡停止提交新的加载任务"]
    Stop --> Safe{"本卡已确认相关访问结束？"}
    Safe -->|是| Free["释放本次加载新增的资源"]
    Safe -->|无法确认| Isolate["隔离相关资源，交由故障恢复处理"]
    style Ready fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Fail fill:#ffe0df,stroke:#be4646,color:#642323
```

例如 TP4 中 Worker 2 因显存不足报告失败，协调器即可判定本次加载失败。其余三张卡各自安全清理，无需等其他卡清理完成才能释放本卡资源。见[第 15.8 节](#weight-validation)。

<a id="parallel-weight-layout"></a>

### 15.9 DP/EP 场景下的权重布局

稠密模型和 MoE 模型继续使用[各自的适配器和执行器](#model-version-isolation)，共用[权重加载模块](#weight-loading)。

1. **普通 DP 各副本独立加载。** 每个副本合计持有完整模型，副本内部沿用已确认的 TP 切分与复制规则。TP=1 时每个副本加载完整权重。TP>1 时输入 Embedding 与 LM Head 按[第 15.6 节](#lm-head-layout)在副本内切分，每个副本独立覆盖全部有效词表行。见[图 103](#fig-dp-weights)和 [TP-04AH](../../project/TODO.md#tp-04ah)。稠密副本的[进程入口和分组核验](IMPLEMENTATION_PLAN.md#dense-dp)与实际权重验收分别记录。
2. **Attention DP/EP 在 TP=1 时，每张卡完整复制除路由专家以外的所有权重。** 包括输入 Embedding、全注意力、线性注意力、归一化、路由器、LM Head，以及模型配置中存在的稠密 MLP、共享专家和共享专家门控。输入查表和输出投影在请求归属卡完成。见 [TP-04AH1](../../project/TODO.md#tp-04ah1)。
3. **路由专家按编号取余分配。** 沿用现有分配策略，每层路由专家的归属为 `ep_rank = expert_id % ep_size`。编号从 0 开始，结果是 EP 组内的 Rank。每个路由专家由一个 Rank 持有完整权重。共享专家不参与取余。见[图 104](#fig-ep-weights)和 [TP-04C4c](../../project/TODO.md#tp-04c4c)。
4. **请求和缓存保持本卡归属。** 模型路由器为每个 Token 选择专家，按专家归属执行计算。仅在专家计算需要时交换 Token 隐藏状态、路由信息和计算结果，归属卡接收并合并所需结果后继续执行。请求上下文、KV Cache、卷积历史和递归状态均留在归属卡。见 [TP-04C4d](../../project/TODO.md#tp-04c4d) 和 [TP-04C4e](../../project/TODO.md#tp-04c4e)。

<a id="fig-dp-weights"></a>

**图 103　普通 DP2 × TP2 的副本内切分**

以 8 行词表为例。每个副本的两张卡共同处理一个请求，分别加载输入和输出权重的对应行。不同副本可以同时使用相同的行范围。

```mermaid
flowchart TD
    A["副本 0 处理请求 A"] --> A0["GPU 0 · TP Rank 0<br/>词表行 0～3"]
    A --> A1["GPU 1 · TP Rank 1<br/>词表行 4～7"]
    B["副本 1 处理请求 B"] --> B0["GPU 2 · TP Rank 0<br/>词表行 0～3"]
    B --> B1["GPU 3 · TP Rank 1<br/>词表行 4～7"]
    classDef first fill:#dbeafe,stroke:#366dbe,color:#163a67
    classDef second fill:#e1f3ef,stroke:#28776a,color:#133e38
    class A0,B0 first
    class A1,B1 second
```

<a id="fig-ep-weights"></a>

**图 104　Attention DP4/EP4 的专家分配与结果回传**

TP=1 时，这四张卡各自处理本卡请求，同时组成一个 EP 组。假设某层有 8 个路由专家，组内 Rank 与 GPU 编号一致。请求 A 在 GPU 0 上，其中一个 Token 选中了专家 1 和 6。

```mermaid
flowchart TD
    A["GPU 0 · 请求 A<br/>本卡注意力和模型路由"] --> T["该 Token 选中专家 1、6"]
    subgraph EP["EP 组内的路由专家归属"]
        G0["GPU 0<br/>专家 0、4"]
        G1["GPU 1<br/>专家 1、5"]
        G2["GPU 2<br/>专家 2、6"]
        G3["GPU 3<br/>专家 3、7"]
    end
    T -->|隐藏状态与路由信息| G1
    T -->|隐藏状态与路由信息| G2
    G1 -->|专家 1 的结果| R["GPU 0 合并结果<br/>继续处理请求 A"]
    G2 -->|专家 6 的结果| R
    classDef selected fill:#fff1d6,stroke:#a96818,color:#603b09
    class G1,G2 selected
    style R fill:#e1f3ef,stroke:#28776a,color:#133e38
```

箭头仅表示该 Token 的数据依赖。请求 A 及其缓存始终保留在 GPU 0。采用集合通信时，组内各卡仍按[约定顺序](#ipc-collectives)参与必要的通信，遵守[最小必要同步原则](#minimal-sync)。

[返回目录](#contents) · [下一章：Qwen3.5 混合状态管理](#hybrid-state)

<a id="hybrid-state"></a>

## 16 Qwen3.5 混合状态管理

**以可继续计算的共同前缀衡量进度。** KV 页记录全注意力历史，卷积窗口和递归矩阵记录线性注意力状态。恢复到某个位置时，这三类状态都要与该位置匹配。多卡场景还要核实参与卡能否恢复到同一个位置。

[三类状态的显存布局](#hybrid-cache-layout) · [缓存更新与执行进度](#hybrid-cache-progress) · [多请求并发与状态隔离](#hybrid-request-isolation) · [多卡缓存与状态管理](#hybrid-multi-gpu) · [同一请求续算与跨请求复用](#hybrid-resume)

<a id="hybrid-cache-layout"></a>

### 16.1 三类状态的显存布局

**Qwen3.5 进程后端优先沿用现有存储布局和缓存管理机制。** 本节描述单个请求在本卡计算时使用的活动缓存。前缀复用沿用[完整 KV 页只读共享、线性状态复制快照](#model-cache-storage)的规则。

| 层类型 | 活动缓存 | 本卡存储布局 | 验证项 |
| --- | --- | --- | --- |
| 全注意力 | KV Cache | 沿用现有进程后端的分页布局。公共缓存管理器分配各层的 K、V 页，按本轮要追加的 Token 数和[尾页可写余量](#kv-page-demand)增配页面 | [TP-04D3](../../project/TODO.md#tp-04d3) |
| 线性注意力 | 卷积历史 | 优先沿用 Qwen3.5 线程后端的布局。每层在本卡卷积历史池中保留该请求最近一段卷积输入，按固定窗口滚动更新 | [TP-04D4](../../project/TODO.md#tp-04d4) |
| 线性注意力 | 递归状态 | 优先采用现有 CUDA 算子可直接读写的矩阵布局。执行器记录实际维度顺序，只有算子要求与当前布局不兼容时才转换，避免重复转置 | [TP-04D5](../../project/TODO.md#tp-04d5) |

- **每个请求独立维护索引。** Worker 核对请求 UUID 和[资源代次](#resource-generation)，取得本卡请求上下文。执行器按[逐层执行计划](#hybrid-attention-execution)中的层号和类型，查找该请求的 KV 页映射，或分别查找卷积历史和递归状态的槽位索引。批次换序不改变缓存归属。见[图 105](#fig-hybrid-cache-layout)和 [TP-04D6](../../project/TODO.md#tp-04d6)。
- **模型执行器管理具体布局。** 本卡执行器根据模型配置、本卡分片和算子要求确定张量形状、维度顺序和数据类型。公共调度器只需掌握资源需求、可用容量和分配结果，无需解析模型内部张量。沿用[资源分配职责](#model-resource-allocation)。

<a id="fig-hybrid-cache-layout"></a>

**图 105　按请求和层号定位本卡活动缓存**

```mermaid
flowchart TD
    Key["请求 UUID 与资源代次"] --> Context["本卡请求上下文"]
    Context --> Lookup["执行器查找该请求在当前层的缓存"]
    Plan["逐层执行计划<br/>当前层号与注意力类型"] --> Lookup
    Lookup -->|全注意力| Pages["该层的 KV 页映射"]
    Pages --> KV["本卡 K、V 页池中的对应页"]
    Lookup -->|线性注意力| Conv["该层的卷积历史槽位索引"]
    Lookup -->|线性注意力| Rec["该层的递归状态槽位索引"]
    Conv --> Window["卷积历史池中的可写窗口"]
    Rec --> Matrix["递归状态池中的可写矩阵"]
    style KV fill:#dbeafe,stroke:#366dbe,color:#163a67
    style Window fill:#fff1d6,stroke:#a96818,color:#603b09
    style Matrix fill:#e1f3ef,stroke:#28776a,color:#133e38
```

例如，每页容纳 128 个 Token 时，已处理 4096 个 Token 的请求在每个全注意力层的 K、V 页池中各映射 32 页。各线性注意力层仍只需各自的固定大小卷积窗口和递归矩阵，活动状态的大小不随序列长度增长。另存的前缀快照单独占用空间。

**移植参考。** 现有进程端的[分页布局 qwen3_paged_cache.cuh:34](../../src/distributed/qwen3_paged_cache.cuh#L34-L43)按页、页内 Token、本卡 KV 头、头维度排列。Qwen3.5 线程后端的[卷积窗口更新 qwen3_5.cpp:10133](../../src/models/qwen3_5.cpp#L10133-L10147)和[递归矩阵布局转换 qwen3_5.cpp:6203](../../src/models/qwen3_5.cpp#L6203-L6221)供进程端适配时核对。

<a id="hybrid-cache-progress"></a>

### 16.2 缓存更新与执行进度

**Qwen3.5 进程后端按请求记录三类缓存共同覆盖的有效前缀长度。** 例如，已确认 2048 个 Token 表示位置 `[0, 2048)` 已计算完成，下一段从位置 2048 开始。卷积历史和递归状态对应这个前缀，存储大小仍由[各层布局](#hybrid-cache-layout)决定。

1. **逐请求记录进度。** 每个 Worker 维护本卡各请求的计算状态，按请求 UUID 和[资源代次](#resource-generation)匹配完成结果。协调器汇总相关执行结果，由[请求生命周期管理模块](#request-state-authority)统一更新公共请求进度。
2. **按层更新三类缓存。** 执行器按[逐层计划](#hybrid-attention-execution)执行。全注意力层追加本段 K、V，线性注意力层在已有状态上滚动更新卷积窗口并递推状态矩阵。分块之间保留这三类状态。
3. **按实际完成的输入位置计数。** 普通 Prefill、分块 Prefill 和普通 Decode 使用同一规则。从已确认的位置开始，连续完成多少个有效输入位置，进度就增加多少。跳过一轮时保持原进度。已恢复的有效前缀只作为续算起点，重复反馈不重复计数。见 [TP-04L2c](../../project/TODO.md#tp-04l2c)。
4. **三类缓存均有效后才确认进度。** 本段所需的模型层计算成功，且各层 KV、卷积历史和递归状态都对应同一段末位置时，才确认该段完成。仅分配了页、提交了任务或写完部分层时，已确认进度保持不变。见[图 106](#fig-hybrid-cache-progress)和 [TP-04D7](../../project/TODO.md#tp-04d7)。
5. **分开记录计划范围、有效计算进度和已生成 Token 数。** 调度计划记录预期处理范围，[前向完成结果](#executor-batch-example)确认有效计算进度，有效采样结果确认生成进度。新采样的 Token 在后续作为输入完成前向计算时才计入缓存进度。见 [TP-04D8](../../project/TODO.md#tp-04d8)。
6. **失败时隔离受损状态。** 计算失败或状态不一致时，不确认受影响的范围，禁止用受损状态续算或发布前缀快照。按[故障影响范围](#lifecycle-stop-scope)处理，若允许恢复，沿用[安全清理、恢复或重算规则](#model-cache-restore)。见 [TP-04D9](../../project/TODO.md#tp-04d9)。

**多卡执行。** 各 Worker 独立更新本卡缓存并[异步反馈](#ipc-batch-reply)。同一请求的同一段只计一次。确认公共进度时，协调器核对该段所需的执行结果。GPU 端可按[已满足的执行依赖](#scheduling-overlap)继续计算，无需等待 CPU 回传进度，也不额外增加逐层或逐轮全组屏障。

<a id="fig-hybrid-cache-progress"></a>

**图 106　第二个 Prefill 分块何时计入有效进度**

```mermaid
flowchart TD
    Start["请求 A 已确认 2048 个 Token"] --> Plan["提交第二块 2048 个 Token<br/>已确认进度仍为 2048"]
    Plan --> Run["按层序执行本块前向计算<br/>追加 KV、滚动更新卷积历史、更新递归状态"]
    Run --> Check{"前向成功且三类状态<br/>均对应前 4096 个 Token？"}
    Check -->|是| Valid["确认本块完成<br/>有效计算进度增至 4096"]
    Check -->|失败或状态不一致| Invalid["不确认本块，隔离受损状态<br/>按故障范围处理"]
    style Valid fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Invalid fill:#ffe0df,stroke:#be4646,color:#642323
```

例如，第二块失败时，KV 和卷积历史可能已更新到 4096，递归状态仍停留在 2048。此时保留上一条 2048 的完成记录，但可写缓存可能已被覆盖。若要续算，必须先取得三类状态都有效的共同起点。

**从分块 Prefill 到 Decode。** 假设请求 A 输入 8192 个 Token，每块 2048 个 Token，无前缀命中，使用普通自回归生成。下表按前向与采样分别列出结果。

| 已完成的操作 | 有效计算进度（Token） | 已生成 Token 数 |
| --- | ---: | ---: |
| 第 1 块 Prefill | 2048 | 0 |
| 第 2 块 Prefill | 4096 | 0 |
| 第 3 块 Prefill | 6144 | 0 |
| 第 4 块 Prefill，尚未采样 | 8192 | 0 |
| 首次采样，得到第 1 个输出 Token | 8192 | 1 |
| 第 1 次 Decode，输入第 1 个输出 Token | 8193 | 1 |
| 第 2 次采样，得到第 2 个输出 Token | 8193 | 2 |

<a id="hybrid-request-isolation"></a>

### 16.3 多请求并发与状态隔离

**Qwen3.5 进程后端按请求维护跨轮状态，批次位置只在本轮有效。** 沿用公共请求生命周期和缓存管理机制，无需另建状态隔离框架。

1. **每个 GPU Worker 支持多请求并发。** 在调度器准入和本卡资源允许的范围内，同一 Worker 可同时保留多个请求上下文，执行包含不同请求的 Prefill、Decode 或混合批次。
2. **同一模型实例的请求可共享权重和执行器。** 各请求共用本卡已加载的模型权重及[对应的执行器](#executor-selection)。临时计算空间沿用[工作区并发复用规则](#model-workspace)。
3. **每个请求独立维护缓存和进度。** Worker 为每个请求分别记录[各层 KV 页映射、卷积历史和递归状态](#hybrid-cache-layout)，按该请求[实际完成的范围](#hybrid-cache-progress)推进计算进度。
4. **每轮建立批次位置与请求上下文的映射。** Worker 按请求 UUID 和[资源代次](#resource-generation)定位本卡上下文。异步结果按提交时的批次映射核对归属，防止用新一轮的位置解释上一轮的结果。
5. **共享前缀只读，后续写入相互独立。** 命中[同一前缀](#model-cache-storage)时，多个请求可只读引用相同的完整 KV 页。各请求向自己的可写页追加 KV，并将卷积历史和递归状态从快照复制到各自的可写空间后再更新。
6. **结束、取消或请求级故障只清理相关请求。** 停止该请求的后续计算，确认设备访问结束后归还其独占资源、解除其共享引用。其他有效请求满足执行条件即可继续。若故障涉及共享资源或通信组，按[实际影响范围](#lifecycle-stop-scope)处理。见 [TP-04E2](../../project/TODO.md#tp-04e2)。
7. **批次换序、缩小或扩大时保持状态归属。** 留在批次中的请求按各自进度续算，新加入的请求按自身输入初始化或恢复。复用批次位置不代表原请求的物理槽位已可复用。见[图 107](#fig-hybrid-request-isolation)和 [TP-04E1](../../project/TODO.md#tp-04e1)。

<a id="fig-hybrid-request-isolation"></a>

**图 107　批次换序与请求替换时的状态归属**

```mermaid
flowchart TD
    Round1["第 1 轮<br/>位置 0 为 A，位置 1 为 B，位置 2 为 C"]
    Round1 -->|批次换序| Round2["第 2 轮<br/>位置 0 为 B，位置 1 为 C，位置 2 为 A"]
    Round2 -->|A 结束，D 加入| Round3["第 3 轮<br/>位置 0 为 B，位置 1 为 D，位置 2 为 C"]
    Round3 -->|位置 0| B["B 的原有上下文<br/>从 B 的进度续算"]
    Round3 -->|位置 1| D["D 的独立上下文<br/>按 D 的输入初始化或恢复"]
    Round3 -->|位置 2| C["C 的原有上下文<br/>从 C 的进度续算"]
    style B fill:#e1f3ef,stroke:#28776a,color:#133e38
    style D fill:#fff1d6,stroke:#a96818,color:#603b09
    style C fill:#e1f3ef,stroke:#28776a,color:#133e38
```

三轮中，位置 1 依次对应 B、C、D。即使第 2 轮位置 1 的结果在第 3 轮组批后才返回，Worker 和协调器仍按第 2 轮的映射核对 C 的身份与资源代次。该结果不能写入 D 的上下文。

<a id="hybrid-multi-gpu"></a>

### 16.4 多卡缓存与状态管理

**Qwen3.5 进程后端的各 GPU Worker 独立管理本卡状态，同一请求的各参与卡从同一有效前缀续算。** 以下规则适用于同一副本内的 TP 组。普通 DP 各副本独立管理缓存，Attention DP/EP 在 TP=1 时请求和缓存留在归属卡，沿用[第 15.9 节](#parallel-weight-layout)。

1. **缓存跟随计算分片。** 全注意力层按[本卡负责的 KV 头](#full-attention-layout)保存 K、V，按需复制的 KV 头在各使用卡上分别维护。线性注意力层按[本卡 Q、K、V 通道](#linear-attention-layout)保存卷积历史，按本卡 V 头保存递归矩阵。见 [TP-04G1](../../project/TODO.md#tp-04g1)。
2. **各卡独立分配和更新。** Worker 按[本卡请求上下文](#hybrid-request-isolation)分配 KV 页和线性状态槽位，输入、资源和计算依赖就绪后即可更新。保留必要的集合通信及其顺序，遵循[最小必要同步原则](#minimal-sync)，不额外增加逐层或逐轮全组屏障。
3. **本卡记录进度，同一段只计一次。** 各卡按[第 16.2 节](#hybrid-cache-progress)确认本卡计算范围并异步上报。协调器核对同一请求、资源代次和输入区间所需的各卡结果，收齐有效结果后由[请求生命周期管理模块](#request-state-authority)更新公共进度。TP2 两张卡各完成同一段 4096 个 Token，请求进度增加 4096。见 [TP-04G2](../../project/TODO.md#tp-04g2)。
4. **同一 TP 组的 Worker 自行协商共同恢复位置。** 各卡仅保留输入匹配、KV 连续覆盖且所有线性层卷积历史和递归状态均可恢复的候选位置。参与同一请求的 Worker 通过[公共通信模块](#ipc-collectives)求各卡候选集合的交集，各自选取请求边界内的最大共同位置，见[图 108](#fig-hybrid-common-position)。各卡直接按该位置恢复，无需向协调器上报候选集合或等待其下发位置。全部确认在同一位置恢复成功后才[共同启用](#fig-common-restore)。见 [TP-04I](../../project/TODO.md#tp-04i)。
5. **各卡独立回收，隔离不可信状态。** 确认本卡相关设备访问结束后，Worker 解除请求的页引用、归还私有槽位并异步反馈。无法确认安全的资源[保持隔离](#resource-state-unknown)。所有参与卡均未分配或已归还该请求的资源，且其余清理完成后，请求才能结束。等待期间[无关任务可继续](#nonblocking-cleanup)。见 [TP-04Z3](../../project/TODO.md#tp-04z3) 和 [TP-04S1](../../project/TODO.md#tp-04s1)。

<a id="fig-hybrid-common-position"></a>

**图 108　TP2 从离散快照中选择共同恢复位置**

两卡的 KV 都连续覆盖前 768 个 Token，输入匹配且请求允许复用这段前缀。两卡保存的完整线性状态快照位置不同。

```mermaid
flowchart TD
    W0["Worker 0 本卡候选<br/>256、768"] <-->|组内直接求交集| W1["Worker 1 本卡候选<br/>256、512"]
    W0 --> R0["Worker 0 选定 256<br/>恢复并校验本卡状态"]
    W1 --> R1["Worker 1 选定 256<br/>恢复并校验本卡状态"]
    R0 -->|确认成功| Ready["两卡均已确认位置 256<br/>从第 257 个 Token 继续计算"]
    R1 -->|确认成功| Ready
    classDef local fill:#fff1d6,stroke:#a96818,color:#603b09
    class W0,W1 local
    style Ready fill:#e1f3ef,stroke:#28776a,color:#133e38
```

只比较两卡最长的可恢复前缀会选到 512。GPU 0 缺少位置 512 的线性状态快照，即使该位置的 KV 完整，也只能和 GPU 1 共同恢复到 256。

**协商约束。** 各 Worker 对同一请求、同一资源代次使用一致的候选位置编号和通信顺序。本卡没有命中时也要参与协商。协商成功但请求边界内没有共同位置时，从头计算。通信失败或结果不可信时，按[通信故障规则](#stop-coordination)处理，不能使用部分结果。选定位置后若本卡恢复失败，按[恢复与失败回退](#model-cache-restore)清理后再协商更短的前缀或重算。

一种候选实现是用 0/1 掩码表示各位置能否恢复，再逐位做 AllReduce MIN。按 256、512、768 排列，上图两卡分别得到 `[1,0,1]` 和 `[1,1,0]`，归约后均得到 `[1,0,0]`。具体编码和通信方式留待实现时验证。省去协调器选取位置的消息往返，不保证消除 Worker 内的主机与设备拷贝或同步。

<a id="hybrid-resume"></a>

### 16.5 同一请求续算与跨请求复用

**同一请求内**，全注意力层逐步追加分页 KV，线性注意力层更新[卷积历史 qwen3_5.cpp:10133](../../src/models/qwen3_5.cpp#L10133)和[递归状态 qwen3_5.cpp:10981](../../src/models/qwen3_5.cpp#L10981)。按[第 16.2 节](#hybrid-cache-progress)确认三类状态共同覆盖的有效位置。正常结束、取消或失败都要处理这三类状态。等待在途访问结束，再解除页引用和归还状态槽。按[故障影响范围](#lifecycle-stop-scope)隔离安全性不明的资源。进程或通信故障使整个 TP 组状态不可信时，回收受影响的组，禁止带着部分状态继续接单。

**跨请求复用**按[单卡快照](../../project/TODO.md#tp-04h)和[多卡共同恢复](../../project/TODO.md#tp-04i)分别验收。按[第 16.4 节](#hybrid-multi-gpu)选定共同位置，各卡预留资源并恢复，确认所有参与卡准备成功后一起启用。回载执行失败另见[回载无法局部恢复时的处理](../../project/TODO.md#kv-19b)。

当前[普通 TP 的长度协商 qwen3_layer.cu:372](../../src/distributed/qwen3_layer.cu#L372)可以处理连续覆盖，离散快照还需按[图 108](#fig-hybrid-common-position)验证共同位置。MTP 另需校验[后继 Token qwen3_5.cpp:7208](../../src/models/qwen3_5.cpp#L7208)，保留[原有分块 512 的差异记录](../../project/TODO.md#kv-20e12)。

<a id="fig-common-restore"></a>

**图 109　TP4 重新准入后恢复共同前缀的两个确认点**

假设四张卡在本地查到的有效快照位置如下，输入匹配且请求允许复用前 512 个 Token。每个位置表示快照覆盖的前缀长度，单位为 Token。

```mermaid
flowchart TD
    W0["Worker 0<br/>256、512、768"] --> Pick["四个 Worker 直接协商<br/>交集为 256、512，各自选定 512"]
    W1["Worker 1<br/>256、512"] --> Pick
    W2["Worker 2<br/>256、512、768、1024"] --> Pick
    W3["Worker 3<br/>256、512、768"] --> Pick
    Pick --> R0["Worker 0<br/>本卡恢复与校验"]
    Pick --> R1["Worker 1<br/>本卡恢复与校验"]
    Pick --> R2["Worker 2<br/>本卡恢复与校验"]
    Pick --> R3["Worker 3<br/>本卡恢复与校验"]
    R0 --> Check["协调器核对四张卡在位置 512 的恢复结果"]
    R1 --> Check
    R2 --> Check
    R3 --> Check
    Check -->|全部成功| Use["共同启用前 512 个 Token 的状态<br/>从第 513 个 Token 继续计算"]
    Check -->|有卡未确认成功| Hold["禁止使用这份共同状态"]
    Hold -->|确认恢复失败| Cleanup["各卡安全清理本次恢复产生的状态"]
    Cleanup -->|清理完成| Retry["尝试更短的共同前缀<br/>无可用前缀则从头计算"]
    classDef confirm fill:#fff1d6,stroke:#a96818,color:#603b09
    class Pick,Check confirm
    style Use fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Hold fill:#fde8e6,stroke:#b84a44,color:#702822
```

第一个确认点由 Worker 组内协商，决定各卡恢复到哪里。随后各卡独立恢复 KV Cache、卷积历史与递归状态。第二个确认点由协调器核对各卡的实际恢复长度和成功状态，全部一致且成功后才允许依赖该前缀的计算。未确认期间仍可推进无关任务。重新准入规则见[第 7.8.3 节](#readmission-sync)，恢复失败后的清理与回退见[第 13.5.5 节](#model-cache-restore)。

[返回目录](#contents) · [下一章：CUDA Graph 捕获与回放](#advanced-features)

<a id="advanced-features"></a>

## 17 CUDA Graph 捕获与回放

CUDA Graph 将一段 GPU 操作及其依赖捕获成可重复执行的计算图。公共框架根据本轮批次规格和执行条件选择计算图，模型执行器提供可捕获的路径。条件不满足时，在执行前切换到普通执行路径（Eager）。

[捕获、回放与安全回退](#graph-capture-replay) · [动态批次适配](#graph-batch-selection) · [多卡执行与通信顺序](#graph-tp-execution)

图使用的固定地址与实际请求的对应关系见[缓冲区生命周期](#graph-buffers)。多 Token 预测需要额外考虑验证长度，见[MTP 与 CUDA Graph](#mtp-tp-graph)。

<a id="graph-capture-replay"></a>

### 17.1 捕获、回放与安全回退

**WeaveInfer 进程后端全项目共用 CUDA Graph 机制，各 GPU Worker 内的模型执行器分别持有本卡模型实例的计算图和固定缓冲区。** 沿用[公共框架与模型专有代码的分工](#model-version-isolation)。例如，Qwen3.5 稠密模型和 MoE 模型可以调用同一套捕获、实例化和回放接口，各自提供前向计算流程，分别生成可执行图。见 [TP-04AJ1](../../project/TODO.md#tp-04aj1)。

| 职责 | 进程后端公共机制 | 本卡模型执行器 |
| --- | --- | --- |
| 启用与捕获 | 统一处理运行选项和能力检查，提供预热、捕获、实例化流程 | 声明支持范围，准备本卡权重、示例输入和固定缓冲区，提供要捕获的模型计算 |
| 选择与执行 | 根据能力、图的有效性和匹配结果选择回放或 Eager，统一反馈执行结果 | 核对模型特有的输入和缓存约束，填入本轮数据，调用公共接口执行本卡计算 |
| 失效与释放 | 提供图失效与销毁操作，沿用公共故障处理规则 | 跟踪本卡图依赖的地址及在途访问，按[固定缓冲区生命周期](#graph-buffers)决定何时停用、重建和释放 |

首轮基础推理验证仍关闭 CUDA Graph。以下安排适用于启用该功能后的 Qwen3.5 进程后端，流程见[图 110](#fig-graph-capture-replay)。

1. **由各 Worker 内的模型执行器负责本卡捕获与回放。** 协调器沿用[批次执行计划](#executor-roles)，计算图及其引用的设备缓冲区留在本卡进程。
2. **首版优先捕获普通 Decode 的模型前向计算。** 每个请求本轮输入一个 Token。前向产生的分数交给[公共采样模块](#sampling-placement)处理。
3. **首版 Prefill 使用 Eager。** 整段和分块 Prefill 均按常规方式提交算子，后续单独[评估 Prefill 捕获收益](../../project/TODO.md#tp-04aj5)。
4. **模型加载后在预热阶段提前捕获。** 执行器以示例输入完成预热，调用公共捕获接口记录前向操作及依赖，再实例化为可执行图。预热使用的临时请求状态与正式请求隔离。见 [TP-04AJ2](../../project/TODO.md#tp-04aj2)。
5. **每轮执行前检查回放条件。** 普通 Decode 按[第 17.2 节](#graph-batch-selection)优先精确匹配，必要时按配置向上补齐。多卡时按[第 17.3 节](#graph-tp-execution)执行全组共同计划。确认图有效、输入布局和设备地址兼容且缓冲区可写后，更新本轮 Token、位置和缓存映射，输入就绪后回放。相同的图可以处理不同的输入值。见 [TP-04AJ3](../../project/TODO.md#tp-04aj3)。
6. **执行前没有可安全回放的图时回退。** 允许使用 Eager 且本轮前向尚未提交时，直接在同一进程后端执行一次 Eager 前向。若图已提交且执行结果不明，按[公共错误处置规则](#executor-errors)处理，禁止盲目重算导致重复写入缓存。见 [TP-04AJ4](../../project/TODO.md#tp-04aj4)。

<a id="fig-graph-capture-replay"></a>

**图 110　GPU Worker 在预热时捕获，在执行前选择回放或 Eager**

以下示例假设已启用 CUDA Graph，且允许执行前回退到 Eager。

```mermaid
flowchart TD
    Load["本卡模型加载完成"] --> Warm["执行器准备固定缓冲区<br/>用示例输入预热普通 Decode"]
    Warm --> Capture["调用公共机制捕获前向计算<br/>实例化并保存本卡可执行图"]
    Batch["Worker 收到本轮执行计划"] --> Check{"本轮是普通 Decode<br/>且能按图 111 选到兼容图？"}
    Capture -.->|提供已捕获的图| Check
    Check -->|是| Update["缓冲区可写后更新本轮<br/>Token、位置和缓存映射"]
    Update --> Replay["输入就绪后回放本卡图"]
    Check -->|否| Eager["按 Eager 执行本轮前向"]
    Replay --> Done["前向完成后按请求反馈进度<br/>需要采样时交给公共采样模块"]
    Eager --> Done
    style Capture fill:#fff1d6,stroke:#a96818,color:#603b09
    style Replay fill:#e1f3ef,stroke:#28776a,color:#133e38
```

**移植参考。** 优先复用 CUDA 后端的[捕获 fastllm-cuda.cu:731](../../src/devices/cuda/fastllm-cuda.cu#L731)、[实例化 fastllm-cuda.cu:1309](../../src/devices/cuda/fastllm-cuda.cu#L1309)和[回放 fastllm-cuda.cu:1402](../../src/devices/cuda/fastllm-cuda.cu#L1402)接口。Qwen3.5 线程后端的[预热准备 qwen3_5.cpp:7725](../../src/models/qwen3_5.cpp#L7725)、[普通 Decode 条件 qwen3_5.cpp:7995](../../src/models/qwen3_5.cpp#L7995)、[更新本轮输入 qwen3_5.cpp:8415](../../src/models/qwen3_5.cpp#L8415)和[捕获前向计算 qwen3_5.cpp:9286](../../src/models/qwen3_5.cpp#L9286)供进程端移植时核对。

<a id="graph-batch-selection"></a>

### 17.2 动态批次适配

**WeaveInfer 进程后端全项目共用方案 B + 方案 C，优先精确匹配，允许向上补齐，无法安全回放时在执行前回退到 Eager。** 首版沿用[第 17.1 节](#graph-capture-replay)的普通 Decode 范围。公共框架按本轮实际参与 Decode 的请求数选择规格，模型执行器核对本卡计算图和缓存是否兼容。

1. **按预设规格捕获。** 模型加载后的预热阶段按预设批次大小生成计算图。下文的 Graph 4 表示按 4 个请求位置捕获的一张图，可供不同轮次、不同请求复用。见 [TP-04AJ2](../../project/TODO.md#tp-04aj2)。
2. **优先精确匹配。** 有与本轮实际请求数相同的兼容图时直接选用，无需填充。请求换序或替换时，仍按[本轮请求映射](#hybrid-request-isolation)更新输入和缓存位置。
3. **向上选择最小兼容规格。** 没有精确匹配且允许 Padding 时，从较大规格中选择能安全容纳本批次的最小有效图，只补齐空余位置。见[图 111](#fig-graph-batch-selection)和 [TP-04AK1](../../project/TODO.md#tp-04ak1)。
4. **隔离填充位置。** 填充位置不绑定真实请求，不得改写真实请求的 KV Cache、卷积历史、递归状态或采样状态。只对真实位置采样、输出和更新进度。执行器无法保证隔离时，该图不可用于补齐。见 [TP-04AK2](../../project/TODO.md#tp-04ak2)。
5. **执行前安全回退。** 超出最大捕获规格、找不到兼容图或不满足回放条件时，按[第 17.1 节的回退规则](#graph-capture-replay)用原始批次执行 Eager。已经提交且结果不明的任务禁止直接重发。见 [TP-04AJ4](../../project/TODO.md#tp-04aj4)。
6. **支持关闭 Padding。** 关闭后只选择精确匹配的兼容图，缺少该规格时走 Eager，已匹配的图仍可回放。见 [TP-04AK3](../../project/TODO.md#tp-04ak3)。

<a id="fig-graph-batch-selection"></a>

**图 111　普通 Decode 的精确匹配、向上补齐与 Eager 回退**

以下流程假设已启用 CUDA Graph，且允许在提交前回退到 Eager。

```mermaid
flowchart TD
    Batch["本轮普通 Decode 的真实请求"] --> Exact{"有精确匹配的兼容图？"}
    Exact -->|有| Direct["按实际请求数回放"]
    Exact -->|无| Padding{"允许 Padding？"}
    Padding -->|是| Larger{"有可安全补齐的更大规格？"}
    Larger -->|有| Pad["选最小兼容规格<br/>隔离填充位置后回放"]
    Padding -->|否| Eager["用原始批次执行 Eager"]
    Larger -->|无| Eager
    Direct --> Done["仅处理真实请求的结果和进度"]
    Pad --> Done
    Eager --> Done
    style Direct fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Pad fill:#fff1d6,stroke:#a96818,color:#603b09
    style Eager fill:#dbeafe,stroke:#366dbe,color:#163a67
```

**示例。** 假设已捕获 1、2、4、8 四种规格，且均满足其余回放条件。上一轮 A、B、C、D 使用 Graph 4。D 退出后，本轮只剩 A、B、C。启用 Padding 时仍可使用 Graph 4，第四个位置必须清除对 D 的关联。关闭 Padding 时用 Eager 处理这三个请求。若有 9 个请求，两种配置都走 Eager。

**规格列表待实测确定。** 示例数字不作为默认值。后续结合显存占用、预热时间、回放覆盖率及实际延迟和吞吐量选择预设规格，见 [TP-04AK4](../../project/TODO.md#tp-04ak4)。普通 TP 从[全组共同可用的规格](#graph-tp-execution)中选图。

<a id="graph-tp-execution"></a>

### 17.3 多卡执行与通信顺序

**WeaveInfer 进程后端首版在普通 TP 组内统一选择本轮前向的执行模式。** 以 TP4 为例，四个 Rank 要么各自回放本卡对应的图，要么全部执行 Eager。各卡可在本地依赖满足后分别开始计算，无需同时起步。

1. **预热时确认共同规格。** 各 GPU Worker 的模型执行器分别捕获、持有和管理本卡图及固定缓冲区。涉及跨卡通信时，参与卡按相同顺序配合捕获。C++ 推理协调器收到参与卡的确认后，才将对应规格列为该组可用。捕获异常按[公共故障规则](#executor-errors)处理，未经确认的规格不得使用。见 [TP-04AL1](../../project/TODO.md#tp-04al1)。
2. **执行前统一选择。** 协调器依据已确认的共同规格和[动态批次规则](#graph-batch-selection)，随执行计划下发统一的模式、批次规格、请求顺序和填充位置。各卡独立准备输入、核对本卡资源并推进计算。沿用[最小必要同步原则](#minimal-sync)，正常推理不逐轮查询全部 Worker，不额外设置逐层或逐轮的全组屏障。见 [TP-04AL2](../../project/TODO.md#tp-04al2)。
3. **按通信依赖回放。** 支持把满足捕获条件的 AllReduce 等操作纳入图。对于同一次 NCCL 集合通信，参与卡必须一致地选择是否捕获。回放时，各卡使用由同一次集合捕获得到的本卡图。依赖通信结果的计算等结果就绪后继续，独立任务照常推进。见 [NVIDIA NCCL 的捕获与回放约束](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)、[第 10.4 节](#ipc-collectives)和 [TP-04AL3](../../project/TODO.md#tp-04al3)。
4. **区分安全回退与执行故障。** 没有共同兼容图时，若允许回退且全组尚未提交本轮前向，统一用原始批次执行一次 Eager。若计划下发后某卡发现图失效，须上报，禁止自行切换模式。其他卡可能已提交时，按[故障中止规则](#stop-coordination)处理，禁止直接重发或重复写入缓存。见 [TP-04AL4](../../project/TODO.md#tp-04al4)、[TP-04AL5](../../project/TODO.md#tp-04al5)。

<a id="fig-graph-tp-execution"></a>

**图 112　TP4 统一选择执行模式，各卡独立推进**

假设本轮 A、B、C 三个请求执行普通 Decode，允许 Padding 和提交前回退。以全组最小兼容规格为 4 或没有兼容图为例。

```mermaid
flowchart TD
    Warm["预热阶段<br/>各卡捕获本卡图，协调器确认共同规格"] -.->|已确认的规格| Select
    Batch["本轮 Decode<br/>请求 A、B、C"] --> Select{"协调器按图 111 选图"}
    Select -->|最小兼容规格为 4| Graph["全组选择 Graph 4<br/>前三个位置为 A、B、C，第四个位置隔离"]
    Select -->|无兼容图| Eager["全组选择 Eager<br/>只处理 A、B、C"]
    Graph --> Plan["下发同一执行计划"]
    Eager --> Plan
    Plan --> R0["Rank 0<br/>准备输入并执行"]
    Plan --> R1["Rank 1<br/>准备输入并执行"]
    Plan --> R2["Rank 2<br/>准备输入并执行"]
    Plan --> R3["Rank 3<br/>准备输入并执行"]
    style Graph fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Eager fill:#dbeafe,stroke:#366dbe,color:#163a67
```

**后续评估分段 CUDA Graph。** 首版将模式统一到本轮前向。以后若将集合通信放在图外，再评估各卡能否为纯本地计算独立选择 Graph 或 Eager，见 [TP-04AL6](../../project/TODO.md#tp-04al6)。

[返回目录](#contents) · [下一章：多 Token 预测（MTP）](#mtp)

<a id="mtp"></a>

## 18 多 Token 预测（MTP）

普通 Decode 每步生成一个 Token。开启多 Token 预测后，模型先提出候选，主模型批量验证，按接受规则确定有效输出。候选在确认前不能直接作为生成结果返回。先看预测和验证，再看回退、预算及多卡约束。

[框架与模型执行器的分工](#mtp-architecture) · [预测、验证与接受](#mtp-verification) · [缓存管理与回退](#mtp-cache-rollback) · [调度预算](#mtp-budget) · [多卡执行与 CUDA Graph 适配](#mtp-tp-graph)

<a id="mtp-architecture"></a>

### 18.1 框架与模型执行器的分工

**MTP（多 Token 预测）是 WeaveInfer 进程后端的公共能力。** 调度器决定本轮给每个请求多少计算资源，GPU Worker 内的公共 MTP 框架组织预测与验证，模型执行器负责具体的前向计算和状态管理。

1. **全项目共用 MTP 框架。** 公共层统一管理开关、参数、候选 Token、接受规则和结果提交。各模型声明自身能力，公共流程不按模型名称分支。见 [TP-04AM1](../../project/TODO.md#tp-04am1)。
2. **在 GPU Worker 内推进预测与验证。** 公共 MTP 框架调用本卡执行器生成候选并执行主模型验证，依据验证结果确定可接受的前缀。公共层协调缓存提交或回退，逐请求报告实际计算进度与有效输出。公共请求状态仍由[生命周期管理模块](#request-state-authority)更新。见 [TP-04AM2](../../project/TODO.md#tp-04am2)。
3. **C++ 请求调度器统一安排预算。** 调度器结合配置、模型能力和可用资源，决定本轮参与 MTP 的请求及各自的预测数量。按[第 18.4 节](#mtp-budget)将主模型的验证位置计入[每轮 Token 预算](#round-token-counting)，单独管理预测资源，记录实际接受数量。见 [TP-04AM3](../../project/TODO.md#tp-04am3)。
4. **复用公共机制。** 采样、CUDA Graph、缓存管理、进程通信和多卡协调沿用公共模块。各卡遵循[最小必要同步原则](#minimal-sync)。MTP 批次的图捕获范围与回放条件见[第 18.5 节](#mtp-tp-graph)。
5. **优先扩展现有批次接口。** C++ 推理协调器通过 [`ExecuteBatch` 批次计划](#ipc-execute-batch)传递本轮任务。按[协议扩展约定](#ipc-extensions)优先使用可选字段，Worker 通过[统一模型执行接口](#executor-batch-io)调用执行器，避免每个候选 Token 都往返协调进程。见 [TP-04AM4](../../project/TODO.md#tp-04am4)。
6. **模型执行器管理专有计算和状态。** 各执行器负责 MTP 网络、权重加载与切分、候选预测及主模型验证所需的前向计算。公共框架指定需保留的有效范围，执行器负责实际保存和恢复模型特有状态，例如 Qwen3.5 的卷积历史和递归状态。见[缓存管理分工](#model-cache-roles)。
7. **按架构版本和模型类型独立实现。** Qwen3.5 稠密模型与 MoE 模型分别维护自己的 MTP 网络和专有代码，遵循[模型实现边界](#model-version-isolation)。见 [TP-04AM5](../../project/TODO.md#tp-04am5)。
8. **按能力启用。** 加载时，Worker 根据执行器、权重和运行配置上报可用能力。协调器核对所需能力，显式要求 MTP 而无法支持时按[第 10.2 节](#ipc-extensions)明确报错。未启用 MTP 的请求沿用普通 Decode。见 [TP-04AM6](../../project/TODO.md#tp-04am6)、[TP-04AM7](../../project/TODO.md#tp-04am7)。

<a id="fig-mtp-architecture"></a>

**图 113　公共 MTP 框架与模型执行器的职责划分**

```mermaid
flowchart TD
    subgraph Host["C++ 推理协调进程"]
        S["请求调度器<br/>选择请求、预测数量与资源预算"] --> C["推理协调器<br/>下发计划并接收结果"]
    end
    subgraph Worker["每个 GPU Worker"]
        M["公共 MTP 框架<br/>管理候选、组织验证、决定接受范围"]
        M --> Shared["公共采样、缓存管理<br/>CUDA Graph 与集合通信"]
        M --> I["统一模型执行接口<br/>调用加载时选定的执行器"]
        I --> Dense["Qwen3.5 稠密执行器<br/>专有网络、权重和状态"]
        I --> MoE["Qwen3.5 MoE 执行器<br/>专有网络、权重和状态"]
        I --> Other["其他支持 MTP 的模型执行器"]
    end
    C -->|ExecuteBatch| M
    M -.->|按请求反馈进度与有效结果| C
    style M fill:#e1f3ef,stroke:#28776a,color:#133e38
    style I fill:#dbeafe,stroke:#366dbe,color:#163a67
```

图中三个执行器是可选实现，每个模型实例只使用加载时选定的执行器。调度器按[第 18.2 节](#mtp-verification)区分候选数量和最终输出数量。

<a id="mtp-verification"></a>

### 18.2 预测、验证与接受

**将现有线程后端的 MTP 基本执行流程移植到[进程后端公共 MTP 框架](#mtp-architecture)。** 每轮先预测候选，再由主模型一次前向验证这些候选，最后按请求提交有效输出。一次前向指主模型的验证步骤，候选预测仍需单独计算。

**每个请求本轮预测多少个 Token**

- 复用 [`--mtp` 配置入口 util.py:577](../../tools/weaveinfer/util.py#L577)。默认值 0 表示关闭，正整数表示每个请求每轮的候选数量上限。见 [TP-04AN1](../../project/TODO.md#tp-04an1)。
- 执行器上报当前执行路径实际支持的最大预测数量。现有 Qwen3.5 线程后端允许配置至 8，批量验证快速路径最多支持 5 个候选，见 [qwen3_5.cpp:132](../../src/models/qwen3_5.cpp#L132-L137) 和 [qwen3_5.cpp:16378](../../src/models/qwen3_5.cpp#L16378-L16384)。这两个数值仅适用于相应实现。见 [TP-04AN2](../../project/TODO.md#tp-04an2)。
- C++ 请求调度器取配置上限与执行器上限的较小值，再根据本轮可用资源按请求缩小预测数量。例如配置上限为 8，执行器最多支持 5，本轮资源只够预测 4 个，就安排 4 个。见 [TP-04AN3](../../project/TODO.md#tp-04an3)。

**预测、验证与接受**

1. **预测候选。** Qwen3.5 执行器从已确认的最后一个 Token 和相关隐藏状态开始，依次预测后续候选，每一步都使用上一步的预测结果。其他模型由各自执行器决定预测方式。见[线程后端的链式预测 qwen3_5.cpp:14997](../../src/models/qwen3_5.cpp#L14997-L15033) 和 [TP-04AN4](../../project/TODO.md#tp-04an4)。
2. **一次前向验证。** 将上轮已输出、尚未写入主模型缓存的 Token `X` 与本轮的 K 个候选按顺序送入主模型。由于候选已经给出，主模型可以并行计算 K+1 个位置的词表分数。因果约束保证每个位置只使用截至该位置的前缀。前 K 行分别验证下一个候选，最后一行供全部接受时生成额外 Token。见[输入组织 qwen3_5.cpp:14991](../../src/models/qwen3_5.cpp#L14991-L14996)、[批量验证 qwen3_5.cpp:16119](../../src/models/qwen3_5.cpp#L16119-L16121) 和 [TP-04AN5](../../project/TODO.md#tp-04an5)。
3. **只接受连续前缀。** 贪心采样逐个比较候选与主模型选出的 Token，严格相同才接受。首个不匹配位置采用主模型的结果，丢弃其余候选及基于错误前缀的后续结果。全部匹配时追加最后一行选出的 Token。见 [qwen3_5.cpp:14913](../../src/models/qwen3_5.cpp#L14913-L14942) 和 [TP-04AN6](../../project/TODO.md#tp-04an6)。
4. **逐个检查停止条件。** 按顺序处理每个待提交 Token，遇到 EOS、指定停止 Token、输出长度或上下文长度限制时，沿用普通生成的停止规则，不再提交后续 Token。`X` 已在上一轮输出，本轮不重复提交。见 [qwen3_5.cpp:19313](../../src/models/qwen3_5.cpp#L19313-L19354) 和 [TP-04AN7](../../project/TODO.md#tp-04an7)。

**随机采样与 MTP 独立配置。** 进程后端的公共采样模块保留请求的采样参数。贪心请求沿用严格匹配。随机请求按相同前缀下的主模型目标分布和实际候选分布做拒绝采样，首次拒绝时从两者差值的正部归一化后补采样，丢弃依赖该候选的后续结果。全部接受且未停止时，按主模型最后一行分布多采样一个 Token。执行条件不满足时，在开始预测前回退到原采样参数下的普通 Decode。见[接受与补采样算法](IMPLEMENTATION_PLAN.md#mtp-random-review)和 [TP-04AN8](../../project/TODO.md#tp-04an8)。

<a id="fig-mtp-verification"></a>

**图 114　一次主模型前向验证四个候选 Token**

```mermaid
flowchart TD
    X["上轮已输出 X"] --> Draft["Qwen3.5 链式预测<br/>A → B → C → D"]
    Draft --> Verify["主模型一次验证前向<br/>输入 X、A、B、C、D"]
    Verify --> Rows["得到 5 行词表分数<br/>按顺序核对 4 个候选"]
    Rows -->|全部匹配| All["接受 A、B、C、D<br/>用第 5 行生成 E"]
    Rows -->|第 3 个首次不匹配| Some["接受 A、B<br/>用第 3 行的 F 替换 C"]
    Rows -->|第 1 个就不匹配| NoneAccepted["不接受候选<br/>用第 1 行的 F 替换 A"]
    All -->|A、B、C、D、E| Commit["逐个检查停止条件<br/>只提交有效输出"]
    Some -->|A、B、F| Commit
    NoneAccepted -->|F| Commit
    style Verify fill:#dbeafe,stroke:#366dbe,color:#163a67
    style Commit fill:#e1f3ef,stroke:#28776a,color:#133e38
```

图中采用贪心采样。以第三个候选被拒绝为例，主模型根据 `X、A、B` 选出 `F`。第 4、5 行都依赖已被拒绝的 `C`，即使其中某一行恰好匹配，也不能继续接受。这样，**4 个候选对应 5 个验证位置，本轮新增输出为 3 个 Token**。一般情况下，若连续接受 k 个候选且未触发停止条件，本轮新增 k+1 个 Token。

输出进度与[主模型缓存进度](#hybrid-cache-progress)分别记录。上例的有效输入截至 `B`，新输出的 `F` 尚未写入主模型缓存。如何恢复到这个位置见[第 18.3 节](#mtp-cache-rollback)。

<a id="mtp-cache-rollback"></a>

### 18.3 缓存管理与回退

**进程后端完成 MTP 验证和缓存处理后，主模型的缓存状态必须与普通 Decode 处理完同一有效输入前缀时一致。** 验证期间写入的候选状态只能暂存，未通过验证的后缀不得用于下一轮计算或发布到前缀缓存。

**如何确定保留位置。** 沿用[图 114](#fig-mtp-verification)，上轮已输出 `X`，主模型本轮验证输入为 `X、A、B、C、D`。GPU Worker 内的公共 MTP 框架按请求确定保留范围。若连续接受 k 个候选且未触发停止条件，主模型缓存就在原有历史上新增 `X` 和前 k 个候选。最后新生成的 Token 留作下一轮输入。见 [TP-04AO1](../../project/TODO.md#tp-04ao1)。

| 验证结果 | 本轮新增输出 | 历史缓存之后保留的输入 | 下一轮输入 |
| --- | --- | --- | --- |
| 第一个候选 A 被拒绝 | F | X | F |
| 接受 A、B，拒绝 C | A、B、F | X、A、B | F |
| 四个候选全部接受 | A、B、C、D、E | X、A、B、C、D | E |

全部接受时直接保留验证完成后的状态，无需回退或重算，见 [TP-04AO2](../../project/TODO.md#tp-04ao2)。若中途触发[停止条件](#mtp-verification)，只保留实际有效的输入前缀，不再安排该请求的下一轮计算。

<a id="fig-mtp-cache-rollback"></a>

**图 115　拒绝候选 C 后，三类缓存统一恢复到 B**

```mermaid
flowchart TD
    Verify["主模型验证 X、A、B、C、D<br/>已临时计算到 D"] --> Decide["公共 MTP 框架确认 A、B 有效<br/>拒绝 C，丢弃后续候选 D"]
    Decide --> KV["公共缓存管理器<br/>将 KV 有效长度截到 B"]
    Decide --> Conv["模型执行器<br/>恢复处理完 B 的卷积窗口"]
    Decide --> Rec["模型执行器<br/>恢复处理完 B 的递归矩阵"]
    KV --> Ready["本请求三类状态均对应 X、A、B"]
    Conv --> Ready
    Rec --> Ready
    Decide --> Output["本轮输出 A、B、F<br/>F 尚未作为输入计算"]
    Ready --> Next["下一轮从 B 之后输入 F"]
    Output --> Next
    style Decide fill:#fff1d6,stroke:#a96818,color:#603b09
    style Ready fill:#e1f3ef,stroke:#28776a,color:#133e38
```

**各卡如何恢复本地状态**

- **KV Cache。** 公共缓存管理器按保留位置更新页表和尾页有效长度。若 B、C 在同一页，保留该页并使 B 之后的位置失效。仅含无效后缀的页按[资源归还规则](#resource-ownership)解除引用或归还，避免提前复用。见 [TP-04AO3](../../project/TODO.md#tp-04ao3)。
- **卷积历史和递归状态。** Qwen3.5 执行器在验证期间为可能的回退位置保存临时快照，包括处理完 X 的位置。发生拒绝时，逐层恢复同一位置的卷积窗口和递归矩阵。两者都可能已被后续计算覆盖，单独缩短 KV 长度无法恢复它们。见 [TP-04AO4](../../project/TODO.md#tp-04ao4)、[TP-04AO5](../../project/TODO.md#tp-04ao5)。
- **快照容量。** 复用线程后端的状态快照机制。执行器结合显存开销和自身能力确定可保留的快照数量，按[第 18.2 节](#mtp-verification)上报可支持的预测上限。临时快照服务于本轮回退，与[跨请求复用的前缀快照](#model-cache-timing)分开管理。见 [TP-04AO6](../../project/TODO.md#tp-04ao6)。
- **进度确认。** 按[第 16.2 节](#hybrid-cache-progress)核对同一请求、同一资源代次的三类缓存。只有它们都对应目标前缀，才能确认该位置的计算进度。恢复不完整时隔离受影响的状态，按[已有恢复规则](#model-cache-restore)处理。见 [TP-04AO7](../../project/TODO.md#tp-04ao7)。

**线程后端移植参考。** [有效输入长度 qwen3_5.cpp:16081](../../src/models/qwen3_5.cpp#L16081-L16090)、[KV 页与尾页长度 qwen3_5.cpp:15650](../../src/models/qwen3_5.cpp#L15650-L15693)、[快照空间安排 qwen3_5.cpp:15799](../../src/models/qwen3_5.cpp#L15799-L15809)、[按请求选择快照和恢复本卡状态 qwen3_5.cpp:16169](../../src/models/qwen3_5.cpp#L16169-L16216)。

预测和验证所需的计算量由[公共调度器统一安排](#mtp-budget)，各卡按[第 18.5 节](#mtp-tp-graph)保持接受结果和有效前缀一致。

<a id="mtp-budget"></a>

### 18.4 调度预算

**每个请求按 K + 1 个位置计入主模型的本轮 Token 预算（方案 C）。** K 是实际参与验证的候选数，另一个位置用于基本解码。预测网络的资源独立管理。 WeaveInfer 进程后端由每个副本的 C++ 公共请求调度器统一分配预算，所有模型共用这一规则。

1. **先保障基本解码。** 在本轮资源允许的范围内，先为每个可执行的解码请求安排 1 个基本位置。额外候选不得挤占其他请求的基本解码机会。该位置已包含在验证输入中，无需再单独执行一次普通 Decode。见 [TP-04AP1](../../project/TODO.md#tp-04ap1)。
2. **用余量安排验证。** 每多验证 1 个候选，就从[副本的每轮预算](#round-token-counting)中再扣 1 个位置。若已为该请求计入基本位置，只需追加 K 个位置，合计 `K + 1`。余量不足时缩小参与验证的候选数。混排时仍遵守[运行中 Prefill 的跨轮公平性规则](#running-fairness)。见 [TP-04L12g](../../project/TODO.md#tp-04l12g)。
3. **单独管理预测资源。** 调度器结合[配置和执行器上限](#mtp-verification)、[可用 KV 页](#kv-page-capacity)、[临时快照容量](#mtp-cache-rollback)及工作区容量调整预测数量。预测网络消耗的计算和存储资源仍需核算，预测位置不再从主模型 Token 预算中扣减。见 [TP-04AN3](../../project/TODO.md#tp-04an3)、[TP-04AP4](../../project/TODO.md#tp-04ap4)。
4. **按实际验证范围计数。** K 取送入主模型验证的候选数量。配置上限、预测数量、最终接受数量和新增输出数量分别记录。验证完成后，即使部分候选被拒绝，[缓存回退](#mtp-cache-rollback)也不会返还已消耗的计算预算。

<a id="fig-mtp-budget"></a>

**图 116　主模型按 K + 1 计数，预测资源独立管理**

```mermaid
flowchart TD
    Scheduler["C++ 公共请求调度器"] --> Base["先保障基本解码<br/>本请求的 X 计 1 个位置"]
    Scheduler --> Draft["独立检查预测资源<br/>执行器上限、KV 页、快照和工作区"]
    Base --> Extra["本轮可用于额外验证的余量"]
    Extra --> Select["确定送入主模型验证的候选数 K"]
    Draft --> Select
    Select --> Verify["验证 A、B、C、D 时 K = 4<br/>主模型处理 X、A、B、C、D"]
    Verify --> Total["主模型预算合计 1 + 4 = 5"]
    style Draft fill:#fff1d6,stroke:#a96818,color:#603b09
    style Total fill:#e1f3ef,stroke:#28776a,color:#133e38
```

以[图 114](#fig-mtp-verification)为例，预测网络给出 4 个候选。下表假设未触发停止条件。

| 本轮安排与验证结果 | 参与验证的候选数 K | 主模型预算 | 新增输出 |
| --- | ---: | ---: | --- |
| 验证前受余量限制，只验证 A、B，均接受 | 2 | 3 | A、B 和 1 个额外 Token |
| 验证 A、B、C、D，拒绝 C | 4 | 5 | A、B、F |
| 验证 A、B、C、D，全部接受 | 4 | 5 | A、B、C、D、E |

前两种情况都输出 3 个 Token。第一种在验证前缩短了输入，节省 2 个主模型位置。第二种在验证后才知道 C 不匹配，主模型已经算完全部 5 个位置。

**后续优化。** 参考 DeepInfer 公开离线版的[耗时统计 mtp_varlen.hpp:146](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L146-L158)和[验证规模选择 mtp_varlen.hpp:251](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/csrc/engine/mtp_varlen.hpp#L251-L279)，后续结合候选接受概率和实测耗时动态选择 K。选定后仍按 `K + 1` 计数，见 [TP-04AP5](../../project/TODO.md#tp-04ap5)。

<a id="mtp-round-fallback"></a>

#### 预算不足时回退普通 Decode

**按轮切换 MTP 与普通 Decode**

**已启用且支持 MTP 的请求，由进程后端的 C++ 公共请求调度器在每轮执行前选择解码方式。** 资源不足时先缩小预测数量，只够基本解码时临时执行一步普通 Decode。用户配置的预测上限保持不变。显式要求 MTP 但模型不支持时，仍按[能力校验规则](#mtp-architecture)报错。

| 本轮该请求可用的资源 | 调度决定 | 主模型计入的 Token 数 |
| --- | --- | ---: |
| 可完成基本解码和全部计划候选的验证，预测状态就绪 | 按计划执行 MTP | `K + 1` |
| 只能支持部分候选，预测状态就绪 | 缩小预测数量，按实际验证的候选数 K 执行 MTP | `K + 1` |
| 可以基本解码，但无法再安排 1 个候选，或预测状态尚未就绪 | 普通 Decode，`K = 0` | 1 |
| 连基本解码所需的预算或资源都不足 | [暂缓本轮调度](#kv-running-delay)，保留进度 | 0 |

**恢复条件。** 每轮重新评估。只要可以额外验证至少 1 个候选，且预测资源充足、MTP 状态已与当前请求的有效前缀和下一轮输入对齐，就自动恢复 MTP。见 [TP-04AP2](../../project/TODO.md#tp-04ap2)、[TP-04AP2a](../../project/TODO.md#tp-04ap2a)。

<a id="fig-mtp-round-fallback"></a>

**图 117　同一请求按轮切换 MTP 与普通 Decode**

假设预测上限为 4，请求持续生成，其他执行条件均满足。图中每轮的可用位置包含该请求的 1 个基本解码位置，K 表示送入主模型验证的候选数。

```mermaid
flowchart TD
    First["第 1 轮 · 可用 5 个位置<br/>MTP，K = 4"] --> Shrink["第 2 轮 · 可用 3 个位置<br/>缩小预测数量，K = 2"]
    Shrink --> Normal["第 3 轮 · 可用 1 个位置<br/>普通 Decode，K = 0"]
    Normal --> Resume["第 4 轮 · 可用 5 个位置，预测状态已就绪<br/>自动恢复 MTP，K = 4"]
    Resume --> Next["第 5 轮 · 可用 5 个位置<br/>继续 MTP，K = 4"]
    style Normal fill:#fff1d6,stroke:#a96818,color:#603b09
    style Resume fill:#e1f3ef,stroke:#28776a,color:#133e38
```

**切换时保持生成连续。** 图中请求始终保持 `RUNNING + DECODE`，无需重新排队或重复 Prefill。若第 3 轮普通 Decode 处理 `X` 并生成 `Y`，主模型缓存推进到 `X`，第 4 轮以 `Y` 为输入继续计算。按[已确认的缓存进度](#hybrid-cache-progress)衔接预测状态，丢弃失效候选，保留请求的采样状态和停止条件，避免重复或遗漏 Token。验证后若拒绝候选，仍按[第 18.3 节](#mtp-cache-rollback)恢复缓存。见 [TP-04AP2b](../../project/TODO.md#tp-04ap2b)。

<a id="mtp-budget-open"></a>
<a id="mtp-startup-budget"></a>

#### 启动时校验 MTP 预算下限

**启动预算下限。** 启用 MTP 后，每个推理副本仍按[第 8.8 节](#running-prefill-gap)校验 `max_batched_tokens >= max_batch - 1 + L`。自动计算和用户指定的上限都按[有效配置](#fig-round-token-limit)校验。每个解码请求按 1 个基本位置计算，预测数量上限不计入启动门槛。见 [TP-04AP3](../../project/TODO.md#tp-04ap3)。

**运行时按余量验证候选。** 调度器先保障基本解码和[运行中 Prefill 的续算机会](#running-fairness)，再按剩余预算和预测资源确定各请求的 K。余量不足时[缩小预测数量或回退到普通 Decode](#mtp-round-fallback)。启动校验通过只说明每轮 Token 上限满足基本推进需求，实际可验证的候选数还受 KV 页、快照和工作区等资源限制。

<a id="fig-mtp-startup-budget"></a>

**图 118　启动预算下限与本轮 MTP 验证用量**

沿用最大并发数为 8、`L = 2` 的例子。假设 7 个解码请求各最多预测 4 个候选，另 1 个运行中的 Prefill 请求本轮处理 2 个 Token，其他资源充足。

```mermaid
flowchart TD
    Base["7 个请求各解码一步<br/>另 1 个请求续算 2 个 Prefill Token"] --> Limit["启动预算下限<br/>7 × 1 + 2 = 9"]
    Limit --> Small["每轮上限为 9<br/>本轮无额外验证位置"]
    Limit --> Large["每轮上限为 37<br/>本轮可额外验证 28 个候选"]
    Small --> Decode["7 个请求执行普通 Decode<br/>本轮合计 9 个位置"]
    Large --> Verify["7 个请求各验证 4 个候选<br/>本轮合计 7 × 5 + 2 = 37 个位置"]
    style Limit fill:#e5efff,stroke:#4172ae,color:#173a65
    style Decode fill:#fff1d6,stroke:#a96818,color:#603b09
    style Verify fill:#e1f3ef,stroke:#28776a,color:#133e38
```

两种配置都满足启动下限。若每轮上限为 9，下一轮只有 1 个解码请求且预测状态就绪，验证 4 个候选只需 5 个位置，同样可以恢复 MTP。

<a id="mtp-tp-graph"></a>

### 18.5 多卡执行与 CUDA Graph 适配

**WeaveInfer 进程后端的 MTP 复用公共 TP 通信、采样和 CUDA Graph 机制。** 同一 TP 组对同一请求使用相同的候选序列、接受结果和有效前缀。每个 GPU Worker 独立管理本卡缓存、计算图和固定缓冲区。普通 DP 的各副本独立执行，Attention DP/EP 在 TP=1 时沿用[请求归属规则](#parallel-weight-layout)。

**同一 TP 组如何验证和续算**

1. **统一验证输入。** C++ 请求调度器按[本轮预算](#mtp-budget)逐请求确定候选数 K，协调器下发一致的请求顺序和各请求的 K。模型执行器决定预测网络的权重切分与计算方式。参与卡通过[公共通信模块](#ipc-collectives)交换必要的数据，按同一顺序用上轮输出 X 和 K 个候选执行本卡的主模型分片。见 [TP-04AQ1](../../project/TODO.md#tp-04aq1)。
2. **统一接受结果。** 沿用[普通 TP 的两条采样路径](#tp-sampling)。通过 MTP 一致性验证的路径允许各卡独立计算。未经验证或无法保证一致时，由组内 Rank 0 决定并广播后续计算所需的候选和接受结果。各卡按请求使用相同的接受长度、有效输出和停止决定。仅 Rank 0 向协调器异步回报有效输出，各卡分别报告进度、资源变化和故障。见 [TP-04AQ2](../../project/TODO.md#tp-04aq2)。
3. **各卡独立处理缓存。** 各卡按[第 18.3 节](#mtp-cache-rollback)将本卡 KV、卷积历史和递归状态保留或恢复至同一有效前缀。协调器按[第 16.4 节](#hybrid-multi-gpu)确认公共进度。同一请求的结果出现分歧时停止受影响的续算并上报。正常推理不逐轮查询全组，不增加逐层或逐轮的全组屏障。见 [TP-04AQ3](../../project/TODO.md#tp-04aq3)。

<a id="fig-mtp-tp-verify"></a>

**图 119　TP4 验证同一候选序列，各卡保留同一前缀**

沿用[图 114](#fig-mtp-verification)的贪心采样示例，假设未触发停止条件。四张卡协作验证同一请求，主模型预算合计 5 个位置。

```mermaid
flowchart TD
    Input["上轮输出 X，候选 A、B、C、D<br/>全组验证输入相同"] --> R0["Rank 0<br/>本卡前向"]
    Input --> R1["Rank 1<br/>本卡前向"]
    Input --> R2["Rank 2<br/>本卡前向"]
    Input --> R3["Rank 3<br/>本卡前向"]
    R0 --> Result["各卡得到相同决定<br/>接受 A、B，拒绝 C，丢弃 D，补充 F"]
    R1 --> Result
    R2 --> Result
    R3 --> Result
    Result --> Cache["各卡独立处理本卡缓存<br/>本轮保留 X、A、B"]
    Cache --> Next["本卡依赖满足后从 F 续算"]
    Result -.-> Report["仅 Rank 0 异步回报<br/>本轮输出 A、B、F"]
    style Result fill:#e5efff,stroke:#4172ae,color:#173a65
    style Cache fill:#e1f3ef,stroke:#28776a,color:#133e38
```

**主模型验证如何使用 CUDA Graph**

先用 Eager 验证 MTP 的预测、验证、接受和缓存回退流程。接入 CUDA Graph 后，首版仅捕获主模型批量验证前向。候选预测使用 Eager，接受判断、缓存提交与回退、结果回报均在图外执行。各执行器通过[公共捕获接口](#graph-capture-replay)预热并持有本卡的验证图，单独管理 MTP 验证规格。见 [TP-04AQ4](../../project/TODO.md#tp-04aq4)。

**选图同时检查请求数和每请求验证长度。** 例如，4 个请求各验证 4 个候选时，需要能处理 4 个请求、每请求 5 个位置的验证图。普通 Decode 的 Graph 4 每请求只有 1 个位置，不能直接复用。首版按同批等长的验证输入匹配全组共同支持的规格，同时检查布局、缓存映射、设备地址、[固定缓冲区](#graph-buffers)及集合通信依赖。各卡按[第 17.3 节](#graph-tp-execution)统一执行模式和通信顺序。见 [TP-04AQ5](../../project/TODO.md#tp-04aq5)。

<a id="fig-mtp-graph-selection"></a>

**图 120　TP 组为主模型验证选择 CUDA Graph 或 Eager**

以下流程假设全组尚未提交主模型验证前向，且允许使用 Eager。

```mermaid
flowchart TD
    Plan["本轮 MTP 验证计划<br/>请求顺序与各请求的 K"] --> Length{"各请求的验证长度 K + 1 相同？"}
    Length -->|是| Match{"全组有匹配请求数与验证长度的图<br/>且满足回放条件？"}
    Length -->|否| Eager["全组执行 Eager 验证<br/>保留各请求实际候选"]
    Match -->|否| Eager
    Match -->|是| Graph["各卡更新输入与映射<br/>回放本卡验证图"]
    Graph --> Commit["按请求判断接受范围<br/>处理本卡缓存并提交有效输出"]
    Eager --> Commit
    style Graph fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Eager fill:#fff1d6,stroke:#a96818,color:#603b09
```

**两种回退的区别**

| 触发条件 | 本轮处理 | 主模型计数 |
| --- | --- | --- |
| 已安排候选，验证长度不同或无共同兼容图 | 提交前全组统一改用 Eager，保留原候选及验证范围 | 每请求仍为 `K + 1` |
| [本轮资源只够基本解码](#mtp-round-fallback) | 该请求执行普通 Decode，K 为 0 | 1 |

计划下发后，发现图失效的 Worker 须上报协调器，禁止单卡自行切换。只有确认全组尚未提交验证前向时，才能统一回退到 Eager。若任一卡已提交或提交状态不明，按[故障中止规则](#stop-coordination)处理，禁止直接重发或重复写入缓存。见 [TP-04AQ6](../../project/TODO.md#tp-04aq6)。

**后续评估。** 分别评估[候选预测等阶段的捕获](../../project/TODO.md#tp-04aq7)、[变长验证图](../../project/TODO.md#tp-04aq8)和[填充位置隔离](../../project/TODO.md#tp-04aq9)。[实际捕获规格](../../project/TODO.md#tp-04aq10)结合显存占用、预热时间、回放覆盖率及端到端性能确定。

[返回目录](#contents) · [下一章：异常处理与故障恢复](#recovery-and-retirement)

<a id="recovery-and-retirement"></a>

## 19 异常处理与故障恢复

协调进程仍在运行时，由它[重建故障 Worker 组](#worker-group-recovery)并[按进度处理请求](#requests-during-recovery)。协调进程自身崩溃时，由[存活的 Python 服务重建故障副本](#coordinator-recovery)。[默认入口切换到进程后端](#default-backend)与[移除旧线程后端](#backend-retirement)分别验收。

[GPU Worker 进程组故障恢复](#worker-group-recovery) · [故障期间的请求处理](#requests-during-recovery) · [C++ 推理协调进程的故障恢复](#coordinator-recovery)

| 失效范围 | 处理入口 | 恢复前要确认的事 |
| --- | --- | --- |
| 单个请求或批次 | [事件与中止协调](#stop-coordination) | 哪些结果仍有效，哪些资源仍可能被访问 |
| 工作进程组 | [组级恢复](#worker-group-recovery) | 原进程组已隔离，新组可以一致地接单 |
| 协调进程 | [副本恢复](#coordinator-recovery) | 故障副本不再接单，旧资源已隔离，新副本已就绪 |

影响范围无法确定时，按[故障隔离规则](#lifecycle-stop-scope)处理。无依赖的健康副本可以继续服务。

<a id="worker-group-recovery"></a>

### 19.1 GPU Worker 进程组故障恢复

**C++ 推理协调进程仍在运行时，由它对失效的 GPU Worker 进程组执行有限次数的自动重建。** 该机制由 WeaveInfer 进程后端的[公共推理协调器](#inference-coordinator)统一实现，各模型复用同一套恢复流程。

1. **隔离故障组。** 例如 TP4 的 Worker 2 崩溃导致整组失效，协调器立即停止向该组分配新请求和提交计算，禁止用其余三卡的部分结果续算。按[故障影响范围](#lifecycle-stop-scope)隔离受影响的通信和资源。见 [TP-04S7](../../project/TODO.md#tp-04s7)。
2. **回收旧组并核实资源安全。** 协调器组织[中止受影响的通信](#ipc-collectives)，终止并限时回收整组 Worker。只有旧组全部回收且重建所需资源已确认可安全使用，才允许开始下一次创建。回收超时或无法确认安全时，保持隔离并上报故障，禁止复用[状态未知的资源](#resource-state-unknown)。见 [TP-04AR1](../../project/TODO.md#tp-04ar1)。
3. **重建完整的 TP 组。** 协调器按原组的并行配置重新创建所有 Worker，启用新会话。按[应答关联规则](#ipc-reply-correlation)隔离旧会话的迟到消息。各卡按[原启动流程](#worker-local-load)独立准备本卡权重，满足依赖后初始化通信、完成权重加载和分片校验，重建缓存池及必要资源。启用 CUDA Graph 时按配置重新预热和捕获本卡图。见 [TP-04AR2](../../project/TODO.md#tp-04ar2)。
4. **限制自动重建次数。** 若本次创建、加载或初始化失败，先清理本次已创建的进程和资源，再检查能否重试。达到上限后停止自动重建，保持故障组隔离并上报失败。重建次数上限和尝试间隔留到配置设计阶段确定，独立于[单条指令的重试策略](#ipc-timeout-retry)。见 [TP-04AR3](../../project/TODO.md#tp-04ar3)。
5. **全组就绪后恢复接单。** 协调器确认新组所有 Worker 初始化成功、[权重分片匹配](#weight-validation)、所需通信可用且必要资源就绪后，才恢复该组的调度。任何单卡的成功应答都不能代替全组就绪确认。见 [TP-04AR4](../../project/TODO.md#tp-04ar4)。
6. **健康独立副本持续服务。** 在故障组回收、重建或保持隔离期间，不依赖故障资源和通信组的副本继续接单和计算，无需重启或等待。见 [TP-04S10](../../project/TODO.md#tp-04s10)。

<a id="fig-worker-group-recovery"></a>

**图 121　故障 TP 组的有限自动重建与恢复接单**

```mermaid
flowchart TD
    Fault["Worker 2 崩溃，所在 TP4 组失效<br/>C++ 推理协调进程仍在运行"] --> Stop["故障组停止接单和新计算<br/>中止受影响的通信"]
    Fault -.-> Healthy["健康独立副本继续服务<br/>无需等待故障组恢复"]
    Stop --> Cleanup["终止并限时回收该组全部 Worker<br/>清理本次占用的资源"]
    Cleanup --> Safe{"进程已全部回收<br/>且所需资源可安全使用？"}
    Safe -->|否| Isolate["保持隔离并上报故障"]
    Safe -->|是| Limit{"本次故障的重建次数<br/>已达上限？"}
    Limit -->|是| Isolate
    Limit -->|否| Rebuild["计入一次尝试，启用新会话<br/>重新创建完整 TP 组"]
    Rebuild -->|创建成功| Init["初始化通信，重新加载和校验权重<br/>重建缓存池，按配置预热"]
    Rebuild -->|创建失败| Cleanup
    Init -->|初始化或校验失败| Cleanup
    Init -->|全组就绪| Serve["故障组恢复接单"]
    style Healthy fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Serve fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Isolate fill:#ffe6e6,stroke:#b84a4a,color:#662222
```

**恢复范围。** 新组就绪后可以接收新任务。故障前的请求按[第 19.2 节](#requests-during-recovery)分别处理。不得因重建成功而[直接重发执行结果不明的批次](#ipc-timeout-retry)。

<a id="requests-during-recovery"></a>

### 19.2 故障期间的请求处理

**GPU Worker 进程组失效、C++ 推理协调进程仍在运行时，按请求的执行进度和对外输出情况决定如何处理。** 协调器隔离故障组，[请求生命周期管理模块](#request-state-authority)逐个处理受影响的请求。若恢复期间协调进程也崩溃，转按[第 19.3 节](#coordinator-recovery)处理。

| 故障发生时的请求 | 首版处理方式 | 验收对象 |
| --- | --- | --- |
| 首次排队、尚未执行 | 留在原[等待队列](#request-queues)，保留原顺序和已等待时间。新组就绪后按原调度规则重新检查准入条件 | [TP-04AS1](../../project/TODO.md#tp-04as1) |
| 正在 Prefill | 原始输入完整且确认尚未对外输出时，允许在新组就绪后从头重算。输入不完整、已输出或无法确认是否输出时，终止并明确报错 | [TP-04AS2](../../project/TODO.md#tp-04as2) |
| 正在 Decode | 终止生成，向客户端明确报告中断。已返回的 Token 不重发，不把部分输出当作正常完成 | [TP-04AS3](../../project/TODO.md#tp-04as3) |
| 已进入收尾 | 保留[原结束原因](#finish-reason-update)，继续核实和清理各卡资源。清理故障单独上报，满足[结束条件](#resource-finish-gate)后才能进入 `FINISHED` | [TP-04AS4](../../project/TODO.md#tp-04as4) |
| 故障期间到达的新请求 | 优先路由至可用的健康副本。没有可用副本时，明确返回服务不可用 | [TP-04AS5](../../project/TODO.md#tp-04as5) |
| 健康独立副本上的请求 | 继续调度和执行，无需等待故障组恢复 | [TP-04S10](../../project/TODO.md#tp-04s10) |

**保留请求的等待期限。** 恢复期间继续按[原请求 UUID](#request-id)处理取消和超时，不重置时限。已取消或超时的请求按原规则收尾，新组就绪后不再执行。若旧组无法安全回收或自动重建最终失败，向仍在等待该组的请求明确返回失败，停止等待。通知客户端后仍须跟踪未清理的资源。见 [TP-04AS6](../../project/TODO.md#tp-04as6)、[TP-04AS7](../../project/TODO.md#tp-04as7)。

<a id="fig-requests-during-recovery"></a>

**图 122　TP4 故障时按请求进度处理**

假设 Worker 2 崩溃。A、B 正在 Decode，C 的原始输入完整，尚未对外输出。D、E 仍在首次排队。图中仅展示这五个请求。

```mermaid
flowchart TD
    Fault["Worker 2 崩溃，TP4 组失效<br/>协调进程仍在运行"] --> Decode["A、B 正在 Decode<br/>分别已生成 100、50 个 Token"]
    Fault --> Prefill["C 正在 Prefill<br/>已处理 4096 个输入 Token"]
    Fault --> Queue["D、E 尚未执行<br/>留在原等待队列"]
    Decode --> Error["A、B 终止生成<br/>向客户端报告中断"]
    Prefill --> Retain["保留 C 的完整原始输入<br/>丢弃失效的计算进度"]
    Retain --> Wait["等待工作进程组恢复结果<br/>原取消和超时规则持续生效"]
    Queue --> Wait
    Wait -->|单个请求取消或超时| Stop["仅该请求按原规则收尾"]
    Wait -->|恢复最终失败| Fail["仍在等待的请求收到错误"]
    Wait -->|新组就绪，C 仍有效| Recompute["为 C 新建执行上下文<br/>从输入起点重新计算"]
    Wait -->|新组就绪，D、E 仍有效| Admit["按原顺序重新评估 D、E 的准入条件"]
    classDef ready fill:#e1f3ef,stroke:#28776a,color:#133e38
    class Recompute,Admit ready
    classDef failed fill:#ffe6e6,stroke:#b84a4a,color:#662222
    class Error,Fail failed
```

**重算与收尾的边界。** C 已处理的 4096 个 Token 不能作为新组的续算位置。重算须使用新会话和新的[资源代次](#resource-generation)，按实际重算量消耗预算，隔离旧会话的迟到结果。[抢占后重新排队](#request-preemption)的请求已有执行历史，不能仅凭 `WAITING` 将它当作 D、E 处理。

按[第 7.8.3 节](#state-resource-consistency)，资源为 `UNKNOWN` 时必须隔离并收尾，[进入收尾的请求不能重新激活](#request-state-transitions)。实现时需明确生命周期模块如何保留同一次提交的重算资格，同时按旧代次独立核实清理进度。该衔接细节随 [TP-04AS2](../../project/TODO.md#tp-04as2) 跟踪。

**后续扩展。** [运行中请求从中断位置透明恢复](../../project/TODO.md#tp-04as8)和[已接收请求跨副本迁移](../../project/TODO.md#tp-04as9)留待后续讨论。首版只对新到达的请求选择健康副本，不将故障组中的请求自动迁往其他副本。

<a id="coordinator-recovery"></a>

### 19.3 C++ 推理协调进程的故障恢复

**由现有 [Python 服务进程](#python-service)监督各副本的 C++ 推理协调进程。协调进程崩溃后，Python 服务有限次尝试重建该副本，无需新增守护进程。** 本节以 Python 服务仍在运行为前提。

每个副本的[等待队列、运行集合和请求生命周期记录](#coordinator-threads)由同一个 C++ 进程维护。这个进程崩溃后，Python 服务无法仅凭客户端连接判断一个已提交请求是否仍在排队、已开始计算或已产生结果。**首版按能否确认请求尚未提交来决定是否允许调度。**

| Python 服务能够确认的情况 | 首版处理方式 | 验收对象 |
| --- | --- | --- |
| 已接收，确定尚未向协调进程提交 | 保留请求及原时限、取消关系，优先交给健康副本。若需等待重建，取消、超时或重建最终失败时结束等待 | [TP-04AT6](../../project/TODO.md#tp-04at6) |
| 已提交且结果不明，或发送中断、无法确认是否提交 | 向客户端明确报错，不自动重发。原 C++ 等待队列、Prefill、Decode 中尚无最终结果的请求都适用。流式输出已开始时报告中断，已发内容不重复返回 | [TP-04AT7](../../project/TODO.md#tp-04at7) |
| 已完成对外响应 | 保留原结果，不追加错误或再次响应 | [TP-04AT8](../../project/TODO.md#tp-04at8) |
| 故障后新到达 | 优先选择健康副本，无可用副本时返回服务不可用 | [TP-04AS5](../../project/TODO.md#tp-04as5) |
| 其他健康独立副本上的请求 | 照常调度和生成，无需等待故障副本重启 | [TP-04S10](../../project/TODO.md#tp-04s10) |

例如，[图 122](#fig-requests-during-recovery) 中的 C、D、E 都已提交给协调进程。仅 Worker 2 崩溃时，存活的协调进程可以保留 D、E 并安排 C 重算。若协调进程也崩溃，原队列和执行进度随之丢失，三个请求都要报告中断。Python 服务不能根据“尚未收到 Token”推断请求尚未提交。

<a id="fig-coordinator-recovery"></a>

**图 123　协调进程崩溃后由 Python 服务重建故障副本**

```mermaid
flowchart TD
    Fault["副本 A 的 C++ 协调进程崩溃"] --> Detect["Python 服务检测故障<br/>停止向 A 提交请求"]
    Fault --> Exit["旧 GPU Worker 检测到父进程消失<br/>自行退出"]
    Detect --> Requests["按提交情况处理客户端请求<br/>不重发结果不明的请求"]
    Detect -.-> Healthy["健康独立副本 B 继续服务"]
    Detect --> Cleanup["Python 服务限时回收 A 的旧进程组<br/>包括残留的 GPU Worker"]
    Exit -.-> Cleanup
    Cleanup --> Safe{"旧组已全部回收<br/>且所需资源可安全使用？"}
    Safe -->|否| Isolate["保持 A 隔离并上报故障"]
    Safe -->|是| Limit{"已达自动重启上限？"}
    Limit -->|是| Isolate
    Limit -->|否| Start["计入一次尝试，创建新会话<br/>启动新的 C++ 协调进程"]
    Start -->|启动成功| Workers["新协调进程创建全组 Worker<br/>加载权重、初始化通信和缓存、按配置预热"]
    Start -->|启动失败| Cleanup
    Workers -->|初始化或校验失败| Cleanup
    Workers -->|新副本就绪并通过校验| Serve["Python 服务恢复向 A 提交请求"]
    classDef ready fill:#e1f3ef,stroke:#28776a,color:#133e38
    class Healthy,Serve ready
    style Isolate fill:#ffe6e6,stroke:#b84a4a,color:#662222
```

**恢复流程与职责**

1. **发现故障并隔离副本。** Python 服务监测协调进程退出和会话连接异常，先停止向失联副本提交请求。连接中断时仍须核实旧进程是否存活。正常停服不触发自动重启。见 [TP-04AT1](../../project/TODO.md#tp-04at1)。
2. **回收整个旧进程组。** Worker 按[父进程监控规则](#gpu-worker-lifecycle)自行退出。Python 服务负责限时清理残留进程并核实回收结果。旧组未全部退出或资源安全性不明时，保持隔离并上报，禁止启动替代副本。见 [TP-04AT2](../../project/TODO.md#tp-04at2)。
3. **按原配置重建副本。** Python 服务创建新会话并启动新的 C++ 协调进程。新协调进程负责创建全部 Worker，重新建立调度及请求管理所需的状态。旧连接的迟到消息不能影响新会话。见 [TP-04AT3](../../project/TODO.md#tp-04at3)。
4. **就绪后恢复接单。** 新协调进程按[原启动流程](#worker-local-load)校验权重分片、通信、缓存及必要的预热结果，确认全组就绪。Python 服务核对新会话的就绪应答后，才恢复该副本的路由。见 [TP-04AT4](../../project/TODO.md#tp-04at4)。
5. **限制自动重启次数。** 每次失败都先回收本次创建的进程及资源，再判断能否继续。达到上限后停止重启、隔离该副本并上报。具体次数和间隔留待配置设计。见 [TP-04AT5](../../project/TODO.md#tp-04at5)。

Python 服务只负责进程监督、路由和客户端响应，重建后的请求状态仍由 [C++ 请求生命周期管理模块](#request-state-authority)维护。向客户端报告中断不能作为旧 GPU 资源已归还的依据。

**后续扩展。** [请求状态持久化](../../project/TODO.md#tp-04at9)、[协调进程热备](../../project/TODO.md#tp-04at10)和[请求透明恢复](../../project/TODO.md#tp-04as8)留待后续讨论。

[返回目录](#contents) · [下一章：开发、迁移与验收](#rollout)

<a id="rollout"></a>

## 20 开发、迁移与验收

首轮从可重复的单卡结果开始，再验证多请求、多卡及扩展能力。每个范围单独保留证据，验收结果只更新到[项目待办主表](../../project/TODO.md#tp-checklist)。默认入口切换和旧后端移除分别验收。

[首轮目标](#first-target) · [开发步骤](#model-integration) · [验收](#model-validation) · [能力清单](#backend-inventory) · [默认入口](#default-backend) · [移除旧后端](#backend-retirement)

<a id="development-and-validation"></a>

**分阶段编码，分项验收。** 在[当前交付范围](#delivery-scope)内，按代码依赖连续开发，无需等待无关项目验收完毕。服务器验证获授权后可与开发并行，具备条件的多项改动可以合并送测，逐项记录结果。

例如，统一接口接通后，Qwen3 回归期间可以继续编写 Qwen3.5 权重加载、单卡前向和请求回收。单卡结果尚未返回时，可以开发双卡分片和缓存恢复。双卡生成对照需要单卡输出时，只等待这项对照所需的数据。

代码完成后照常 Review 和静态检查。送测时记录对应代码版本，发现问题后修复、再次 Review 并复测受影响范围。各项依据实际验证结果更新[主表](../../project/TODO.md#tp-checklist)。

<a id="first-target"></a>

### 20.1 首轮开发目标

**第一步，让同一个常驻 GPU 工作进程用 Qwen3.5-4B 依次处理短请求 A、长请求 B、原短请求 A。** 复用现有进程协调器。首轮单卡验证每次提交一个请求，沿用[多请求管理框架](#multi-request-admission)，采用 FP16、Eager 和贪心采样。[默认连续批处理](#continuous-batching)的多请求调度单独验证。关闭前缀复用、分层缓存、MTP 和 CUDA Graph，保留单次请求内的 KV、卷积和递归状态。先用固定 Token ID 验证计算，再走聊天模板核对输入和输出。

这一阶段保留旧入口作独立对照。显式选择进程时，遇到未支持的组合应报告具体原因，禁止自动改用线程。[全项目切换默认值](#default-backend)和[删除旧实现](#backend-retirement)分别验收。

<a id="model-integration"></a>

### 20.2 从单卡对照到正式入口

1. **先固定对照。** 用同一模型版本保存两条不同长度的输入、模板、EOS、采样参数、逐步候选和输出 Token。短请求后接长请求，再重复短请求，检查状态隔离。沿用[旧版整模测试 hicache_qwen35.cpp:109](../../test/distributed/hicache_qwen35.cpp#L109)的生成证据格式。冻结基线后可离线复查，切换期间保留独立旧版构建。
2. **抽取公共推理协调器，让现有 Qwen3 接入统一接口。** 将加载、执行计划下发、结果汇总和异常处理移入[公共协调流程](#inference-coordinator)。普通 TP 工作进程将[七项公共操作](#model-executor)委托给 Qwen3 执行器。保持现有通信格式、采样及取消语义。验证 Qwen3 生成、状态查询、缓存清理和资源回收，回归 Qwen2 MoE，暂保留后者的专用操作。
3. **增加 Qwen3.5 稠密模型的加载准备。** C++ 按模型配置读取文本参数、位置编码、层类型、词表、权重前缀和绑定关系，校验每层权重，建立[本卡逐层执行计划](#hybrid-attention-execution)。Python 用相同的文本词表和 EOS 规则校验请求。拒绝未支持的 MoE、量化与图像输入，允许带视觉配置的目标模型执行纯文本。见下表。
4. **抽取单卡前向。** 从现有[单卡入口 qwen3_5.cpp:9413](../../src/models/qwen3_5.cpp#L9413)提取接受本卡权重、流和请求状态的计算。逐步去除对[多卡对象查找 qwen3_5.cpp:9476](../../src/models/qwen3_5.cpp#L9476)和[线程组 qwen3_5.cpp:12536](../../src/models/qwen3_5.cpp#L12536)的依赖。首轮先验证完整预填充的首个输出，再验证携带状态的连续解码。无需同时重写 CUDA 算子或实现多卡通信。
5. **接通正式入口。** Python 只开放已实现的组合。启动回执和生成结果都要校验模型、执行后端与工作进程身份。现有会话会校验固定后端标识，见 [qwen3_process_session.py:573](../../tools/weaveinfer/qwen3_process_session.py#L573)、[qwen3_process_session.py:762](../../tools/weaveinfer/qwen3_process_session.py#L762)。保留对旧模型的校验，协议变化时明确版本，错配直接拒绝。

| 需要单独处理的差异 | 现有依据 | 设计决定 |
| --- | --- | --- |
| 模型识别与嵌套文本配置 | [process_tp.py:217](../../tools/weaveinfer/process_tp.py#L217)、[qwen3_process_chat.py:44](../../tools/weaveinfer/qwen3_process_chat.py#L44)、[process_tp.py:226](../../tools/weaveinfer/process_tp.py#L226)、[qwen3_5.cpp:18543](../../src/models/qwen3_5.cpp#L18543) | 统一解析外层模型与内层文本配置，核对词表、EOS 和部分旋转位置编码。只改模型白名单会漏掉请求校验和本地权重规划 |
| 权重与层布局 | [qwen3_shard_loader.cpp:196](../../src/distributed/qwen3_shard_loader.cpp#L196-L205)、[qwen3_5.cpp:9607](../../src/models/qwen3_5.cpp#L9607)、[qwen3_5.cpp:9678](../../src/models/qwen3_5.cpp#L9678) | 复用文件读取和校验，独立规划门控全注意力与线性注意力层。先核对合并投影顺序、归一化、卷积及递归权重的布局与精度 |
| 显存预算 | [qwen3_device_weights.cpp:41](../../src/distributed/qwen3_device_weights.cpp#L41-L51)、[qwen3_5.cpp:7118](../../src/models/qwen3_5.cpp#L7118) | 全注意力按实际层数、分片头数和页容量计算显存。线性层按请求槽位、卷积历史与递归矩阵计算，单列工作区和后续快照预算 |
| 请求范围和结果大小 | [qwen3_generation.cpp:23](../../src/distributed/qwen3_generation.cpp#L23)、[process_protocol.h:20](../../src/distributed/process_protocol.h#L20)、[process_group.cpp:826](../../src/distributed/process_group.cpp#L826) | 按[单请求有效上下文](#process-context-limit)核对输入和输出位置。GPU 采样按实际返回字段核算消息大小。CPU 参考路径预检每卡词表分片的 24 字节头及 FP32 数据能否装入 1 MiB 消息。长输入验收见 [EP-14](../../project/TODO.md#ep-14) |

<a id="model-validation"></a>

### 20.3 Qwen3.5 验收与扩展

- **单卡生成**。先核对固定输入的首个 Token 和连续 16 个输出，再测真实模板。逐请求依次比较 exact、top5、top5_near_tie，记录首次分歧、候选与接受等级。候选通过保留先前 WARNING，后续未执行项记 SKIP。执行异常或证据缺失判 FAIL。旧线程版验收只作参考。
- **生命周期**。验证连续请求、预填充或解码取消、异常退出、重新加载。核对进程身份、活动请求、引用计数、状态槽和卸载后资源。常驻权重和空闲页池与活动请求占用分开统计。断开工作进程时确认整组退出且无残留。
- **扩展 Qwen3.5**。TP2 先分别核对全注意力头和线性注意力头分片，保证所有 rank 的集合通信次序一致，再测生成。后续按独立范围验证前缀快照、分层回载、MTP、CUDA Graph、并发、MoE、多模态、量化和性能。每次扩展保留相同配置的对照，性能单独报告。

<a id="backend-inventory"></a>

### 20.4 全项目能力清点

第 20.4～20.6 节保留全项目迁移的最终要求。[后续阶段暂不开发](#delivery-scope)，当前只核对现有交付范围涉及的依赖，保留原入口并验证显式进程路径。

- **全项目清点**。从[模型工厂 model.cpp:724](../../src/model.cpp#L724)、[Python 直连入口 llm.py:1196](../../tools/weaveinfer/llm.py#L1196)、[原生库 CMakeLists.txt:985](../../CMakeLists.txt#L985)向外查 CLI、HTTP、WebUI、工具调用、C/C++ 接口和发行包。逐项记录模型、格式、设备、平台、使用入口、进程替代路径与验证证据。CPU、CPU/GPU 混合、其他加速器和平台需要单独设计进程支持，未确认放弃的能力保留在迁移清单中。
- **按清单实施**。将清点结果记入 [TP-04A](../../project/TODO.md#tp-04a)，逐项用于[分批切换默认后端](#default-backend)和[最终移除旧线程后端](#backend-retirement)的验收。

取消的是旧的推理调度方式。CPU 算子线程池、异步 I/O、服务并发等可以继续使用线程。判断是否迁移成功，要查实际运行的请求循环和资源所有者。若工作进程调用旧的[请求入口 basellm.cpp:2878](../../src/models/basellm.cpp#L2878)，仍会启动旧调度循环。

<a id="default-backend"></a>

### 20.5 分批切换默认入口

**WeaveInfer 全项目最终默认使用进程后端。按模型、设备和功能的适配及验证结果分批切换，单卡和多卡沿用同一套进程架构。** 实施和验收进度见 [TP-04J](../../project/TODO.md#tp-04j)。

**切换后的使用方式。** 以 Qwen3.5-4B 的 TP4 HTTP 服务为例。该组合完成验证并切换默认值后，在配置文件也未指定后端的情况下，执行 `weaveinfer serve /models/Qwen3.5-4B --tp 4` 即可使用进程后端，无需附加 `--tp-backend process`。这是目标行为，当前命令行参数的[默认值仍为 thread，见 util.py:530](../../tools/weaveinfer/util.py#L530)。

| 场景 | 处理规则 | 验收对象 |
| --- | --- | --- |
| 分批切换 | 依据[依赖清单](../../project/TODO.md#tp-04a)逐入口核对模型、格式、设备、平台和功能。仅切换已完成适配并通过验证的组合，其他组合暂时沿用原有选择规则 | [TP-04J1](../../project/TODO.md#tp-04j1) |
| 单卡默认启动 | TP1 保留 C++ 推理协调进程和一个 GPU Worker | [TP-04J2](../../project/TODO.md#tp-04j2) |
| 多卡默认启动 | 普通 TP 副本沿用[一卡一进程](#one-worker-per-gpu)，TP4 由一个 C++ 协调进程管理四个 GPU Worker | [TP-04J3](../../project/TODO.md#tp-04j3) |
| 进程路径不受支持或执行失败 | 显式选择进程时，不支持的组合直接说明原因。默认或显式选中进程后，启动和运行异常按进程故障规则处理并上报，禁止自动改用线程后端 | [TP-04J4](../../project/TODO.md#tp-04j4) |
| 迁移期间的对照验证 | 保留旧线程后端用于独立对照。需要回滚时可部署保留的旧版本，运行中的推理服务不得自行切换后端 | [TP-04J5](../../project/TODO.md#tp-04j5) |

<a id="fig-default-backend"></a>

**图 124　分批切换期间，启动时如何选择默认后端**

```mermaid
flowchart TD
    Entry["启动推理服务或创建模型<br/>调用参数和配置均未指定后端"] --> Switched{"该入口的模型、设备和功能组合<br/>已通过验证并完成默认切换？"}
    Switched -->|尚未切换| Previous["沿用该组合原有的选择规则<br/>继续适配和验证"]
    Switched -->|已切换| Process["默认选择进程后端"]
    Process --> Single["TP1<br/>协调进程与一个 GPU Worker"]
    Process --> Multi["普通多卡 TP<br/>协调进程与每卡一个 GPU Worker"]
    Single --> Execute["按进程架构启动并执行推理"]
    Multi --> Execute
    Execute -->|成功| Result["返回推理结果"]
    Execute -->|发生故障| Fault["按故障范围上报和处理<br/>禁止自动改用线程后端"]
    style Process fill:#e1f3ef,stroke:#28776a,color:#133e38
    style Previous fill:#fff1d6,stroke:#a96818,color:#603b09
    style Fault fill:#ffe6e6,stroke:#b84a4a,color:#662222
```

**切换完成的判断。** 逐项核对 CLI、HTTP、WebUI、Python 和 C/C++ 等保留入口在未指定后端时的实际执行进程与生成结果。单个入口或单卡验证通过只覆盖对应组合。全部保留能力迁移并验证通过、各入口完成默认切换后，再按[第 20.6 节](#backend-retirement)统一移除旧线程后端。

<a id="backend-retirement"></a>

### 20.6 移除旧线程推理后端

**WeaveInfer 最终只维护一套进程推理架构。** 在[第 20.5 节](#default-backend)迁移期间保留旧线程后端作对照。只有全部保留的模型和功能完成迁移并通过验证、各入口完成默认切换后，才允许删除旧实现。整体验收见 [TP-04](../../project/TODO.md#tp-04)。

**删除前先核对范围并保留回滚版本。** 逐项检查[依赖清单](../../project/TODO.md#tp-04a)和[默认切换记录](../../project/TODO.md#tp-04j)。未明确放弃的能力仍在迁移范围内。删除前保留可回滚的 Git 版本，记录对应提交及适用的构建和部署配置。需要回滚时重新部署该版本，禁止在运行中自动改用线程后端。见 [TP-04AU1](../../project/TODO.md#tp-04au1)。

| 对象 | 移除后的要求 | 验收对象 |
| --- | --- | --- |
| 旧请求调度器和线程级 TP 实现 | 删除旧后端专属实现及调用路径，保留进程后端的公共调度框架 | [TP-04AU2](../../project/TODO.md#tp-04au2) |
| 后端选择参数和配置 | 取消 `--tp-backend` 和 `--tp_backend` 两种写法，见 [util.py:530](../../tools/weaveinfer/util.py#L530)。同步清理配置中的选择项，见 [util.py:663](../../tools/weaveinfer/util.py#L663)。显式要求旧线程后端时明确报错，不能静默忽略 | [TP-04AU3](../../project/TODO.md#tp-04au3) |
| 构建与打包 | 移除旧线程后端专属的源文件引用、构建选项和打包项 | [TP-04AU4](../../project/TODO.md#tp-04au4) |
| 共用算子、基础组件及必要线程 | 保留公共 CUDA 算子和通用数据结构。C++ 协调进程内的[服务通信、调度与控制、GPU Worker 通信三个工作线程](#coordinator-threads)继续按原职责运行 | [TP-04AU5](../../project/TODO.md#tp-04au5) |

<a id="fig-backend-retirement"></a>

**图 125　旧线程推理后端的移除条件与验收流程**

```mermaid
flowchart TD
    Inventory["清点模型、功能、平台和入口<br/>核对每项进程替代路径"] --> Ready{"全部保留能力已迁移并验证通过<br/>且默认入口已完成切换？"}
    Ready -->|否| Keep["保留旧线程后端作对照<br/>继续完成缺失的迁移与验证"]
    Keep --> Ready
    Ready -->|是| Save["保留可回滚的 Git 版本"]
    Save --> Remove["删除旧后端专属代码、配置和构建项<br/>保留公共组件及进程内部必要线程"]
    Remove --> Build["从干净构建目录重新构建<br/>生成并安装发行包"]
    Build --> Verify["逐入口验证执行路径、旧配置报错和实际输出<br/>运行全项目回归"]
    Verify --> Pass{"各项验收均通过？"}
    Pass -->|否| Fix["保留失败证据并修复<br/>必要时部署已保留的旧版本"]
    Fix --> Build
    Pass -->|是| Done["完成旧后端移除验收<br/>全项目只维护进程推理架构"]
    style Keep fill:#fff1d6,stroke:#a96818,color:#603b09
    style Fix fill:#ffe6e6,stroke:#b84a4a,color:#662222
    style Done fill:#e1f3ef,stroke:#28776a,color:#133e38
```

**删除后分别验收。** 从[干净构建](../../project/TODO.md#tp-04au6)生成[发行包并安装](../../project/TODO.md#tp-04au7)，通过[各正式入口](../../project/TODO.md#tp-04au8)验证实际执行路径和输出，确认运行时不依赖旧版产物。全项目回归覆盖[保留能力清单](#backend-inventory)，包括 [Qwen3.5](../../project/TODO.md#tp-04au9)、[Qwen3](../../project/TODO.md#tp-04au10)、[Qwen2 MoE](../../project/TODO.md#tp-04au11)、[普通 DP](../../project/TODO.md#tp-04au12)、[Attention DP/EP](../../project/TODO.md#tp-04au13) 和 [PD](../../project/TODO.md#tp-04au14)。各项保留独立证据。

[返回目录](#contents) · [查阅原讨论编号](#topic-map)

<a id="terms"></a>

## 附录 A　术语速查

| 术语 | 在本文中的含义 |
| --- | --- |
| 副本、Worker 与 Rank | 副本独立调度请求。Worker 是管理一张 GPU 的进程。Rank 是参与方在指定通信组中的编号 |
| TP、DP、EP | 张量并行按模型张量分片协同计算，数据并行由多个副本处理不同请求，专家并行分配路由专家并按需交换数据 |
| Prefill 与 Decode | 预填充处理输入前缀，解码根据已确认的前缀继续生成。长输入可以分块处理 |
| 等待队列、运行集合与批次 | 等待队列保存尚待准入的请求。运行集合保存已准入请求。本轮批次只包含这次实际安排的任务 |
| Token 预算与 KV 页容量 | 前者限制当轮计算位置数量，后者限制可驻留的缓存。缩小分块可以减少当轮用量，完整输入的最低驻留需求仍须校验 |
| 请求 UUID 与资源代次 | UUID 标识一次请求。资源代次区分同一请求多次申请的资源，避免迟到的确认影响新分配 |
| IPC 与集合通信 | IPC 传递进程指令、控制信息和反馈。集合通信由参与计算的设备按约定顺序交换数据 |
| Logits 与采样 | Logits 是模型给出的词表分数，采样根据这些分数和请求参数选出 Token |
| Eager 与 CUDA Graph | Eager 逐次提交操作。CUDA Graph 捕获符合条件的执行过程，并在条件匹配时回放 |
| MTP | 多 Token 预测，先产生候选，再由主模型验证。未被接受的候选不得计入有效输出 |

<a id="topic-map"></a>

## 附录 B　原讨论编号与新章节

原来的 12 个讨论项按决策顺序编号。正文改按架构层次组织。下表保留讨论编号，旧链接仍通过原锚点定位。原第 4 项内部使用过局部编号，例如其中的 5.3 指模型缓存，对应完整编号 4.5.3。原第 5 项的 5.3 则指调度准入与预算。

| 原讨论项 | 原主题 | 新位置 |
| --- | --- | --- |
| 1 | 进程架构与进程划分 | [第 1 章 设计目标与范围](#design-overview) · [第 3 章 系统整体架构](#process-topology) |
| 2 | 公共推理框架与模型解耦 | [第 2 章 顶层架构设计原则](#design-principles) · [第 4 章 核心模块与职责](#process-responsibilities) · [第 11 章 统一模型执行接口](#model-executor) |
| 3 | GPU 工作进程的创建、管理与销毁 | [第 6 章 GPU 工作进程管理](#inference-coordinator) |
| 4 | 请求生命周期管理 | [第 7 章 请求生命周期管理](#request-lifecycle) · [第 13 章 公共缓存与资源管理](#resource-management) |
| 5 | 请求调度、连续批处理与线程设计 | [第 8 章 请求调度与连续批处理](#request-scheduler) · [第 9 章 协调进程内部的线程设计](#coordinator-threading) |
| 6 | 采样位置、提前提交与结果同步 | [第 12 章 公共采样框架](#sampling) |
| 7 | 进程通信协议与集合通信 | [第 10 章 进程通信与集合通信](#ipc-protocol) |
| 8 | 统一模型执行接口 | [第 11 章 统一模型执行接口](#model-executor) |
| 9 | Qwen3.5 权重加载与多卡切分 | [第 14.1 节 模型配置解析](#model-config-parsing) · [第 15 章 Qwen3.5 权重加载与多卡切分](#vocab-layout) |
| 10 | Qwen3.5 混合注意力与缓存管理 | [第 14.2 节 混合注意力的逐层执行计划](#hybrid-attention-execution) · [第 16 章 Qwen3.5 混合状态管理](#hybrid-state) |
| 11 | CUDA Graph 与 MTP | [第 17 章 CUDA Graph 捕获与回放](#advanced-features) · [第 18 章 多 Token 预测（MTP）](#mtp) |
| 12 | 异常恢复与旧线程后端退出 | [第 19 章 异常处理与故障恢复](#recovery-and-retirement) · [第 20 章 开发、迁移与验收](#rollout) |

[第 5 章](#inference-flow)串联各模块，展示一次推理的完整路径。

<details>
<summary>请求生命周期与资源管理的子项对照</summary>

| 原编号 | 原设计主题 | 新位置 |
| --- | --- | --- |
| 4.1.1 | 请求 ID 设计 | [第 7.1 节](#request-id) |
| 4.1.2 | 请求状态定义 | [第 7.2 节](#request-state) |
| 4.2.1 | 公共请求状态修改权限 | [第 7.3 节](#request-state-authority) |
| 4.2.2 | 请求主状态转换 | [第 7.4 节](#request-state-transitions) |
| 4.2.3 | 执行阶段转换 | [第 7.5 节](#execution-phase-transitions) |
| 4.2.4 | 结束原因的确定与修改 | [第 7.6 节](#finish-reason) |
| 4.2.5 | 资源回收状态转换 | [第 7.7 节](#resource-state-transitions) |
| 4.2.6 | 四个维度之间的一致性约束 | [第 7.8 节](#state-consistency) |
| 4.2.6.1 | 主状态与执行阶段 | [第 7.8.1 节](#phase-validity) |
| 4.2.6.2 | 主状态与结束原因 | [第 7.8.2 节](#finish-reason-consistency) |
| 4.2.6.3 | 主状态与资源回收状态 | [第 7.8.3 节](#state-resource-consistency) |
| 4.2.6.4 | 执行阶段与资源回收状态 | [第 7.8.4 节](#phase-resource-consistency) |
| 4.3.1 | 取消接口与目标定位 | [第 7.9 节](#cancel-interface) |
| 4.3.2 | 事件传递与中止协调 | [第 7.11 节](#stop-coordination) |
| 4.4.1 | 资源所有权 | [第 13.1 节](#resource-ownership) |
| 4.4.2 | 资源归还确认与重复回收防护 | [第 13.2 节](#release-idempotency) |
| 4.4.3 | 请求对象销毁与回收记录保留 | [第 7.13 节](#request-retention) |
| 4.5.1 | 模型特有资源的分配 | [第 13.3 节](#model-resource-allocation) |
| 4.5.2 | 模型特有资源的回收 | [第 13.4 节](#model-resource-release) |
| 4.5.2.1 | 回收通知机制 | [第 13.4.1 节](#model-release-notification) |
| 4.5.2.2 | 回收结果反馈机制 | [第 13.4.2 节](#model-release-feedback) |
| 4.5.2.3 | 缓存资源的使用权与引用 | [第 13.4.3 节](#prefix-cache-ownership) |
| 4.5.3 | 模型特有资源的缓存 | [第 13.5 节](#model-state-caching) |
| 4.5.3.1 | 缓存管理职责 | [第 13.5.1 节](#model-cache-roles) |
| 4.5.3.2 | 缓存保存方式 | [第 13.5.2 节](#model-cache-storage) |
| 4.5.3.3 | 缓存保存时机 | [第 13.5.3 节](#model-cache-timing) |
| 4.5.3.3.1～4.5.3.3.4 | Prefill 定期保存、末块、Decode 与配置 | [第 13.5.3 节](#model-cache-timing-rules) |
| 4.5.3.4 | 缓存一致性 | [第 13.5.4 节](#model-cache-consistency) |
| 4.5.3.5 | 缓存恢复机制 | [第 13.5.5 节](#model-cache-restore) |
| 4.5.3.6 | 缓存淘汰机制 | [第 13.5.6 节](#model-cache-eviction) |
| 4.5.4 | 模型计算工作区的并发复用 | [第 13.6 节](#model-workspace) |
| 4.5.5 | CUDA Graph 固定缓冲区的生命周期 | [第 13.7 节](#graph-buffers) |

</details>

<details>
<summary>调度、预算和 KV 页不足处理的子项对照</summary>

| 原编号 | 原设计主题 | 新位置 |
| --- | --- | --- |
| 5.1 | 默认采用连续批处理 | [第 8.1 节](#continuous-batching) |
| 5.2 | 请求队列与调度策略 | [第 8.2 节](#queue-policy) |
| 5.2.1 | 请求队列设计 | [第 8.2.1 节](#request-queues) |
| 5.2.2 | 默认调度策略 | [第 8.2.2 节](#default-scheduling-policy) |
| 5.2.3 | 请求优先级 | [第 8.2.3 节](#request-priority) |
| 5.2.4 | 队首阻塞处理 | [第 8.2.4 节](#head-of-line) |
| 5.2.5 | 防止请求饥饿 | [第 8.2.5 节](#request-starvation) |
| 5.3 | 请求准入与资源预算 | [第 8.3 节](#admission-budget) |
| 5.3.1 | 最大并发请求数 | [第 8.3.1 节](#max-batch) |
| 5.3.2 | 每轮 Token 预算 | [第 8.3.2 节](#round-token-budget) |
| 5.3.2 第 1 项 | 每副本独立预算 | [第 8.3.2 节](#round-token-constraints) |
| 5.3.2 第 2 项 | 独立启动参数 | [第 8.3.2 节](#round-token-option) |
| 5.3.2 第 3 项 | 预算上限与计算时机 | [第 8.3.2 节](#round-token-limit) |
| 5.3.2 第 4 项 | 共用预算及计数规则 | [第 8.3.2 节](#round-token-counting) |
| 5.3.2 第 5 项 | 预算不足时分块 | [第 8.3.2 节](#round-token-overflow) |
| 5.3.3 | KV Cache 页预算与请求准入 | [第 8.5 节](#kv-page-budget) |
| 5.3.3.1 | KV 页需求计算 | [第 8.5.1 节](#kv-page-demand) |
| 5.3.3.2 | KV 页分配策略 | [第 8.5.2 节](#kv-page-allocation) |
| 5.3.3.3 | KV 页可用容量 | [第 8.5.3 节](#kv-page-capacity) |
| 5.3.3.4 | 前缀缓存命中与回载预算 | [第 8.5.4 节](#kv-prefix-budget) |
| 5.3.3.5 | KV 页不足时的处理策略 | [第 8.6 节](#kv-page-shortage) |
| 5.3.3.5.1 | 动态缩小 Prefill 分块 | [第 8.6.1 节](#kv-prefill-shrink) |
| 5.3.3.5.2 | 缓存淘汰 | [第 8.6.2 节](#kv-demand-eviction) |
| 5.3.3.5.3 | 延迟执行 | [第 8.6.3 节](#kv-delay) |
| 5.3.3.5.3.1 | 新请求延迟执行 | [第 8.6.3 节](#kv-new-request-delay) |
| 5.3.3.5.3.2 | 运行集合中请求的暂缓调度 | [第 8.6.3 节](#kv-running-delay) |
| 5.3.3.5.3.3 | 重新调度时机 | [第 8.6.3 节](#kv-reschedule) |
| 5.3.3.5.3.4 | 所有运行中请求均无法推进时的处理 | [第 8.6.3 节](#kv-progress) |
| 5.3.3.5.4 | 请求抢占 | [第 8.6.4 节](#kv-preemption) |
| 5.3.3.5.4.1 | 正式抢占的触发条件 | [第 8.6.4 节](#kv-preemption-trigger) |
| 5.3.3.5.4.2 | 抢占对象的选择 | [第 8.6.4 节](#kv-preemption-selection) |
| 5.3.3.5.4.3 | 抢占数量 | [第 8.6.4 节](#kv-preemption-count) |
| 5.3.3.5.5 | 请求拒绝 | [第 8.7 节](#kv-shortage-next) |
| 5.3.3.5.5.1 | 请求的最低 KV 页需求 | [第 8.7.1 节](#kv-minimum-pages) |
| 5.3.3.5.5.2 | 副本最大可用 KV 页容量 | [第 8.7.2 节](#kv-maximum-pages) |
| 5.3.3.5.5.3 | 拒绝检查时机 | [第 8.7.3 节](#kv-rejection-timing) |
| 5.3.3.5.5.4 | 请求拒绝后的错误反馈 | [第 8.7.4 节](#kv-rejection-next) |
| 5.3.7 | 批次组织与 Prefill、Decode 混排 | [第 8.8 节](#mixed-batch) |
| 原第 5 项的线程设计 | 线程分工、五处等待与计算重叠 | [第 9 章](#coordinator-threading) |

</details>

<details>
<summary>采样、通信与执行接口的子项对照</summary>

| 原编号 | 原设计主题 | 新位置 |
| --- | --- | --- |
| 6.1 | 采样执行位置 | [第 12.1 节](#sampling-placement) |
| 原第 6 项的多卡同步 | 各卡一致性采样与 Rank 0 广播 | [第 12.2 节](#tp-sampling) |
| 6.2、6.3 | Token 占位符和下一轮任务提前提交 | [第 12.3 节](#sampling-async) |
| 6.4 | 失效任务及结果处理 | [第 12.4 节](#sampling-invalidated) |
| 7.1 | 公共指令集与消息格式 | [第 10.1 节](#ipc-commands) |
| 7.2 | 模型特殊能力的扩展方式 | [第 10.2 节](#ipc-extensions) |
| 7.3 | 两条通信链路的编码格式 | [第 10.3 节](#ipc-encoding) |
| 7.4 | GPU 集合通信的管理边界 | [第 10.4 节](#ipc-collectives) |
| 8.1 | 统一模型执行接口的操作与职责 | [第 11.1 节](#executor-roles) |
| 8.2 | 模型执行器的创建、注册与选择 | [第 11.2 节](#executor-selection) |
| 8.3 | 批次执行的输入、输出及异常反馈 | [第 11.3 节](#executor-batch-io) |
| 8.4 | 统一模型执行接口的参数、返回值和错误码 | [第 11.4 节](#executor-signatures) |

</details>

<details>
<summary>模型接入、高级功能和故障恢复的子项对照</summary>

| 原编号 | 原设计主题 | 新位置 |
| --- | --- | --- |
| 9.1 | 普通 TP 的输入 Embedding 布局 | [第 15.1 节](#embedding-layout) |
| 9.2 | 模型配置解析 | [第 14.1 节](#model-config-parsing) |
| 9.3 | 全注意力层的权重切分 | [第 15.2 节](#full-attention-layout) |
| 9.4 | 线性注意力层的权重切分 | [第 15.3 节](#linear-attention-layout) |
| 9.5 | 稠密 MLP 层的权重切分 | [第 15.4 节](#mlp-layout) |
| 9.6 | 归一化层的权重布局 | [第 15.5 节](#normalization-layout) |
| 9.7 | 输入 Embedding 与 LM Head 的权重绑定和词表边界 | [第 15.6 节](#lm-head-layout) |
| 9.8 | 权重文件读取与加载流程 | [第 15.7 节](#weight-loading) |
| 9.9 | 权重完整性校验与加载异常处理 | [第 15.8 节](#weight-validation) |
| 9.10 | DP/EP 场景下的权重布局 | [第 15.9 节](#parallel-weight-layout) |
| 10.1 | 混合注意力层执行流程 | [第 14.2 节](#hybrid-attention-execution) |
| 10.2 | 三类缓存的显存布局 | [第 16.1 节](#hybrid-cache-layout) |
| 10.3 | 缓存更新与执行进度 | [第 16.2 节](#hybrid-cache-progress) |
| 10.4 | 多请求并发与状态隔离 | [第 16.3 节](#hybrid-request-isolation) |
| 10.5 | 多卡缓存与状态管理 | [第 16.4 节](#hybrid-multi-gpu) |
| 11.1 | CUDA Graph 捕获与回放 | [第 17.1 节](#graph-capture-replay) |
| 11.2 | CUDA Graph 动态批次适配 | [第 17.2 节](#graph-batch-selection) |
| 11.3 | CUDA Graph 多卡执行 | [第 17.3 节](#graph-tp-execution) |
| 11.4 | MTP 架构与职责划分 | [第 18.1 节](#mtp-architecture) |
| 11.5 | MTP 预测与验证流程 | [第 18.2 节](#mtp-verification) |
| 11.6 | MTP 缓存管理与回退 | [第 18.3 节](#mtp-cache-rollback) |
| 11.7 | MTP 调度预算 | [第 18.4 节](#mtp-budget) |
| 11.8 | MTP 多卡执行与 CUDA Graph 适配 | [第 18.5 节](#mtp-tp-graph) |
| 12.1 | GPU Worker 进程组故障恢复 | [第 19.1 节](#worker-group-recovery) |
| 12.2 | 故障期间的请求处理 | [第 19.2 节](#requests-during-recovery) |
| 12.3 | C++ 推理协调进程自身的故障恢复 | [第 19.3 节](#coordinator-recovery) |
| 12.4 | 默认入口切换到进程后端 | [第 20.5 节](#default-backend) |
| 12.5 | 移除旧线程推理后端 | [第 20.6 节](#backend-retirement) |

</details>

<a id="decision-history"></a>

### 设计决策记录

以下记录对应设计讨论时间。实施进度与验收证据由 [TP 主表](../../project/TODO.md#tp-checklist) 维护。

| 日期 | 讨论范围与决定 |
| --- | --- |
| 2026-12-23 | 保留 Python 服务与独立 C++ 协调进程，按卡创建 Worker。公共框架负责请求管理、调度、采样和进程通信。开发依赖与验收进度分开处理 |
| 2026-12-24 | 明确资源归还、模型状态保存与最小必要同步原则。默认连续批处理，采用 FCFS、每轮 Token 预算和分块预填充 |
| 2026-12-25 | 按整体架构、公共框架、模型接入、高级功能与切换四部分组织讨论。明确按需分配、增长预留、混排与协调进程的线程分工 |
| 2026-12-26 | 确定 GPU 采样、提前提交、通信与模型接口，明确版本和稠密、MoE 实现隔离。确认权重切分、混合状态、CUDA Graph、MTP、异常恢复与后端切换方案。原 12 项架构讨论完成 |
| 2026-12-27 | 确认[公共显存管理器](#unified-gpu-memory-manager)按卡独立实例化，保留专用池和直接分配路径。[混合注意力统一缓存池](#hybrid-cache-pool)单独评估 |
| 2026-12-27 | 确认[抢占后默认重算](#preemption-resume)，优先复用有效前缀，保持输出连续。重新入队时[保留首次入队序号](#preemption-requeue)。整请求 Swap 留作后续扩展 |
| 2026-12-27 | 确认[请求优先级字段、授权与 HTTP 响应](#priority-validation)。Python 服务校验权限及参数，C++ 调度器使用校验通过的优先级 |
| 2026-12-27 | 确认[KV 容量超限的错误反馈](#kv-rejection-next)。返回 HTTP 400、最低需求、容量上限及缩短输入的建议 |
| 2026-12-27 | 确认[取消接口的兼容与反馈](#cancel-interface-details)。保留 DELETE 入口，唯一定位后异步受理，重复取消按同一提交幂等处理 |
| 2026-12-27 | 确认[入口限流与推理排队的分工](#entry-queue-boundary)。Python 服务校验、限流并转发，每个副本只保留 C++ 调度器的推理等待队列 |
| 2026-12-27 | 确认[空闲调度器的唤醒机制](#scheduler-wakeup)。各副本独立使用 C++ 条件变量，收到事件通知或到达最近期限时复查 |
| 2026-12-27 | 确认[入口按未结束请求总数限流](#entry-request-limit)。默认不限，可配置上限，满额返回 HTTP 503。网关处理客户端配额和 QPS 限制 |
| 2026-12-27 | 确认[最小合法分块与尾块](#prefill-chunk-limits)。普通文本无额外限制时最小为 1 个 Token，执行器上报限制，调度器选取最大合法中间块，允许合法短尾块 |
| 2026-12-27 | 确认[默认启用启动显存规划](#startup-memory-plan)。各卡独立评估，按副本联合选择并发数、每轮 Token 预算和缓存容量，预热验证后生效 |
| 2026-12-27 | 确认[每卡显存预算与安全预留](#startup-memory-utilization)。首版默认按本卡总显存的 90% 规划，支持手动调整，启动时核对实际空闲显存和预热峰值 |
| 2026-12-27 | 确认[并发数和每轮 Token 预算的初始档位](#startup-batch-defaults)对齐 vLLM V1，区分在线与离线。自动项按实际资源调整，允许档位之间的值，预热通过后生效 |
| 2026-12-27 | 确认[启动时的缓存容量保障标准](#startup-cache-capacity)。逐池保障单请求最大服务上下文，按并发数核算模型状态，剩余可用空间分配给 KV。容量不足时按占用来源调整自动项，优先降低每轮 Token 上限 |
| 2026-12-27 | 确认[启动参数选择规则](#startup-parameter-selection)。各副本采用首个满足全部约束且通过预热的组合，首版启动时不比较多组参数的性能 |
| 2026-12-27 | 确认[队首阻塞时的搜索上限](#head-of-line)。每轮默认最多向后检查 8 个请求，设为 0 关闭有限跳过，保留跨轮等待保护 |
| 2026-12-27 | 确认[等待保护](#request-starvation)的首版默认阈值为 5 秒，允许配置。达到阈值时获得保护候选资格 |
| 2026-12-27 | 确认[请求调度器的五个模块](#scheduler-modules)。准入与组批[共用四类资源预算](#scheduler-shared-budget)，新请求首块只计一次 |
| 2026-12-27 | 确认[公共缓存管理器的三类职责](#fig-cache-manager-functions)为 KV 页管理、前缀缓存管理和缓存淘汰管理。前缀索引登记与查询归入前缀缓存管理，保留现有代码结构和接口 |
| 2026-12-30 | 确认[进程后端随机 MTP](#mtp-verification)采用概率比值拒绝采样和残差补采样，保持普通 Decode 的目标分布。贪心验证规则不变 |

<details>
<summary>按讨论日期定位正文中的设计决定与待办边界</summary>

同一节可能跨多日讨论。日期表示确认设计方向或保留待办的时间，具体决定以链接所指段落为准。

**2026-12-23**

- 系统整体架构　[3.1](#one-worker-per-gpu) · [3.2](#python-service)
- GPU 工作进程管理　[6](#inference-coordinator) · [6.1](#gpu-worker-lifecycle)
- 请求生命周期管理　[7](#request-lifecycle) · [7.1](#request-id) · [7.2](#request-state) · [7.3](#request-state-authority) · [7.4](#request-state-transitions)
- 请求调度与连续批处理　[8](#request-scheduler)
- 进程通信与集合通信　[10](#ipc-protocol)
- 统一模型执行接口　[11](#model-executor)
- 公共采样框架　[12](#sampling)
- 开发、迁移与验收　[20](#development-and-validation)

**2026-12-24**

- 顶层架构设计原则　[2.2](#minimal-sync)
- GPU 工作进程管理　[6.1](#worker-local-load) · [6.3](#coordinator-execution-scope)
- 请求生命周期管理　[7.5](#execution-phase-transitions) · [7.5.1](#preemption-resume) · [7.5.2](#fig-chunked-prefill) · [7.6](#finish-reason) · [7.6.1](#finish-reason-update) · [7.6.2](#finish-reason-priority) · [7.7](#resource-state-transitions) · [7.7.2](#resource-state-unknown) · [7.7.3](#resource-generation) · [7.8.1](#phase-validity) · [7.8.2](#finish-reason-consistency) · [7.8.3](#state-resource-consistency) · [7.8.4](#phase-resource-consistency) · [7.9](#cancel-interface) · [7.10](#lifecycle-stop-scope) · [7.11](#stop-coordination) · [7.12](#nonblocking-cleanup) · [7.13](#request-retention)
- 请求调度与连续批处理　[8.1](#continuous-batching) · [8.2.1](#request-queues) · [8.2.2](#default-scheduling-policy) · [8.2.3](#request-priority) · [8.2.4](#head-of-line) · [8.2.5](#request-starvation) · [8.3.1](#max-batch) · [8.3.2](#round-token-constraints) · [8.4](#dynamic-prefill) · [8.5.1](#kv-page-demand) · [8.9](#startup-memory-plan)
- 协调进程内部的线程设计　[9.2](#batching-waits)
- 公共缓存与资源管理　[13.1](#resource-ownership) · [13.2](#release-idempotency) · [13.3](#model-resource-allocation) · [13.4.1](#model-release-notification) · [13.4.2](#model-release-feedback) · [13.4.3](#prefix-cache-ownership) · [13.5](#model-state-caching) · [13.5.1](#model-cache-roles) · [13.5.2](#model-cache-storage) · [13.5.3](#model-cache-timing) · [13.5.4](#model-cache-consistency) · [13.5.5](#model-cache-restore) · [13.5.6](#model-cache-eviction) · [13.6](#model-workspace) · [13.7](#graph-buffers)

**2026-12-25**

- 请求调度与连续批处理　[8.3](#admission-proposal) · [8.5.2](#kv-page-allocation) · [8.5.3](#kv-page-capacity) · [8.5.4](#kv-prefix-budget) · [8.6.1](#kv-prefill-shrink) · [8.6.2](#kv-demand-eviction) · [8.6.3](#kv-new-request-delay) · [8.6.4](#kv-preemption-trigger) · [8.7.1](#kv-minimum-pages) · [8.7.2](#kv-maximum-pages) · [8.7.3](#kv-rejection-timing) · [8.8](#mixed-batch)
- 协调进程内部的线程设计　[9.1](#coordinator-threads) · [9.2.1](#multi-request-admission) · [9.2.2](#worker-replies) · [9.2.3](#worker-connection-ownership) · [9.2.4](#request-kv-cleanup) · [9.2.5](#session-concurrency) · [9.3](#scheduling-overlap)
- 公共采样框架　[12.1](#sampling-placement)

**2026-12-26**

- 顶层架构设计原则　[2.1](#model-version-isolation)
- 协调进程内部的线程设计　[9.3](#scheduling-overlap)
- 进程通信与集合通信　[10.1](#ipc-commands) · [10.1.1](#ipc-message-format) · [10.1.2](#ipc-payload) · [10.1.3](#ipc-execute-batch) · [10.1.4](#ipc-reply-correlation) · [10.1.5](#ipc-timeout-retry) · [10.2](#ipc-extensions) · [10.3](#ipc-encoding) · [10.4](#ipc-collectives)
- 统一模型执行接口　[11.1](#executor-roles) · [11.2](#executor-selection) · [11.3](#executor-batch-io) · [11.4](#executor-signatures)
- 公共采样框架　[12.2](#tp-sampling) · [12.3](#sampling-async) · [12.4](#sampling-invalidated)
- Qwen3.5 模型架构　[14.1](#model-config-parsing) · [14.2](#hybrid-attention-execution)
- Qwen3.5 权重加载与多卡切分　[15](#vocab-layout) · [15.1](#embedding-layout) · [15.2](#full-attention-layout) · [15.3](#linear-attention-layout) · [15.4](#mlp-layout) · [15.5](#normalization-layout) · [15.6](#lm-head-layout) · [15.7](#weight-loading) · [15.8](#weight-validation) · [15.9](#parallel-weight-layout)
- Qwen3.5 混合状态管理　[16.1](#hybrid-cache-layout) · [16.2](#hybrid-cache-progress) · [16.3](#hybrid-request-isolation) · [16.4](#hybrid-multi-gpu)
- CUDA Graph 捕获与回放　[17.1](#graph-capture-replay) · [17.2](#graph-batch-selection) · [17.3](#graph-tp-execution)
- 多 Token 预测（MTP）　[18.1](#mtp-architecture) · [18.2](#mtp-verification) · [18.3](#mtp-cache-rollback) · [18.4](#mtp-budget) · [18.5](#mtp-tp-graph)
- 异常处理与故障恢复　[19.1](#worker-group-recovery) · [19.2](#requests-during-recovery) · [19.3](#coordinator-recovery)
- 开发、迁移与验收　[20.5](#default-backend) · [20.6](#backend-retirement)

**2026-12-27**

- 公共显存管理器与专用资源池　[13.3.1](#unified-gpu-memory-manager) · [混合注意力统一缓存池的评估范围](#hybrid-cache-pool)
- 抢占后的恢复策略　[7.5.1](#preemption-resume) · [重算示例](#fig-preemption-recompute) · [Swap 扩展范围](#preemption-swap)
- 抢占后的排队顺序　[8.2.2](#preemption-requeue) · [按原序号重新入队示例](#fig-preemption-requeue)
- 请求优先级　[8.2.3 字段、授权与 HTTP 响应](#priority-validation) · [准入顺序示例](#fig-request-priority)
- KV 容量超限　[8.7.4 请求拒绝后的错误反馈](#kv-rejection-next) · [检查时机](#fig-kv-rejection-timing)
- 主动取消　[7.9.1 旧客户端兼容与 HTTP 响应](#cancel-interface-details) · [外部 ID 复用示例](#fig-cancel-target)
- 入口与排队　[8.2.1 入口限流与推理排队的分工](#entry-queue-boundary) · [总数上限与 HTTP 503](#entry-request-limit) · [副本等待队列示例](#fig-request-queues)
- 调度器空闲等待　[8.6.3 条件变量、事件通知与定时唤醒](#scheduler-wakeup) · [逐轮复查与空闲唤醒](#fig-kv-reschedule)
- 分块 Prefill　[8.4 最小合法分块与尾块](#prefill-chunk-limits) · [分块选择示例](#fig-prefill-chunk-selection) · [启动预算下限](#running-prefill-gap)
- 启动显存规划　[8.9 每卡预算与安全预留](#startup-memory-utilization) · [在线与离线初始档位](#startup-batch-defaults) · [缓存容量保障标准](#startup-cache-capacity) · [参数选择规则](#startup-parameter-selection) · [各卡评估与副本预热](#fig-startup-memory-plan) · [自动计算与显式配置](#startup-memory-options)

</details>

**讨论与实施约定。** 架构、模块职责和资源安全问题逐项讨论，已确认的原则直接沿用。每次聚焦一个影响架构或行为的决定，记录结论与后续工作。实现细节按接口集中整理。

- **架构设计**由双方共同确定模块职责、进程边界和资源安全约束。
- **关键策略**由设计方给出完整建议、取舍和适用条件，由用户决策。
- **实现细节**随详细设计集中整理。字段、参数和错误码一并审阅，影响兼容性或资源安全的分歧单独提出。

<a id="open-decisions"></a>

## 附录 C　待细化问题与实施验证

架构设计已确定的行为继续适用。下表列出需要再做选择或实测的边界，详细范围和验收状态见各节关联的待办。

| 范围 | 已确定的行为 | 仍需细化或验证 |
| --- | --- | --- |
| [入口与排队](#entry-queue-boundary) | Python 服务[校验优先级与权限](#priority-validation)，按[未结束请求总数](#entry-request-limit)限流并转发。各副本独立排队和准入，抢占后[保留首次入队序号](#preemption-requeue)，空闲时[通过条件变量等待事件或到期](#scheduler-wakeup) | 验证并发限流、名额归还、等待前后事件不遗漏及定时唤醒。入口 Token 总量限流留作扩展 |
| [队首阻塞与等待保护](#head-of-line) | 每轮默认最多向后检查 8 个请求，设为 0 关闭有限跳过。[等待保护](#request-starvation)独立生效，默认阈值为 5 秒，可配置 | 验证[等待保护的触发边界](../../project/TODO.md#tp-04l9a)和搜索边界，并[对比四种搜索上限](../../project/TODO.md#tp-04l8c) |
| [错误与取消](#cancel-interface-details) | 按单次提交异步取消，兼容旧入口，重复取消幂等处理。[确认 KV 容量超限时返回 HTTP 400](#kv-rejection-next) | 联调[外部 ID 复用后的取消响应](#fig-cancel-target) |
| [分块与抢占](#dynamic-prefill) | 按执行器上报的限制选择[合法中间块和尾块](#prefill-chunk-limits)，保留未抢占请求的执行阶段，正式抢占后[默认重算缺失部分](#preemption-resume) | 验证对齐边界、短尾块与跨轮续算。单独评估[整请求 Swap 的适用条件与开销](#preemption-swap) |
| [启动显存规划](#startup-memory-plan) | 默认按[每卡总显存的 90%](#startup-memory-utilization)规划。按[在线与离线档位](#startup-batch-defaults)选初值，[保障单请求最大服务上下文](#startup-cache-capacity)，采用[首个满足约束且通过预热的组合](#startup-parameter-selection)，显式上限冲突时报错 | 验证实际预热峰值、调整顺序和停止条件。动态安全余量、默认档位优化及多组参数自动调优单独评估 |
| [公共显存管理](#unified-gpu-memory-manager) | 每卡独立管理，保留各专用池和直接分配路径 | 单独评估[混合注意力统一缓存池](#hybrid-cache-pool) |
| [通信与回收](#ipc-retry-candidates) | 按操作语义重试并保证归还幂等 | 超时与重试参数、[回收记录保留期](#request-retention) |
| [可选扩展](#model-cache-cow) | 完整 KV 页共享引用，线性状态复制快照 | 写时复制、[休眠与唤醒](#model-sleep)、[大规模 TP 的线性注意力布局](#linear-attention-large-tp) |
| [高级功能](#graph-batch-selection) | 按可用规格回放，条件不满足时安全回退 | 捕获规格、预热代价、[MTP 与图适配](#mtp-tp-graph)的性能验证 |

<a id="figure-index"></a>

## 附录 D　图示索引与原图号

按正文顺序列出 132 张图。原有 124 张图保留原锚点，新增[请求全流程图](#fig-request-journey)、[抢占后重算示例](#fig-preemption-recompute)、[调度器模块分工图](#fig-scheduler-modules)、[重新入队示例](#fig-preemption-requeue)、[Prefill 分块选择图](#fig-prefill-chunk-selection)、[启动显存规划图](#fig-startup-memory-plan)、[本卡显存管理分工图](#fig-worker-memory-manager)和[公共缓存管理器职责图](#fig-cache-manager-functions)。点击图名可跳到正文，展开对应主题后，按“原编号”列查找旧图。

<details>
<summary>系统架构与进程管理（5 张）</summary>

| 图号与内容 | 原编号 |
| --- | --- |
| [图 1　单副本 TP4 的六个主要进程](#fig-processes) | 原图 1 |
| [图 2　公共框架与各版本稠密、MoE 模型的实现边界](#fig-model-isolation) | 原图 101 |
| [图 3　一个请求经过的模块与关键决策](#fig-request-journey) | 新增 |
| [图 4　TP4 各卡独立准备权重，协调进程确认全组就绪后接单](#fig-worker-lifecycle) | 原图 2 |
| [图 5　TP2 中，只有依赖归约结果的计算需要等待该结果](#fig-minimal-sync) | 原图 21 |

</details>

<details>
<summary>请求生命周期（21 张）</summary>

| 图号与内容 | 原编号 |
| --- | --- |
| [图 6　复用外部 ID 时如何区分两次提交](#fig-request-id) | 原图 4 |
| [图 7　谁能修改公共请求状态](#fig-state-authority) | 原图 5 |
| [图 8　五种主状态与七条允许的转换](#fig-transitions) | 原图 6 |
| [图 9　同一次 `RUNNING` 期间允许的执行阶段转换](#fig-phase-transitions) | 原图 7 |
| [图 9a　复用的前缀越长，恢复时需要计算的位置越少](#fig-preemption-recompute) | 新增 |
| [图 10　四轮预填充只发生一次从 `PREFILL` 到 `DECODE` 的转换](#fig-chunked-prefill) | 原图 8 |
| [图 11　请求生命周期管理模块如何确定唯一的结束原因](#fig-finish-reason) | 原图 9 |
| [图 12　单个 GPU Worker 正常回收请求资源的两条路径](#fig-resource-transitions) | 原图 10 |
| [图 13　如何根据核实结果处理未知的资源状态](#fig-resource-unknown) | 原图 11 |
| [图 14　同一请求重新分配资源后，如何处理上一代迟到的归还确认](#fig-resource-generation) | 原图 12 |
| [图 15　运行中确认取消时，其他模块能读到的主状态与结束原因](#fig-finish-reason-consistency) | 原图 13 |
| [图 16　正式抢占后，保留原资源和归还资源的两条路径](#fig-preemption-resources) | 原图 14 |
| [图 17　单卡首次准入后分配资源，再开始预填充的示例](#fig-admission-resources) | 原图 15 |
| [图 18　任一卡的资源状态未知时，请求如何收尾](#fig-unknown-finishing) | 原图 16 |
| [图 19　TP4 预填充期间，Worker 2 分配资源与其他三张卡的本地计算可以重叠](#fig-worker-overlap) | 原图 17 |
| [图 20　TP2 的一次 Decode 任务如何跨越多个模型层](#fig-decode-coordination) | 原图 18 |
| [图 21　断连与主动取消如何定位原请求](#fig-cancel-target) | 原图 22 |
| [图 22　同一 TP 组处理 A、B、C 时，哪些任务可以继续](#fig-fault-scope) | 原图 23 |
| [图 23　普通取消与通信故障的处理路径](#fig-stop-coordination) | 原图 24 |
| [图 24　TP4 中请求 A 等待最后一张卡归还资源时，请求 B 可以继续执行](#fig-request-cleanup) | 原图 20 |
| [图 25　请求对象和本卡回收记录各自按条件清理](#fig-request-retention) | 原图 27 |

</details>

<details>
<summary>调度与准入（34 张）</summary>

| 图号与内容 | 原编号 |
| --- | --- |
| [图 25a　请求调度器的五个模块与共享预算](#fig-scheduler-modules) | 新增 |
| [图 26　连续批处理中的请求加入与退出](#fig-continuous-batching) | 原图 39 |
| [图 27　等待队列、运行集合与本轮计算批次](#fig-request-queues) | 原图 40 |
| [图 27a　D 被抢占后按首次入队序号排回 C 与 E 之间](#fig-preemption-requeue) | 新增 |
| [图 28　FCFS 与优先级调度的准入顺序](#fig-request-priority) | 原图 41 |
| [图 29　队首资源不足时的有限跳过](#fig-head-of-line) | 原图 42 |
| [图 30　等待保护与逻辑预留](#fig-request-starvation) | 原图 43 |
| [图 31　本轮用量、下一步预留与新请求准入](#fig-resource-admission) | 原图 65 |
| [图 32　副本并发上限与本轮计算批次](#fig-max-batch) | 原图 44 |
| [图 33　调度器构建本轮执行计划的四类约束](#fig-round-token-constraints) | 原图 47 |
| [图 34　启动时确定上限与运行时逐轮分配](#fig-round-token-limit) | 原图 45 |
| [图 35　Prefill 与 Decode 的共享预算计数示例](#fig-round-token-counting) | 原图 46 |
| [图 36　分块之间重新调度与跨轮续算](#fig-chunked-prefill-scheduling) | 原图 48 |
| [图 37　根据剩余预算动态调整 Prefill 分块](#fig-dynamic-prefill) | 原图 49 |
| [图 37a　按剩余输入和执行限制选择 Prefill 分块](#fig-prefill-chunk-selection) | 新增 |
| [图 38　尾页余量与新增 KV 页数](#fig-kv-page-demand) | 原图 50 |
| [图 39　进程后端按需逐轮分配 KV 页](#fig-kv-page-allocation) | 原图 51 |
| [图 40　KV 页的立即可用容量与回收后可用容量](#fig-kv-page-capacity) | 原图 52 |
| [图 41　前缀缓存命中后的 GPU 页预算](#fig-kv-prefix-budget) | 原图 53 |
| [图 42　KV 页不足时优先缩小 Prefill 分块](#fig-kv-prefill-shrink) | 原图 54 |
| [图 43　按最小执行需求回收 KV 页](#fig-kv-demand-eviction) | 原图 55 |
| [图 44　逐轮复查与空闲唤醒](#fig-kv-reschedule) | 原图 56 |
| [图 45　所有运行中请求均因缺页无法推进时的处理](#fig-kv-progress) | 原图 57 |
| [图 46　从抢占评估到正式抢占](#fig-kv-preemption-trigger) | 原图 58 |
| [图 47　FCFS 与优先级模式下的抢占对象](#fig-kv-preemption-selection) | 原图 59 |
| [图 48　按 KV 页缺口确定抢占数量](#fig-kv-preemption-count) | 原图 60 |
| [图 49　分块 Prefill 的最低 KV 页需求](#fig-kv-minimum-pages) | 原图 61 |
| [图 50　同一页池的三种容量](#fig-kv-maximum-pages) | 原图 62 |
| [图 51　KV 页容量上限的上报与使用](#fig-kv-capacity-report) | 原图 63 |
| [图 52　入队前检查与排队期间复查](#fig-kv-rejection-timing) | 原图 64 |
| [图 53　方案 B 同批混排与分轮执行对照](#fig-mixed-batch) | 原图 66 |
| [图 54　Decode 优先分配预算，Prefill 动态使用余量](#fig-mixed-batch-budget) | 原图 67 |
| [图 55　运行中的 Prefill 请求轮转使用剩余预算](#fig-prefill-rotation) | 原图 68 |
| [图 55a　从各卡显存评估到副本预热](#fig-startup-memory-plan) | 新增 |

</details>

<details>
<summary>线程、通信、执行与采样（23 张）</summary>

| 图号与内容 | 原编号 |
| --- | --- |
| [图 56　C++ 推理协调进程的三个核心工作线程](#fig-coordinator-threads) | 原图 69 |
| [图 57　GPU 计算期间接收新请求和取消事件](#fig-thread-events) | 原图 70 |
| [图 58　A 正在解码时，同一副本如何准入 B](#fig-multi-request-admission) | 原图 71 |
| [图 59　Worker 应答乱序接收与按需汇总](#fig-worker-replies) | 原图 72 |
| [图 60　GPU Worker 控制连接与同步保护范围](#fig-worker-connection-ownership) | 原图 73 |
| [图 61　A 收尾时保留 B 的 KV 和共享前缀](#fig-request-kv-cleanup) | 原图 74 |
| [图 62　同一常驻会话中提交 B 并分别返回 A、B 的结果](#fig-session-concurrency) | 原图 75 |
| [图 63　CPU 提前提交一轮，Worker 满足依赖后执行](#fig-scheduling-overlap) | 原图 76 |
| [图 64　一条批次指令共用一个消息头，每个请求各有一条记录](#fig-ipc-header) | 原图 82 |
| [图 65　一条 ExecuteBatch 指令如何安排两个请求](#fig-ipc-execute-batch) | 原图 81 |
| [图 66　普通 TP 混合批次中各卡独立反馈，Rank 0 异步回报采样结果](#fig-ipc-batch-reply) | 原图 84 |
| [图 67　TP4 中按需查询 Worker 2 上的请求 A](#fig-ipc-query-state) | 原图 83 |
| [图 68　同一会话内，乱序应答按原指令和请求分别处理](#fig-ipc-reply-correlation) | 原图 85 |
| [图 69　模型特殊能力如何接入公共协议](#fig-ipc-extensions) | 原图 86 |
| [图 70　两条通信链路的编码格式](#fig-ipc-encoding) | 原图 87 |
| [图 71　通信组管理与卡间集合通信](#fig-ipc-collectives) | 原图 88 |
| [图 72　从公共指令到下一个 Token](#fig-executor) | 原图 3 |
| [图 73　执行器的选择、创建与复用](#fig-executor-selection) | 原图 89 |
| [图 74　批次输入、输出及异常反馈](#fig-executor-batch-io) | 原图 90 |
| [图 75　批次提交、前向完成与缓冲区复用](#fig-executor-completion) | 原图 91 |
| [图 76　普通 TP 的各卡一致性采样与 Rank 0 广播](#fig-tp-sampling) | 原图 80 |
| [图 77　批次重排后按请求映射组装 Decode 输入](#fig-decode-mapping) | 原图 77 |
| [图 78　提前提交后 A 的续算失效，B 继续执行](#fig-sampling-invalidated) | 原图 78 |

</details>

<details>
<summary>资源与缓存（15 张）</summary>

| 图号与内容 | 原编号 |
| --- | --- |
| [图 79　A 归还独占 KV 页并解除共享前缀引用，B 继续使用共享页](#fig-resource-ownership) | 原图 25 |
| [图 80　Worker 2 重发归还确认，B 的共享引用保持不变](#fig-release-retry) | 原图 26 |
| [图 81　TP2 中公共缓存管理器和模型执行器分别在本卡分配资源](#fig-model-resource-allocation) | 原图 28 |
| [图 81a　本卡显存管理器与资源所有者的分工](#fig-worker-memory-manager) | 新增 |
| [图 82　请求 A 的结束指令与进程内回收通知](#fig-model-release-notification) | 原图 29 |
| [图 83　执行器立即反馈，Worker 继续处理独立任务并检查回收进度](#fig-model-release-feedback) | 原图 30 |
| [图 84　请求 A 结束、请求 B 继续读取和快照存储回收](#fig-prefix-cache-ownership) | 原图 31 |
| [图 85　现有线程后端公共循环如何确定 Qwen3.5 的可复用前缀](#fig-thread-prefix-cache) | 原图 32 |
| [图 85a　公共缓存管理器的三类职责](#fig-cache-manager-functions) | 新增 |
| [图 86　前缀缓存的本卡校验、组内协商与结果反馈](#fig-cache-roles) | 原图 33 |
| [图 87　完整 KV 页共享引用，卷积历史和递归状态分别复制](#fig-model-cache-storage) | 原图 34 |
| [图 88　相同 Token 间隔在不同 KV 页长下对应的页数](#fig-snapshot-interval) | 原图 35 |
| [图 89　从 Prefill 到 Decode 按累计已计算的 Token 数保存快照](#fig-snapshot-timing) | 原图 36 |
| [图 90　同一张 GPU 上的批内共享、并发隔离和串行复用](#fig-model-workspace) | 原图 37 |
| [图 91　CUDA Graph 固定缓冲区的保留、重新分配与释放](#fig-graph-buffers) | 原图 38 |

</details>

<details>
<summary>模型架构、权重与混合状态（18 张）</summary>

| 图号与内容 | 原编号 |
| --- | --- |
| [图 92　从模型配置到本卡权重加载计划](#fig-model-config-parsing) | 原图 93 |
| [图 93　加载时生成逐层执行计划，推理时按层执行](#fig-hybrid-attention-execution) | 原图 104 |
| [图 94　普通 TP4 按词表切分 LM Head](#fig-vocab-layout) | 原图 79 |
| [图 95　普通 TP4 的输入 Embedding 查表](#fig-embedding-layout) | 原图 92 |
| [图 96　TP2 全注意力头分工与输出合并](#fig-full-attention-layout) | 原图 94 |
| [图 97　TP2 线性注意力按 K 头分组与输出合并](#fig-linear-attention-layout) | 原图 95 |
| [图 98　TP2 稠密 MLP 按中间通道切分与输出合并](#fig-mlp-layout) | 原图 96 |
| [图 99　TP2 两张卡独立执行 MLP 前的归一化](#fig-normalization-layout) | 原图 97 |
| [图 100　TP2 输入与输出共用本卡词表分片](#fig-tied-vocab) | 原图 98 |
| [图 101　各 GPU Worker 按本卡计划独立加载权重](#fig-weight-loading) | 原图 99 |
| [图 102　Qwen3.5 多卡权重校验与失败清理](#fig-weight-validation) | 原图 100 |
| [图 103　普通 DP2 × TP2 的副本内切分](#fig-dp-weights) | 原图 102 |
| [图 104　Attention DP4/EP4 的专家分配与结果回传](#fig-ep-weights) | 原图 103 |
| [图 105　按请求和层号定位本卡活动缓存](#fig-hybrid-cache-layout) | 原图 105 |
| [图 106　第二个 Prefill 分块何时计入有效进度](#fig-hybrid-cache-progress) | 原图 106 |
| [图 107　批次换序与请求替换时的状态归属](#fig-hybrid-request-isolation) | 原图 107 |
| [图 108　TP2 从离散快照中选择共同恢复位置](#fig-hybrid-common-position) | 原图 108 |
| [图 109　TP4 重新准入后恢复共同前缀的两个确认点](#fig-common-restore) | 原图 19 |

</details>

<details>
<summary>高级功能、故障恢复与迁移（16 张）</summary>

| 图号与内容 | 原编号 |
| --- | --- |
| [图 110　GPU Worker 在预热时捕获，在执行前选择回放或 Eager](#fig-graph-capture-replay) | 原图 109 |
| [图 111　普通 Decode 的精确匹配、向上补齐与 Eager 回退](#fig-graph-batch-selection) | 原图 110 |
| [图 112　TP4 统一选择执行模式，各卡独立推进](#fig-graph-tp-execution) | 原图 111 |
| [图 113　公共 MTP 框架与模型执行器的职责划分](#fig-mtp-architecture) | 原图 112 |
| [图 114　一次主模型前向验证四个候选 Token](#fig-mtp-verification) | 原图 113 |
| [图 115　拒绝候选 C 后，三类缓存统一恢复到 B](#fig-mtp-cache-rollback) | 原图 114 |
| [图 116　主模型按 K + 1 计数，预测资源独立管理](#fig-mtp-budget) | 原图 115 |
| [图 117　同一请求按轮切换 MTP 与普通 Decode](#fig-mtp-round-fallback) | 原图 116 |
| [图 118　启动预算下限与本轮 MTP 验证用量](#fig-mtp-startup-budget) | 原图 117 |
| [图 119　TP4 验证同一候选序列，各卡保留同一前缀](#fig-mtp-tp-verify) | 原图 118 |
| [图 120　TP 组为主模型验证选择 CUDA Graph 或 Eager](#fig-mtp-graph-selection) | 原图 119 |
| [图 121　故障 TP 组的有限自动重建与恢复接单](#fig-worker-group-recovery) | 原图 120 |
| [图 122　TP4 故障时按请求进度处理](#fig-requests-during-recovery) | 原图 121 |
| [图 123　协调进程崩溃后由 Python 服务重建故障副本](#fig-coordinator-recovery) | 原图 122 |
| [图 124　分批切换期间，启动时如何选择默认后端](#fig-default-backend) | 原图 123 |
| [图 125　旧线程推理后端的移除条件与验收流程](#fig-backend-retirement) | 原图 124 |

</details>

[返回目录](#contents)
