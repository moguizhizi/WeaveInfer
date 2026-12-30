# WeaveInfer 进程推理架构迁移实施计划

[架构设计](QWEN35_PROCESS_MIGRATION.md#contents) · [验收主表](../../project/TODO.md#tp-checklist) · [依赖清单](../../project/TODO.md#tp-04a)

**按[两阶段交付范围](QWEN35_PROCESS_MIGRATION.md#delivery-scope)执行。** 保留十个实施步骤的原编号。当前只为公共框架、Qwen3.5 和现有兼容模型（Qwen3、Qwen2 MoE）执行第 1～8 步及第 9 步的故障恢复。第 9 步的全项目扩展与第 10 步暂不开发。

每项功能都要接入正式进程路径，在[验收主表](../../project/TODO.md#tp-checklist)中分别记录证据。当前范围完成或仅剩外部验证时，汇总待验证项和阻塞条件。后续阶段待用户明确恢复后再启动。仍待决策的参数和候选优化见[待细化问题](QWEN35_PROCESS_MIGRATION.md#open-decisions)。

Qwen3.5-4B 单卡是首个模型验证目标。按[第 20.2 节](QWEN35_PROCESS_MIGRATION.md#model-integration)，先让现有 Qwen3 通过统一接口执行，验证公共框架能够服务不同模型。其后依次完善请求与资源生命周期、协调进程三个核心线程、通信连接独占与大锁移除、连续批处理和多请求状态隔离，再扩展多卡与高级功能。按依赖连续开发，可以合并送测，逐项验收。旧线程路径在切换前保留作独立对照。

### 进程上下文实施更新（EP-14）

[单请求有效上下文](QWEN35_PROCESS_MIGRATION.md#process-context-limit)覆盖普通 TP 与 Attention DP/EP。
下文早期任务中的 2048 位置、16 页和固定页池描述保留为当时的对照规格。当前按加载时确定的上限计算页数，分块大小独立配置。

| 模块 | 语言与职责 |
| --- | --- |
| 服务、命令行和恢复入口 | Python 透传上下文与页池参数，校验启动及恢复回执，按实际限制提供拒绝提示 |
| 协调器与消息协议 | C++ 读取模型上限、选择预热候选、传递并复核容量，在准入前独立检查输入驻留和生成位置 |
| GPU Worker 与模型执行器 | C++ 按加载上限规划 KV、前缀候选、图页表和预测缓存。复用已有 CUDA C++ 算子与集合通信，保持线程后端的配置语义 |
| 验证 | Python 模拟入口与回执。C++ 主机用例核对加载帧、容量反馈、四轮分块与 Decode。M3 分别编译、实机验证普通 TP、Attention DP/EP，再复测长前缀回载 |

当前交付和待验收范围见 [EP-14](../../project/TODO.md#ep-14) 与 [KV-19G17](../../project/TODO.md#kv-19g17)。

<a id="rollout-inventory"></a>

## 一、十阶段依赖与交付

[设计与正式入口逐章对照](IMPLEMENTATION_CHECKLIST.md#migration-audit) · [模型、格式、设备与调用入口清点](IMPLEMENTATION_CHECKLIST.md#process-entry-inventory)

先按正式调用路径识别缺失功能，再查主表确认验收对象。已在正式入口接通的范围直接安排构建和运行验证。相同功能的离线判读、主机协议检查、设备结果和性能各自留证，不按待办行数计算开发完成率。

实线表示当前开发依赖。故障检查、资源清理和旧入口回归从首次接入开始。虚线后的任务暂不执行。

```mermaid
flowchart TD
    A["1 公共框架与单卡生成"] --> B["2 请求与资源生命周期"]
    B --> C["3 并发通信"]
    C --> D["4 连续批处理"]
    B --> E["5 多卡切分"]
    B --> F["6 前缀与分层缓存"]
    D --> G["7 异步采样"]
    E --> G
    D --> H["8 CUDA Graph 与 MTP"]
    E --> H
    F --> H
    G --> H
    H --> I["9 当前模型和服务的故障恢复"]
    I -.-> Later["9 全项目扩展（暂不开发）"]
    Later -.-> J["10 默认切换与旧后端退出（暂不开发）"]
```

| 阶段 | 实现顺序和范围 | 验收对象与证据 |
| --- | --- | --- |
| 1 | C++ 公共执行接口、常驻协调进程、Qwen3 统一接口迁移、Qwen3.5 稠密单卡、GPU 贪心采样、显式进程入口 | [TP-04B](../../project/TODO.md#tp-04b) 至 TP-04F。分别检查接口、加载、生成、回收和入口，见第二节 |
| 2 | 生命周期模块独占状态写权限，逐卡维护代次、回收记录和本卡显存预算。保留专用页池和模型状态池 | TP-04R/S/T/U/V/Y/Z/AA/AB/AD。重放取消、迟到应答和重复归还，验证设备停止访问后才归还，未知资源隔离 |
| 3 | 服务、调度控制、Worker 通信分工。服务用 JSON，Worker 用二进制。取消首尾常规全组查询、顺序收包、通信大锁和会话串行等待 | TP-04M/P/Q/L3/L27。制造慢卡、乱序响应和断连，核对指令归属、无关请求进度及集合通信顺序 |
| 4 | 按[五个模块](QWEN35_PROCESS_MIGRATION.md#scheduler-modules)实现 C++ 请求调度器，准入与组批共用并发、Token、KV 页和模型状态预算。默认连续批处理和 FCFS，授权后才启用优先级。优先保障运行中请求，动态缩小 Prefill，允许混排 | TP-04K/L/X/AE。核对[新请求首块只计一次](../../project/TODO.md#tp-04l13e)。覆盖默认 90% 规划比例、队头后最多检查 8 项及关闭、5 秒保护、每副本一个保护对象、Decode 优先、抢占重算与原序入队 |
| 5 | TP2 后 TP4。Embedding 按词表分片并求和，LM Head 分词表，全注意力按头与门控配套，线性注意力按 K 头分组，MLP 按中间维切分，归一化复制 | TP-01/02/03/04G。核对有效行、填充、不均分、逐卡缓存、采样结果一致性及通信开销。各卡独立执行，仅按数据依赖同步 |
| 6 | GPU 前缀复用先行，再接 CPU 和磁盘。完整 KV 页共享只读引用，卷积历史和递归状态复制快照 | TP-04H/I/S26。核对共同有效恢复点、部分命中、回载失败重算、淘汰与并发引用。不同位置的快照不能拼接 |
| 7 | 公共 GPU 采样，先由 Rank 0 采样广播。全组分数与随机状态一致性验证后接入各卡一致采样，仅 Rank 0 回报。以设备映射提前提交一轮 | TP-04O/L28。检查请求独立随机状态、重排、EOS、取消与失效输出，保留清理记录，核对 CPU 与 GPU 的实际重叠 |
| 8 | Decode 预热捕获，精确匹配优先，填充行隔离，TP 组执行前统一回退。MTP 默认关闭，验证 K 个候选和额外位置 | TP-04AJ1 至 TP-04AQ。核对跨规格、失效图、拒绝后混合状态回退、预算不足转普通 Decode，分别对比 Eager 和普通生成 |
| 9 · 当前 | 区分 Worker 组与协调器故障，覆盖当前模型和服务入口，包括单副本 HTTP 协调进程重建 | TP-04AR1/AS1/AT1、[TP-04AT3b](../../project/TODO.md#tp-04at3b)。验证等待请求保留、未输出的 Prefill 重启、Decode 故障终止及资源隔离 |
| 9 · 暂不开发 | 将进程后端扩展至其余模型、平台和存量能力。保留其他架构及 MoE、多模态、量化、权重卸载、CPU 混合、非 CUDA 平台和 DP、Attention DP/EP、PD 的全项目覆盖要求 | TP-04A。恢复后按模型、格式、平台、入口逐项留证。当前模型已确认的功能与现有兼容回归仍按原范围执行 |
| 10 · 暂不开发 | 仅为通过验证的组合切换默认入口。全部保留能力验收并完成切换后，保存可回滚版本和构建信息，再移除旧推理后端 | TP-04J/AU1 至 AU14、TP-04。干净构建、安装发行包、入口逐项回归，覆盖 Qwen3、Qwen2 MoE、DP/EP、PD。保留无关线程与通用算子 |

<a id="m1-m2-handoff"></a>

### M1、M2 编码范围与 M3 验证顺序

本轮按[当前阶段](QWEN35_PROCESS_MIGRATION.md#delivery-scope)交接。M1、M2 覆盖上表第 1～8 步及第 9 步的当前模型故障恢复。以[主表](../../project/TODO.md#tp-checklist)逐项区分代码接入、离线检查和设备验收。本轮已在授权服务器完成[八阶段测试计划](M3_TEST_PLAN.md)规定的场景组。具体设备、模型和未覆盖的独立验收条件见[交付评审](../../project/TODO.md#m3-progress)。以下为复验时的依赖顺序。

1. **构建与主机回归。** 分开核对[主机目标](../../project/TODO.md#tp-04a1)和 [CUDA 目标](../../project/TODO.md#tp-04a2)。从控制契约开始，验证命令与应答归属、超时、取消、跨代回执及资源回滚。用主机模拟回执验证[普通 TP 交错归还](#tp-resident-room)、[四卡缩短恢复](#tp-retry-batch)和[专家卡余量](#expert-prefix-room)，确认过期证据不能增加可用页。
2. **单卡基线。** 从[首轮 Qwen3.5-4B](#first-round-tasks)的短、长、短三次生成开始。再用常驻入口检查并发混排、跨页续算、抢占恢复、前缀复用和回收。分别验证稠密及 MoE 的单卡路径。Qwen3 与 Qwen2 MoE 的旧入口和显式常驻组批分开回归。
3. **多卡与高级功能。** 稠密 TP2、TP4 核对权重分片、逐卡缓存、集合通信和采样结果。按支持组合分别对照 Eager 与 Decode Graph、普通生成与贪心 MTP。[随机 MTP](#mtp-random-review)单独验证目标分布、停止和回退。[MoE 专家组](#tp-moe-ep-generation)检查 TP=1 的 EP2、EP4，使用 Eager，关闭 Graph 与 MTP。先验[启动容量与失败重载](#ep-startup-gate)，再对照关闭前缀缓存和开启[归属卡前缀复用](#expert-prefix)的结果，最后分开验证[EP2 主机回载与 EP4 磁盘回载](#expert-prefix-tiers)。
4. **故障与性能。** 注入慢卡、断连和进程退出，分别复验 [Worker 组](../../project/TODO.md#tp-04ar1)与[协调进程](../../project/TODO.md#tp-04at3b)重建、请求终态和资源隔离。正确性通过后，采集[调度重叠时间线](#continuation-timeline)并执行[固定负载三路采样对照](#sampling-comparison)。[普通 TP](QWEN35_PROCESS_MIGRATION.md#tp-sampling)在一致性验证前保持 Rank 0 采样并广播。

**保留的限制。** 当前常驻执行器采用 FP16，每页 128 个位置，按[加载时确定的上下文上限](QWEN35_PROCESS_MIGRATION.md#process-context-limit)规划容量。[非整数页映射与独立增长的异构页池](#kv-pool-geometry)、[同组在线扩缩容](../../project/TODO.md#tp-04l23e)没有对应的设备执行路径。[随机 MTP 条件分布试验](../../project/TODO.md#tp-04an8)限合成 MoE 的小词表第二步。4B 的[拒绝后续算](../../project/TODO.md#tp-04an8e)仅验证功能。以上结果不触发默认入口切换。

<a id="first-round-tasks"></a>

## 二、首轮分工

以 Qwen3.5-4B 稠密文本、TP1、FP16 权重和 KV、Eager、单活动请求、贪心生成 16 个 Token 为基线。关闭前缀复用、分层缓存、Graph 与 MTP。固定输入长度加最大输出长度减一不超过 2048，长上下文扩展另按 EP-14 验收。模型只加载一次，连续运行短 A、长 B、短 A，三次请求使用独立 UUID。

```mermaid
flowchart TD
    I["1.2 入口清单"] --> J["1.3 公共契约"]
    J --> C["1.4 至 1.6 注册、协调与 Qwen3 接入"]
    J --> M["1.7 至 1.9 配置与加载"]
    I --> M
    J --> R["1.10 至 1.11 资源与状态"]
    M --> L["1.12 至 1.14 混合前向"]
    R --> L
    J --> S["1.15 采样"]
    C --> G["1.16 至 1.18 生成与入口"]
    L --> G
    S --> G
    G --> V["1.19 集成验收"]
    B["1.1 对照输入与结果"] --> V
```

表中依赖省略首位 1。每行可独立分工，交付物用于定位失败环节。

| 编号 | 负责模块及技术 | 依赖 | 交付物和检查点 |
| --- | --- | --- | --- |
| 1.1 | 对照组，Python 测试与旧线程入口 | 无 | 固定模型版本、模板、Token ID、EOS、精度与种子，保存完整输出和候选 |
| 1.2 | 入口组，Python、C++、打包配置 | 无 | 按 CLI、HTTP、直接调用、平台与格式列依赖、替代路径及待确认范围 |
| 1.3 | 框架组，C++17 | 2 | [七个接口](QWEN35_PROCESS_MIGRATION.md#executor-signatures)、17 类错误、可移动完成句柄。验证提交失败和完成失败分离 |
| 1.4 | 框架组，C++ | 3 | Worker 本地注册与工厂。未注册、重复注册、模型与变体不匹配均显式拒绝 |
| 1.5 | 通信组，C++ | 3 | 下发加载与批次计划，按会话、序号和 Worker 匹配应答，检查短包和旧代次 |
| 1.6 | 框架及模型组，C++、CUDA C++ | 4、5 | [拆分 Qwen3 初始化与首次前向](../../project/TODO.md#tp-04b16)，[接入七个公共操作](../../project/TODO.md#tp-04b17)，[统一协调器生成流程](../../project/TODO.md#tp-04b18)。保留现有通信、采样及取消语义，[单独回归 Qwen2 MoE](../../project/TODO.md#tp-04b19) |
| 1.7 | 模型组，C++ | 3 | [解析文本配置、RoPE 和逐层注意力类型](#qwen35-config)，拒绝不匹配架构，结合第 1.8 项的文件头生成本卡加载计划 |
| 1.8 | 加载组，C++ | 2 | [按本卡计划读取权重](#qwen35-weight-loading)，校验类型、区间和三维卷积布局 |
| 1.9 | 模型组，C++、CUDA Runtime | 4、7、8 | 按层加载真实权重，核对词表、共享权重、缺失张量及失败清理 |
| 1.10 | 资源组，C++、CUDA Runtime | 3 | 本卡显存申请、统计和预算接口，确认释放后恢复额度，保留专用池 |
| 1.11 | 资源组，C++ | 7、10 | 上下文按 UUID 和代次隔离，分开管理 KV、卷积历史与递归状态 |
| 1.12 | 模型组，C++、CUDA C++ | 9、11 | 全注意力的 Q/K 归一化、位置编码、门控与分页追加，检查跨页边界 |
| 1.13 | 模型组，C++、CUDA C++ | 9、11 | 线性注意力的卷积历史与递归更新，验证整段和分块结果 |
| 1.14 | 模型组，C++、CUDA C++ | 12、13 | 按层计划串接注意力、MLP、残差、归一化与词表输出，检查首步分数 |
| 1.15 | 采样组，CUDA C++ | 3 | 设备端有效词表贪心选择，核对相同分数、无效行和越界 |
| 1.16 | 通信及模型组，C++ | 5、6、14、15 | 首次 Prefill 只算一次，逐步 Decode，分开记录已计算位置与已生成步 |
| 1.17 | 资源组，C++ | 11、16 | 结束、取消和失败后的资源确认，重复结束、旧代次和卸载保护 |
| 1.18 | 入口组，Python、C++ | 16、17 | 正式进程入口显式选择，CLI、HTTP 使用相同模型校验，拒绝未支持组合 |
| 1.19 | 验收组，Python | 1、6、18 | 核对真实 Worker、首 Token、完整 16 步、A/B/A、取消、故障、卸载重载与旧路径回归 |

## 三、证据与切换条件

- 代码交付前审查模型边界、输入范围、设备依赖、异步寿命和错误路径。不同架构版本、同版稠密与 MoE 分开维护。共用框架和通用算子。
- 服务器构建和 GPU 功能各自验收。测试在后台运行，每脚本最多 50 个独立用例，独立目录保留 PID、命令、输出、退出码、设备和 Git 信息，生成 Markdown、CSV、JSON、XLSX。历史短输出不能代替本轮完整对照。
- 每请求依次执行 exact、top5、top5_near_tie。首个通过等级决定接受，之前差异保留 WARNING，后续标 SKIP。全部未通过或执行、证据、协议、资源错误判 FAIL。张量专属数值检查单列。
- 性能在正式入口同配置对比，至少五轮独立样本，保留中位数、P95、CV、吞吐和实际后端。回退路径单独记录，禁止用静默回退代替目标路径通过。
- [待细化问题](QWEN35_PROCESS_MIGRATION.md#open-decisions)随依赖处理。通信阶段核对提交标识交付及超时重试参数，调度阶段核对关闭连续批处理的边界，高级功能阶段实测图规格与 MTP 随机接受，恢复阶段确定重启上限。写时复制、交换恢复等优化单列。
- 任一入口缺证据时保留原默认。切换失败按已记录版本回滚，禁止在请求内静默换后端。删除前逐一核对[退出条件](QWEN35_PROCESS_MIGRATION.md#backend-retirement)。

<a id="tp1-delivery"></a>

## 四、首轮代码与运行边界

### 4.1 入口与依赖

单卡路径要求 Linux、NVIDIA CUDA、NCCL、可读取的本地稠密 Qwen3.5 HF 目录及与其配套的分词器。正式入口显式指定 `--tp-backend process --tp 1`，按模型配置选择执行器。输入和最大输出长度之和减一最多为 2048，页长 128，`--chunked_prefill_size` 控制单次提示词计算上限。未指定时使用 2048。首轮基线为文本、FP16、Eager、单活动请求、贪心采样。后续扩展见[多槽调度](#generation-rounds)、[普通 TP 常驻会话](#tp-dense-session)和[图回放](#dense-tp-graph-entry)。C++ 进程组的多请求接口见[第 4.11 节](#qwen35-request-index)。模型目录按文本配置识别。其他规模须独立留证。

| 入口或模块 | 实现语言与调用边界 | 继续迁移时需保留的依赖 |
| --- | --- | --- |
| CLI、模型工厂、HTTP | Python 读取参数、聊天模板与分词，生成内部 UUID，传递取消信号和流式输出 | 正式入口的显式后端选择、原有请求 ID、会话异常清理。HTTP 还要核对断连和超时 |
| 推理协调进程 | C++ 通过 JSON 接收请求，统一组织加载、Prefill 和 Decode 计划、采样结果交付、取消与各卡结束确认。通信适配层负责二进制控制帧 | 单卡请求初始化传一次输入。每个分块报告进度，只有末块和 Decode 采样。常驻会话按请求标识处理并发生成与取消，见[多槽调度](#generation-rounds) |
| 进程组与 Worker | C++ 校验会话和指令序号，匹配请求、代次和生成步。多卡控制事务按就绪顺序收帧，按 Rank 交付 | 独立通信线程管理连接，[首轮与续算交错接收](#tp-paired-receipts)和无关任务并发推进需单独验收 |
| 权重文件 | C++ 公共模块核对 safetensors 单文件、分片索引、数据区间和类型。Qwen3.5 稠密执行器独立检查文本各层形状和三维卷积，按 TP 规模和 Rank 规划切片 | 首轮支持 HF 标准分开存放的投影。先校验文件头，再按计划读取本卡需要的区间。文件内预合并投影另行适配 |
| Qwen3 普通 TP 兼容入口 | C++ 协调器按[加载能力](#tp-model-features)选择[带身份的执行计划](../../src/distributed/qwen3_request_protocol.h)。稠密 Worker 用公共请求键创建上下文，校验资源代次、进度、生成步和分片范围 | 旧兼容入口保留单活动请求，[显式常驻组批](#qwen3-resident-batch)单独验证。兼容入口按全组能力启用[设备采样](#compat-device-sampling)。首批合并初始化与 Prefill。旧组和借用已加载组时沿用会话及启动序号 |
| Qwen3 收尾和诊断 | C++ 进程组验证各卡应答，协调器用同一批收尾状态生成 KV 和 Graph 报告。取消及观察回调异常也要收尾 | 借用已加载组和 PD 操作后重新核对活动请求。无法确认的执行或收尾结果隔离，禁止复用或重发 |
| Qwen3 稠密执行器 | C++ 按需创建本卡层实例，管理加载、恢复、前向计划、查询、清理及卸载。CUDA C++ 沿用分页 KV、集合通信及 Eager 和 Graph 前向，设备分数按引用交付 | 只计算未命中后缀或单步 Decode。无状态诊断使用独立输入。旧协议复用已校验的 FP32 主机副本，仍由协调器拼接和采样。PD 接收上下文与 Qwen2 MoE 专用操作单独保留 |
| Qwen3.5 稠密执行器 | C++ 校验配置和权重，将公共读取器的结果写入同版本单卡前向使用的权重表。CUDA C++ 执行两类注意力和词表投影 | 模型对象、专用页池及逐层状态仍依赖现有核心库。保留旧线程生成入口作为独立对照。其他版本和 MoE 另行注册 |
| Qwen3.5 单卡采样和存储 | CUDA C++ 对 FP32 词表做贪心归约，C++ Worker 留存采样 ID 并准备下一步。显式诊断才传完整分数 | 默认只返回 ID。[单卡 Decode](#device-decode-token)读取设备结果，[单卡常驻续算](#ahead-decode)可提前排队，设备采样仍同步确认。多卡采样另行验收。显存管理器先托管采样缓冲，权重和页池独立管理 |
| 批次结果归属 | C++ Worker 按[提交时的请求映射](#qwen35-batch-ownership)核对进度、采样行和上下文，整批成功后更新主机记录 | 同步路径覆盖混排、换序和成员增减，实际异步完成由 [TP-04B11](../../project/TODO.md#tp-04b11) 跟踪 |
| 资源归还 | C++ 在本卡确认访问结束后核对归属，销毁指定上下文，再核对物理页池后发回执 | Qwen3.5 关闭前缀复用时检查独占的线性状态和 K、V 页，保留其他活动请求的引用。见[单卡请求回收](#qwen35-request-release) |
| 其他入口与平台 | 保留 Qwen3、Qwen2 MoE 的兼容回归，核对当前交付涉及的模型工厂、服务、打包与动态库依赖 | 其余模型、格式、设备及入口的全项目覆盖和旧后端退出暂不开发，保留[依赖清单](IMPLEMENTATION_CHECKLIST.md#process-entry-inventory) |
| 构建与验收 | CMake 声明原生目标。Bash 后台启动，Python 调用已有产物、比对并归档 | [主机侧构建](../../project/TODO.md#tp-04a1)与 [CUDA 构建](../../project/TODO.md#tp-04a2)分别留证。任一失败均保留原始日志 |

### 4.2 验收入口

控制契约、[配置解析](#qwen35-config)与 GPU 生成分别启动。下列脚本内部使用 `nohup`，启动时输出本次结果目录。构建目录、模型路径及实际编译架构通过环境变量提供。

```bash
test/distributed/launch_qwen35_process.sh --control-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

- 主机侧控制契约共 50 例。公共协调流程占 9 例。1 例由 C++ 检查公共协议的分块、设备采样 ID 和收尾顺序。另 8 例由 C++ 正式进程组连接两个 Python 协议对端，覆盖固定种子采样、EOS、回调异常、生成中取消、回载取消、过期应答、收尾异常和借用已有组。对端只模拟控制消息和固定 FP32 分片，不能用来判断 GPU 数值正确性。
- 其余 41 例中，8 例由 Python 枚举、C++ 通过兼容入口调用记录型执行器，核对七项操作、无状态诊断、回载取消与复用、计算失败、批次代次、分片范围、采样步和回收代次。另有 8 例使用固定的两层小模型文件，覆盖单文件、分片、截断、索引错配、非法类型、三维卷积轴序、缺失输出头和重复配置字段。其余检查消息截断、身份和步号错误、回收确认、重复消费、状态转换与跨卡收包。故障夹具令 Rank 0 只发送部分帧头，Rank 1 发出完整错误后保持存活，检查协调器能否在共同超时前报告 Rank 1 的错误。
- Qwen3 正式 Worker 另用原有进程解码、前缀和生成回归，核对首个输出、跨页 Decode、图回放、活动请求清缓存、回载取消、重复收尾、卸载及重载。主机夹具不执行 GPU 计算，不能作为 [TP-04B17](../../project/TODO.md#tp-04b17) 和 [TP-04B18](../../project/TODO.md#tp-04b18) 的正式验收。
- Qwen3.5 GPU 侧共 14 例，含[常驻实例层序检查](#qwen35-layer-plan)及[逐请求归还和首段状态对照](#qwen35-request-release)。单独运行线程对照程序，随后通过模型工厂加载一次，连续执行短、长、短输入。长输入跨页，进程侧按 128 个 Token 分块，对照侧整段执行。另查提交前取消、运行中取消、取消后复用、EOS 与长度同时命中、非法输入及卸载。
- 报告按运行目录保存，核对 `exit_code`、`summary.json`、原始输出和各用例接受等级。控制用例通过不代表 GPU 通过，单卡通过也不能替代多卡、HTTP、并发、性能或发行包验收。

<a id="qwen2-moe-compat"></a>

### 4.3 Qwen2 MoE 兼容性回归

第 1.6 项调整了普通 TP 的请求准备、执行器和生成协调流程。Qwen2 MoE 沿用原有普通 TP 指令和专用专家指令，两条路径都要和迁移前的进程程序对照。验收状态见[项目主表](../../project/TODO.md#tp-04b19)。

| 模块 | 实现及职责 |
| --- | --- |
| [后台启动](../../test/distributed/launch_qwen2_moe_compat.sh) | Bash 使用 nohup 和 setsid 启动独立会话，保留命令、PID、标准输出、标准错误和退出码 |
| [版本对照](../../test/distributed/run_qwen2_moe_compat.py) | Python 固定输入、依次启动两个版本的正式进程会话、检查执行证据并归档。复用同一份 Python 会话代码，仅切换原生程序 |
| 普通 TP 与 Attention DP/EP | 已有 C++ 协调器分别负责普通 TP 生成和多副本联合步进。Worker 使用 CUDA C++、cuBLAS 和 NCCL 运行实际模型与通信 |
| [专家层检查](../../test/distributed/run_qwen_moe_layer.py) | 已有 C++ 检查器通过进程组下发专用操作。Python 复用权重、专家编号、通信及生命周期检查，在版本对照时收集两版浮点输出 |

使用两套已有的同架构 CUDA 构建，分别指定迁移前的 `BASELINE_BUILD` 和待测的 `BUILD`。两边均需包含 CMake 缓存、`weaveinfer_tp_worker`、`weaveinfer_tp_generate`、`weaveinfer_moe_generate` 和 `weaveinfer_moe_layer_check`。建议使用首次拆分请求准备前的提交 `246d9802` 作为基线。基线版本由运行者声明，报告另存当前仓库提交、程序路径及 SHA-256 摘要，无法仅凭文件名确认产物对应的源码版本。

```bash
test/distributed/launch_qwen2_moe_compat.sh \
    --baseline-build "$BASELINE_BUILD" --baseline-revision 246d9802 \
    --build "$BUILD" --devices 0,1
```

两个版本共用固定种子生成的两层 FP16 小模型，含 5 个路由专家，每个 Token 选择 2 个。共 19 对、含基线 38 例。

| 验收对象 | 对数 | 核对内容 |
| --- | ---: | --- |
| [普通 TP](../../project/TODO.md#tp-04b19) | 9 | TP1 Eager、TP2 Eager、TP2 Graph 加前缀缓存，各执行 A、B、A |
| [Attention DP/EP](../../project/TODO.md#tp-04b19a) | 6 | 双卡 Eager 和 Graph 加前缀缓存，两组都按副本 0、1、0 执行 A、B、A |
| [专家层](../../project/TODO.md#tp-04b19b) | 3 | 完整层、单卡 3 个 Token 另一卡空闲的专家层、两卡各 1 个 Token 的索引路径 |
| [异常拒绝](../../project/TODO.md#tp-04b19c) | 1 | 加载专家并行权重后误用稠密层接口，核对拒绝原因和进程组清理 |

A、B 分别输入 33、17 个 Token，每次贪心生成 4 个 Token，关闭 EOS 截断。页长为 16，启用前缀缓存时第 3 次应恢复 32 个 Token。夹具没有文本分词器，使用可逆的十进制 Token 串对照。逐请求按 exact、top5、top5_near_tie 顺序判定，保留首次分歧与告警。专家张量单独比较最大绝对误差、平均绝对误差和超差元素数，阈值为 `0.008 + 0.008 × |基线值|`，超差单列 WARNING。

在启动脚本输出的目录中检查 `exit_code`、`summary.json`、Markdown、CSV、XLSX 以及各组的 `baseline` 和 `candidate` 原始记录。缺少一侧结果、路径不符、生成三级均未通过或资源未回收均导致非零退出。通过范围仅限上述小模型与配置，不覆盖真实大模型、并发压力和性能。

<a id="qwen35-config"></a>

### 4.4 Qwen3.5 稠密文本配置与本卡加载计划

按[设计第 14.1 节](QWEN35_PROCESS_MIGRATION.md#model-config-parsing)在 Worker 内完成配置解析。协调器接收层序标识、词表分片和能力信息，文件偏移及各层权重范围随模型实例留在本卡。

| 模块 | 实现与职责 |
| --- | --- |
| [公共配置与索引](../../src/distributed/checkpoint_index.h) | C++ 读取本地 JSON，校验重复键、通用尺寸和 safetensors 文件头。既有 Qwen3 加载器复用同一入口，分别执行架构校验 |
| [Qwen3.5 稠密适配器](../../src/distributed/qwen35_config.cpp) | C++ 解析平铺或嵌套文本配置、头数、位置编码及输入输出绑定。以显式层序为准，未提供时按全注意力间隔展开。拒绝误入的 MoE、量化配置和冲突字段 |
| [本卡计划](../../src/distributed/qwen35_checkpoint.cpp) | C++ 从实际词表识别前缀，逐层核对形状，记录文件、字节偏移、源精度、全局形状、切分轴和有序区间。Q 与门控成对切分，线性 Q、K、V 和卷积按三段取用。明确绑定且无独立输出头时，输出引用输入词表 |
| [单卡执行器](../../src/distributed/qwen35_executor.cpp) | C++ 在 GPU 加载前完成检查，按本卡计划填充目标权重并核对模型尺寸与层类型。预热通过后保存计划，跨请求用于检查逐层缓存，卸载时清空。CUDA C++ 的单卡前向沿用原路径 |
| [服务入口](../../tools/weaveinfer/qwen3_process_chat.py) | Python 校验文本词表与请求边界。未显式指定 EOS 时优先读生成配置，再读文本配置，缺少该字段才读外层配置。合并分词器 EOS 并去重 |
| [后台启动](../../test/distributed/launch_qwen35_process.sh)与[配置用例](../../test/distributed/run_qwen35_config.py) | Bash 分离会话并记录命令、PID 和退出码。Python 构造小型文件并保存报告。[C++ 主机检查器](../../test/distributed/executor_contract.cpp)调用正式解析入口，逐项检查计划和拒绝原因 |

**执行边界。** 读取计划识别 `model.language_model.` 和 `model.`。两种文件前缀均映射到同版前向的 `model.language_model.`。配置用例只检查范围，正式生成仍限 TP1、FP16、Eager。按计划读取本卡权重、共享显存和多卡前向分别见 [TP-04C7a](../../project/TODO.md#tp-04c7a)、[TP-04C6](../../project/TODO.md#tp-04c6) 和 [TP-04G](../../project/TODO.md#tp-04g)。

两条命令独立生成结果目录。第一条仅验证 Python 服务入口，第二条使用已有的 `weaveinfer_executor_check`，均无需 GPU。

```bash
test/distributed/launch_qwen35_process.sh --config-only --service-only
test/distributed/launch_qwen35_process.sh --config-only --build "$BUILD"
```

- [TP-04C1a](../../project/TODO.md#tp-04c1a) 共 8 例，固定分词结果，核对 EOS 来源、词表边界和架构拒绝。真实分词器及模型生成另验。
- [TP-04C1](../../project/TODO.md#tp-04c1) 共 30 例。8 例合法配置覆盖平铺、嵌套、层序变化、位置编码、独立输出头、词表不均分以及 KV 分组与复制。22 例拒绝路径核对具体错误并检查失败时未覆盖原计划。文件内容使用零值，仅检查元数据。

<a id="qwen35-weight-loading"></a>

### 4.5 进程后端公共权重加载

[图 101](QWEN35_PROCESS_MIGRATION.md#fig-weight-loading)中的每个 Worker 只读取本卡需要的张量区间。协调器下发加载指令并接收状态，权重数据留在 Worker。Qwen3 和 Qwen3.5 分别决定目标布局。

| 模块 | 语言和职责 |
| --- | --- |
| [公共文件读取](../../src/distributed/weight_loading.cpp) | C++ 用已校验的文件索引复核矩形区间和字节数。完整行连续读取，切列时逐行取用，三维卷积只允许按完整通道切分。读取线程按文件交错领取目标，任一任务出错后停止派发，等待在途读取退出再释放目标 |
| [公共权重转换和复制](../../src/distributed/weight_transfer.cpp) | C++ 计算权重占用，调用 CUDA Runtime 查询本卡剩余显存。主机分块转换 F16、BF16、F32，拒绝非有限值及 FP16 越界。设备路径提交复制并确认完成后复用暂存区，主机路径交给对应存储模块 |
| [Qwen3](../../src/distributed/qwen3_device_weights.cpp) | C++ 保留原有模型切分、偏置补零、CPU 卸载和专家分页策略，复用公共读取、精度转换与复制。原有生成、卸载和 MoE 回归单独验收 |
| [Qwen3.5 目标布局](../../src/distributed/qwen35_checkpoint.cpp) | C++ 在加载前确定各投影的目标名称、维度和顺序。全注意力拼接带门控的 Q、K、V，线性注意力按 Q、K、V、Z、B、A 排列，MLP 按 Gate、Up 排列。每个目标只有一个写入线程，允许不同来源采用不同磁盘精度 |
| [Qwen3.5 设备加载](../../src/distributed/qwen35_weights.cpp) | C++ 创建同版模型权重表，调用公共模块在各读取线程的 CUDA 流上写入。投影和词表用 FP16。卷积、递归参数和归一化用 FP32。需要加一的归一化权重在预热前留在主机，沿用同版本首次前向的处理。绑定且无独立输出头时，输出借用输入词表显存，由输入持有者释放 |
| [进程入口](../../tools/weaveinfer/process_tp.py) | Python 校验并转交读取并发度。Qwen3.5 的 `--threads -1` 默认使用 2 个读取线程，正整数最多取 32，0 和其他负数拒绝。仅写入本次会话的 Worker 环境 |
| [检查器](../../test/distributed/qwen35_weight_check.cpp)和[核对脚本](../../test/distributed/run_qwen35_weights.py) | C++ 通过正式加载方法导出主机分片或预热前权重，用 CUDA Runtime 回读设备数据。Python 独立从源文件计算区间、维度与字节参考，核对实际参与线程及每个目标。Bash 后台运行并保留 PID、命令、日志、退出码和四种汇总报告 |

**验证范围**

- 夹具与入口共 13 例。7 组小型权重覆盖单文件、多文件、两种文本前缀、层序变化、绑定与独立输出头，以及 TP2 的词表不均分和 KV 头复制。另有 6 例校验读取线程参数。此组不调用原生程序。
- 主机检查器 `weaveinfer_qwen35_weight_check` 共 23 例。7 组权重分别用 1 和 3 个读取线程，核对实际读取区间、顺序和原始字节。另查暂存上限、文件大小变化、切片越界、卷积核不完整、写入失败和[四种词表布局错误](#tp-vocabulary)。
- 设备检查器 `weaveinfer_qwen35_device_check` 指定单卡时运行 6 例，指定两张卡时共 14 例。分别使用 3 组或 7 组权重和两档读取线程数，逐个 Rank 核对转换后字节、存储位置和词表别名。TP2 检查分别在指定设备加载对应分片，不执行通信、联合前向或生成。实际 TP1 模型仍须按[第 4.1 节](#tp1-delivery)验证预热和生成。

使用已有检查器，按验证范围分别启动。设备编号按进程可见顺序填写，`ARCH` 记录实际编译架构。

```bash
test/distributed/launch_qwen35_process.sh --weights-only --fixtures-only
test/distributed/launch_qwen35_process.sh --weights-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --weights-only --build "$BUILD" --devices 0,1 --architecture "$ARCH"
```

<a id="weight-validation-delivery"></a>

### 4.6 权重校验与加载失败处理

按[设计第 15.8 节](QWEN35_PROCESS_MIGRATION.md#weight-validation)执行。模型目录必须同时可供协调器读取配置、Worker 读取配置与权重。只有加载应答携带分片，后续批次不再传输。新版协调器与 Worker 需配套部署。

| 模块 | 语言、职责和边界 |
| --- | --- |
| [公共读取](../../src/distributed/weight_loading.cpp)和[设备复制](../../src/distributed/weight_transfer.cpp) | C++ 校验文件、数据范围和字节预算，CUDA Runtime 提供实际剩余显存并完成复制。已提交的读取任务结束后才能清理 |
| [稠密模型加载](../../src/distributed/qwen35_checkpoint.cpp)和[执行器](../../src/distributed/qwen35_executor.cpp) | C++ 依据配置检查全局形状、本卡区间、目标精度、融合顺序和词表别名。回调读完并写入成功后才记录区间。以目标顺序合并各读取线程的记录，保留卷积 Q、K、V 的通道次序。失败时调用 CUDA Runtime 确认访问结束，无法确认时隔离到进程退出 |
| [加载应答](../../src/distributed/executor_protocol.h) | C++ 追加分段数及每段的源张量名和行列半开区间，列按首维以外各维展平。沿用 1 MiB 帧上限，超限、截断或额外尾部均拒绝 |
| [整组确认](../../src/distributed/weight_validation.cpp)和[进程组](../../src/distributed/process_group.cpp) | C++ 按连接确定 Rank。协调器只读模型配置，按 Rank 和组大小重建各源的计划，允许计划内的 KV 头及归一化复制。收齐有效控制帧后若内容不符，尝试整组卸载，保留原始错误与卸载失败原因。连接中断或 Worker 报错时直接隔离并回收故障组 |
| [校验入口](../../test/distributed/run_qwen35_validation.py) | Python 生成小型输入、检查落盘故障和汇总结果。Bash [后台启动器](../../test/distributed/launch_qwen35_process.sh)记录命令、PID、输出与退出码。C++ [检查器](../../test/distributed/qwen35_validation.cpp)调用正式读取器、应答编解码和整组确认逻辑，设备模式调用真实进程组加载指令 |

| 检查范围 | 用例数 | 通过条件 |
| --- | ---: | --- |
| 仅输入文件 | 10 | 3 组合法结构及 7 组损坏文件均符合指定条件。只验收 [TP-04C8e](../../project/TODO.md#tp-04c8e) |
| 主机检查器 | 25 | 加载真实小文件，按 Rank 模拟 TP1、TP2、TP4 回执。拒绝范围重复、缺失、越界、目标错配、帧错误和词表不符，验证卸载次数和原始错误。显存边界通过给定字节数检查 |
| TP1 GPU Worker | 7 | 各文件故障均在推理前失败，核对原始原因、设备号、影响范围和子进程回收 |

以下命令使用已有的检查器。真实生成仍限 TP1。TP2 和 TP4 的联合前向、在途设备访问发生故障时的多卡回收，以及真实显存不足场景仍须在设备上分别验证。

```bash
test/distributed/launch_qwen35_process.sh --validation-only --fixtures-only
test/distributed/launch_qwen35_process.sh --validation-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --validation-only --build "$BUILD" --device 0 --architecture "$ARCH"
```

<a id="qwen35-layer-plan"></a>

### 4.7 稠密模型的逐层执行计划

[TP-04D1](../../project/TODO.md#tp-04d1) 和 [TP-04D2](../../project/TODO.md#tp-04d2) 按[设计第 14.2 节](QWEN35_PROCESS_MIGRATION.md#hybrid-attention-execution)接入 Qwen3.5 稠密 TP1、FP16、Eager 路径。模型实例固定层序，每轮批次只决定计算哪些输入位置。末个 Prefill 分块即使只剩一个 Token，仍按 Prefill 记录。

| 模块 | 实现和边界 |
| --- | --- |
| [进程执行器](../../src/distributed/qwen35_executor.cpp) | C++ 核对配置层序、模型维度、本卡张量和设备存储，在预热前绑定一次计划。检查缓存进度和页归还时查询同一计划。模型卸载时计划随实例销毁 |
| [同版模型前向](../../src/models/qwen3_5.cpp) | C++ 按层号绑定全注意力的合并 QKV 或线性注意力的合并 QKVZBA 及各自的输出投影。计划借用模型权重表中的张量对象。缺失、类型不符或重复绑定均报错。预热、各 Prefill 分块及各 Decode 步按配置逐层分派，沿用既有 CUDA C++ 算子，不增加逐层通信或同步。未绑定计划的线程实例保持原有判定方式 |
| [小型权重检查器](../../test/distributed/qwen35_weight_check.cpp) | C++ 在实际加载本卡权重后，先验证末层不匹配时拒绝绑定，再绑定正确计划并验证拒绝重复绑定。Python [权重用例](../../test/distributed/run_qwen35_weights.py)独立校对 LF、FL 两种层序及原有的权重读回结果 |
| [正式生成对照](../../test/distributed/run_qwen35_process.py) | Python 在启动常驻进程时设置 `WEAVEINFER_QWEN35_LAYER_TRACE=1`。C++ 仅在显式开启时向原生日志写入一次绑定记录和各轮实际分派的层号与类型。每轮沿用 CUDA Runtime 的计算完成检查，通过缓存检查后才输出记录 |
| [层序检查](../../test/distributed/qwen35_layer_trace.py) | Python 根据原始配置和实际请求长度独立还原期望记录，检查短、长、短三个请求只绑定一次计划。逐轮核对上下文、代次、阶段、输入范围及每层类型。首个输出来自最后一个 Prefill 分块，每个请求生成 16 个 Token 时另有 15 步 Decode。生成准确性仍按原有三级规则单独判定 |

使用 [Bash 后台启动器](../../test/distributed/launch_qwen35_process.sh)分别运行下面三种检查。第一条仅检查 16 份合成日志，覆盖显式层序、间隔配置和 14 种异常，仅用于 [TP-04D2a](../../project/TODO.md#tp-04d2a)。后两条需要更新后的设备检查器和原生进程产物，分别验证真实权重绑定与常驻进程执行。

```bash
test/distributed/launch_qwen35_process.sh --layer-fixtures-only
test/distributed/launch_qwen35_process.sh --weights-only --build "$BUILD" --devices 0 --architecture "$ARCH"
test/distributed/launch_qwen35_process.sh --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-kv-boundary"></a>

### 4.8 稠密模型的全注意力 KV 分页布局

[TP-04D3](../../project/TODO.md#tp-04d3) 按[设计第 16.1 节](QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout)检查进程后端 TP1、FP16、Eager 路径。每页 128 个 Token，位置从零计数。每个全注意力层的 K、V 各用一个页池。物理页号可以不连续。

| 模块 | 实现和边界 |
| --- | --- |
| [进程执行器](../../src/distributed/qwen35_executor.cpp) | C++ 从加载配置取得本卡头数和头维度。每轮前向完成后、推进请求进度前检查各层 K、V 的布局和逻辑长度。当前融合 Decode 复用首层的插入位置和页表，因此要求各全注意力层的 K、V 在各自池内使用相同的页号序列。校验失败时隔离 Worker |
| [模型前向](../../src/models/qwen3_5.cpp) | C++ 继续调用现有 CUDA C++ Prefill 写页和融合 Decode 算子。仅诊断时在 Prefill 追加前借用旋转位置编码后的 K 和对应的 V，按 `[本卡头数, 分块长度, 头维度]` 读取 |
| [分页检查](../../src/distributed/qwen35_paged_kv.cpp) | C++ 校验页池形状、步长、页号范围、重复页和尾页用量。显式设置 `WEAVEINFER_QWEN35_KV_TRACE_DIR` 后，才通过 CUDA Runtime 将边界位置复制到主机。写页后按 `[物理页号, 页内偏移, 本卡头号, 通道]` 读回，后续跨页步骤也复查已写位置。原始 FP16 数据只写入本次运行的独立目录，文件已存在或写入失败即报错 |
| [边界对照](../../test/distributed/run_qwen35_kv.py) | Python 通过正式模型工厂启动常驻 Worker，将分块上限设为 127。首个请求用 127 个输入 Token 生成 3 个 Token，后两次前向分别在位置 127、128 写页。第二个请求将原输入和前两个实际生成的 Token 合并，按 127 和 2 分块执行 Prefill，取得相同输入的写页前参考值 |

检查位置 126、127、128 的所有全注意力层、头和通道。Prefill 的同类型复制要求逐位相同，跨步覆盖、错页、非有限值或记录缺失均判失败。首个请求的实际页与第二个请求的参考张量另作数值比较，记录最大及平均绝对误差、超过零阈值的元素数和首次差异。跨算子的数值差异记为 WARNING。完整生成序列仍由第 4.7 节单独验证。

第一条命令用 13 组合成记录验证 [TP-04D3a](../../project/TODO.md#tp-04d3a) 的 Python 判定逻辑。第二条使用已更新的原生进程产物，在 GPU 上检查实际分页数据。两条命令都由 [Bash 启动器](../../test/distributed/launch_qwen35_process.sh)后台运行。

```bash
test/distributed/launch_qwen35_process.sh --kv-only --fixtures-only
test/distributed/launch_qwen35_process.sh --kv-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-conv-history"></a>

### 4.9 稠密模型线性注意力的卷积历史

[TP-04D4](../../project/TODO.md#tp-04d4) 按[设计第 16.1 节](QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout)检查 Qwen3.5 稠密进程后端 TP1、FP16、Eager 的活动窗口。每层按 Q、K、V 依次排列通道，通道数 `C = 2 × K 头数 × K 头维度 + V 头数 × V 头维度`。每个通道按从旧到新的顺序保留最近四个卷积输入。单层窗口固定占用 `C × 4 × 2` 字节，不计递归矩阵、前缀快照或临时工作区。

| 模块 | 实现和边界 |
| --- | --- |
| [稠密模型前向](../../src/models/qwen3_5.cpp) | C++ 继续调用现有 CUDA C++ 算子。融合 Prefill 直接更新窗口。单 Token 首次输入先建零窗口，再追加输入并按首次前向初始化递归状态。关闭融合时，短首块左侧补零，已有窗口与新分块拼接后执行因果卷积，只保留末四列。普通分块不生成 MTP 快照 |
| [进程执行器](../../src/distributed/qwen35_executor.cpp)与[窗口校验](../../src/distributed/qwen35_conv_history.cpp) | C++ 在加载时确定通道数、核宽和合并投影宽度。推进请求进度前检查每层活动历史的设备类型、FP16 布局、步长和实际分配容量。仅显式设置 `WEAVEINFER_QWEN35_CONV_TRACE_DIR` 时，通过 CUDA Runtime 读回本轮投影中最后至多四行 QKV 及更新后的窗口。原始记录由本次运行目录独占 |
| [线程模型对照](../../test/distributed/hicache_qwen35.cpp) | C++ 使用独立的同版线程模型。进程模型卸载后，将每个长度至少为 2 的实际前缀放入新上下文，经公开 GPU 前向一次完成 Prefill，再通过 CUDA Runtime 读取逐层活动窗口。输入包含进程路径已实际消费的生成 Token |
| [检查与报告](../../test/distributed/run_qwen35_conv.py) | Python 通过正式进程入口连续提交两个请求，按本轮投影的原始 FP16 位独立重建各层窗口。首个单 Token 单独核对三列零和一列输入。丢失历史、通道或时间错序、错误占用、执行路径不符和证据缺失均判失败。与线程整段前向的差异另按零阈值记录最大和平均绝对误差、超阈值元素数及首次差异，数值超差记 WARNING |

设备检查使用两种输入，分别为 1 个 Token 后接 4 步 Decode、6 个 Token 后接 2 步 Decode。分块上限为 2 时分别检查开启和关闭融合的路径。另以分块上限 5 检查整窗替换和只剩一个 Token 的末块。所有设备用例均关闭前缀缓存、CUDA Graph 和 MTP。

[Bash 启动器](../../test/distributed/launch_qwen35_process.sh)后台运行以下两种检查。第一条仅覆盖 [TP-04D4a](../../project/TODO.md#tp-04d4a) 的合成记录判定。第二条要求服务端已有更新后的协调器、Worker 和 `weaveinfer_qwen35_reference`。

```bash
test/distributed/launch_qwen35_process.sh --conv-only --fixtures-only
test/distributed/launch_qwen35_process.sh --conv-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-recurrent-layout"></a>

### 4.10 稠密模型线性注意力的递归矩阵布局

[TP-04D5](../../project/TODO.md#tp-04d5) 对应[设计第 16.1 节](QWEN35_PROCESS_MIGRATION.md#hybrid-cache-layout)。本轮范围为 Qwen3.5 稠密进程后端的 TP1、FP16、Eager 单请求。每个线性层独立保存一份活动矩阵。令 H 为本卡 V 头数，K、V 分别为键和值的头维度，单层活动矩阵占用 H × K × V × 2 字节，转置期间的临时空间另计。

| 模块 | 实现及边界 |
| --- | --- |
| [进程执行器](../../src/distributed/qwen35_executor.cpp) | C++ 按模型配置确定 H、K、V，每次前向后检查逐层设备指针、FP16 类型、逻辑形状、步长和容量。仅显式设置 `WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR` 时，通过 CUDA Runtime 同步并导出转换前后和本步更新后的原始矩阵。记录包含请求派生数据，使用独立的受限目录 |
| [稠密模型前向](../../src/models/qwen3_5.cpp) | C++ 保留逻辑形状 `[1,H,K,V]` 和对应步长，另用转置标记表示物理顺序。分块和普通单步读写 `[K,V]`，融合单步读写 `[V,K]`。两个融合候选之间及连续融合步复用相同顺序。可选转置未完成时沿用原布局走普通路径，必需的反向转换失败则终止本次前向 |
| [设备算子](../../src/devices/cuda/fastllm-cuda.cu) | 复用 CUDA C++ 的 FP16 转置和融合单步计算。每头逻辑坐标 `(k,v)` 在两种物理顺序下的元素偏移分别为 `k × V + v` 和 `v × K + k`。即使 K 等于 V，也要按标记解释数据 |
| [线程对照](../../test/distributed/hicache_qwen35.cpp) | C++ 在进程模型卸载后使用同版线程模型，每个实际消费的前缀使用新上下文做一次完整 Prefill。通过 CUDA Runtime 读取各层原始 `[K,V]`，不复用进程端的布局转换 |
| [判定与报告](../../test/distributed/run_qwen35_recurrent.py) | Python 复用[正式进程入口的采集流程](../../test/distributed/run_qwen35_conv.py)，用 NumPy 按头号和逻辑坐标还原 FP16 位模式。转换前须与上步结果逐位相同，转换后须与转换前逐位相同。路径、层号、布局、转换次数、非有限值或证据完整性出错均判失败。与线程整段前向的数值对照单列最大和平均绝对误差、超零阈值元素数及首次差异，超差记 WARNING |

设备用例将 4 个输入 Token 分成两块，随后执行两次单步 Decode，分别对照前缀长度 2、4、5、6。关闭前缀缓存、CUDA Graph 和 MTP。对 Qwen3.5-4B 的 K 维度 128 路径，要求各层首次融合单步只转换一次，下一步直接复用。反向转换及可选转置未执行的记录另用合成样本检查，正常设备用例不强制制造算子失败。

[Bash 启动器](../../test/distributed/launch_qwen35_process.sh)在后台执行。第一条只检查 [TP-04D5a](../../project/TODO.md#tp-04d5a) 的合成记录，第二条使用已有的协调器、Worker 与线程对照产物。

```bash
test/distributed/launch_qwen35_process.sh --recurrent-only --fixtures-only
test/distributed/launch_qwen35_process.sh --recurrent-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-request-index"></a>

### 4.11 稠密模型请求级缓存索引

[TP-04D6](../../project/TODO.md#tp-04d6) 对应[图 105](QWEN35_PROCESS_MIGRATION.md#fig-hybrid-cache-layout)。同一张卡上，批内顺序决定本轮的输入偏移和采样行号。请求 UUID、资源代次和本地上下文决定缓存归属。当前范围为 Qwen3.5 稠密 TP1、FP16、Eager，关闭前缀复用、CUDA Graph 和 MTP。

| 模块 | 实现与边界 |
| --- | --- |
| [进程组](../../src/distributed/process_group.cpp)与[协议](../../src/distributed/executor_protocol.h) | C++ 在加载时用 `requestSlots` 指定活动请求数，默认 1，单项沿用原帧。当前 16 个逻辑页共用 2048 个位置，槽位上限 16。多项使用 `ExecuteModelBatch`，每个请求每轮至多出现一次。应答逐项核对身份、生成步和进度。整行词表诊断仅支持单项 |
| [GPU Worker](../../src/distributed/executor_worker.cpp) | C++ 按 UUID 查找本卡记录，单独核对资源代次。分块 Prefill 从本请求原始输入取值，Decode 按计划顺序读取各请求上次采样的 Token。中间分块不占采样行 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp) | C++ 为每次分配生成独立上下文编号，层号定位本请求的 K、V 页表或卷积与递归状态描述符。提交前检查整批身份、上下文、连续区间、采样步及新增页数。前向后核对页表追加、层间页号、请求间可写页及线性状态隔离 |
| [模型前向](../../src/models/qwen3_5.cpp)与[采样](../../src/distributed/executor_sampling.cu) | C++ 按计划逐项调用已有单请求 CUDA C++ 前向。仅一行采样时直接引用输出，多行时通过 CUDA Runtime 在设备上按序复制 FP32 分数，沿用 CUDA C++ 单行贪心归约。当前未做融合批量前向，CLI 和服务会话仍按单请求生成 |
| 资源回收 | C++ 在本卡确认设备访问结束后销毁指定代次的上下文。核对其页引用归零和其他请求仍持有各自的页。回执按 UUID 和代次保留至少 60 秒，由[本卡后台清理](#tp-release-history)，卸载时清空。共享只读完整页和独立写入状态留给[前缀复用](../../project/TODO.md#tp-04s26b)验证 |

[原生检查器](../../test/distributed/qwen35_index_check.cpp)通过 C++ 进程组启动正式 Worker。加载两个请求槽，先执行 A、B，再交换顺序，两个请求都跨过第 128 个位置。归还 A 后，以同一 UUID 的新代次重新准入，并重发旧代次归还。逐轮核对单请求和全卡占用，最后卸载。检查器使用查询指令取证，正常生成无需额外查询。

[Python 检查器](../../test/distributed/run_qwen35_index.py)在设备用例中显式设置 `WEAVEINFER_QWEN35_INDEX_TRACE_DIR`。执行器只读取主机元数据，在受限目录记录 UUID、代次、上下文、批内偏移、计算范围、Decode 输入 ID 及逐层索引。线性槽位以本地上下文和描述符编号共同标识，编号在请求创建时绑定，不导出指针。检查器独立核对五轮九项的归属、实际输入、页表变化和槽位。生成质量及数值对照另行验收。

[Bash 启动器](../../test/distributed/launch_qwen35_process.sh)分别在后台运行[合成记录判定](../../project/TODO.md#tp-04d6a)、[主机协议检查](../../project/TODO.md#tp-04d6b)和设备检查。后两条依赖已有的 `weaveinfer_qwen35_index_check`，设备检查还需要同版本的 `weaveinfer_tp_worker` 和模型。

```bash
test/distributed/launch_qwen35_process.sh --index-only --fixtures-only
test/distributed/launch_qwen35_process.sh --index-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --index-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-cache-progress"></a>

### 4.12 三类缓存的有效计算进度

[TP-04D7](../../project/TODO.md#tp-04d7) 对应[图 106](QWEN35_PROCESS_MIGRATION.md#fig-hybrid-cache-progress)。稠密 TP1 Worker 按请求确认连续输入区间 `[start, end)`。全注意力层能从 K、V 页表核对长度。线性层沿用固定大小的窗口和矩阵，须同时检查这次前向是否实际提交了两项更新。

| 模块 | 实现与边界 |
| --- | --- |
| [模型前向](../../src/models/qwen3_5.cpp)与[分段记录](../../include/models/qwen3_5_progress.h) | C++ 为每个请求的每个区间单独核对层号、类型和输入长度。全注意力层追加 K、V 后记一次。线性层依次记录卷积和递归，布局转换不计数。复用现有 CUDA C++ 算子，不增加逐层同步 |
| [进程执行器](../../src/distributed/qwen35_executor.cpp) | C++ 等待本卡当前流完成，核对逐层写入、实际 KV 长度和线性状态布局，全部符合后才推进有效前缀。缺层、重复、错位或设备错误时隔离 Worker，保留原进度。正常路径无缓存内容回读 |
| [同前缀参考](../../test/distributed/hicache_qwen35.cpp) | C++ 在进程模型卸载后使用同版线程模型。每个段末单独创建上下文，从零执行一次完整 Prefill，按参考页表和线性层描述符读出 FP16 原始数据 |
| [采集](../../test/distributed/run_qwen35_conv.py)与[判定](../../test/distributed/run_qwen35_progress.py) | Python 调用正式进程会话，核对 UUID、代次、区间和实际输入 ID。NumPy 逐层比较全部有效 K、V、段末卷积窗口及按物理布局还原的递归矩阵。Bash 在后台执行并保存日志和退出码 |

设备检查沿用 FP16、Eager、贪心采样，关闭前缀复用、CUDA Graph 和 MTP。在同一卡上顺序执行两条请求，各生成 3 个 Token。最后一个采样结果尚未作为输入参与前向，因此每条请求只追加两个 Decode 位置。

| 请求 | Prefill 输入 | 逐段对照的有效前缀长度 |
| --- | --- | --- |
| A | 5 个 Token 一次计算 | 5、6、7 |
| B | 128 个 Token 分为 65 和 63 两段 | 65、128、129、130 |

只有显式设置 `WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR` 才通过 CUDA Runtime 回读有效数据。检查器使用独立的受限目录。每段保留实际输入及张量，不读取尾页的无效空间。既有 K、V 前缀必须逐位保持。输入、记录、层序、布局或历史保护出错以及非有限值均判失败。不同前向方式的张量误差按零阈值记录最大绝对误差、平均绝对误差、超差元素数及首次差异，超差单独记 WARNING。此项只核对缓存，生成准确性另行验收。

[后台启动器](../../test/distributed/launch_qwen35_process.sh)分别执行[合成证据检查](../../project/TODO.md#tp-04d7a)、[C++ 主机检查](../../project/TODO.md#tp-04d7b)和设备对照。后两条分别需要已有的 `weaveinfer_qwen35_index_check` 以及同版本的 `weaveinfer_tp_generate`、`weaveinfer_tp_worker` 和 `weaveinfer_qwen35_reference`。

```bash
test/distributed/launch_qwen35_process.sh --progress-only --fixtures-only
test/distributed/launch_qwen35_process.sh --progress-only --host-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --progress-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-generation-counts"></a>

### 4.13 计划、计算与生成进度分开计数

[TP-04D8](../../project/TODO.md#tp-04d8) 落实[第 16.2 节](QWEN35_PROCESS_MIGRATION.md#hybrid-cache-progress)的普通自回归计数规则。每次提交记录输入区间 `[start, end)`。计划位置可以领先于有效输入前缀。采样产生的 ID 只有在后续作为输入完成前向时才计入前缀。

以输入 9 个 Token、分块上限 4、输出 3 个 Token 为例，前两块完成后进度为 `(8, 8, 0)`。以下位置均从 0 起算，表中末位置不含该位置。

| 事件 | 计划末位置 | 已确认输入长度 | 已生成数 |
| --- | ---: | ---: | ---: |
| 提交最后一块 Prefill | 9 | 8 | 0 |
| 最后一块前向完成 | 9 | 9 | 0 |
| 接受第一个采样结果 | 9 | 9 | 1 |
| 提交第一次 Decode | 10 | 9 | 1 |
| 用第一个输出完成前向 | 10 | 10 | 1 |
| 接受第二个采样结果 | 10 | 10 | 2 |
| 第二次 Decode 完成并接受最后一个输出 | 11 | 11 | 3 |

| 模块 | 实现与边界 |
| --- | --- |
| [请求生命周期](../../include/distributed/request_lifecycle.h) | C++ 按 UUID 和资源代次保存三项进度，允许登记当前段和提前一段。核对连续范围、阶段和采样步号。收尾时撤销未完成段，保留最后的计数。重复反馈不会再推进进度。 |
| [公共生成协调器](../../src/distributed/process_generation.cpp) | C++ 根据已确认输入和生成数构造下一轮指令。每段只消费一次适配层汇总结果，设备与主机采样都在输出校验后登记。独立建请求和合并启动帧沿用各自的分配确认顺序。 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp) | 沿用 C++ 驱动的 CUDA C++ 前向与三类缓存检查。显式诊断时记录执行区间及 Decode 实际消费的 ID，不新增设备同步或状态查询。 |
| [主机契约](../../test/distributed/executor_contract.cpp)及[事件核对](../../test/distributed/run_qwen35_counts.py) | C++ 注入提前提交、重复、取消、恢复和异常事件。Python 对照两次请求的输出、协调器事件与 Worker 索引首行，Bash 后台启动并记录退出码。 |

设备检查显式启用 `WEAVEINFER_GENERATION_PROGRESS_TRACE=1`，按提交、前向完成、接受采样三个时点记录协调器快照。正常服务默认关闭。单次生成同步收取应答，常驻路径可[提前下发单步 Decode](#ahead-decode)。调度重叠见 [TP-04L28](../../project/TODO.md#tp-04l28)，异步回传见 [TP-04O2a](../../project/TODO.md#tp-04o2a)，多卡分片延迟和乱序汇总见 [TP-04G2](../../project/TODO.md#tp-04g2)。

下列三条命令分别检查合成记录、已有的 `weaveinfer_executor_check` 和已构建的稠密 TP1 进程入口。仅第一条不需要原生产物。

```bash
test/distributed/launch_qwen35_process.sh --counts-only --fixtures-only
test/distributed/launch_qwen35_process.sh --counts-only --host-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --counts-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-cache-failure"></a>

### 4.14 计算失败后的缓存保护

[TP-04D9](../../project/TODO.md#tp-04d9) 落实[图 106](QWEN35_PROCESS_MIGRATION.md#fig-hybrid-cache-progress)的失败分支。以 Qwen3.5 稠密 TP1 的第二个 Prefill 分块为例，前 128 个 Token 已经完成。即使下一块只更新了部分层，旧卷积窗口也可能已被覆盖。此时保留 128 供诊断，禁止从 128 继续使用这份缓存。

| 模块 | 实现与边界 |
| --- | --- |
| [请求缓存位置](../../src/distributed/qwen35_cache_state.h) | C++ 在写入前检查起点和长度。通过检查后立即撤销旧前缀的可用性。前向、设备完成和各层写入检查全部成功后，再同时确认新长度和可用性。中途失败的请求代次不可重新启用。 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp) | C++ 调用原有 CUDA C++ 前向并核对 KV 页、卷积历史和递归矩阵。部分写入后无法证明各层页池一致时，隔离本 Worker，交给进程组回收。禁止继续执行、查询旧占用或凭旧页表确认归还。已确认的归还回执仍允许重复读取。 |
| [主机检查](../../test/distributed/qwen35_index_check.cpp) | C++ 直接驱动请求缓存位置，覆盖写入前拒绝、KV 追加后中断、卷积更新后中断、缺失递归写入和设备完成失败。检查原代次无法重试，独立新上下文可从头计算。 |
| [故障判定](../../test/distributed/run_qwen35_cache_failure.py)与[后台入口](../../test/distributed/launch_qwen35_process.sh) | Bash 分次启动并保存退出码。Python 核对故障位置、实际输入、协调器事件、诊断文件、采样输出和进程组退出状态。 |

设备检查通过正式生成入口分别在首块 Prefill、第二块 Prefill、首次 Decode 注入故障。仅显式开启索引诊断并设置 `WEAVEINFER_QWEN35_TEST_FAIL_AFTER_CONV` 时启用，值为目标段起点。选取全注意力层之后首个线性层，更新卷积窗口后、写入该层递归状态前中断。每例要求命中指定层和输入区间，失败段只有提交事件，不能再确认前向、返回采样或导出该段的索引与进度记录。正常推理默认关闭注入。

本组诊断关闭跨请求前缀缓存和故障恢复，只验证进度与输入。实际快照发布和恢复分别见[单卡](#tp-dense-prefix)与[普通 TP](#tp-common-prefix)的独立对照。

以下命令分别运行合成记录检查、已构建的主机检查程序和已构建的 TP1 设备用例。

```bash
test/distributed/launch_qwen35_process.sh --cache-failure-only --fixtures-only
test/distributed/launch_qwen35_process.sh --cache-failure-only --host-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --cache-failure-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-request-release"></a>

### 4.15 单卡请求状态隔离与回收

[TP-04E](../../project/TODO.md#tp-04e) 验证同一常驻 Qwen3.5 稠密 TP1 Worker 串行处理多个请求时的资源归属。每个请求独占可写状态，结束时只归还自己的页和槽位。本卡模型权重和页池继续常驻，卸载后才销毁。前缀共享仍关闭。

| 模块 | 实现与边界 |
| --- | --- |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp) | C++ 在现有 CUDA 设备完成检查后，核对请求代次、有效长度、每层页表、卷积与递归缓冲区的独占性。检查失败时隔离 Worker，禁止按可疑页表归还。正常时销毁指定上下文，核对剩余占用再发回执。重复收尾沿用原回执 |
| [页池检查](../../src/distributed/qwen35_cache_state.h) | C++ 在本卡逐池持锁，检查每个物理页都恰好归属一个活动请求或一个空闲列表，引用数分别为 1 或 0。逻辑页数按请求计算，不能累加各层的 K、V 页数 |
| [常驻会话](../../test/distributed/run_qwen35_process.py) | Python 经正式工厂加载一次。C++ Worker 沿用 CUDA C++ 前向和贪心采样。测试显式设置 `WEAVEINFER_QWEN35_RELEASE_TRACE_DIR`，每个上下文只采集首个分块的有效张量，回收成功后记录 UUID、代次、上下文、结束原因、有效长度、归还页数及剩余占用。正常服务默认关闭 |
| [记录核对](../../test/distributed/qwen35_release.py) | Python 核对协调器结果、真实层序、回收时点和卸载结果。NumPy 按逻辑形状还原并比较同输入首块的 FP16 K、V、卷积窗口与递归矩阵。张量差异单独报告 WARNING，缺失、错位、非法形状和非有限值判失败。生成结果继续使用三级比对 |
| [主机检查](../../test/distributed/qwen35_index_check.cpp)和[合成记录](../../test/distributed/run_qwen35_release.py) | C++ 直接检查物理页归属。Python 构造正常和损坏记录，验证判定规则。Bash 分批后台启动，记录退出码和证据 |

常驻会话先执行短 A、跨页长 B、原短 A。然后在准入前取消一次，确认没有分配上下文。再次执行 B，在收到首个输出后发出取消，再运行 A 并检查 EOS 结束。取消时可能刚完成一次尚未交付采样结果的前向，要求实际层序和回收长度一致。每次完成后都应没有活动请求占用，允许后续请求复用已归还的物理页。

下列命令依次验证合成记录、已有的主机检查程序和正式 GPU 常驻入口。计算失败导致 Worker 隔离的独立进程验证见[第 4.14 节](#qwen35-cache-failure)。批次换序和同批退出分别见 [TP-04E1](../../project/TODO.md#tp-04e1)、[TP-04E2](../../project/TODO.md#tp-04e2)。

```bash
test/distributed/launch_qwen35_process.sh --release-only --fixtures-only
test/distributed/launch_qwen35_process.sh --release-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-batch-ownership"></a>

### 4.16 批次换序与增减后的请求状态归属

[TP-04E1](../../project/TODO.md#tp-04e1) 落实[图 107](QWEN35_PROCESS_MIGRATION.md#fig-hybrid-request-isolation)。同一请求换到另一行时，沿用自己的缓存、已计算长度和上次采样结果。即便新请求占用相同的批内位置，旧结果也不能更新它。

| 模块 | 实现与边界 |
| --- | --- |
| [批次映射](../../src/distributed/executor_batch.h) | C++ 按提交顺序保存 UUID、资源代次、本卡上下文、执行阶段、起点、长度与生成步。单卡 Decode 按请求借用设备结果位置，采样行按需要采样的项紧凑排列。中间 Prefill 分块不占采样行 |
| [公共 Worker](../../src/distributed/executor_worker.cpp) | C++ 先检查整批身份、进度及采样行，再调用已有的 [CUDA C++ 贪心采样](../../src/distributed/executor_sampling.cu)。采样完成后再次核对所有目标，统一更新 Worker 的主机记录。任何一项失败都不提交本批主机进度。设备缓存可能已有写入，沿用[故障隔离](#qwen35-cache-failure)，禁止原地重试 |
| [主机检查与正式进程组](../../test/distributed/qwen35_index_check.cpp) | C++ 主机用例向实际回填函数提供模拟结果。设备用例经正式进程组在同一稠密 TP1 Worker 上执行混排和独立对照，使用 FP16、Eager、贪心采样，关闭前缀共享和 MTP。状态查询仅供验收 |
| [证据核对](../../test/distributed/qwen35_batch.py) | Python 按请求关联索引、有效进度、前向输入和采样 ID，NumPy 逐层核对有效 K、V、卷积历史与递归矩阵。逐请求执行 exact、top5、top5_near_tie 三级规则。只比较输入历史相同的张量，记录跳过的区间。两侧仍各自检查历史 KV 未被改写、形状、有限性和归属 |
| [后台启动](../../test/distributed/launch_qwen35_process.sh)与[用例](../../test/distributed/run_qwen35_batch.py) | Bash 分开启动合成、主机和设备检查。Python 保存原始证据及四种格式的报告。仅设备验收设置 `WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR`，各采样行的完整 FP32 分数留在 Worker 本地文件中，多项应答仍只回传采样 ID 和必要的执行信息 |

混排按下表执行。A 和 A2 使用同一 UUID，资源代次分别为 1 和 2，输入不同。B 在两者交替期间保持活动。括号中为本轮计算的 Token 数量。

| 轮次 | 第一项 | 第二项 | 核对重点 |
| --- | --- | --- | --- |
| 1 | A Prefill（127） | — | 记录首次采样 |
| 2 | B Prefill（64） | A Decode（1） | B 仍在分块，唯一采样行属于 A |
| 3 | A Decode（1） | B Prefill（64） | 交换位置，A 跨页，B 完成输入 |
| 4 | B Decode（1） | — | A 退出，B 独立跨页 |
| 5 | B Decode（1） | A2 Prefill（127） | A2 加入，重复结束旧代次不能清理 A2 |
| 6 | A2 Decode（1） | — | B 退出，A2 从自身的采样结果续算 |

随后为三条输入分别创建独立上下文，以相同的分块和生成长度逐个执行。共核对 18 个前向区间、16 个采样结果。专属张量数值差异保留 WARNING 和首次分歧。旧 KV 被改写、证据缺失或映射错误直接判失败。当前 Worker 同步消费完成句柄，主机模拟的迟到结果与[实际异步完成](../../project/TODO.md#tp-04b11)分开验收。

```bash
test/distributed/launch_qwen35_process.sh --batch-only --fixtures-only
test/distributed/launch_qwen35_process.sh --batch-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --batch-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-peer-exit"></a>

### 4.17 同批请求退出后其他请求续算

[TP-04E2](../../project/TODO.md#tp-04e2) 先验证独占页路径。A、B 的前 128 个 Token 相同，后缀分别有 1、2 个 Token。当前稠密 TP1 关闭前缀复用，两个请求各持有两个物理页。实际共享的只读前缀需要另做[共享引用验收](../../project/TODO.md#tp-04e2c)。

| 执行顺序 | 验收条件 |
| --- | --- |
| A、B 分块 Prefill，第二轮交换位置 | 两条输入都完成预填充，各取得第一个采样结果 |
| A 达到长度上限、被取消或提交前发现单项参数错误 | 三个场景独立运行。错误场景把 B 排在 A 之前，令 A 的计算长度为零，检查整批没有执行 |
| 两次通知结束 A | 只产生一次实际回收记录。A 释放两页，B 仍有一个活动槽、两个原有页，已计算位置为 130 |
| B 继续两步 Decode，随后独立重放 B | 每次结束后活动槽和页数都归零。按相同分块比较 B 的三个生成 Token，以及四段同输入历史的有效缓存 |

| 模块 | 实现与边界 |
| --- | --- |
| [计划校验](../../src/distributed/executor_protocol.h)与[进程组](../../include/distributed/process_group.h) | C++ 在发送前先检查整批身份、指令和诊断模式。只有身份唯一且仅一个成员的阶段值、计算长度或范围非法时，才向调用方返回带 UUID 和资源代次的异常。调用方须确认当前代次后收尾，并重新安排其他请求。身份冲突、多项错误均拒绝整批，不单独归责 |
| [正式进程组检查器](../../test/distributed/qwen35_index_check.cpp) | C++ 在两次提交间触发退出，查询状态仅用于验收。Worker 沿用现有 C++ 本卡资源归属检查、CUDA C++ 混合前向和贪心采样。发送后发生的设备写入失败仍按[故障隔离](#qwen35-cache-failure)处理。在途取消见 [TP-04S5](../../project/TODO.md#tp-04s5) |
| [后台启动](../../test/distributed/launch_qwen35_process.sh)与[证据检查](../../test/distributed/run_qwen35_peer.py) | Bash 启动，Python 核对前向与回收顺序、索引、实际输入及采样归属。复用[批次对照](#qwen35-batch-ownership)的三级生成判定及 NumPy 张量对照。改写历史 KV、串用页、进度或归还错误直接失败 |

三条命令依次运行合成证据检查、已有 C++ 主机程序、已有稠密 TP1 进程组程序。主机用例不启动 Worker。

```bash
test/distributed/launch_qwen35_process.sh --peer-only --fixtures-only
test/distributed/launch_qwen35_process.sh --peer-only --build "$BUILD"
test/distributed/launch_qwen35_process.sh --peer-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

<a id="qwen35-entry-identity"></a>

### 4.18 显式进程入口与进程身份

[TP-04F](../../project/TODO.md#tp-04f) 覆盖显式启用进程后端的 Qwen3.5 稠密文本 TP1 Eager。显式图模式另见[单行图入口](#dense-graph-entry)。命令行和 HTTP 服务共用模型工厂。启动方、C++ 协调器和 GPU Worker 各有独立 PID。默认入口切换仍按[阶段 10](../../project/TODO.md#tp-04j)的验收条件执行。

| 模块 | 实现与边界 |
| --- | --- |
| [协调器](../../tools/src/tp_generate.cpp) | C++ 在模型加载成功后将模型类型和自身 PID 写入报告。Worker 身份来自实际进程组。单次结果、常驻就绪与关闭回执共用这些信息 |
| [入口校验](../../tools/weaveinfer/qwen3_process_chat.py) | Python 对照本次启动的子进程 PID，检查后端、模型类型、执行模式、唯一 Worker、Rank 0 及逻辑设备编号。仅在常驻启动时核实 Worker 属于协调器进程组。单次调用返回时进程已退出，不再查询旧 PID |
| [生成 Token 的词表边界](../../project/TODO.md#tp-04fg) | Python 启动时从本地文本配置读取完整词表大小。单次生成、常驻成功结果及连续批处理的失败步骤均按全局 ID 校验。流式事件在交给回调前检查，越界即隔离会话，禁止交给分词器。旧配置缺少词表时仅检查无符号 32 位范围。C++ 采样和跨卡同步流程保持不变 |
| [生成成功回执](../../tools/weaveinfer/qwen3_process_chat.py) | Python 核对 C++ 协调器发送的逐步 Token 与最终序列，顺序、数量和整数 ID 必须一致。Qwen3.5 单次调用必须同时提供逐步记录、生成后和卸载后的逐卡零占用证明，单卡 Eager 同样适用。常驻会话显式返回准入标记时，成功要求已准入且逐步记录完整。兼容旧会话同时省略这两个字段 |
| [常驻拒绝回执](../../tools/weaveinfer/qwen3_process_session.py) | C++ [入队检查](../../tools/src/tp_generation_queue.h)拒绝请求时上报未准入、空步骤和错误信息。执行中失败由[协调器](../../tools/src/tp_generate.cpp)附上原请求、结束原因和已交付步骤。Python 只在核对进度、错误信息和资源归还凭据后允许复用会话。证据矛盾时关闭连接并通知同组等待者。取消、超时和 KV 容量拒绝仍按各自规则检查 |
| [常驻会话](../../tools/weaveinfer/qwen3_process_session.py) | Python 核对通过后才发布就绪状态。退出时核对原协调器与 Worker 身份。启动或关闭失败均沿用进程组回收逻辑。旧版 Qwen3.5 协调器缺少身份字段时会显式失败，须配套更新。其他模型的应答要求不变 |
| [启动与证据](../../test/distributed/launch_qwen35_process.sh) | Bash 后台启动[入口检查](../../test/distributed/run_qwen35_entry.py)。Python 模拟模式通过[独立子进程](../../test/distributed/qwen35_entry_fixture.py)和固定分词器核对协议及错误路径。设备模式只使用已有原生产物、本地模型和实际分词器 |

检查覆盖 `run`、`chat`、`serve`、`server` 和单次生成。两条文本命令检查一个生成 Token 和终端输出。服务命令创建模型及实际服务调度线程，读取监听前的健康状态，随后关闭并检查进程回收。此处不绑定网络端口，不代替 HTTP、SSE 或生成准确性验收。

```bash
test/distributed/launch_qwen35_process.sh --entry-only --fixtures-only
test/distributed/launch_qwen35_process.sh --entry-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"
```

## 五、请求与资源生命周期

<a id="lifecycle-finish"></a>

### 5.1 结束事件与清理故障

[状态与结束原因](../../project/TODO.md#tp-04z2)由 C++ 控制线程单独裁决，其他线程在请求存续且位置稳定时用一次原子读取取得两者的值。跨线程交接只传值，不向读者开放可变资源表或执行进度。抢占后回到等待时原因仍为空。进入收尾后，单次生成、批次归还和最终交付均按同一份快照判断状态和原因。调度试算复制出独立的值，不能改写原记录。

[主机契约](../../test/distributed/executor_contract.cpp)用并发读者核对运行、收尾和完成三个阶段，逐一检查六种结束原因及副本隔离。需要编译后执行，Python 模拟只验证既有的清理故障协议。

[结束原因](QWEN35_PROCESS_MIGRATION.md#finish-reason)只在首次收尾时确定。同一次裁决中优先处理独立执行故障，其次依次为取消、超时、EOS、停止条件和长度上限。取消引发的正常中止只报取消。已确定的原因不受迟到事件影响。

| 模块 | 实现与边界 |
| --- | --- |
| [请求生命周期](../../include/distributed/request_lifecycle.h) | C++ 调度控制线程统一处理本次已知候选，忽略空值，先校验再一次发布主状态与原因。没有候选时继续执行，不为等待更高优先级事件增加同步 |
| [生成协调](../../src/distributed/process_generation.cpp) | C++ 在设备采样回调后一起判断取消、EOS、请求指定停止 ID 和长度。合并首批的兼容会话保留下一次提交前探测取消的时机。归还失败隔离会话，保留生成异常并另存清理异常。稠密单卡常驻 HTTP 服务已传递[原始请求时限](#request-deadline-tp1)，其他入口的时限按各自能力检查 |
| [连续批处理](../../src/distributed/generation_round.cpp)与[本卡续算](../../src/distributed/executor_batch.h) | C++ 协调器在准入及重入时将 EOS 和指定停止 ID 的并集写入已有的续算保护字段。各 Worker 在执行提前提交的行和接受 MTP 候选时检查该集合。协调器逐个核对有效输出，命中两类 ID 时优先记 EOS，拒绝越过边界的验证回执 |
| [服务](../../tools/weaveinfer/qwen3_process_server.py)、[文本接口](../../tools/weaveinfer/process_tp.py)与[单次入口](../../tools/weaveinfer/qwen3_process_chat.py) | Python 接受可选的 `stop_token_ids` 列表，CLI 可重复指定 `--stop-token-id`。每个 ID 独立触发，关闭 EOS 不影响指定 ID。原始序列和用量保留命中步，文本与流式解码排除指定停止符。原生回执区分 `stop` 和 `eos`，HTTP 均返回 `stop`。不解析多 Token 停止字符串 |
| [Qwen2 MoE 专用会话](../../tools/weaveinfer/qwen_moe_process_session.py) | 保持专用入口已有 Python 逐步交付循环，按相同顺序检查单个 ID，禁止强制输入诊断与指定停止条件并用。普通 TP 与 Qwen3.5 的生成裁决在 C++ 端执行 |
| [进程报告](../../tools/src/tp_generate.cpp) | C++ 在单次及常驻失败报告中附加 `request_cleanup`，携带内部 UUID、十进制字符串形式的资源代次、首次结束原因和归还错误。正常响应格式不变 |
| [常驻会话](../../tools/weaveinfer/qwen3_process_session.py) | Python 校验报告身份、故障与不可复用标记。归还失败时关闭进程组，异常保留完整报告，关闭请求日志时也可取得。旧协议只在协调器生成内部 UUID |
| [检查入口](../../test/distributed/run_request_lifecycle.py) | Bash 后台启动，Python 分开汇总模拟应答和已有 C++ [主机契约](../../test/distributed/executor_contract.cpp)。模拟模式只检查接收、隔离和错误证据，不代替原生裁决及 GPU 回收验收 |

**初始化帧中的停止 ID。** 直接提交的 JSON 请求可能只含 EOS，且同一 ID 出现多次。每个 ID 在 Worker 协议中占 4 字节，原样发送 262144 个 ID 就会用完 1 MiB，无法再容纳请求身份和输入。C++ 协调器只对下发给 Worker 的停止集合排序去重，保留原请求和两类停止条件，重入时沿用同一规则。消息大小与词表范围检查保持不变。

[提前续算主机用例](../../tools/src/tp_ahead_check.h)在同批两行中让首行携带 262143 个 ID 1 和一个 ID 11，经正式编解码后仅保留 1 和 11。首行命中 EOS 后跳过续算，另一行继续输出。[单请求 MTP 用例](../../test/distributed/mtp_budget_check.cpp)检查乱序重复 EOS 的下发集合与验证截断位置。两者均待编译运行，见 [TP-04AA3](../../project/TODO.md#tp-04aa3)。

```bash
test/distributed/launch_qwen35_process.sh --lifecycle-only --fixtures-only
test/distributed/launch_qwen35_process.sh --lifecycle-only --build "$BUILD"
```

<a id="lifecycle-resources"></a>

### 5.2 逐卡分配与归还确认

[请求生命周期模块](../../include/distributed/request_lifecycle.h)用 C++ 按请求、代次和 Worker 记录资源状态。分配提交后仍保留待确认标记。此时即使尚未收到分配成功应答，取消也不能让请求提前结束。未参与分配的卡不需要补发回收指令。

| 收到的证据 | 协调器处理 |
| --- | --- |
| 收尾期间才确认分配成功 | 登记为使用中，完成归还后再结束。禁止重新计算 |
| 明确未占用任何资源 | 清除待确认标记，检查其他参与卡 |
| 已停止提交，仍有访问 | 记录等待访问结束。必须确认已停止访问后才可归还 |
| 已确认无在途访问 | 可直接记为已停止访问。正常归还回执只有首次生效 |
| 分配、访问或归还情况不明 | 隔离该代资源。核实后可分别记录仍有访问、已停止访问或已经归还。超时和恢复通信均不构成归还证据 |

[公共生成会话](../../src/distributed/process_generation.cpp)在 C++ 适配层提交分离初始化或合并首批前登记各卡分配。当前同步收尾只在收到完整有效应答后确认停止访问及归还。组级通信失败时保守隔离本次组内结果不明的资源，不重发。常驻生成的[逐卡归还与回执核实](#tp-release-progress)和[故障隔离](#idle-group-failure)单独跟踪。

沿用第 5.1 节的后台检查入口。Python 主机模式新增 8 项 [C++ 契约](../../test/distributed/executor_contract.cpp)，覆盖两张卡进度不一致、取消后才收到分配确认、重复归还、故障核实和两种初始化路径的回执丢失。模拟应答模式只检查服务侧行为。

<a id="lifecycle-phase"></a>

### 5.3 普通生成的执行阶段

[公共生成会话](../../src/distributed/process_generation.cpp)用 C++ 在创建请求时登记原始提示词长度。[生命周期模块](../../include/distributed/request_lifecycle.h)按输入位置核对本轮阶段、区间和采样步。中间 Prefill 分块不采样，末块预测第一个输出。普通 Decode 每步只处理一个位置，前向进度和上一采样步必须匹配。恢复部分前缀只能缩短预填充范围，不能凭前缀长度跳过首个有效采样。

可以在当前段仍在计算时登记下一段计划。登记不推进当前执行阶段。提前准备的首个 Decode 必须等前一采样结果生效且进入解码阶段后，才能确认前向结果。兼容协议只允许首次整段 Prefill 与初始化合并，采样仍须检查本卡分配与执行阶段。

第 5.1 节的 Python 主机检查入口新增 5 项 [C++ 阶段检查](../../test/distributed/executor_contract.cpp)，分别核对部分前缀恢复、分块边界、合并启动、解码步进及提前一轮计划。范围限普通自回归生成，抢占后重新准入和 MTP 分别验收。

<a id="lifecycle-reentry"></a>

### 5.4 抢占后的状态与重算计划

[正式抢占](QWEN35_PROCESS_MIGRATION.md#request-preemption)发生在可安全暂停的边界。调度器须先持有输入、已接受输出、采样和交付进度。C++ [生命周期模块](../../include/distributed/request_lifecycle.h)只维护身份、资源证据与计数。存在待确认分配、当前段或提前一段的未完成计划、尚未接受的采样时，拒绝此次暂停。通过检查后请求回到等待状态并清除执行阶段，保留 UUID 和输出步数，结束原因仍为空。

| 可用证据 | 重新准入与计算 |
| --- | --- |
| 原资源全部保留 | 按卡核对本次暂停的恢复确认、输入进度及输出步号。保持原代次，继续未完成的 Prefill 或直接进入下一步 Decode |
| 原代资源全部归还 | 再准入时代次加一，各卡从未分配开始独立准备。旧代次的计算、故障或回收消息不能操作新分配 |
| 资源仍在回收或只归还了部分卡 | 保持等待。当前每个请求使用一个公共资源代次，不能把仍在使用的旧资源改标为新代次 |
| 等待时取消或有资源失联 | 进入收尾，保留原代次并继续跟踪归还或隔离，不允许重新准入 |

[普通生成计划](../../src/distributed/process_generation.cpp)使用 C++ 计算下一段。重新分配后，历史长度等于原提示词长度加已接受的输出数。已核实的共同前缀不重算，重建历史的中间分块不采样。以 3 个提示词 Token、已输出 2 个 Token 为例，历史共 5 个位置。若恢复了前 3 个位置，只处理最后 2 个位置，末段才请求第 3 次采样。

第 5.1 节的 Python 主机检查入口另有 7 项 [C++ 重入契约](../../test/distributed/executor_contract.cpp)。覆盖保留原资源后的分块续算与直接解码、旧代次隔离、等待时取消及失联、有无可恢复前缀的重算范围。现有同步生成入口复用普通计划计算。调度器触发抢占、原序重新入队、Worker 释放单次分配、跨卡共同前缀协商及客户端输出连续性分别接入和验收。抢占不得借用请求结束指令。

<a id="lifecycle-history"></a>

### 5.5 重新分配时的历史输入与采样步号

1. C++ [生成协调器](../../src/distributed/process_generation.cpp)在新一代分配前核对原提示词长度、已接受输出数与位置上限。把已接受的输出按原序接到提示词之后，包含最后一个尚未送入 Decode 的 Token。原资源仍在使用或已经提交初始化时，禁止重复创建上下文。
2. C++ [二进制协议](../../src/distributed/executor_protocol.h)仅在重算已生成输出时给初始化帧追加一个小端 64 位无符号计数。首代和未生成输出的重入沿用原帧。应答在已有步号字段回显该计数，与请求 UUID 和资源代次一起校验。普通执行帧仍用步号指定本段采样任务。
3. C++ [Worker](../../src/distributed/executor_worker.cpp)把历史及计数交给 [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)。首个新采样步为已接受输出数加一。缓存进度仍从实际恢复位置开始，当前单卡路径从零重算。旧版兼容执行器拒绝非零历史输出计数。

第 5.1 节的 Python 入口登记 5 个 C++ 主机用例，覆盖原帧、历史顺序及零值 Token、进度冲突、损坏消息和应答关联。当前同步入口使用同一初始化函数启动普通请求。带有历史输出的重新准入还需抢占调度器驱动，GPU 生成与客户端交付连续性单独验收。

<a id="context-receipt"></a>

### 5.6 本卡上下文归还确认

C++ [公共 Worker](../../src/distributed/executor_batch.h) 在本卡按请求 UUID 和资源代次跟踪活动上下文。初始化时执行器同时提供上下文编号和所属资源池，两个值仅在本卡模型实例内有效。回收时按以下顺序处理。

1. [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)和 [Qwen3 兼容执行器](../../src/distributed/qwen3_executor.cpp)各自确认本卡资源已归还后返回明细。已回收的分配只返回保留期内可核实的原回执。
2. [公共回执检查](../../src/distributed/executor_result.h)核对请求身份及独占上下文。上下文池只能归还本次取得的一个编号，不能同时记录为解除共享引用。其他池可以使用相同的数字编号。
3. 只有当前代次的明细匹配时，Worker 才移除本卡对应的活动记录。已完成分配的重复回执不能删除新代次。身份或明细冲突时保留活动记录并沿用故障隔离路径。此检查不改变进程间帧格式，不触发新的全组查询。

[Python 索引检查入口](../../test/distributed/run_qwen35_index.py)在主机模式下调用 [C++ 检查器](../../test/distributed/qwen35_index_check.cpp)，分 10 项核对重复、迟到、错代、错池、错号、缺失、重复明细、夹带其他请求和共享引用冲突。另保留原有协议检查。此处只验证本卡回执与活动索引，设备实际释放、在途重试及抢占触发单独验证。

<a id="lifecycle-preempt-release"></a>

### 5.7 单卡抢占时只归还当前分配

本节实现[抢占后重算](QWEN35_PROCESS_MIGRATION.md#preemption-resume)所需的释放操作。请求 A 处于等待状态，调度器保留它的历史。归还成功后，本卡可以将这次分配的空间交给其他请求。A 再次准入时使用原 UUID 和新代次，第 5.5 节的初始化流程负责重建历史。

| 模块 | 实现和边界 |
| --- | --- |
| [生命周期](../../include/distributed/request_lifecycle.h)和[生成协调器](../../src/distributed/process_generation.cpp) | C++ 只允许已正式抢占且未确认保留原资源的单卡请求提交。同步调用收到有效回执后依次确认停止访问和归还。提交结果无法核实时隔离占用 |
| [公共二进制协议](../../src/distributed/executor_protocol.h) | C++ 在 ExecuteBatch 中单独传输释放计划，计算项数为零，后接请求键、REL1 标记、32 位已计算输入长度和 64 位累计接受步数。应答核对同一请求键、标记和两项进度，要求本次占用归零且没有采样。普通计算的帧格式保持不变 |
| [GPU Worker](../../src/distributed/executor_batch.h) | C++ 按代次核对活动记录及暂停边界，复用第 5.6 节的上下文回执校验。旧代回执不能清除新代索引。旧版兼容路径拒绝抢占释放 |
| [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp) | C++ 再核对本代输入进度和采样步数。沿用当前单卡 CUDA Runtime 设备同步及页归属检查，释放后短期保存边界与回执。相同代次重复提交时只返回已核实的回执。后续异步回收单独验收 |

[Python 检查入口](../../test/distributed/run_qwen35_index.py)分开执行模拟证据检查、[C++ 主机协议用例和 TP1 设备用例](../../test/distributed/qwen35_index_check.cpp)。设备用例让 A 和 B 同时持有资源，抢占 A 后继续解码 B。A 重新分配、重算到 128 个位置后重发旧释放计划，核对本卡共占 3 页。再处理 2 个位置后共占 4 页。逐行核对实际贪心输出和采样步，收尾后占用归零。

此处由检查器在明确的安全边界触发正式进程组调用。服务调度器自动选择抢占对象、按原序号重新入队、多卡恢复及客户端输出连续性另行接入。

<a id="worker-memory-stats"></a>

### 5.8 单卡显存统计

[公共显存管理器](QWEN35_PROCESS_MIGRATION.md#unified-gpu-memory-manager)提供按需诊断。协调器通过已有的 C++ [QueryState 指令](../../src/distributed/executor_protocol.h)向单卡 Worker 请求统计，空请求键加 MEM1 标记。普通资源查询和按请求查询沿用原帧。常规生成、准入和收尾不增加查询。

| 数据来源 | 采集方式与使用范围 |
| --- | --- |
| 设备总量与空闲量 | C++ [本卡显存管理器](../../src/distributed/worker_memory.h)通过 CUDA Runtime 读取同一次驱动快照。其他进程也会影响读数 |
| 托管已用与余额 | 从该管理器的分配记录和当前额度取得。余额属于既有额度，不能和设备空闲量相加 |
| KV 池、卷积历史和递归矩阵 | C++ [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)独立核对设备存储归属及分配字节数。全注意力层的 K、V 各按底层页池计一次。线性层按已分配的活动槽和空闲槽统计两类存储，另计前缀和验证快照 |
| 逻辑页与活动槽位 | C++ [GPU Worker](../../src/distributed/executor_worker.cpp)保留原逻辑占用字段，显存查询另返回七项无符号 64 位字节数。身份、范围及容量不一致时拒绝该快照 |

例如 A 归还 2 个逻辑页后，B 可以继续使用自己的页。KV 页池仍保留底层分配，统计容量不变。线性状态的内容随请求失效，完整的独占分配由[本卡专用池](#dense-resident-slots)持有。统计只说明当前资源持有量，不能用这些字段推算驱动已释放多少显存，也不包含全部权重和工作区。

[Python 显存检查入口](../../test/distributed/run_qwen35_memory.py)通过 [C++ 检查器](../../test/distributed/qwen35_index_check.cpp)分别核对协议和实际设备读数。设备模式覆盖双槽分配、首次前向、同卡两请求、抢占、重入、跨页、收尾和首次前向前取消，共十次取样。按模型配置独立计算每个逻辑页跨层的存储量及每份 FP16 线性状态的字节数。[池卸载](#dense-cache-unload)和整卡启动预算另行验收。

<a id="worker-allocation-budget"></a>

### 5.9 按本卡预算申请显存

C++ [显存管理器](../../src/distributed/worker_budget.h)由每个 Worker 单独持有。设定托管上限后，单次可申请字节数取「托管上限减去尚未归还的字节数」与「本次驱动空闲字节数」的较小值。例如余额 32 字节，设备只剩 7 字节时，8 字节的申请会直接失败。外部占用减少后，下一次申请使用新读数。查询、借用已有地址和逐 Token 采样都不会重复扣费。

[C++ 设备接口](../../src/distributed/worker_memory.h)核对 CUDA 设备号并调用 CUDA Runtime。检查和分配之间其他进程仍可能占用显存，只有底层申请成功才登记用量。按分配编号归还，确认释放成功后恢复额度。释放结果不明时禁止继续使用这个实例，也不再重试该地址。

各卡的 [C++ Worker](../../src/distributed/executor_worker.cpp)在加载时申请采样及通信存储，在卸载时归还。逐笔申请还要满足[本卡启动预留](#worker-tp-reservation)。专用池保留自己的分配和回收方式。启动时如何核算这些资源见[启动规划](QWEN35_PROCESS_MIGRATION.md#startup-memory-plan)。

[Python 显存检查入口](../../test/distributed/run_qwen35_memory.py)按名称调用 [C++ 主机检查器](../../test/distributed/qwen35_index_check.cpp)。检查器只替换设备接口，逐项验证生产管理器的分配、拒绝、计费、归还和隔离。真实设备上的托管申请、采样和卸载另行验证。

<a id="worker-startup-memory"></a>

### 5.10 单卡加载前后核算显存

本节接入 Qwen3.5 稠密版单卡进程。公共 C++ [显存管理器](../../src/distributed/worker_budget.h)在模型加载前通过 CUDA Runtime 读取总量和空闲量。默认按总量的 90% 向下取整，得到本卡引擎上限。加载前已存在的外部占用只影响实际空闲量。按两者中较小的值扣除后续采样存储，得到本次加载的权重和必需缓存合计上限。

1. [Worker](../../src/distributed/executor_worker.cpp)通过 C++ [运行选项](../../include/distributed/model_executor.h)把字节上限交给[稠密执行器](../../src/distributed/qwen35_executor.cpp)。[权重加载器](../../src/distributed/qwen35_weights.cpp)按目标精度核算设备存储，包含预热时迁移的归一化参数，绑定的输出头与输入权重只算一次。分配目标张量前检查预算和即时可用量。
2. 预热结束，Worker 从本地执行器读取已建的缓存大小，再查一次本卡空闲量。常驻占用估计取「已知权重与缓存之和」和「加载期间设备空闲量的净减少」中的较大值。两者都包含权重，不能相加。从引擎上限中减去估计值，再留出第 5.13 节的状态缺口后确定托管额度，申请采样存储时再检查当前空闲量。采样存储只在申请成功后实际扣费。
3. 例如状态已全部分配、总量 24 GiB、常驻占用 14 GiB 时，引擎预算剩余约 7.6 GiB。设备实际空闲 5 GiB 时，当前新分配最多 5 GiB。模型发布前记录本卡加载前后读数、实际额度、权重、缓存及采样存储字节数。

加载期间其他进程的申请和归还也会改变设备读数。外部申请可能抬高估计值，外部归还可能掩盖尚未单独统计的工作区开销。该估计只反映加载前后两个时点。预热峰值、后建的池、每种工作区的独立测量及多卡联合规划仍需分别核验。

[Python 检查入口](../../test/distributed/run_qwen35_memory.py)按启动记录独立计算余额并与首次统计对照。[C++ 主机用例](../../test/distributed/qwen35_index_check.cpp)覆盖默认比例、外部占用变化、常驻下限、异常容量、预热超额和重新加载。[设备权重检查器](../../test/distributed/qwen35_weight_check.cpp)另按各目标回读字节数核对执行器上报的权重合计。

<a id="process-gpu-utilization"></a>

### 5.11 设置进程后端的显存比例

显式选择 Qwen3.5 稠密版单卡或[普通 TP 进程](#tp-gpu-utilization)时，可传入 `--gpu-memory-utilization 0.75`，让本卡引擎预算上限为整卡总量的 75%。取值大于 0 且不超过 1，默认 0.90。设置为 1 也要核对设备实际空闲量。该项只在会话启动时确定，不改变推理后端默认选择。

| 位置 | 实现与验证 |
| --- | --- |
| [Python 参数入口](../../tools/weaveinfer/util.py)和[模型工厂](../../tools/weaveinfer/process_tp.py) | 新参数与原有 `--gpu_mem_ratio` 共用同一配置。未支持自定义比例的进程路径拒绝非默认值 |
| [Python 单次入口](../../tools/weaveinfer/qwen3_process_chat.py)、[HTTP 入口](../../tools/weaveinfer/qwen3_process_server.py)及[常驻会话](../../tools/weaveinfer/qwen3_process_session.py) | 仅非默认值追加原生参数。核对单次报告或常驻启动、关闭应答中的比例。自定义比例缺失或不一致时拒绝使用该结果 |
| [C++ 协调器](../../tools/src/tp_generate.cpp)和[生成会话](../../src/distributed/process_generation.cpp) | 创建进程组前校验参数。通过公共加载指令下发，加载成功后保留已校验的输入文本作为比例应答，避免 JSON 数字输出时舍入 |
| [C++ 进程协议](../../src/distributed/executor_protocol.h) | 默认比例沿用单槽、多槽原帧。非默认值在模型路径后写入 32 位槽数、GMU1 标记和 64 位小端双精度数。拒绝越界、非有限、截断、重复默认值及用于其他操作的扩展 |
| [本卡 C++ 管理器](../../src/distributed/worker_budget.h) | 按 CUDA Runtime 读出的设备总量计算字节上限，加载后依第 5.10 节核算余量。其他卡和外部进程的用量不改变计算基数 |

[入口检查](../../test/distributed/run_qwen35_entry.py)区分 Python 模拟与实机路径。后者还需从 Worker 的启动日志核对实际字节上限、进程退出和生成结果或监听前健康状态。[配置检查](../../test/distributed/run_qwen35_config.py)使用 [C++ 主机检查器](../../test/distributed/executor_contract.cpp)核对帧兼容、异常拒绝及不同总容量的计算结果。

<a id="worker-startup-kv"></a>

### 5.12 按最长请求逐池检查 KV 容量

[缓存保障标准](QWEN35_PROCESS_MIGRATION.md#startup-cache-capacity)先接入 Qwen3.5 稠密版 TP1、FP16、Eager。一个请求最多写入 2048 个位置，每页 128 个位置，所以每个全注意力层的 K 池和 V 池都至少需要 16 页。增加并发槽数不改变这个下限。即使 K 有 17 页，V 只有 15 页仍无法启动。

1. [公共 C++ 容量计算](../../src/distributed/startup_cache.h)按单请求驻留位置向上取整。每个池每页的字节数等于页长乘本卡 KV 头数、头维度和每个元素的字节数。按全注意力层数的两倍计算所需的池数。页数扣除固定不可用页后逐池核对，当前单卡路径固定不可用页为零。
2. [稠密执行器](../../src/distributed/qwen35_executor.cpp)在加载权重前从第 5.10 节的上限中留出这些池的最低字节数。预热后复用已有池，缺池时按正式前向的层号和 K、V 编号建池。[C++ 布局检查](../../src/distributed/qwen35_paged_kv.cpp)核对设备张量的形状、步长及精度。执行器通过 CUDA Runtime 核对设备归属，检查各池存储独立、没有活动引用，按真实分配顺序预览各层共用的插入页号。预览不为请求领页。核对失败时拒绝发布模型。
3. [本卡 C++ 预算管理器](../../src/distributed/worker_budget.h)按实际分配量复核权重与缓存总量。汇总时不重复扣减启动前估算的最低字节数。线性层的卷积和递归状态单独核算。

[Python 启动容量检查](../../test/distributed/run_qwen35_capacity.py)通过[后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--capacity-only` 选择。合成记录覆盖页池不足、层号错配和最终页表错误。已有产物模式调用 [C++ 检查器](../../test/distributed/qwen35_index_check.cpp)核对算术与拒绝边界。实机模式通过正式模型工厂分块处理 2047 个输入 Token，生成两个 Token。第一次采样结果在位置 2047 写入 KV，最后一次采样结果无需再做前向。逐层核对启动记录与实际 16 页的索引。[显存检查](../../test/distributed/run_qwen35_memory.py)同时要求首次快照与启动日志中的页池字节数一致。

<a id="worker-startup-state"></a>

### 5.13 按并发槽位核算模型状态

[启动状态池标准](QWEN35_PROCESS_MIGRATION.md#startup-cache-capacity)要求每个请求的可写状态独立。Qwen3.5 稠密版 TP1 的[模型执行器](../../src/distributed/qwen35_executor.cpp)用 C++ 从文本配置推导本卡全部线性层的单槽需求，通过[模型加载结果](../../include/distributed/model_executor.h)交给 Worker。两种状态都采用 FP16。

| 状态 | 每槽字节数 |
| --- | --- |
| 卷积历史 | 线性层数 × 窗口宽度 × (2 × K 头数 × K 头维度 + V 头数 × V 头维度) × 2 |
| 递归矩阵 | 线性层数 × V 头数 × K 头维度 × V 头维度 × 2 |

[公共 C++ 容量计算](../../src/distributed/startup_cache.h)按池计算「单槽字节数 × 加载时的请求槽数 + 整批额外临时字节数 + 启用前缀复用时的快照预算」。临时项由执行器按执行模式提供，当前 Eager 普通前向的验证和回滚空间均为零。前向工作区另计。

- 加载前先给最长请求的 KV 和两种状态留出空间，其余额度交给权重加载器。预热后，[Worker](../../src/distributed/executor_worker.cpp)按实有存储核对每池的缺口。假设卷积池需要 8 MiB、递归池需要 12 MiB，已有量分别为 10 MiB 和 9 MiB，仍须留出 3 MiB 递归空间。
- [C++ 显存管理器](../../src/distributed/worker_budget.h)核对引擎上限、CUDA Runtime 实际空闲量以及采样存储需求。发布前从托管额度中扣除两池缺口。当前执行器在首次前向时分配每个请求的状态，启动时的预算预留不会锁定物理显存。其他进程后续占用显存仍可能使实际分配失败。[常驻池复用](#dense-resident-slots)和[卸载核对](#dense-cache-unload)分别跟踪。

[Python 容量检查](../../test/distributed/run_qwen35_capacity.py)与[显存检查](../../test/distributed/run_qwen35_memory.py)分别核对单槽及双槽日志。双槽路径还将两类状态的逐次读数与模型配置对照。[C++ 主机检查器](../../test/distributed/qwen35_index_check.cpp)直接调用生产核算逻辑，包含非零临时空间的算术边界。MTP 实际验证与回滚需在对应执行路径接入后另验。

<a id="worker-kv-budget"></a>

### 5.14 预热后确定本卡共享 KV 页数

[TP-04AE5c](../../project/TODO.md#tp-04ae5c)接入 Qwen3.5 稠密版 TP1、FP16、Eager。单请求仍最多写入 2048 个位置。共享池的每层 K、V 都可以超过 16 页。同一个请求占用一页时，各全注意力层的 K 池和 V 池各占一个相同页号。

1. [Worker 的 C++ 显存管理器](../../src/distributed/worker_budget.h)通过 CUDA Runtime 读取本卡空闲量。把已核对的 KV 数据字节加回空闲量，以便计算整个新池的容量。加载前后空闲量之差和权重字节数取较大值，作为不含 KV 的常驻量。额外分配开销仍计入占用。
2. 分别检查引擎预算减常驻量、加回 KV 后的设备空闲量。取较小值扣除采样存储，并受加载前的模型上限减权重约束。再扣除尚未建立的卷积与递归状态池。[公共 C++ 计算](../../src/distributed/startup_cache.h)将余额除以一个逻辑页跨全部 K、V 池的字节数，向下取整。若低于第 5.12 节的逐池下限，加载失败。
3. [稠密 C++ 执行器](../../src/distributed/qwen35_executor.cpp)只在本 Worker 独占模型、设备已同步且所有页均无活动引用时重建。先解除旧地址依赖，确认设备访问结束，再清理旧池。新池沿用[该模型实例的层号偏移](../../src/models/qwen3_5.cpp)，与正式前向查找相同的池。按实际读数复核时只允许调小目标页数。预算足够且容量稳定后才发布模型。
4. [C++ 加载回执](../../src/distributed/executor_protocol.h)在权重明细后可附加 KVP1 和 64 位页数。原帧无该字段时容量未知。执行器按确认页数检查整批需求，单请求进度和占用仍受原长度限制。整卡查询及清理反馈按活动槽数校验汇总占用。

[后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--kv-budget-only` 使用[独立 Python 检查](../../test/distributed/run_qwen35_kv_budget.py)和[C++ 检查器](../../test/distributed/qwen35_index_check.cpp)。合成记录只验证判定逻辑。主机用例覆盖预算、设备读数和协议。设备用例需要每池至少 18 页，在同一正式进程组中交替执行两个 1024 Token 的请求，逐次核对占用 8、16、18、9、0 页，并从实际 FP32 分数核对各请求的两步贪心输出。此项不扩大公开入口的并发范围，候选组合的预热峰值验证另见 [TP-04AE4](../../project/TODO.md#tp-04ae4)。

<a id="worker-schedule-profile"></a>

### 5.15 按单卡硬件与调用场景选择初值

[TP-04AE8](../../project/TODO.md#tp-04ae8)先接入 Qwen3.5 稠密 TP1 的显式进程入口。初始候选用于启动评估，不能据此宣布可同时执行 256 或 1024 个请求。现有公开生成会话仍逐请求执行。

| 模块与技术 | 职责 |
| --- | --- |
| [模型工厂适配](../../tools/weaveinfer/process_tp.py)、[服务入口](../../tools/weaveinfer/qwen3_process_server.py)与[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)，Python | `serve` 和 `server` 明确传入在线模式。单次生成、`run` 和 `chat` 使用离线模式。会话持久化不影响场景 |
| [进程组](../../src/distributed/process_group.cpp)与 [Worker](../../tools/src/tp_worker.cpp)，C++ 和 CUDA Runtime | 需要规划时在创建进程前约定扩展。Worker 复用绑定设备时取得的名称和总显存，在 Hello 的 UUID 和设备名之间追加 GPM1 标记及 64 位总字节数。其余入口沿用原帧，无需额外查询 |
| [公共选档函数](../../include/distributed/startup_schedule.h)与[协调进程](../../tools/src/tp_generate.cpp)，C++ | 加载前按[单卡分档表](QWEN35_PROCESS_MIGRATION.md#startup-batch-defaults)选取并发及 Token 初值。设备型号按完整单词识别，GB100 不属于 GB10 例外。每轮 Token 候选约束单次 Prefill，分块上限仍单独配置 |
| [应答检查](../../tools/weaveinfer/qwen3_process_chat.py)，Python | 核对启动报告的 `startup_candidate` 场景、总量字符串及两个候选上限，退出时核对与启动记录一致。离线调用兼容旧应答 |

[选档检查](../../test/distributed/run_qwen35_schedule.py)的合成模式只验收 Python 应答检查。已有产物模式通过 [C++ 检查器](../../test/distributed/qwen35_index_check.cpp)覆盖 70 和 160 GiB 上下一个字节及边界、设备例外和损坏帧。[入口检查](../../test/distributed/run_qwen35_entry.py)在设备模式下再核对真实启动命令、设备信息和显存预算记录。显式上限、自动降档和实测预热分别见 [TP-04AE3](../../project/TODO.md#tp-04ae3)、[TP-04AE9](../../project/TODO.md#tp-04ae9) 和 [TP-04AE4](../../project/TODO.md#tp-04ae4)。

<a id="worker-schedule-limits"></a>

### 5.16 显式上限与自动项的联合校验

[TP-04AE3](../../project/TODO.md#tp-04ae3)在[初始档位](#worker-schedule-profile)之后应用用户配置。省略参数和 `-1` 都表示自动。正整数表示显式上限。每轮预算约束实际安排的计算位置，单个请求的分块大小仍可单独设置。

| 模块与技术 | 职责 |
| --- | --- |
| [参数与模型工厂](../../tools/weaveinfer/util.py)、[进程适配](../../tools/weaveinfer/process_tp.py)，Python | 命令行和 JSON 接受 `max_batch`、`max_batched_tokens` 及连字符别名。当前 Qwen3.5 稠密 TP1 公开入口一次处理一个请求，显式并发只支持 1。线程入口不接受自定义每轮预算 |
| [常驻会话](../../tools/weaveinfer/qwen3_process_session.py)、[单次生成](../../tools/weaveinfer/qwen3_process_chat.py)与[服务入口](../../tools/weaveinfer/qwen3_process_server.py)，Python | 只传递显式上限。配置显式值后，旧应答缺失候选组合或上限被改写都导致启动失败。常驻会话退出时再次核对 |
| [公共预算计算](../../include/distributed/startup_schedule.h)，C++ | 解析正 int32 或 `-1`，使用 64 位计算[最低预算](QWEN35_PROCESS_MIGRATION.md#running-prefill-gap)。仅指定每轮上限时约束自动并发数。仅指定并发时自动预算至少满足下限。显式预算不足时报告最小值，超出整型范围时提示减小并发或最小块长 |
| [协调器](../../tools/src/tp_generate.cpp)与[生成执行计划](../../src/distributed/process_generation.cpp)，C++ | TP1 Eager 最小分块为 1。每次选取剩余输入、分块上限与本轮预算三者的最小值。自动并发候选值仅用于评估，当前入口没有开放多请求并发 |

[后台检查](../../test/distributed/run_qwen35_limits.py)使用 `--limits-only`。模拟模式检查命令、应答、实际进程回收与错误出口。已有产物模式通过 [C++ 检查器](../../test/distributed/qwen35_index_check.cpp)核对四种组合、下限及溢出。单卡设备模式分别设置预算小于分块、分块小于预算及单 Token 预算，从正式生成的提交、前向和采样日志核对每段范围与最终输出。实际显存不足时调整自动项及重新预热分别见 [TP-04AE9](../../project/TODO.md#tp-04ae9) 和 [TP-04AE4](../../project/TODO.md#tp-04ae4)。

<a id="worker-prefill-warmup"></a>

### 5.17 按实际最大 Prefill 分块预热

[TP-04AE4](../../project/TODO.md#tp-04ae4)先接入 Qwen3.5 稠密 TP1 的形状校验。以每轮预算 2、单请求分块上限 4 为例，启动预热用 2 个 Token，运行时每段最多计算 2 个 Token。完整上下文保障仍为 2048 个位置。这里验证单请求形状，显存峰值及容量不足重试还需单独验证。

| 模块与技术 | 职责 |
| --- | --- |
| [生成协调](../../src/distributed/process_generation.cpp)与[控制协议](../../src/distributed/executor_protocol.h)，C++ | 对独立初始化的请求，取第 5.16 节计算的有效块长和 2048 的较小值。加载指令在请求槽数和可选显存比例后追加 PFW1 与 32 位块长。原帧仍可读取，拒绝重复、乱序、截断及越界值。逐轮执行指令不带此字段 |
| [GPU Worker](../../src/distributed/executor_worker.cpp)与[稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ 和 CUDA Runtime | 将加载上限交给本卡模型，未声明时采用最大服务长度。等待设备完成，检查分块参数和页面配置，再确定最终页池。运行时逐项拒绝超过该块长的 Prefill |
| [通用预热](../../src/models/basellm.cpp)，C++ 调用 CUDA 前向 | 进程入口按计划长度建立独立预热上下文，执行后不向其中追加 Decode。允许完整的 2048 Token，避免沿用预留一页后只跑 1920 Token 的通用裁剪。原有无参数预热保留原行为 |

[后台检查](../../test/distributed/run_qwen35_warmup.py)使用 `--warmup-only`。模拟模式单独检查记录完整性、实际长度和先后顺序。主机模式由 [C++ 检查器](../../test/distributed/qwen35_index_check.cpp)校验协议。设备模式通过正式 CLI 核对单 Token、1921、2048、预算与分块分别生效、两者均超过上下文的情形。核对前向记录、预算计算、加载完成和真实输出后才能判定结果。

<a id="worker-warmup-memory"></a>

### 5.18 以预热期间的显存读数限制 KV 扩容

[TP-04AE4](../../project/TODO.md#tp-04ae4)在稠密 TP1 Eager 预热期间记录本卡最小空闲显存。只用结束时的读数可能漏掉执行后已经释放的临时工作区。新上限与第 5.14 节的常驻量核算同时生效，取较小值。

| 模块与技术 | 职责 |
| --- | --- |
| [预热采样](../../include/devices/cuda/worker_memory_probe.h)和 [CUDA 分配路径](../../src/devices/cuda/fastllm-cuda.cu)，CUDA C++ | 在调用线程登记单次预热的采样器。进入、成功执行受检分配、[目标前向完成](../../src/models/basellm.cpp)以及设备同步后分别读取显存。前向结束时活动状态仍在，即使全部复用内存池也能采样。异常退出时注销，采样故障不得改变分配返回值 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)和[本地加载接口](../../include/distributed/model_executor.h)，C++ | 只在本卡同步加载期间传递观测、权重和缓存布局。执行器预热一个请求，计算单槽卷积历史与递归状态，以及所有槽位需要的状态容量 |
| [Worker](../../src/distributed/executor_worker.cpp)和[显存管理器](../../src/distributed/worker_budget.h)，C++ | 在首次规划 KV 之前检查采样结果。每次重新核算页数都保留同一上限，发布模型时再核对实占与托管余额。读数不可信或容量不足时停止加载 |

以字节为单位，取加载前空闲量与预热最小空闲量之差、权重加基础 KV 池和一个活动槽位之和，两者较大值作为预热占用估计。引擎预算减去该值后，与最小空闲量取较小值。从中扣除额外状态槽、多槽所需的分数矩阵和待申请的各槽采样输出，所得余量允许扩充基础 KV 池。余量为负时不可发布。基础 KV 和已覆盖的单槽状态不会再扣一次。最终托管余额也受扩容后剩余空间约束。

该观测只覆盖指定采样点，其他进程可能影响设备读数，库内和其他线程的短时申请可能落在采样点之间。多卡、图回放及自动降档后重新预热需另行验证。当前代码不改动默认入口。

[后台检查](../../test/distributed/run_qwen35_peak.py)使用 `--peak-only`。Python 独立复算每次扩容和发布余额。[C++ 主机用例](../../test/distributed/qwen35_index_check.cpp)通过受控设备读数检查正式预算函数。设备用例从单卡 CLI 分别提交完整、单 Token 和小分块预热，核对真实进度、显存记录和输出。

<a id="worker-startup-adjustment"></a>

### 5.19 稠密单卡按预热结果调整自动预算

[TP-04AE9](../../project/TODO.md#tp-04ae9)先覆盖当前只有一个活动请求的公开入口。比如硬件初值为 256 个请求、每轮 8192 个 Token，当前入口只开放一个请求，预热长度受 2048 个位置和分块上限约束。首次组合满足资源要求就直接采用。配置的并发上限超过当前能力时仍明确拒绝。

| 模块与技术 | 职责 |
| --- | --- |
| [启动参数选择](../../include/distributed/startup_schedule.h)，C++ | 对照状态槽上限与每轮工作区能力，先限制自动 Token 预算，再按最小分块要求和可用槽位收缩自动并发。显式上限不可调低。单槽入口在预热确认容量不足时，将实际预热块长折半作为下一轮自动预算，向下取整，最低为 1。成功后立即停止 |
| [本卡预算](../../src/distributed/worker_budget.h)与[稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ | 仅在设备已同步且预热读数可信时区分本次组合的容量不足。读数异常、普通加载失败、协议故障和执行错误不触发重试 |
| [Worker](../../src/distributed/executor_worker.cpp)、[二进制协议](../../src/distributed/executor_protocol.h)与[进程组](../../src/distributed/process_group.cpp)，C++ | 单槽加载的专用失败应答使用 WMC1、原预热块长及有界诊断文本。先核对会话、序号、块长和完整帧，再隔离失败实例并回收进程。回收未确认时按故障退出，不解析错误文本来决定重试 |
| [生成协调器](../../tools/src/tp_generate.cpp)，C++ | 新建 Worker，核对逻辑设备、型号及总显存，重新加载和预热。保留初始候选与启动记录，每次记录进程、预算、实际块长和结果。只有最后一个成功的实例可以接收请求 |
| [单次入口](../../tools/weaveinfer/qwen3_process_chat.py)与[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)，Python | 核对每次尝试的形状、降档原因和最终 Worker。会话关闭时复核同一组记录，兼容未上报重试历史的旧应答。Python 不选择预算 |

折半是当前单槽路径的试探步长，目的是跳过多次相同的预热形状。以分块上限 7 为例，首次预热 7 个位置，容量不足时依次试 3、1。每次均重新核算基础 KV 和状态池需求。显式每轮预算冲突或最小块仍不可用时保留失败原因。实际多槽状态池和 TP 多卡的联合调整仍需后续接入。

[后台检查](../../test/distributed/run_qwen35_adjust.py)使用 `--adjust-only`。模拟模式核对应答和会话收尾。[C++ 主机检查器](../../test/distributed/qwen35_index_check.cpp)覆盖档间取值、协议畸形、同文案的普通错误、回收失败和首个可行值。设备模式分别检查首次通过和受控预算下的真实重试。后者先按本卡观测确定验证区间，再通过公开显存比例参数启动。没有可用区间或未触发预期路径时不能判定通过。

## 六、进程通信与线程分工

<a id="worker-io-owner"></a>

### 6.1 每个副本由一个通信线程管理 Worker 连接

按[图 60](QWEN35_PROCESS_MIGRATION.md#fig-worker-connection-ownership)将原先的监控线程用于收发控制指令、检查心跳和监测子进程退出。一个副本内的所有 Rank 共用这一个通信线程。各 GPU 进程仍独立执行本卡工作。

| 模块与技术 | 职责 |
| --- | --- |
| [进程组接口](../../include/distributed/process_group.h)，C++ | 心跳、单卡公共模型指令和批次可异步提交，调用方通过各自的 `std::future` 取得结果或错误。异步接口按值交接输入。旧同步接口等本次应答后返回 |
| [进程组实现](../../src/distributed/process_group.cpp)，C++、Linux | 用短时互斥锁保护任务队列和状态快照。空队列首次收到任务时以 `eventfd` 唤醒通信线程。由该线程握手、分配指令序号、使用非阻塞套接字收发、检查 `pidfd` 并完成正常关闭。Qwen3 兼容路径、MoE 和 PD 控制指令也经该队列交接 |
| [控制面检查器](../../tools/src/tp_check.cpp)，C++ | 调用公开进程组接口检查慢响应、关闭、故障、并发提交、重启和回收。并发场景使用正式 Worker 的控制模式 |
| [应答夹具](../../test/distributed/control_exit_worker.py)和[报告脚本](../../test/distributed/run_worker_io.py)，Python | 控制两张卡的应答顺序，核对各次指令、返回值和退出证据，不加载模型 |

**慢卡场景。** 第一条心跳已发到两张卡。Rank 1 先回复，Rank 0 暂缓回复。此时调用方可以提交第二条心跳，读取本地的进程组状态和 Worker 身份。通信线程先收取 Rank 1 的完整帧，等 Rank 0 的应答也通过校验后完成第一条心跳，然后发送第二条。

**停止与故障。** 主动停止时关闭提交入口，尚未出队的任务收到未发送错误，已出队的事务沿用原截止时间。通信线程完成退出握手和回收后，停止方才释放唤醒句柄。发生故障时先关闭提交入口并通知控制线程本组已隔离，完成有界回收并发布最终结果后再通知未下发的事务。无法确认回收的进程保留在本组，禁止重新启动。重新启动清除旧序号和加载标志。

**后续接入。** 普通批次等待期间的[定向查询](#batch-target-query)、[逐卡心跳](#batch-heartbeat)和[归还过程中的独立计算](#release-stream)沿用同一通信线程。默认入口保持不变。

[后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--worker-io-only`。加 `--fixtures-only` 核对双进程夹具，加 `--build` 并指定已有产物目录运行四项 C++ 主机检查。两组都不执行 GPU 推理。

<a id="session-io"></a>

### 6.2 常驻会话的并发提交与应答分发

本步接续第 6.1 节的常驻会话收发任务，对应[服务通信线程](../../project/TODO.md#tp-04l27a)、[并发提交](../../project/TODO.md#tp-04l3r)和[逐请求应答](../../project/TODO.md#tp-04l3s)。普通 TP 的 Python 客户端可以在 A 未结束时向同一连接发送 B。C++ 服务线程将完整命令交给控制线程，继续接收取消事件、发送结果。控制线程当前逐条执行生成，HTTP 并发转发和多请求准入、组批仍待接入。

| 模块与技术 | 职责 |
| --- | --- |
| [常驻入口](../../tools/src/tp_generate.cpp)，C++ | 声明并发协议能力，控制线程处理生成、PD、清缓存和退出，将逐请求结果交给服务线程。保留公共生成及资源归还检查 |
| [服务通信线程](../../tools/src/tp_service_io.h)，C++、Linux | 独占服务流和兼容取消通道，按可读写事件推进半帧，用条件变量通知控制线程，用 eventfd 通知待发送消息与可中止的事务。协议损坏时停止复用 |
| [会话](../../tools/weaveinfer/qwen3_process_session.py)和[应答分发](../../tools/weaveinfer/tp_session_io.py)，Python | 协商能力、串行写入完整帧，一个读线程按会话序号与 UUID 核对应答。每个调用者处理自己的 Token 和错误。清缓存、PD 与关闭先排空已提交请求 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++ 和[会话用例](../../test/distributed/run_session_io.py)，Python | C++ 检查本地套接字上的正式服务线程，Python 对接独立模拟协调器并记录每个请求的应答和退出状态 |

**协议兼容。** 就绪帧含整数 `session_multiplex=1` 时采用并发协议。连接序号从 1 连续递增。生成请求携带内部 UUID，Token、负载、最终应答都回显该标识。取消使用原序号与 UUID，不占新序号。收到最终应答后迟到的取消不再生效。未协商并发能力时仍按原协议逐次收发，旧客户端可以继续使用四字节取消数据报。独立命令行和默认推理入口保持原选择逻辑。

**验收。** [后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--session-io-only`。加 `--fixtures-only` 检查 15 项 Python 用例。加 `--build` 并指定已有产物目录执行本节 8 项收发用例及[等待队列的 6 项主机用例](#generation-queue)。两类检查分别记录在主表，均不覆盖真实 GPU 调度。

<a id="http-admission"></a>

### 6.3 HTTP 入口按未结束请求总数限流

本步将[并发会话](#session-io)接到[正式 HTTP 入口](../../project/TODO.md#tp-04l5a)。支持并发协议的普通 TP 会话直接接收通过检查的请求。各请求独立等待应答，服务统一跟踪截止时间。Python 仅负责接收、限流、输入准备、取消转发和输出，推理排序、抢占与组批仍由 C++ 调度器负责。

| 模块与技术 | 职责 |
| --- | --- |
| [参数入口](../../tools/weaveinfer/util.py)与[模型适配](../../tools/weaveinfer/process_tp.py)，Python | 正式服务使用 `--tp-max-inflight-requests` 指定正整数，省略时不限。校验后传给服务。生成调用转交服务已分配的 UUID |
| [HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)，Python | 同一把锁内检查总数并登记内部 UUID。独立服务脚本参数为 `--max-inflight-requests`。支持并发的会话复用原生连接，每个未结束请求使用一个转发线程，HTTP 连接线程负责流式回送和检测断连。停止时先通知取消并等待转发结束，再关闭会话 |
| [入口检查](../../test/distributed/run_http_admission.py)和[会话夹具](../../test/distributed/qwen35_entry_fixture.py)，Python | 使用正式 HTTP 处理器和本机套接字检查请求归属、名额争用及释放。用受控会话区分取消受理和生成结束 |

**名额。** 通过请求格式检查后即占一个名额，覆盖分词、等待、生成和收尾。达到上限后新推理请求收到 HTTP 503，健康检查和取消仍可进入。取消通知不会释放名额。输入准备失败、明确未提交或处理完最终应答才归还。迟到的旧通知无法影响重复使用同一外部 ID 的新请求。健康响应的 `inflight_requests` 和 `max_inflight_requests` 分别报告当前总数和配置上限。

**普通 DP 的预约时限。** 按负载选卡时，[Python HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)在登记前向副本池申请预约。若此时已过请求截止时间，普通请求和未开流的 SSE 请求均返回 HTTP 504，不占用名额或推进选卡顺序。见[预约超时回环验证](../../project/TODO.md#tp-04l5a6)。

**最终响应。** 原生生成成功后，Python 服务仍需将 Token 转成文本。旧队列、负载预约和直接转发入口都在登记最终结果前持锁复核取消和时限。若在此期间已受理取消，原非流式请求返回 499，超时返回 504。已有错误保留原响应。该检查只决定 HTTP 交付结果，保持 C++ 请求结束原因不变。见[交付前取消与超时](../../project/TODO.md#tp-04l5a4)。

**流式交付。** Python HTTP 线程在取出增量、开启 SSE 和发送正文之间复核取消和时限。原生超时回执先到时也停止发送缓存文本。尚未开启 SSE 时，主动取消返回 HTTP 499，超时返回 504。已经开流时保留已发送内容，收尾后仅发送对应的错误事件，不发送成功结束标记。HTTP 写入期间不持有服务锁，已开始的网络写入无法撤回。按时成功结束的请求仍可发完队列中的有效文本。见[流式交付检查](../../project/TODO.md#tp-04l5a5)。

**兼容范围。** 旧会话和未迁移的副本池继续使用原队列或预约机制，另受原队列容量限制。并发路径的 `--tp-queue-size` 仅供连接读入保护，已转发的请求不再占用读入名额。默认不限制未结束请求数时，连接、线程和内存仍受系统可用资源约束。C++ 副本内准入及多请求执行另行验证。

[后台检查](../../test/distributed/launch_qwen35_process.sh)使用 `--http-admission-only --fixtures-only`。用例范围见[入口模拟](../../project/TODO.md#tp-04l5a3)。

<a id="generation-queue"></a>

### 6.4 单卡副本的等待队列与步间取消

Qwen3.5 稠密模型的单卡常驻入口先保留一个运行名额。A 正在生成时，B 可以在计算步之间完成校验、入队或取消。B 取得运行名额时沿用入队时创建的生命周期记录。兼容协议仍逐次执行，单次命令行调用不经过服务队列。

| 模块与技术 | 职责 |
| --- | --- |
| [服务线程](../../tools/src/tp_service_io.h)，C++ | 在交接锁内移交完整生成消息及取消序号，遇到管理命令停止取新请求。活动取消标记保留到最终应答 |
| [会话入口](../../tools/src/tp_generate.cpp)和[消息交接](../../tools/src/tp_generation_queue.h)，C++ | 控制线程解析固定输入，保存响应上下文。非法输入和等待取消单独返回未分配回执，不读取其他请求的 KV 状态 |
| [公共生成会话](../../src/distributed/process_generation.cpp)，C++ | 按副本分配首次入队序号，按序取出队首。连接序号用于取消查找与应答，UUID 用于请求身份。运行请求继续通过原有计算、采样和归还流程结束 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++，及[测试入口](../../test/distributed/run_session_io.py)，Python | 检查器用套接字驱动正式队列，仅模拟设备回执。Python 按用例核对开始顺序、步数及结束次数并记录结果 |

**边界。** 等待取消不向 Worker 发送初始化或回收指令。已取出队首的请求在初始化前再次检查取消，设备分配后按实际资源归还。控制线程在确认前一笔通信后处理已到达事件，不在等待设备回执时改动生命周期。清缓存和卸载不能越过已有等待请求。现有单卡长度与采样能力校验保持不变，后续仍需接入容量准入、运行集合、多请求组批与抢占重排。

**验收。** [后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--session-io-only --build` 并指定已有产物目录。第 6.2 节的 8 项收发检查与[新增 6 项队列检查](../../project/TODO.md#tp-04l5b1)分别判定。仅运行 Python 模拟用例无法验证 C++ 队列。

<a id="kv-admission"></a>

### 6.5 单卡副本入队前的 KV 容量检查

**范围。** Qwen3.5 稠密 TP1 的全注意力层采用相同的完整历史页池，每页容纳 128 个 Token。各层 K 和 V 分别核对容量后上报相同上限，不能把各池的页数相加。卷积历史和递归状态单独核算。当前服务上下文仍限 2048 个位置。

| 模块与技术 | 职责 |
| --- | --- |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)和 [Worker](../../src/distributed/executor_worker.cpp)，C++ 调用已有 CUDA 运行时 | 沿用启动时逐层校验和加载回执，取预热、调整后实际建立的每池页数 |
| [生成会话](../../src/distributed/process_generation.cpp)和[容量记录](../../include/distributed/process_generation.h)，C++ | 每次加载保留静态上限，卸载成功后清除。计算和回收回执只更新动态信息。入队前将完整输入长度除以页长并向上取整，不加最大输出量，不按 Prefill 块长拆开比较 |
| [服务入口](../../tools/src/tp_generate.cpp)和[拒绝回执](../../tools/src/tp_generation_queue.h)，C++ | 就绪帧声明已确认的容量。仅在严格超限时按错误原因收尾，返回实际输入、所需页数、同一页池上限和该池对应的输入上限。拒绝不消耗排队序号或申请设备资源 |
| [模板适配](../../tools/weaveinfer/qwen3_process_chat.py)、[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)与 [HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)，Python | 支持容量回执的直接转发路径将长度判定交给协调器，保留输入格式、词表和消息大小限制。核对容量与本次请求的关联和证据，JSON 和首个 SSE 事件前的拒绝都返回 HTTP 400。证据损坏时隔离会话，旧协议沿用原长度检查 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++，以及[回归入口](../../test/distributed/run_kv_admission.py)，Python | 分开验证 C++ 的判定和 Python 的应答适配。模拟回执不代表设备容量验收 |

**限制。** 上限未确认时不能断言超限。需求等于上限时仍需独立校验上下文长度、采样能力及本轮准入条件。容量错误中的输入上限只说明页池能承载的长度。若服务上下文更短，错误消息会额外提示该限制。各卡异构页池、排队中容量更新与逐轮空闲量调度分别跟踪。

[后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--kv-admission-only`，配合 `--fixtures-only` 运行[13 项模拟用例](../../project/TODO.md#tp-04l25a)，或用 `--build` 指定已有产物目录运行[8 项主机用例](../../project/TODO.md#tp-04l25b)。

<a id="generation-rounds"></a>

### 6.6 稠密单卡常驻会话的逐轮调度

[运行集合](../../project/TODO.md#tp-04l10c)接入 Qwen3.5 稠密 TP1、FP16、Eager、贪心生成。第 5.19 节的单槽限制和第 6.4 节的逐请求交付描述仅适用于早期实现和兼容路径。新常驻会话在确认页池容量后启用逐轮调度。单次命令仍只允许一个请求，默认后端入口保持原样。

| 模块与技术 | 职责 |
| --- | --- |
| [参数适配](../../tools/weaveinfer/process_tp.py)、[启动校验](../../tools/weaveinfer/qwen3_process_chat.py)、[会话](../../tools/weaveinfer/qwen3_process_session.py)，Python | 传递配置，核对并发、每轮预算、重试顺序、连接能力和最终 Worker 身份。并发提交沿用序号及 UUID 分发，无 Python 组批逻辑 |
| [启动选择](../../include/distributed/startup_schedule.h)、[加载应答](../../src/distributed/executor_protocol.h)、[Worker](../../src/distributed/executor_worker.cpp)，C++ | 自动并发受硬件初值、每轮预算和 16 个物理槽上限约束。显式并发支持 1 至 16。固定状态放不下时只调整自动并发。预热容量不足时先缩小自动 Token 预算，最低保证各请求一步，再尝试缩小自动并发。每次重试均须先确认旧进程退出 |
| [本卡预算](../../src/distributed/worker_budget.h)和[稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ 调用 CUDA 运行时 | 逐槽计算卷积和递归状态。多槽还需预留并发数乘词表大小乘 4 字节的 FP32 采样矩阵。核对预热峰值、KV 扩容和后续托管分配，避免重复承诺显存 |
| [生成会话](../../src/distributed/process_generation.cpp)、[逐轮计划](../../src/distributed/generation_round.cpp)，C++ | 维护等待队列及运行集合。先安排普通 Decode 每请求一步，再轮转已有 Prefill，最后按首次入队次序接纳首块。所有请求共享本轮位置预算，逐请求核算独占尾页和新增页。未选中的运行请求保留资源和进度 |
| [控制线程](../../tools/src/tp_generate.cpp)和[消息队列](../../tools/src/tp_generation_queue.h)，C++ | 轮间收取新请求和取消事件，管理指令保持原有顺序。普通混排一次提交整批，要求完整词表的诊断批次按原顺序拆帧。核对整批回执后交付有效输出，单请求归还确认后交付终态，归还失败单独报告并隔离会话 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++，以及[回归入口](../../test/distributed/run_generation_rounds.py)，Python | 主机检查注入确定性应答。设备检查通过同一正式会话比较独立和并发生成，按 UUID、代次和采样步读取原始分数，按请求依次比较 exact、top5、top5_near_tie |

**页预算与抢占。** 当前每池每页 128 个位置，单请求服务上限 2048 个位置。只处理无共享前缀、各必需页池同规格的路径。以本轮计划末端估算下一步跨页增长，逻辑预留只限制新准入。若仍有任一运行请求可继续，先推进它。若全部停在满页边界，当前路径只需多一页即可让至少一个请求继续。按实际准入顺序释放最晚加入者的一代分配，确认后再计算余量。被抢占者保留首次排队序号和 UUID，再次准入时递增代次，以原始输入和已接受历史重算。完成历史之前不采样，不重复发送已经交付的输出。

**验收边界。** 当前执行器在同一批次内仍逐请求执行前向，现有 CUDA 算子保持原样。调度器没有跨批提前提交。多卡、共享前缀以及吞吐收益须另行验证。通过[后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--rounds-only` 选择以下独立范围。

| 参数 | 证据 |
| --- | --- |
| `--fixtures-only` | [22 项客户端模拟](../../project/TODO.md#tp-04l10d)，含会话能力、交错响应和参数降档 |
| `--build` 指向已有产物 | [21 项 C++ 主机检查](../../project/TODO.md#tp-04l10e)，核对实际控制流及故障注入 |
| 上述产物另配 `--model` 和 `--architecture` | [2 项 GPU 生成检查](../../project/TODO.md#tp-04l10f)，必须观测到已确认的混排帧或三个请求的 Decode 帧，缺少证据即失败 |

<a id="admission-policy"></a>

### 6.7 等待队列排序、有限跳过与累计等待保护

各副本的[逐轮调度](#generation-rounds)在公共 C++ 协调器中执行[准入策略](QWEN35_PROCESS_MIGRATION.md#request-priority)，负责排序、等待计时和抢占选择。Python 服务经常驻会话传递参数并核对回执。普通 DP 的优先级只在选中的副本内生效。

| 服务参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--scheduling-policy` | `fcfs` | `priority` 按整数升序准入，数值相同按首次入队顺序。FCFS 仅接受省略优先级或整数零 |
| `--admission-lookahead` | `8` | 首次遇阻后再检查的请求数，成功准入也计一次。零关闭普通跳过 |
| `--waiting-protection-ms` | `5000` | 达到该正整数毫秒数才获得保护资格。计时只覆盖在等待队列中的时间 |

**服务授权。** 请求体中的 `priority` 必须是 JSON 整数。省略或传零沿用普通请求权限。类型错误或 FCFS 模式传非零值返回 400。优先级模式下，服务启动时读取可选的 `WEAVEINFER_PRIORITY_API_KEY`。提交非零值需要唯一的 `Authorization: Bearer <凭据>` 请求头。未配置、凭据不符或重复传入时返回 403。此凭据只授予非零优先级权限，普通服务访问控制仍由原部署负责。凭据不进入协调器环境、推理消息或请求日志。

| 模块与技术 | 责任 |
| --- | --- |
| [参数](../../tools/weaveinfer/util.py)、[策略配置](../../tools/weaveinfer/process_admission.py)、[HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)，Python | 在登记请求和分词前检查字段与权限。配置文件兼容连字符与下划线参数名 |
| [子进程启动](../../tools/weaveinfer/tp_process_utils.py)与[副本监督](../../tools/weaveinfer/process_dp.py)，Python | 首次启动、重建副本和单独复查设备时，从子进程环境副本中移除优先级凭据。保持父进程的授权配置和原 CUDA 设备顺序，见[重建验证](../../project/TODO.md#tp-04l7b3) |
| [模型入口](../../tools/weaveinfer/process_tp.py)和[会话](../../tools/weaveinfer/qwen3_process_session.py)，Python | 校验原生启动与关闭回执。非零优先级以规范十进制文本放在私有生成消息的外层，绕开 JSON 浮点精度限制 |
| [原生启动](../../tools/src/tp_generate.cpp)与[消息接入](../../tools/src/tp_generation_queue.h)，C++ | 解析启动选项，随启动重试沿用同一配置。仅向等待队列传递已校验的优先级，不下发给 Worker |
| [准入队列](../../include/distributed/admission_queue.h)和[生成会话](../../src/distributed/process_generation.cpp)，C++ | 同一记录按准入策略、累计排队时间和可选的绝对时限索引。抢占重排沿用首次序号、累计等待时间和原始时限。撤销及准入时清除保护并移除排队索引 |
| [逐轮计划](../../src/distributed/generation_round.cpp)，C++ | 扣除运行请求及必要增长后，先检查一个已到期且累计等待最久的请求。未满足时仅在准入预算中保留所需额度，普通请求可使用余量。新请求不会触发抢占。全部运行请求均无法推进时，先选数值最大的可抢占请求，同值选最晚准入者 |

**累计排队时间。** C++ 调度器在扫描开始时检查等待保护，每个候选实际出队时再读取单调时钟。同轮 A 初始化期间，仍在队列里的 B 继续累计等待。若 B 的首次申请被全部参与卡确认为未占槽，恢复索引时沿用 B 的出队时刻，保留原等待起点。B 成功出队后，运行和归还耗时不计入下一次排队。见[同轮准入与槽位重试](../../project/TODO.md#tp-04l9a1)。

单卡独占页首块可缩到 1 个计算位置，最低需求均为 1 个运行槽、1 个计算位置和每个必需池 1 页。不同页需求下的跳过及预留由[主机检查器](../../tools/src/tp_check.cpp)构造资源条件。共享前缀、跨卡协商与搜索上限性能仍需分别验证。

[后台启动器](../../test/distributed/launch_qwen35_process.sh)使用 `--policy-only` 调用[策略回归](../../test/distributed/run_admission_policy.py)。`--fixtures-only` 验证 [30 项 Python 配置、HTTP 与会话模拟](../../project/TODO.md#tp-04l7d)。`--build` 指向已有原生产物，执行 [20 项 C++ 主机检查](../../project/TODO.md#tp-04l7e)。两组均不作 GPU 验收。

<a id="generation-budget"></a>

### 6.8 单卡副本的准入与组批共享预算

[共享预算规则](QWEN35_PROCESS_MIGRATION.md#scheduler-shared-budget)在 Qwen3.5 稠密单卡常驻路径的调度控制线程执行。每轮重建预算，先登记所有活动请求的实际占用，再为续算和首块安排计算。试算只查看余量。首块准入时扣账，加入批次时沿用同一笔记录。

| 模块与技术 | 职责 |
| --- | --- |
| [准入余量](../../include/distributed/admission_queue.h)和[单轮预算](../../include/distributed/generation_budget.h)，C++ | 分别核算运行名额、计算位置、每个必需池的可用页和模型状态槽。卷积历史和递归状态组成一个完整状态槽，不能用空闲 KV 页抵扣 |
| [GPU Worker](../../src/distributed/executor_worker.cpp)，C++ 调用 CUDA 运行时 | 加载时已检查本卡实际状态槽与请求的并发上限一致，资源归还沿用逐请求回执。本步不增加状态查询或设备同步 |
| [调度会话](../../include/distributed/process_generation.h)和[组批](../../src/distributed/generation_round.cpp)，C++ | 按已确认进度计算独占页和尾页余量。运行请求先用页，下一步增长预留只限制新请求。提交前取消时撤回未执行的位置、新增页需求及增长预留。物理占用和名额保留到确认归还 |
| [协调器](../../tools/src/tp_generate.cpp)，C++ | 启用 `WEAVEINFER_GENERATION_PROGRESS_TRACE=1` 时向标准错误输出 `WEAVEINFER_GENERATION_BUDGET`，依次记录阶段、通信序号、剩余运行名额、Token、页、状态槽。提交前的整批记录使用序号零 |
| [原生检查器](../../tools/src/tp_budget_check.h)，C++ | 主机端以确定性回执驱动生成会话，核对三处余量、实际下发范围和生成结果，独立检查四类资源不足、增长、尾页和撤销 |
| [预算检查](../../test/distributed/run_generation_budget.py)和[生成回归](../../test/distributed/run_generation_rounds.py)，Python | 检查预算轨迹，与整批成功回执中的请求数、计算位置总数交叉核对。设备生成仍按原始输出逐请求比较 |

**复核示例。** 三个名额和三个状态槽，每池 32 页，每页 128 个位置。A 已占一页，解码一步无需扩页。B 的 512 个位置正好完成输入且无需再送入生成结果。C 还有 1536 个位置要计算。

| 事件 | 剩余名额 | 剩余 Token | 每池剩余页 | 剩余状态槽 |
| --- | ---: | ---: | ---: | ---: |
| A 续算后试算 B | 2 | 2047 | 31 | 2 |
| B 准入 | 1 | 1535 | 27 | 1 |
| B 编入批次 | 1 | 1535 | 27 | 1 |
| 试算 C | 1 | 1535 | 27 | 1 |
| C 分块计算 1535 个位置的计划已确定 | 0 | 0 | 15 | 0 |
| 若提交前取消 B，尚未确认归还 | 0 | 512 | 19 | 0 |

[后台启动器](../../test/distributed/launch_qwen35_process.sh)的 `--round-budget-only` 配合 `--fixtures-only` 检查[模拟轨迹](../../project/TODO.md#tp-04l13f)，配合 `--build` 使用已有的[主机检查器](../../project/TODO.md#tp-04l13g)。[真实 GPU 记录](../../project/TODO.md#tp-04l13h)复用 `--rounds-only` 的两项模型回归。当前路径假设各必需池同页长、无共享前缀，跨卡逐池计算仍需单独接入。

<a id="scheduler-wake-tp1"></a>

### 6.9 单卡常驻调度器的事件唤醒

[调度器等待规则](QWEN35_PROCESS_MIGRATION.md#scheduler-wakeup)在 Qwen3.5 稠密单卡常驻服务中沿用三个核心线程。无请求时，控制线程在本副本的条件变量上等待首条命令。提交计算、正常归还或抢占归还后，控制线程仍能登记新请求、取消排队请求、更新等待保护。确认回执之前，不能释放在途请求的占用或下发依赖其结果的新计算。

| 模块与技术 | 职责 |
| --- | --- |
| [事件交接区](../../include/distributed/scheduler_wake.h)，C++ | 每个副本持有独立的互斥锁和条件变量。每次事务有自己的完成标记，提前通知仍可读取，过期通知不能满足新事务的等待条件 |
| [服务通信](../../tools/src/tp_service_io.h)，C++ | 先在锁内记录完整命令、取消、故障或断连，再解锁唤醒。管理命令留在原位，不跨过它交接后续生成请求 |
| [进程组通信](../../src/distributed/process_group.cpp)，C++ | 原通信线程在 future 保存应答或异常后发布完成标记，包括进程组关闭时尚未派发的事务。凭据独立持有交接区，不持有连接或请求 |
| [服务队列](../../tools/src/tp_generation_queue.h)与[生成调度](../../src/distributed/generation_round.cpp)，C++ | 控制线程检查本次事务、待交接消息和[等待保护期限](../../include/distributed/admission_queue.h)。期限按累计排队时间计算，选出保护对象后取消该定时等待。归还后重新核实取消标记，已取消的抢占请求不重算 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++，及[会话回归](../../test/distributed/run_session_io.py)，Python | 主机端通过套接字与模拟回执检验通知归属、等待保护、交错取消和失败隔离。Python 核查子进程状态、顺序与输出，生成各例报告 |

[后台启动器](../../test/distributed/launch_qwen35_process.sh)使用 `--session-io-only` 和 `--build` 指向已有检查器，包含 [12 个唤醒用例](../../project/TODO.md#tp-04l21h1)。其中两个用例要求 A 的计算或归还回执发出前，B 已收到未准入的取消结果。仅用 `--fixtures-only` 时只检查原有 Python 会话协议。

**适用范围。** [首块初始化](#tp-restore-handoff)、计算与归还的通知只表示事务已结束，控制线程检查完结果才更新资源账目。下一轮计算仍在本轮确认后提交。请求时限与资源归还等待上限分别见 [TP-04L21i1](../../project/TODO.md#tp-04l21i1) 和 [TP-04L21k](../../project/TODO.md#tp-04l21k)。

<a id="request-deadline-tp1"></a>

### 6.10 单卡常驻请求时限

Qwen3.5 稠密单卡 HTTP 服务在接受请求时确定一次绝对截止时间。分词、排队、计算、抢占和重新准入都沿用这个时刻。按[调度器唤醒规则](QWEN35_PROCESS_MIGRATION.md#scheduler-wakeup)，控制线程等待在途计算或归还时，取待处理请求和等待保护中最近的有效时刻。后到的短时限可以提前唤醒控制线程，其他通知不能延长期限。

| 模块与技术 | 职责 |
| --- | --- |
| [HTTP 入口](../../tools/weaveinfer/qwen3_process_server.py)，Python | 保留原有服务超时配置，禁止客户端传入内部截止时间。到期停止发送新内容，未开始流式响应时返回 504。显式取消和断连仍通知原请求。入口名额保留到请求收尾 |
| [常驻会话](../../tools/weaveinfer/qwen3_process_session.py)，Python | 只向声明 `request_deadline=monotonic_ns` 的并发会话发送外层 `deadline_ns`。同一 Linux 主机上按单调时钟的绝对纳秒值传正整数文本，避免 JSON 浮点精度损失。未声明能力时沿用取消通知 |
| [服务队列](../../tools/src/tp_generation_queue.h)和[回执](../../tools/src/tp_generate.cpp)，C++ | 在入队前严格解析时限，最大有符号 64 位数留给无时限标记。到期回执关联原请求、原始截止时间、实际准入情况与已交付的生成步骤 |
| [排队索引](../../include/distributed/admission_queue.h)和[生成协调](../../src/distributed/process_generation.cpp)，C++ | 直接取出时限最早的等待请求，独立于准入顺序和搜索范围。首次准入前到期不发设备指令。抢占已归还的请求保留原输出和准入记录 |
| [逐轮执行](../../src/distributed/generation_round.cpp)，C++ | 交接服务事件后复核活动请求的取消标记。普通批次、诊断拆帧和提前续算均从下次唤醒时限中剔除已取消请求，继续等原事务。按[结束原因优先级](QWEN35_PROCESS_MIGRATION.md#finish-reason)统一裁决，提交前撤回过期计划，诊断拆帧逐帧复查。在途结果仍校验整批回执，忽略已到期请求的迟到输出，继续交付同批有效结果。确认归还后才复用资源 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++，及[协议检查](../../test/distributed/run_request_deadline.py)和[模拟端](../../test/distributed/qwen35_entry_fixture.py)，Python | [后台启动器](../../test/distributed/launch_qwen35_process.sh)使用 `--deadline-only`。搭配 `--fixtures-only` 检查 HTTP 与会话协议，搭配 `--build` 指向已有主机检查器，分别记录证据 |

**隔离边界。** 会话通信超时仍是独立的硬上限。配置时应为请求到期后的计算收尾和资源确认留出时间。通信先超时、丢失回执或归还失败都会隔离会话。首块初始化期间继续交接服务事件，原始时限到达时裁决结束，确认资源占用后再归还。等待资源可用的独立上限见 [TP-04L21k](../../project/TODO.md#tp-04l21k)。

<a id="request-query-tp1"></a>

### 6.11 稠密单卡的按需查询与错误隔离

[按需查询](QWEN35_PROCESS_MIGRATION.md#ipc-query-state)只在诊断或核对时发起。正常准入、计算和收尾仍使用已有回执。当前范围是 Qwen3.5 稠密单卡的独占页，跨卡定向查询和共享前缀的归属核对另行验收。

| 模块 | 实现与边界 |
| --- | --- |
| [Worker](../../src/distributed/executor_worker.cpp)、[活动表](../../src/distributed/executor_batch.h)和[模型执行器](../../src/distributed/qwen35_executor.cpp)，C++ | 不指定请求时查询本卡占用。指定 UUID 时核对 Worker 和执行器记录中的实际代次、已确认位置、页数、槽位与工作区字节数。查询中省略代次可读取当前进度，核查某次分配时必须指定代次 |
| [查询协议](../../src/distributed/executor_protocol.h)和[进程组](../../src/distributed/process_group.cpp)，C++ | 两份记录均确认无此请求或指定代次不符时，回显原查询身份并以 `QER1` 标记操作级错误。完整核验应答后只通知本次调用方。成功帧格式保持不变。记录冲突、设备故障、损坏帧或通信异常仍走隔离流程 |
| [进程组检查器](../../test/distributed/qwen35_index_check.cpp)，C++ | 用主机用例检查查询结果与异常帧。设备用例在[同批请求退出](#qwen35-peer-exit)时先查询 B 的错误代次，再查已归还的 A 和仍在运行的 B。核对 B 保持 130 个已计算 Token、一个槽和两页，继续生成并与独立执行对照。抢占重入后另查旧代次，核对新代次进度 |
| [后台启动器](../../test/distributed/launch_qwen35_process.sh)，Bash，及[分派](../../test/distributed/run_qwen35_batch.py)和[证据核验](../../test/distributed/run_qwen35_peer.py)，Python | 复用第 4.17 节的 `--peer-only` 三种运行方式。合成记录、原生主机检查、正式 GPU 会话分别报告。缺少查询记录、请求身份不符或同批进度异常均判失败 |

查询未命中只能说明本次查不到匹配的活动记录。资源归还仍需核对原代次的回收回执，不能据此恢复预算或判定请求结束。验收范围见 [TP-04L3d](../../project/TODO.md#tp-04l3d)。

<a id="continuation-draft"></a>

### 6.12 稠密单卡在本轮回执前准备下一轮续算

[调度与计算重叠](QWEN35_PROCESS_MIGRATION.md#scheduling-overlap)先接入控制线程的候选准备与复核。第 N 轮发往通信线程后，如果回执尚未就绪，控制线程为第 N+1 轮试排运行集合。例如，A 预计完成最后一个 Prefill 分块，B 仍有输入未处理。此时可以为 A 准备引用上一采样步的 Decode 指令，再按剩余额度为 B 选下一块。若随后 A 产生 EOS，待收尾确认后重新安排 B。

| 模块 | 职责 |
| --- | --- |
| [生成协调](../../src/distributed/process_generation.cpp)，C++ | 按本轮预计结束位置、资源代次和输出步数构造候选。试算复用普通生成的阶段与采样步号规则，使用独立的四维预算。候选只持有身份和计划数据，不改变请求状态、真实进度、轮转游标或物理资源 |
| [逐轮执行](../../src/distributed/generation_round.cpp)，C++ | 整批回执和采样确认后，处理停止事件并核对整个运行集合。成员、代次、已确认进度或本卡使用状态变化时丢弃旧安排。按实际占用重新计算可用量，分块上限变化时重建该项。新请求只按最新队列和余量准入，提交前仍检查取消和到期。异常时清空候选并隔离未确认的资源 |
| [常驻服务](../../tools/src/tp_generate.cpp)，C++ | 启用原有进度诊断时记录会话序号、代次、阶段、范围、生成步及单调时钟纳秒值。`draft` 表示试排，`adopt` 表示复核后用于组批，实际提交和前向完成仍须另查原有记录 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++ | 在正式调度器等待时才发布模拟回执，核对试排先于回执、采用晚于回执，以及取消、EOS、抢占重算、错误回执和诊断拆帧的处理 |
| [预算判定](../../test/distributed/run_generation_budget.py)和[常驻会话检查](../../test/distributed/run_generation_rounds.py)，Python | 复核候选与采用记录的归属及相邻轮次关系，保留原始日志。通过 [Bash 后台启动器](../../test/distributed/launch_qwen35_process.sh)的 `--round-budget-only` 运行合成或主机用例，`--rounds-only` 设备模式记录场景中实际出现的候选 |

**当前边界。** 同步路径、分帧诊断、回执已经就绪或预计有成员达到长度上限时，沿用确认后组批。仅准备候选时，前一批确认后再下发。可提前下发的范围见[第 6.14 节](#ahead-decode)。设备端输入映射见[第 6.13 节](#device-decode-token)，提前提交到 Worker 排队见 [TP-04O2](../../project/TODO.md#tp-04o2)。主机记录不能证明 GPU 正在计算，需结合设备时间线验收 [TP-04L28](../../project/TODO.md#tp-04l28)，性能另测。

<a id="device-decode-token"></a>

### 6.13 稠密单卡 Decode 直接读取设备端采样结果

[TP-04O1](../../project/TODO.md#tp-04o1) 先在 Qwen3.5 稠密 TP1、Eager、贪心采样路径接入[图 77](QWEN35_PROCESS_MIGRATION.md#fig-decode-mapping)。协调器下发请求、资源代次和目标生成步，Worker 解析出本卡设备位置。例如 A、B、C 分别持有槽 0、1、2。下一轮只安排 C、A 时，两项的输入来自槽 2、0。B 保持原槽 1，恢复时继续读取上一步的结果。

| 模块 | 实现与边界 |
| --- | --- |
| [单卡 Worker](../../src/distributed/executor_worker.cpp)，C++ | 加载时按最大并发数申请每槽 4 字节。多槽另预留并发数 × 词表大小 × 4 字节的 FP32 分数矩阵。前者由本卡显存管理器持有至卸载，后者由执行器按批次使用 |
| [请求映射](../../src/distributed/executor_batch.h)，C++ | 每次新分配绑定空槽。生成步、UUID、代次、起点和上下文须与本地记录一致。已确认归还才解除占用。重新准入只继承已接受的步数，必须完成重算采样后才可读槽，Token ID 为零也有效 |
| [采样](../../src/distributed/executor_sampling.cu)，CUDA C++ | 整批前向完成后，由单行贪心归约或[随机采样](#sampling-device-random)写回对应请求的槽。当前上限 250000 个词表项，所有整数 ID 都能用 FP32 精确表示。主机回执仍为无符号整数，非有限分数使该批失败 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)与[模型前向](../../src/models/qwen3_5.cpp)，C++ 和 CUDA C++ | C++ 按项区分主机 Prefill 输入和 Decode 只读设备视图。CUDA 嵌入算子直接读取该位置。低显存 CPU 嵌入模式在加载时拒绝。设备地址只在本卡进程内有效。旧模型入口保持各自的输入约定 |
| [检查器](../../test/distributed/qwen35_index_check.cpp)和[证据核对](../../test/distributed/run_decode_mapping.py)，C++、Python、Bash | [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--decode-mapping-only`。合成模式校验记录判定，主机模式调用正式映射函数，设备模式复用正式进程组混排与独立执行对照。诊断记录读写槽号和前向实际读取位置的 ID，逐步对照独立采样、回执和缓存证据 |

当前单卡 Worker 在整批设备读取完成后才覆盖参批槽，采样同步确认后才使用新结果执行下一批，允许提前接收一轮计划。采样失败时不提交本批主机进度，进程隔离后不得继续读取可能部分更新的设备结果。异步回报和提前排队仍分别按 [TP-04O2a](../../project/TODO.md#tp-04o2a) 和 [TP-04O2](../../project/TODO.md#tp-04o2) 验收。

<a id="ahead-decode"></a>

### 6.14 稠密单卡提前下发一轮 Decode

[第 12.3 节](QWEN35_PROCESS_MIGRATION.md#sampling-async)的首条接入路径为 Qwen3.5 稠密 TP1 常驻会话、Eager、贪心采样。A、B 的末块 Prefill 已经下发时，调度器可以同时安排两者的下一步 Decode。若 A 在首轮生成 EOS，Worker 按原位置跳过 A，B 从自己的设备槽读取真实 Token。两轮的回执各自核对，所有涉及该请求的任务排空后才发归还指令。

| 模块 | 实现与职责 |
| --- | --- |
| [控制线程](../../src/distributed/generation_round.cpp)，C++ | 仅当运行集合全部入选且本轮都采样时尝试追加。复核代次、位置、停止条件和并发、状态槽、页、Token 预算。计划只推进已提交位置。同步调用、完整词表诊断、中间 Prefill、预计有成员达到长度上限、仍可准入等待请求等场景保留逐轮调度 |
| [交接区](../../include/distributed/batch_window.h)和[通信线程](../../src/distributed/executor_window.h)，C++ | 同一连接使用两个独立指令序号，控制线程用 Linux eventfd 通知。首轮回执封口时，已接收的计划必须送出，未接收的候选留给下一次正常调度。首帧可以先交付，控制线程收齐两轮才重新选批 |
| [公共协议](../../src/distributed/executor_protocol.h)，C++ | 初始化帧保留本代 EOS 和单调时钟时限。续算帧仅引用请求、代次、范围和步号，附发送前已知的撤销位。后续撤销使用相同会话、续算序号和原行号，迟到的撤销不得影响下一批 |
| [工作进程](../../tools/src/tp_worker.cpp)和[批次执行](../../src/distributed/executor_worker.cpp)，C++ | 首轮前向完成、采样前只尝试接收一个完整帧，半帧留在连接中。实际续算前核对输入映射和本卡停止条件。跳过项回显身份，已开始的项按原批次完成。控制线程核实迟到结果后丢弃失效输出，异常仍隔离 |
| [主机检查器](../../tools/src/tp_ahead_check.h)与[设备检查](../../test/distributed/run_generation_ahead.py)，C++、Python、Bash | [后台入口](../../test/distributed/launch_qwen35_process.sh)选 `--ahead-only`。合成模式检查记录判定，主机模式用本地套接字和受控回执，设备模式调用正式常驻生成。进度诊断中的 `queued` 表示采样前收到续算帧，`completed` 记录该帧行数和跳过掩码 |

**验收边界。** 目前每组两轮，未连续滚动追加。设备计算和采样仍沿用原 CUDA C++ 路径。Worker 可在首帧尚未写完时处理已收到的续算，见[第 6.15 节](#async-worker-reply)。主机收发、调度、日志和设备对照分别见 [TP-04O2b](../../project/TODO.md#tp-04o2b)、[TP-04O2c](../../project/TODO.md#tp-04o2c)、[TP-04O2d](../../project/TODO.md#tp-04o2d)、[TP-04O2e](../../project/TODO.md#tp-04o2e)。

<a id="async-worker-reply"></a>

### 6.15 单卡续算与首轮回执并行推进

在[提前提交](#ahead-decode)的稠密单卡路径中，若首轮结果已经生成而套接字暂时写不下，Worker 保留首轮回执的独立主机副本。只要下一轮计划已到、设备端 Token 可用且请求仍然有效，就能继续计算。两轮回执在同一连接上按原序号写出。

| 模块 | 实现与职责 |
| --- | --- |
| [控制协议](../../src/distributed/process_protocol.h)和[收发实现](../../src/distributed/process_group.cpp)，C++ | 非阻塞尝试写入一帧。短写时保存偏移和原始截止时刻。尚未收到续算时同时监听读写，收到半帧必须读完，禁止重放已写部分 |
| [工作进程](../../tools/src/tp_worker.cpp)，C++ | 沿用单一连接读写者。最多暂存一帧，发送续算回执前必须写完首帧。中途超时或断连时终止受影响会话，半帧后不追加错误帧 |
| [主机检查](../../tools/src/tp_ahead_check.h)，C++ | 通过小发送缓冲和延迟读端制造短写，对照两帧完整字节和序号。另查反向计划、半帧、禁止覆盖、断开、超时和直接完成 |
| [后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash 和[记录检查](../../test/distributed/run_generation_ahead.py)，Python | `--ahead-only` 的主机模式共 24 项，合成模式共 24 项，设备模式共 2 项。启用进度诊断时，`pending N`、`completed N+1`、`drain N` 分别表示暂存、续算完成和首帧写完。写完只说明已交给套接字，协调器仍须接收并校验 |

**验收边界。** 现有 CUDA C++ 采样仍在本卡确认结果并取得主机副本。此处仅解除控制连接写入对续算的阻塞，未验证设备到主机拷贝重叠或多卡回报。普通设备对照不保证触发短写。受阻场景另用独立会话检查，见 [TP-04O2a3](../../project/TODO.md#tp-04o2a3)。

**设备压力用例。** [Python 入口](../../test/distributed/run_generation_rounds.py)只在 `ahead_pressure_gpu` 的子进程环境中同时启用进度跟踪和 `WEAVEINFER_TEST_REPLY_PRESSURE=1`。普通对照显式移除故障注入。两个用例均通过正式常驻会话执行三请求并发和独立生成三级比对。

1. [C++ 通信线程](../../src/distributed/executor_window.h)发送多请求续算后，在原时限内等首字节至多 1 秒，到达后暂缓读取至多 20 毫秒。等待只在显式压力诊断中生效。
2. Worker 已提前收到多请求续算时，将本测试连接的发送缓冲请求值设为 4096 字节，逐字节发送同一帧。系统返回 `EAGAIN` 或 `EWOULDBLOCK` 时才记录 `saturated N`，余下字节沿用正式排空路径。没有添加填充数据或更改消息格式。
3. Python 对照同一连接中的 `queued N+1`、`saturated N`、`pending N`、`completed N+1` 和 `drain N`。没有实际受阻证据时，压力用例失败。关联的主机小帧检查见 [TP-04O2a4](../../project/TODO.md#tp-04o2a4)，记录判定见 [TP-04O2a5](../../project/TODO.md#tp-04o2a5)。压力注入改变连接时序，仅用于功能验证。

<a id="ahead-stop"></a>

### 6.16 提前提交后单个请求命中 EOS

以 Qwen3.5 稠密单卡常驻会话为例。A 的最后一段 Prefill 和 B、C 的本轮计算均已提交。下一轮已给三者各安排一个 Decode 位置。A 的首个采样结果命中 EOS 后，Worker 跳过 A 的第二步，B、C 继续读取各自的设备结果。排队时为三行核算预算，真实续算只执行两行。

| 模块 | 实现与职责 |
| --- | --- |
| [C++ 协调器](../../src/distributed/generation_round.cpp) | 进度诊断下，逐行核对 Worker 回执和停止原因后记录 `skip`。已执行但在交付前失效的结果记录 `discard`。两者都不输出新 Token，资源归还仍需独立确认 |
| [Python 常驻会话对照](../../test/distributed/run_generation_rounds.py) | 用 A 的相同输入单独生成一个 Token，作为 A 的唯一 EOS。正式独立与并发请求均为 A 保留六步上限，B、C 各生成十二步。A 的 35 个输入 Token 跨越多个 Prefill 分块，以便同伴加入 |
| [Python 记录判定](../../test/distributed/run_generation_stops.py) | 按请求编号、UUID、代次和步号关联控制端提交、Worker 跳过掩码及逐步回执。核对三行设备槽独立、两行继续 Decode、A 没有第二次采样。未观察到三请求共同续算时，本项失败 |
| [Python 生成比对](../../test/distributed/generation_alignment.py) | 仅在首步停止专项中要求单个明确的 EOS、输出长度为一、停止原因为 EOS、无额外采样行。沿用完整词表证据和逐请求三级接受规则。其他对照继续要求固定长度和禁用 EOS |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--ahead-stop-only`。合成模式只验证判定逻辑。设备模式沿用已有常驻程序与 CUDA C++ 前向、采样及资源回收，保留原始证据。设备验收见 [TP-04O3c](../../project/TODO.md#tp-04o3c)，记录检查与生成比对分别见 [TP-04O3d](../../project/TODO.md#tp-04o3d)、[TP-04O3e](../../project/TODO.md#tp-04o3e)。迟到结果、在途取消及多卡通信另行验收。

<a id="cancel-receipt-tp1"></a>

### 6.17 连续批处理的取消回执

请求取消与收到生成结果可能相邻。若请求已正常结束，后来发出的取消不改变结果。若协调器已裁决取消，只保留此前确认的输出。等待和计算中的请求均在确认没有资源占用后返回可复用应答。

| 模块与技术 | 处理范围 |
| --- | --- |
| [C++ 消息交接](../../tools/src/tp_generation_queue.h)与[结果组装](../../tools/src/tp_generate.cpp) | 连续批处理的取消回执带上原请求、准入标志、取消原因和已交付的生成步骤。未准入时步骤为空。清理失败仍走独立故障应答 |
| [Python 会话适配](../../tools/weaveinfer/qwen3_process_session.py) | 用本次提交的实际取消记录复核回执。兼容旧版缺少结束原因的应答，未准入的旧版回执可缺原请求。检查取消和到期的有效前缀、流式结果以及空闲缓存字段类型。身份、输出或资源证据矛盾时隔离连接 |
| [Python 协议检查](../../test/distributed/run_generation_cancel.py)与[模拟端](../../test/distributed/qwen35_entry_fixture.py) | [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--cancel-receipt-only --fixtures-only`。以真实取消帧安排回包，检查结果先确定、回调异常、旧版应答、错误隔离和后续请求复用。另用两个并发请求验证[普通拒绝](../../project/TODO.md#tp-04ff)只结束当前请求，损坏的回执会唤醒另一个等待者 |

[TP-04O3f](../../project/TODO.md#tp-04o3f)只覆盖 Python 协议。原生执行和多卡回收仍分别按 [TP-04O3a](../../project/TODO.md#tp-04o3a) 和 [TP-04O3b](../../project/TODO.md#tp-04o3b) 验收。

<a id="ahead-late"></a>

### 6.18 续算已完成，回执到达前取消或超时

A、B、C 在同一稠密单卡批次执行。A 的第一步可以交付。第二步已在设备上执行，协调器在收到第二步回执前裁决 A 取消或到期。Worker 照常回传原批次，协调器先校验全部行，再丢弃 A 的第二步。此时 A 的设备已计算输入数比协调器接受的输入数多一，生成数仍为一。归还按实际设备占用核对，同伴继续生成。

| 模块与技术 | 检查边界 |
| --- | --- |
| [C++ 公共请求标识](../../include/distributed/model_executor.h)、[协调器](../../src/distributed/process_generation.cpp)与[稠密执行器](../../src/distributed/qwen35_executor.cpp) | 使用相同的 UUID 文本格式关联提交、丢弃和本代实际归还记录。保留设备真实进度和协调器已接受进度 |
| [C++ Worker](../../tools/src/tp_worker.cpp) | 仅进度跟踪开启且指定测试目标 UUID 时，在前一帧写完和本批真实计算完成后，暂缓发送包含该请求第二步的多请求续算应答。按原时限接收并校验本批撤销消息，随后发送原始结果。无目标时不增加等待 |
| [C++ 主机检查](../../tools/src/tp_ahead_check.h) | 用受控回执验证两个结果之间到期的请求不能再交付，及取消后进度或资源证据损坏仍须中止本批。独立于设备验收 |
| [Python 常驻会话检查](../../test/distributed/run_generation_late.py) | 用单独的子进程环境设置 `WEAVEINFER_TEST_LATE_REPLY_UUID`。取消时收到 Worker 已算完的标记后才发出通知。到期时要求 Worker 已算完的时间早于原始截止时间。未复现规定顺序则失败 |
| [Python 设备槽检查](../../test/distributed/run_generation_stops.py)和[采样检查](../../test/distributed/run_generation_rounds.py) | A 的两次真实采样都须有完整词表和设备映射。只允许第一步进入输出。B、C 各自与同输入的独立生成按三级规则比对。核对 A 释放时同伴仍持有各自的页和槽位 |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--ahead-late-only`。按[记录判定](../../project/TODO.md#tp-04o3g)、[主机控制流](../../project/TODO.md#tp-04o3h)、[设备取消](../../project/TODO.md#tp-04o3i)和[设备超时](../../project/TODO.md#tp-04o3j)分别验收。设备实际前向与采样沿用原 CUDA C++ 路径。该场景只延迟结果交付，不证明取消时 GPU 仍处于计算中，也不覆盖多卡集合通信。

<a id="sampling-cpu-reference"></a>

### 6.19 公共采样与单卡贪心对照

落实[采样与模型解耦](QWEN35_PROCESS_MIGRATION.md#sampling)和 [TP-04Oa](../../project/TODO.md#tp-04oa)。协调器和设备诊断共用同一行有效词表上的 CPU 规则。请求种子、生成步、随机数的推进和 EOS 判定留在各自调用方。

| 模块与实现语言 | 职责及验证边界 |
| --- | --- |
| [进程采样接口](../../include/distributed/process_sampling.h)和[参考计算](../../src/distributed/process_sampling.cpp)，C++ | 校验温度、Top-P、外部传入的随机数和完整 FP32 分数。贪心同分选最小 ID。随机采样按分数降序、同分 ID 升序取 Top-K，减最大值后按温度求权重，截到首次达到 Top-P 的前缀，再用保留权重抽样 |
| [普通 TP](../../src/distributed/qwen3_generation.cpp)和[稠密 PD](../../tools/src/tp_generate.cpp)，C++ | 保留原 Qwen3 兼容函数。普通请求和 PD 交接上下文各自使用 MT19937-64 的高 53 位。PD 在创建随机状态及调用 Decode 前检查参数 |
| [MoE](../../tools/src/moe_generate.cpp)和[MoE PD](../../tools/src/pd_moe.h)，C++ | 通过公共接口采样，保留原 32 位 MT19937 序列。正常请求按当前所属卡和请求初始化，PD 按交接上下文维护。跨路径抽样对照要用相同的实际随机数 |
| [设备贪心](../../src/distributed/executor_sampling.cu)，CUDA C++ 和 [Worker 诊断](../../src/distributed/executor_worker.cpp)，C++ | GPU 继续写入本卡结果槽。仅设置 `WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR` 时，Worker 用已回读的有效分数进行 CPU 贪心复核。每次在同一目录保存设备样本、输入分数、槽号及参考 ID，后者按本卡上下文、代次和步号命名，含请求 UUID。结果不一致时保留证据并报错，禁止用参考结果继续生成 |
| [主机检查](../../tools/src/tp_sampling_check.cpp)，C++ 和[设备证据检查](../../test/distributed/run_decode_mapping.py)，Python | 主机 24 项覆盖边界和拒绝。设备端沿用[后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--decode-mapping-only`，对混排和独立执行的每个采样步核对相同输入下的 CPU 与 GPU ID、实际回执和下一步输入。单次采样实现的对照须完全一致，独立生成仍按项目三级规则验收 |

合成记录、主机黄金用例和设备实测分别见 [TP-04Oa1](../../project/TODO.md#tp-04oa1)、[TP-04Oa2](../../project/TODO.md#tp-04oa2)、[TP-04Oa3](../../project/TODO.md#tp-04oa3)。普通单卡生成无需额外传回完整词表。[单卡 GPU 随机采样](#sampling-device-random)和普通 TP 跨卡一致性分别验证。

<a id="sampling-request-stream"></a>

### 6.20 按请求和生成步推进抽样序列

**普通生成的重复惩罚**　Python 的进程文本、HTTP 和命令行入口验证并转交 `repeat_penalty`。C++ 协调器只在创建请求时向执行器传递系数，默认值 1 保留原帧。非默认值采用 SMP2，在原有四个参数之后追加一个 FP64 数值，采样计算时转为有限正 FP32。进程后端沿用最近 64 个已接受输出的窗口，提示词、未匹配草稿和作废代次均不计入。重入从输入末尾的已接受输出重建，缓存命中长度不改变历史。

C++ Worker 为各请求分别维护历史，验证同轮后续位置时仅临时追加已匹配前缀。CUDA C++ 采样在已有排序工作区修正分数，按 ID 出现次数逐次把负分乘以系数、非负分除以系数，再执行贪心或 Top-K、Top-P。只有承担采样的卡使用这段工作区。普通 TP 兼容入口启用设备采样时也复用该规则。旧主机帧与 Qwen2 MoE 独立 Attention 槽位使用同规则的 C++ 主机采样。Python 设备核对脚本从原始分数和实际已接受输出独立复算，覆盖默认和非默认参数混排。

[普通 TP 抽样规则](QWEN35_PROCESS_MIGRATION.md#tp-sampling)先在兼容主机路径接入。假设 A、B 都在生成第二个 Token，B 暂缓两轮后恢复。A 取第三、四个随机数不会改变 B 的下一次取数。若 B 的第二个结果已被接受，使用同一种子重建时跳过两次，下一次仍取第三个随机数。

| 模块与实现语言 | 取数和恢复边界 |
| --- | --- |
| [请求随机流](../../include/distributed/process_sampling.h)和[取数实现](../../src/distributed/process_sampling.cpp)，C++ | 每个请求按步内抽样序号分别持有 MT19937-64。低 32 位为原种子，高 32 位为抽样序号。普通单次采样序号为零，保留原高 53 位归一化规则。按已接受的生成步数重建，重复和跨步调用在取数前拒绝 |
| [普通生成](../../src/distributed/process_generation.cpp)，C++ | 只为使用主机采样的请求创建随机流。前向回执有效且未取消后，按生成步号取数。中间 Prefill 块不取数。单卡设备贪心不创建随机流 |
| [稠密 PD](../../tools/src/tp_generate.cpp)，C++ | 以交接上下文隔离各条随机流，在实际 Decode 返回后取数，结束时移除。原协议不传独立生成步号，按该上下文下一步取数。MoE 的 32 位兼容路径保持不变 |
| [原生检查器](../../tools/src/tp_sampling_check.cpp)，C++ 和[逐项核对](../../test/distributed/run_process_sampling.py)，Python | 原无参数入口保留 24 个采样用例。按项运行时另有 10 个随机流用例，记录 53 位整数及步号。对照原 MT19937-64 顺序，覆盖种子边界、交错调用、分开取数、恢复及拒绝后继续取数 |

[重复惩罚专项](../../test/distributed/run_sampling_penalty.py)使用独立的 `--sampling-penalty-only --build <已有构建目录>`。Python 逐项调用同一 C++ 主机检查器的 7 个用例，分别核对正负分数、Top-K、历史窗口、零系数和两种 FP32 溢出。主机计算与多卡广播分别验收，见 [TP-04S6e](../../project/TODO.md#tp-04s6e)。

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--sampling-only`。合成检查仅核对样本报告，见 [TP-04Ob2a](../../project/TODO.md#tp-04ob2a)。主机模式直接使用已有产物，不加载模型，分别见 [TP-04Oa2](../../project/TODO.md#tp-04oa2) 和 [TP-04Ob2b](../../project/TODO.md#tp-04ob2b)。请求重入的随机流按已接受步数重建。单卡 Worker 接入见[第 6.23 节](#sampling-device-random)，多卡及 MTP 另行验收。

<a id="sampling-begin-frame"></a>

### 6.21 单卡请求初始化时传递固定采样参数

按[公共指令消息体](QWEN35_PROCESS_MIGRATION.md#ipc-payload-roles)，每次建立请求上下文时传入固定采样参数。本代其他计算只引用请求键。重新分配时再次下发相同参数，已接受步数独立传递。

| 模块与实现语言 | 已接入的行为 |
| --- | --- |
| [公共参数](../../include/distributed/sampling_parameters.h)、[生成计划](../../src/distributed/process_generation.cpp)和[逐轮准入](../../src/distributed/generation_round.cpp)，C++ | 单次请求和常驻批次使用相同的初始化计划。温度、Top-K、Top-P 和种子按值复制，停止条件和已接受进度继续由原字段表达 |
| [内部协议](../../src/distributed/executor_protocol.h)，C++ | 默认值为温度零、Top-K 零、Top-P 一、种子零，沿用原帧。非默认配置在输入之后携带已接受步数、可选停止条件和固定采样段。遇到未识别或重复的段、截断、非法参数、非法顺序或尾部数据时拒绝消息。单项和批量计算指令都不允许重发采样参数 |
| [本卡请求表](../../src/distributed/executor_batch.h)和 [Worker](../../src/distributed/executor_worker.cpp)，C++ | 绑定当前资源代次，归还后销毁。按本批请求查找各自的参数，用于[同输入诊断](#sampling-cpu-reference)。单卡 Worker 已按请求参数选择[贪心或随机采样](#sampling-device-random)。模型专有代码无需解析此段 |
| [主机检查器](../../test/distributed/sampling_protocol.cpp)，C++ 和 [Python 对照](../../test/distributed/run_sampling_protocol.py) | C++ 调用正式初始化计划和编解码接口。Python 独立构造期望字节，逐项验证正常帧或拒绝原因。Bash 后台入口使用 `--sampling-protocol-only`，主机模式依赖已有的 `weaveinfer_sampling_protocol_check` 产物 |

固定采样段以四字节 `SMP1` 开头，依次为 FP64 温度、uint32 Top-K、FP64 Top-P 和 uint32 种子，均为小端，共 28 字节。计算停止 ID 列表的可用长度时计入该段。新 Worker 支持旧初始化消息，使用扩展时须配套更新 Worker。没有更改兼容模型的专有消息、GPU 算子或默认入口。合成报告、主机协议和设备参数归属分别验收，见 [TP-04Q6a](../../project/TODO.md#tp-04q6a)、[TP-04Q6b](../../project/TODO.md#tp-04q6b) 和 [TP-04Q6c](../../project/TODO.md#tp-04q6c)。

<a id="sampling-owner"></a>

### 6.22 逐步核对单卡采样参数归属

零温度下，更换种子不会改变贪心输出。为查出批次换序时取错参数的问题，另行比对每次采样时 Worker 从活动请求中读取的值。只有显式开启采样诊断才写出文件，正常生成不增加消息和设备同步。

| 模块与实现语言 | 核对内容 |
| --- | --- |
| [Worker](../../src/distributed/executor_worker.cpp) 和[参数编码](../../src/distributed/executor_protocol.h)，C++ | 每个实际采样步独占一份 64 字节小端记录。前 40 字节为 UUID、资源代次、本卡上下文和生成步，后 24 字节为温度、Top-K、Top-P 和种子。记录与设备输出及参考 ID 共用相同的文件名后缀 |
| [进程组检查器](../../test/distributed/qwen35_index_check.cpp)，C++ | 混排和独立执行按输入配对，三个输入的种子分别为 0、17 和 4294967295。另一个抢占场景让 A 以相同参数重新准入。A 重算时跳过已接受的首步，B 暂缓后继续第三步。显存专项保持原序列 |
| [参数对照](../../test/distributed/sampling_evidence.py)、[混排](../../test/distributed/qwen35_batch.py) 和[重入](../../test/distributed/run_qwen35_index.py)，Python | 从预定的请求顺序和采样步推导期望值。先核对文件名集合与每份原始字节，完整保留逐行参数。重入时检查略大于 0.5 的 FP64 阈值没有被舍入，禁止为中间重算段多生成一条记录 |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--decode-mapping-only` 和 `--index-only` 分别覆盖混排和抢占。合成检查见 [TP-04Q6d](../../project/TODO.md#tp-04q6d)，[TP-04Q6c](../../project/TODO.md#tp-04q6c) 须以已有构建和真实设备核对。两组用例均检查贪心采样，不能据此判断 GPU 随机采样的分布或性能。

<a id="sampling-device-random"></a>

### 6.23 稠密单卡逐请求 GPU 随机采样

Qwen3.5 稠密 TP1、FP16、Eager 的显式进程入口支持零温度贪心和正温度随机采样。两类请求可以同批执行。默认温度仍为零，其他模型的执行入口和采样方式保持原样。

| 模块与语言 | 职责与约束 |
| --- | --- |
| [聊天入口](../../tools/weaveinfer/qwen3_process_chat.py)、[模型适配](../../tools/weaveinfer/process_tp.py)和 [HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)，Python | 接收有限非负温度、Top-K、Top-P 和种子。拒绝布尔值冒充数值。单次和常驻请求均由 [C++ 协调器](../../src/distributed/process_generation.cpp)校验并下发固定参数 |
| [Worker](../../src/distributed/executor_worker.cpp)和[请求表](../../src/distributed/executor_batch.h)，C++ | 正温度请求独占一条主机 MT19937-64 输出流。[随机 MTP](#mtp-random-review)另用两条独立序列生成候选和判断接受。验证本批采样行和步号后取高 53 位，按步传给设备。中间 Prefill、暂缓以及执行前撤销的行不取数。重入按原种子和已接受输出数重建。执行后失效的结果沿用丢弃和归还规则 |
| [公共采样器](../../src/distributed/executor_sampling.cu)，CUDA C++ | 有效输入为完整 FP32 分数行。零温度直接归约。正温度用 CUB 按分数降序、同分 ID 升序排列，正负零并列。先做 Top-K，再减去最大分数、按温度计算 FP64 权重，保留首次达到 Top-P 的前缀。按保留总权重抽样，写入原请求独占的设备槽。非有限分数导致本批失败 |
| [模型预热](../../src/distributed/qwen35_executor.cpp)和[显存预算](../../src/distributed/worker_budget.h)，C++ | 模型报告有效词表长度，公共采样器查询本卡 CUB 临时区。加载时为任意温度请求预留一行排序空间，所有行依次复用。按两段分别对齐至 256 字节的 64 位键数组加临时区计费。排序后输入键空间改存 FP64 权重。另计每槽 4 字节结果和多槽分数矩阵，后者由模型执行器使用。预算不足不发布实例，卸载时归还托管分配 |

正常采样只回读 ID，下一轮直接读取本卡设备槽。当前仍按行同步，未测量性能。显式诊断时另存每步分数、设备和 CPU 参考 ID、实际参数与槽位。随机请求另存 `draw_上下文_代次_步号.bin`，依次是 16 字节 UUID 和四个小端 uint64，分别表示代次、上下文、生成步和 53 位抽样整数。CPU 参考和设备使用同一行与同一随机数，出现差异时保留证据并报错。临界概率附近的 CPU 与 GPU 指数计算舍入差异仍须实测。

[后台入口](../../test/distributed/launch_qwen35_process.sh)使用 Bash，按模式分别验收。

- `--device-sampling-only --fixtures-only` 由 [Python 检查器](../../test/distributed/run_device_sampling.py)核对入口和合成记录。见 [TP-04O4a](../../project/TODO.md#tp-04o4a)。
- `--peak-only --build <已有构建目录>` 由 [C++ 主机检查器](../../test/distributed/qwen35_index_check.cpp)覆盖额外预留、释放和越界。见 [TP-04O4b](../../project/TODO.md#tp-04o4b)。
- `--device-sampling-only --build <已有构建目录> --model <本地模型目录> --architecture <编译架构>` 通过正式常驻入口先独立再混排，逐步核对随机数、原始分数和实际输出，并用项目三级规则比较两次自由生成。另按 [Python 预算检查](../../test/distributed/run_qwen35_memory.py)复算实际启动余额。见 [TP-04O4c](../../project/TODO.md#tp-04o4c)、[TP-04O4d](../../project/TODO.md#tp-04o4d) 和 [TP-04O4e](../../project/TODO.md#tp-04o4e)。

<a id="sampling-device-reentry"></a>

### 6.24 抢占重算后的采样步号

A 在生成第一个 Token 后被抢占，B 留在运行集合中。A 重新准入时，Worker 以原种子跳过一次取数。A 的第一块只重算 128 个位置，末块计算剩余两个位置并为第二个输出取数。下一轮 Decode 从第二代设备槽读入第二个输出。B 从未换代，即使中途暂缓，下一次仍按原先的步号取数。

| 模块与语言 | 对照方法 |
| --- | --- |
| [进程组检查器](../../test/distributed/qwen35_index_check.cpp)，C++ | 向正式 Worker 提交两个请求。按原 UUID 保持两条连续的参考随机流，参考流不随抢占重建。使用 Worker 实际产生的首个 Token 构造重算历史，逐步用回传分数和连续随机流复核设备结果 |
| [启动](../../test/distributed/run_qwen35_index.py)和[记录核对](../../test/distributed/run_device_sampling.py)，Python | 另行推导两次准入对应的代次、上下文、固定参数和抽样整数。第二代的首次采样来自重算后的 Prefill，不能引用第一代的 Decode 槽。两请求均须取得三次有效结果，中间重算段不得额外取数 |

沿用第 6.23 节的 Bash 后台入口 `--device-sampling-only`。[合成记录](../../project/TODO.md#tp-04o4f)刻意让每步只可能选出 ID 0，检查结果相同但抽样序列已错位的情况。[设备检查](../../project/TODO.md#tp-04o4g)增加 `random_reentry`，依赖已有的 `weaveinfer_qwen35_index_check` 和正式 Worker。该检查由已知计划触发抢占，自动选择抢占对象和端到端生成质量分别验收。

## 七、普通 TP 的多卡执行

<a id="tp-vocabulary"></a>

### 7.1 输入和输出共用词表行映射

[设计第 15.6 节](QWEN35_PROCESS_MIGRATION.md#lm-head-layout)要求同一 Token 的查表和输出投影归同一张卡。以 TP2 切分 15 行为例，Rank 0 读取全局行 0～7，Rank 1 读取 8～14。Rank 1 的本地行 0 对应 ID 8。若通信缓冲区按 8 行对齐，末行没有对应的全局 ID。

| 模块与语言 | 交付范围 |
| --- | --- |
| [公共词表映射](../../include/distributed/vocabulary.h)，C++ | 按副本内 TP 规模和 Rank 生成连续区间，分别记录全局行数、起点、有效行数和物理行数。区分本卡、其他卡和非法 ID，拒绝把本地填充行还原为 Token |
| [稠密权重计划](../../src/distributed/qwen35_checkpoint.cpp)与[执行器](../../src/distributed/qwen35_executor.cpp)，C++ | 文件和本卡权重均紧凑存储。输入、输出和加载回执使用同一份映射。并发读取前核对 Rank、目标形状和源行列。执行器另查实际设备张量、别名和本卡尺寸。仅行映射一致不代表两份权重共享显存 |
| [加载检查器](../../test/distributed/qwen35_weight_check.cpp)，C++ 与 [Python 参考](../../test/distributed/run_qwen35_weights.py) | 沿用第 4.5 节 Bash 后台入口。Python 独立列举预期 ID 和形状。原生检查器保存逐行映射，主机模式另注入错误 Rank、错误物理行数、隐藏维度缺列及独立输出头错行，要求写入次数为零 |

[夹具](../../project/TODO.md#tp-04ag1)、[主机原生检查](../../project/TODO.md#tp-04ag2)与[设备加载](../../project/TODO.md#tp-04ag)分别验收。仅验证分片不能开启多卡生成。查表合并见 [TP-01](../../project/TODO.md#tp-01)，输出填充排除见 [TP-04Ob1](../../project/TODO.md#tp-04ob1)。

<a id="tp-embedding-lookup"></a>

### 7.2 GPU 本地查表和输入向量合并

稠密 Qwen3.5 的预热和正式 Eager 前向使用同一个查表操作。目前正式入口仍限 TP1。TP2、TP4 的查表和 NCCL 合并先按张量验收，多卡模型生成还依赖后续各层投影、缓存和采样的接入。

| 模块与语言 | 职责 |
| --- | --- |
| [进程入口](../../tools/src/tp_worker.cpp)和[公共执行服务](../../src/distributed/executor_worker.cpp)，C++ | 通信组初始化后，在首个公共指令到达时创建执行服务。设备、Rank、TP 规模取自本 Worker。执行器借用通信组，模型卸载不负责销毁通信组 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)和[前向](../../src/models/qwen3_5.cpp)，C++ | 在进程层计划上绑定操作。检查设备、精度、形状与连续步长，分配本次前向独占的 FP16 输出。Prefill 按输入 ID 查表，Decode 直接借用设备采样槽。线程路径继续使用原查表操作 |
| [查表](../../src/distributed/vocabulary_embedding.cu)，CUDA C++ | 一个线程块读取一个位置。按八个 FP16 一组搬运对齐行，其他行逐元素复制。仅本卡有效 ID 读取权重，其他位置写零。非法 ID 在设备端置位，Worker 在已有的预热或前向同步后核对，出错时停止使用该实例 |
| [合并](../../src/distributed/vocabulary_embedding.h)，C++ 与 NCCL | 单卡直接使用输出。多卡在同一线程默认流上原地执行 FP16 SUM，第一层读到完整隐藏向量。卡间只交换查表结果，查表内核不启动通信 |

**检查方式。** [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)提供 `--embedding-only`。每组 1、2 或 4 张卡均取所给设备序列的前若干张。检查不涉及模型下载或编译。

- `--fixtures-only` 使用 [Python](../../test/distributed/run_vocabulary_embedding.py) 按指定行数切分文件、模拟本地查表和合并，另用全局词表独立计算参考值。[TP-01a](../../project/TODO.md#tp-01a) 覆盖 18 个普通和边界输入、7 个检查器故障用例。人为修改一项数值时应报告 WARNING。
- `--build <已有构建目录> --devices 0,1,2,3 --architecture <编译架构>` 使用 [C++ 设备检查器](../../test/distributed/vocabulary_check.cpp) 和 CUDA Runtime 驱动同一查表与 SUM。先保存每卡贡献，再重新查表并在无中间主机同步时执行规约。Python 分别核对两份输出、非法 ID 拒绝和填充隔离。单卡运行 8 例，两卡累计 13 例，四卡累计 18 例。每个用例进程只负责这一组卡的算子验证。见 [TP-01b](../../project/TODO.md#tp-01b)、[TP-01c](../../project/TODO.md#tp-01c)、[TP-01d](../../project/TODO.md#tp-01d)。

<a id="tp-dense-partition"></a>

### 7.3 稠密投影分片与本卡缓存尺寸

同一份加载计划决定本卡读取的张量、模型初始化时看到的头数和启动缓存预算。以 6 个 Q 头、3 个 KV 头的 TP4 为例，前两卡各拿一个 Q 头，共用编号 0 的 KV 头。后两卡各拿两个 Q 头，分别使用 KV 头 1 和 2。四卡都要为本卡持有的 KV 头留足缓存。门控跟随 Q 头，O 投影只读取对应的输入列。

| 模块与语言 | 职责 |
| --- | --- |
| [稠密分片计划](../../src/distributed/qwen35_checkpoint.cpp)，C++ | 保存全注意力 Q 与 KV、线性注意力 K 与 V、稠密 MLP 的全局起点和数量。写权重前按 Rank 和 TP 规模复核各区间。线性 K 头对应的 V 头始终一起分配 |
| [模型初始化](../../src/distributed/qwen35_weights.cpp)，C++ | 使用本卡头数和中间层通道数，保留全局隐藏维度、词表、单头宽度和位置参数 |
| [执行器](../../src/distributed/qwen35_executor.cpp)，C++ | 加载前按本卡的 FP16 布局计算 KV 页池下限、每槽卷积历史和递归状态大小。加载后复核融合投影、卷积和输出列，预热后用同一局部尺寸检查页池和活动状态 |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh) 的 `--partition-only` 模式运行 [Python 对照](../../test/distributed/run_qwen35_partition.py)。四种分配分别覆盖整组切分、复制 KV、同一组内不等宽的 Q 头和跨组不均匀分配。每个 Rank 独立报告。

- `--fixtures-only` 逐元素读取两层夹具，以手工列出的 12 份本卡区间生成独立参考，并从实际切片尺寸反推缓存字节数。
- `--build <已有构建目录>` 调用 [C++ 主机检查器](../../test/distributed/qwen35_weight_check.cpp) 对照实际读取位置、目标数据、各投影区间及缓存预算。另有 5 例分别破坏分片起点，要求在任何写入前拒绝。
- 追加 `--devices 0,1,2,3 --architecture <编译架构>` 调用同一源文件的设备检查器，逐卡回读模型配置和转换后的设备张量。只提供两张卡时覆盖 TP2 的 4 例。

[验收范围](../../project/TODO.md#tp-04c1b)限定为分片计划和加载，各层输出合并、真实缓存分配和多卡生成仍需单独验证。

<a id="tp-output-reduction"></a>

### 7.4 注意力和 MLP 的输出合并

每层有两处输出需要全组求和。全注意力层先合并 O 投影，线性注意力层先合并线性输出投影。随后各卡执行归一化、Gate 和 Up 计算，再合并 Down 投影。每次只对本卡矩阵乘的结果求和，各卡在完整结果上加一次本地残差。以残差为 3、两卡部分和为 2 和 5 为例，两卡都应先得到 7，最后得到 10。

| 模块与语言 | 职责 |
| --- | --- |
| [公共 FP16 求和](../../src/distributed/fp16_sum.h)，C++ 与 NCCL | 复用 Worker 持有的通信组。加载时核对设备、Rank 和组大小，查表和输出投影都在前向所在的线程默认流上原地求和。通信提交失败时抛出异常 |
| [执行器](../../src/distributed/qwen35_executor.cpp)和[模型层计划](../../src/models/qwen3_5.cpp)，C++ | 多卡绑定求和操作，单卡和原线程路径沿用已有算子。进程 TP 的普通前向跳过会提前写入残差的融合路径，保留本地 Gate 与 Up 合并投影。每层只提交对应的一种注意力输出和一次 Down 合并 |
| [本卡投影](../../include/models/qwen3_5_projection.h)，C++ 调用现有 CUDA C++ 算子 | 核对本卡 FP16 连续张量及无偏置约束。输入为本卡 K 列，权重形状为 [H,K]。先写独立的完整 H 维部分和，规约后按原流顺序加到隐藏状态。协调器不参与逐层同步 |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh) 提供 `--projection-only`。使用全注意力门控后、线性注意力输出门控后和 MLP 激活后的合成输入，范围从输出投影到残差相加。各用例保留完整矩阵参考及每卡 SUM 与残差张量。只核对输出投影，前序注意力和 Gate、Up 的实际计算分别验收。

- `--fixtures-only` 由 [Python](../../test/distributed/run_qwen35_projection.py) 将完整矩阵按列切分，比较分片相乘求和与完整矩阵乘。同一份输入覆盖 1 和 5 个位置，另有 7 个证据异常和数值告警用例。
- `--build <已有构建目录> --devices 0,1,2,3 --architecture <编译架构>` 调用 [C++ 设备检查器](../../test/distributed/qwen35_projection_check.cpp)。每卡独立线程提交正式投影、求和及残差操作，回读前才同步。两卡运行 8 例，四卡累计 14 例。逐卡结果不一致、残差次数错误或证据不完整均判失败。仅投影值与完整矩阵的误差单列数值告警。

[参考夹具](../../project/TODO.md#tp-04c2a1)和[设备投影检查](../../project/TODO.md#tp-04c2a2)分开跟踪。普通 TP 多卡生成仍需接入多卡采样、缓存协调和进程入口。

<a id="tp-vocabulary-logits"></a>

### 7.5 普通 TP 采样前汇总词表分数

[设计第 12.2 节](QWEN35_PROCESS_MIGRATION.md#tp-sampling)要求先取得全词表分数，再选取候选。以 1001 个有效 ID、TP4 为例，本卡投影宽度分别为 251、250、250、250。各卡按 251 个分数通信。接收端跳过末三段各自的最后一列，得到 1001 个连续的 FP32 分数。直接取接收区前 1001 项会误收填充并丢失末尾 ID。

| 模块与语言 | 职责 |
| --- | --- |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ | 按本卡有效列数预留和组装多行分数。只有需要采样的项占行。返回分片全局起点和宽度，预热仍把全局词表大小交给公共采样模块 |
| [批次核对](../../src/distributed/executor_batch.h)和[Worker](../../src/distributed/executor_worker.cpp)，C++ | 加载时核对分片，按全词表预留一次排序区及单行汇总区，计入本卡显存管理器，卸载时归还。整批身份、步号和本卡行布局通过后，逐行汇总和采样。返回 ID 按全局范围校验 |
| [通信组校验](../../src/distributed/worker_collective.h)和[分数汇总](../../src/distributed/vocabulary_logits.h)，C++、NCCL、CUDA Runtime | 与投影求和共用组身份检查。单卡借用输入。均分时直接 AllGather 有效列。非均分时在各卡接收区中准备等宽分片，原地 AllGather 后按长短两类分片分别复制，忽略本地和通信填充。沿用前向线程默认流 |
| [设备采样](../../src/distributed/executor_sampling.cu)，CUDA C++ | 在连续有效分数上执行贪心或 Top-K、Top-P。随机采样对非负 FP32 分数只翻转低 31 位，负分保留原编码，正负零同分。升序排列后分数从高到低，同分按全局 ID 升序。重复惩罚复用临时区后用同一变换还原分数。正常路径不把分数搬回主机 |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh) 提供 `--logits-only`。检查覆盖单卡、TP2、TP4，含物理行尾高分、并列分数、正负零、非均匀分片和连续多行复用。

- 固定重复惩罚用例使用 17 个有效列，将末列 ID 16 放入历史一次，系数为 2。Python 对原始分数独立计算预期值，C++ 将同一历史交给正式 GPU 采样入口。五行分别检验正负零并列、正分与零、最高分在中间分片、负分乘以系数和正分除以系数。固定抽样位置为 0.78，预期 ID 依次为 8、0、8、16、0，原始分数须逐位不变。
- `--fixtures-only` 使用 [Python 夹具](../../test/distributed/run_vocabulary_logits.py) 生成分片和完整参考，验证证据检查能够识别错位、漏行和错误 ID。见 [TP-04Ob1a](../../project/TODO.md#tp-04ob1a)。
- `--build <已有构建目录> --devices 0,1,2,3 --architecture <编译架构>` 使用 [C++ 设备检查器](../../test/distributed/vocabulary_logits_check.cpp) 直接从汇总进入正式采样。逐卡核对分数位模式和固定抽样结果，并验证短行与工作区不足时拒绝。见 [TP-04Ob1b](../../project/TODO.md#tp-04ob1b)。

此处验证分数传输与候选选择。正式多卡生成还依赖组内采样路径选择、结果同步、缓存容量协调和进程入口接入，保持现有入口限制。

<a id="tp-sampling-group"></a>

### 7.6 组内选择采样卡和广播结果

按[设计第 12.2 节](QWEN35_PROCESS_MIGRATION.md#tp-sampling)，一致性未经验证的普通 TP 组使用 Rank 0 采样并广播。例：同一请求在 Rank 0 使用槽 2，在 Rank 1 使用槽 0。两卡均按计划中的采样行顺序汇总分数。Rank 0 将选出的 ID 写到槽 2，广播直接写入 Rank 1 的槽 0。下一步各卡继续按本地请求映射读取。

| 模块与语言 | 职责 |
| --- | --- |
| [采样组](../../src/distributed/sampling_group.h)，C++、NCCL | 构造时检查设备和组身份，固定本卡是否计算、是否广播。单卡无需通信。独立采样路径仅在检查器和[逐步诊断会话](#sampling-agreement)中显式验证，正式多卡路径没有通过验证前统一选择广播 |
| [公共 Worker](../../src/distributed/executor_worker.cpp)，C++ | 仅实际采样的卡预留、申请、归还排序区，正温度时用请求原种子和已接受步数初始化随机流。接收卡不创建随机流。中间 Prefill 和本轮未执行的请求都不抽样。各卡保留本地结果槽和已接受步号 |
| [采样器](../../src/distributed/executor_sampling.cu)，CUDA C++、CUDA Runtime | 只在选定卡提交贪心或随机采样。广播模式在同一线程默认流上将一个 FP32 结果从组内 Rank 0 传至各卡，随后逐卡回读校验。非法分数产生的无效 ID 也按同一顺序传递并拒绝。通信错误交给组故障处理 |
| [设备检查器](../../test/distributed/vocabulary_logits_check.cpp)，C++ 与 [Python 对照](../../test/distributed/run_sampling_group.py) | 使用不同槽号、连续三步、均分及不均分词表。检查执行卡、排序空间、每步 53 位抽样整数、原始分数与 ID。恢复用例从第 8 步继续。各卡结果必须严格一致 |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh) 提供 `--sampling-group-only`。用 `--fixtures-only` 验证[证据判定](../../project/TODO.md#tp-04ob3a)。用 `--build <已有构建目录> --devices 0,1,2,3 --architecture <编译架构>` 验证[设备采样与广播](../../project/TODO.md#tp-04ob3b)。两卡 8 例，四卡累计 16 例。逐卡检查器不涉及多进程启动、异步回报或真实模型续算。正式多卡生成仍需协调本卡容量和批次回执，保留入口限制。

<a id="tp-group-replies"></a>

### 7.7 普通 TP 的批次回执

沿用[两条采样路径的同一回报规则](QWEN35_PROCESS_MIGRATION.md#tp-sampling)。以 TP4 下三个请求的混排为例，末块 Prefill、Decode 和中间 Prefill 依次占三行。每卡报告三行进度，协调器只从 Rank 0 取得前两行的采样 ID。中间块没有输出，按计划中的生成步区分，合法 ID 零不能当成缺失。

| 模块与语言 | 职责 |
| --- | --- |
| [公共 Worker](../../src/distributed/executor_worker.cpp)，C++ | 先在本卡更新结果槽和请求状态。只在根卡准备通信诊断行，按本卡组内编号编码回执，非根卡保留设备结果供后续 Decode |
| [回执协议](../../src/distributed/executor_protocol.h)，C++ | 单卡和 Rank 0 沿用原帧。普通执行一行无诊断时根卡为 76 字节，其他卡为 68 字节，省去 ID、分数数量及所有分数。各卡均按原顺序保留身份、代次、步号、词表、已计算位置及占用。控制指令和独立释放帧保持原格式 |
| [通信线程](../../src/distributed/process_group.cpp)及[结果](../../include/distributed/executor_command.h)，C++ | 按就绪顺序接收，按连接确定组内编号。单项和批量均检查完整性和各卡逻辑进度，失败时隔离组。逻辑页和槽位按请求计一次，各卡工作区字节数分别保留。不额外查询 Worker 或下发采样结果 |
| [Python 帧构造](../../test/distributed/run_group_replies.py)及[C++ 主机检查器](../../test/distributed/group_replies_check.cpp) | 独立构造逐卡小端帧，检查器通过正式解码和汇总入口验证，合法帧逐字节对照编码结果，异常帧核对具体拒绝原因 |

公共批次按每页 128 个位置核算逻辑页。C++ 协调器解码每卡的普通执行回执时，先核对实际位置等于计划起点加本轮长度，再按实际位置向上取整核对持有页数。即使四张卡都声称第 129 个位置只占一页，也要拒绝该批结果。该检查独立于前缀缓存开关，适用于[提前续算](#tp-ahead-window)中实际执行的行。MTP 按最终保留位置核对，兼容协议使用自身页长。

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh) 使用 `--group-replies-only`。加 `--fixtures-only` 检查[合成帧](../../project/TODO.md#tp-04o2a6)，加 `--build <已有构建目录>` 运行[主机协议检查](../../project/TODO.md#tp-04o2a7)。[单请求主机检查](../../test/distributed/kv_prefill_check.cpp)通过 `--kv-safe-only` 在组内汇总后注入错误，单独检验生成入口的页数复核。

<a id="tp-load-capacity"></a>

### 7.8 按卡保存加载容量与检查预热失败

按[设计第 8.7.2 节](QWEN35_PROCESS_MIGRATION.md#kv-maximum-pages)，每张卡上报本卡逐池确认的逻辑页上限。普通稠密 TP 当前按[逐层 K、V 回执](#kv-layer-report)保存各池上限。全组旧帧沿用同页长下的卡内最小值，通信和调度都不跨卡相加。不同页长和动态扩缩容留在原待办中。

| 模块与语言 | 职责 |
| --- | --- |
| [加载确认](../../src/distributed/weight_validation.cpp)与[进程组](../../src/distributed/process_group.cpp)，C++ | 逐卡检查容量专用帧及成功回执。多卡缺少任一卡容量时禁止就绪。所有成功回执通过模型校验后，将逐卡容量和同等需求的共同上限交给调度器 |
| [Qwen3.5 稠密分片校验](../../src/distributed/qwen35_checkpoint.cpp)，C++ | 只跳过已明确报告容量不足的位置。用第一个成功回执识别命名前缀和共享权重，仍按原组大小及实际 Rank 验证每张成功卡。分片损坏优先按故障处理 |
| [容量快照](../../include/distributed/generation_budget.h)与[常驻调度器](../../src/distributed/process_generation.cpp)，C++ | 仅加载后保存上限，普通计算回执不能覆盖。入队前逐卡检查，等于上限时放行。当前每卡页长与需求相同，组批时用共同上限核算动态余量。卸载成功后清空 |
| [主机检查器](../../test/distributed/qwen35_validation.cpp)，C++ 与[用例入口](../../test/distributed/run_qwen35_validation.py)，Python | Python 构造小型权重与元数据，C++ 经真实加载回执编解码核对容量、分片与清理。沿用 Bash 后台入口 `--validation-only --build <已有构建目录>`，新增 8 项见 [TP-04L23g](../../project/TODO.md#tp-04l23g) |

例如四卡上限为 1000、980、960、1000 页。各需 990、970、950、990 页时逐卡均满足。各需 960 页时也可通过，各需 961 页时第三张卡不足。没有增加逐请求查询。

若一部分卡明确报告预热容量不足，另一部分卡已加载，禁止向尚未加载的卡下发全组卸载。由通信线程隔离并回收整组进程，仅在确认回收且无协议、权重等故障后允许按既有规则重试。任一卡固定槽位不足时，缩小块长无法消除该限制。此处处理已收齐的启动回执，多卡预热前的执行条件、请求控制回执和正式多卡入口仍需接入。

**加载成功后协调器拒绝配置时的清理。** 加载指令本身失败时，进程组负责回滚或隔离，协调器不重复发送卸载。收到成功回执后，[C++ 协调器](../../src/distributed/process_generation.cpp)还要核对 MTP 能力、Prefill 启动预算、专家组信息和逐卡 KV 容量。任一项失败都在构造退出前发送一次卸载，按物理参与卡数核对归还。卸载确认后保留原异常类型，允许[启动调度](../../include/distributed/startup_schedule.h)处理可重试的预算不足。卸载失败或回执不全时同时报告两处错误，停止参数重试。

[C++ 主机检查器](../../test/distributed/mtp_budget_check.cpp)借用现有的模拟传输接口驱动正式会话构造。[Python 入口](../../test/distributed/run_mtp_budget.py)通过 `--mtp-budget-only` 分别组织 29 个预算用例与 [7 个加载清理用例](../../project/TODO.md#tp-04ae4g)，核对错误类型、原因及卸载次数。主机验证不覆盖设备实际释放情况。

<a id="tp-group-control"></a>

### 7.9 普通 TP 的逐卡请求确认与抢占重入

以四卡请求 A 为例。A 被抢占时，协调器向四卡下发同一代次、同一已确认进度的释放命令。三卡已归还、第四卡尚未确认时，调度器仍保留 A 的预算。收到最后一张卡的有效零占用回执后才恢复预算。A 重新准入时沿用原 UUID，递增代次，按历史重算，保留此前已经输出的 Token。旧代回执不能释放新代资源。

| 模块与语言 | 职责 |
| --- | --- |
| [进程组](../../src/distributed/process_group.cpp)与[控制协议](../../src/distributed/executor_protocol.h)，C++ | 按连接收齐并核对初始化、结束、独立归还、清缓存和卸载回执。校验身份、进度、词表及占用。允许各卡在使用期间所占字节数不同。按需查询单独处理 |
| [生命周期](../../include/distributed/request_lifecycle.h)与[连续批处理](../../src/distributed/generation_round.cpp)，C++ | 每张卡分别登记提交、分配和执行。整代归还须有所有卡的证据，重复归还不再次恢复额度。提交结果不明时隔离尚未确认的资源，不能据此结束请求 |
| [常驻协调器](../../src/distributed/process_generation.cpp)，C++ | 以副本实际卡数创建请求，按已确认的槽位和页池容量调度。多卡允许准备下轮计划，设备提前续算仍限单卡，避免各卡独立撤销造成集合通信顺序不一致 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++ 与[报告检查](../../test/distributed/run_replica_control.py)，Python | C++ 用合成回执驱动正式编解码、调度器与生命周期。Python 分别检查参与卡数、故障位置、重入和释放次数。用 [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh) 选择 `--replica-control-only`，加 `--fixtures-only` 或 `--build <已有构建目录>` 分开验证 |

[报告判定](../../project/TODO.md#tp-04ab2d)与[主机调度用例](../../project/TODO.md#tp-04ab2e)分开验收。这里仅接入副本控制逻辑。多卡预热与真实进程入口尚未开放，实卡回收、故障恢复和提前续算仍需单独验证。

<a id="tp-warmup-slots"></a>

### 7.10 普通 TP 预热前确认各卡并发槽位

假设同一副本申请四个并发槽位，Rank 2 确认能容纳单请求和基础 KV 池，但无法容纳额外状态。若 Rank 2 直接向协调器返回，其他卡可能已经开始等待它参与预热的集合通信。以下检查只在多卡且申请多个槽位时执行一次。

| 模块与语言 | 职责 |
| --- | --- |
| [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ | 每卡独立读取分片规划、核算权重、最低 KV 容量、状态池与批次工作区。明确缺少额外槽位的卡直接提交不足编号。其他卡继续本地加载及权重校验，直到首次联合预热前才参加同一次确认 |
| [Worker 通信](../../src/distributed/worker_collective.h)，C++ 调用 CUDA Runtime 和 NCCL | 借用本组通信句柄。槽位不足时提交 Rank，否则提交组大小。对一个 32 位无符号整数取最小值，在本次加载流上确认结果和临时空间释放。正常计算不重复执行 |
| [协调器](../../src/distributed/weight_validation.cpp)，C++ | 全组收到相同的首个不足编号后，各自返回固定槽位不足，禁止进入模型预热。沿用现有容量回执及进程回收流程。设备或通信异常不能按槽位不足重试 |
| [设备检查器](../../test/distributed/warmup_slots_check.cpp)，C++ 调用 CUDA Runtime 和 NCCL，与 [Python 判定器](../../test/distributed/run_warmup_slots.py) | 覆盖 TP1、TP2、TP4 各卡充足与不足的全部分布。若全部满足，再用每卡编号加一做求和，检查下一次集合通信结果。没有获得许可时必须没有求和结果 |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh) 选择 `--warmup-slots-only`。[合成报告](../../project/TODO.md#tp-04l23h)使用 `--fixtures-only`。[设备确认](../../project/TODO.md#tp-04l23i)使用 `--build <已有构建目录> --architecture <编译架构> --devices 0,1,2,3`。本项覆盖执行器进入预热的条件。真实多卡模型加载和生成仍需接通进程组与服务入口并单独验收。

<a id="tp-dense-group"></a>

### 7.11 多卡进程组执行与指定卡只读查询

Qwen3.5 稠密执行器在同一普通 TP 副本内处理相同顺序的计划。各卡独立持有本地状态。协调器收到有效的逐卡回执后，每项只推进一次。诊断某张卡时，其他卡无需回答，也无需执行额外的集合通信。

| 模块与技术 | 职责及边界 |
| --- | --- |
| [进程组](../../src/distributed/process_group.cpp)，C++ | 复用通信线程发送加载、请求、混排批次和收尾指令。多卡查询通过指定 Rank 的连接，核对会话、指令序号和请求代次。明确未命中由调用方处理，通信错误或回执损坏隔离组。多卡广播查询和提前续算在发送前拒绝 |
| [Worker 入口](../../tools/src/tp_worker.cpp) 和 [公共执行流程](../../src/distributed/executor_worker.cpp)，C++ 调用 CUDA Runtime 与 NCCL | 校验通信组和运行选项，绑定本卡设备及组内编号。各卡使用相同计划，采样结果由根卡反馈。提前续算仍限单卡 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ | 多卡下将索引、进度、回收和三类状态的可选诊断记录写入各自的 `rank_N` 子目录，避免相同请求互相覆盖。单卡保留原路径 |
| [设备检查器](../../test/distributed/qwen35_group_check.cpp)，C++，CMake 独立目标 | 真实加载后使 A 先执行 Prefill，再将 A 的 Decode 和 B 的 Prefill 混排。逐卡查询两项资源，归还 A 后让 B 继续执行。核对两次带分数的全词表贪心结果、错误查询后的可用性、归还与卸载 |
| [报告判定](../../test/distributed/run_qwen35_group.py)，Python 和 [后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | `--model-group-only --fixtures-only` 验证合成证据。设备模式改传 `--build <已有构建目录> --model <权重目录> --architecture <编译架构> --devices 0,1,2,3`，分别检查 TP2 和 TP4 |

[合成证据](../../project/TODO.md#tp-04g2a)与[设备控制流程](../../project/TODO.md#tp-04g2b)分别验收。进程组检查不覆盖生成入口、TP1 输出对照、DP/EP、CUDA Graph 或提前提交多卡 Decode。

<a id="tp-dense-generate"></a>

### 7.12 稠密多卡单次生成

显式进程入口使用 `--model-type qwen3_5 --devices 1,0` 时，逻辑设备 1 为 Rank 0，逻辑设备 0 为 Rank 1。稠密入口必须指定设备，不隐式沿用旧协议的双卡列表。保持 FP16 Eager、128 个位置一页、2048 个位置的上下文上限。分片合法性由模型加载器核对。

| 模块与技术 | 职责 |
| --- | --- |
| [生成程序](../../tools/src/tp_generate.cpp) 和 [启动规划](../../include/distributed/startup_schedule.h)，C++ | 分别按设备型号、总显存和使用场景取初始档。并发数和每轮 Token 上限分别取最小值，再合入显式配置。每次确认容量不足后先收回旧组，重建时核对每个 Rank 的设备顺序、型号和显存。每次尝试记录整组 PID |
| [生成会话](../../include/distributed/process_generation.h) 和 [响应构造](../../tools/src/tp_generation_queue.h)，C++ | 绑定副本规模。请求尚未分配或已确认归还时，按参与卡数返回零占用记录，不发新的全组查询。未确认的归还失败单独报告 |
| [单次调用](../../tools/weaveinfer/qwen3_process_chat.py)，Python | 根据调用方提供的设备数核对后端、逐卡身份、显存及最后一次加载 PID 顺序。核对生成后和卸载后每张卡对本请求的零占用记录。保留原 TP1 兼容格式 |
| [对照检查](../../test/distributed/run_qwen35_tp_generate.py)，Python 和 [后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | `--tp-generate-only --fixtures-only` 用独立子进程模拟启动与退出。设备模式改传 `--build <已有构建目录> --model <权重目录> --architecture <编译架构> --devices 0,1,2,3`。每个目标都用列表首卡另起 TP1，以相同提示词、每轮 128 Token 上限、关闭 EOS、16 步贪心对比短输入及分块输入，按 exact、top5、top5_near_tie 逐级记录 |

[入口回执](../../project/TODO.md#tp-04ga)、[双卡输出](../../project/TODO.md#tp-04g)和[四卡输出](../../project/TODO.md#tp-04gb)各自验收。入口检查不会切换全项目默认后端。

<a id="tp-dense-session"></a>

### 7.13 稠密多卡常驻会话和服务提交

正式模型工厂在显式选择进程后端、普通 TP 和 Qwen3.5 稠密模型时沿用同一套生成会话。用 `--tp 2` 选择前两张逻辑卡，用 `--tp 1,0` 指定相反顺序。启动时固定设备顺序、Worker 身份和执行后端。多卡会话要求原生协调器声明连续批处理、并发收发和 KV 容量。

| 模块与技术 | 职责 |
| --- | --- |
| [模型工厂适配](../../tools/weaveinfer/process_tp.py)，Python | 区分配置决定的模型种类和实际卡数决定的执行路径。转发请求 UUID、优先级及已协商的单调时钟截止时间，保留分词结果和采样参数检查 |
| [聊天与服务入口](../../tools/weaveinfer/qwen3_process_server.py)及[会话](../../tools/weaveinfer/qwen3_process_session.py)，Python | 直接调用独立服务脚本时显式指定稠密模型设备。启动时核对每个 Worker 所属的进程组，计算回执核对请求、后端、逐卡身份与归还状态，关闭时再次比对启动信息。多卡不接受缺失的并发能力或单卡回执 |
| [生成程序](../../tools/src/tp_generate.cpp) 和 [调度循环](../../src/distributed/generation_round.cpp)，C++ | 在协商过容量的路径中由协调器判断最低 KV 页需求和长度上限。执行准入、调度、到期及结果归还。多卡 Eager 沿用逐卡确认，不开启单卡提前续算 |
| [入口用例](../../test/distributed/run_qwen35_tp_session.py)，Python 和 [后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | `--tp-session-only --fixtures-only` 通过模拟协调器检查服务提交、同一外部 ID 的多次使用、截止时间、超容量后复用、两请求逆序反馈和错误隔离。未监听外部端口 |
| [设备对照](../../test/distributed/run_qwen35_tp_generate.py)，Python | 在 7.12 的设备命令中增加 `--resident`。模型工厂只加载一次多卡副本，两个不同 UUID 的独立生成逐次核对流式 Token 和最终输出，每次均与相同输入的 TP1 对照。两次都通过且确认进程组退出才接受 |

[模拟提交](../../project/TODO.md#tp-04gc)、[双卡常驻生成](../../project/TODO.md#tp-04gd)与[四卡常驻生成](../../project/TODO.md#tp-04ge)分别验收。DP、前缀复用、分层缓存、权重卸载、CUDA Graph 和自定义归约仍不在本入口的支持范围内。

<a id="tp-dense-prefix"></a>

### 7.14 稠密单卡混合前缀缓存

[TP-04H](../../project/TODO.md#tp-04h) 接入 Qwen3.5 稠密版 FP16、Eager 的 TP1 进程入口。显式指定 `--prefix-cache true`，单卡保持每页 128、每请求最多 2048 个位置。跨请求复用需要常驻同一模型实例。多卡共同恢复、CPU 和磁盘回载、MTP 独立验收。

| 模块和技术 | 运行方式 |
| --- | --- |
| [模型工厂](../../tools/weaveinfer/process_tp.py)与[会话](../../tools/weaveinfer/qwen3_process_session.py)，Python | 经正式入口传参，核对启动和退出时的同一配置，以及生成结果中的 `restored_tokens`。该值表示最后一次准入复用的输入位置数。重入时输入可能包含之前已交付的输出 |
| [协调器](../../tools/src/tp_generate.cpp)、[协议](../../src/distributed/executor_protocol.h)和[准入预算](../../include/distributed/generation_budget.h)，C++ | 加载时传递策略，初始化时至少留下一个输入和一页可写空间。按实际恢复结果扣减原可回收页，已共享的页不重复扣减。只对续算部分消耗计算 Token。归还一份引用后，其他请求仍在用的页不恢复额度 |
| [公共索引](../../src/distributed/worker_prefix.h)，C++ | 每个 Worker 按实际 Token、所有 K/V 池的有效前缀及页号核对快照，领取时增加各池引用。每个实例最多保留八份快照，同一请求上下文最多四份。失效时回退到更短的完整前缀或从头计算。清空索引保留活动请求的引用 |
| [模型执行器](../../src/distributed/qwen35_executor.cpp)，C++ 和 CUDA Runtime | C++ 确认整段进度、页面归属和模型布局。CUDA Runtime 在本卡复制独立的卷积窗口与递归矩阵，保留转置标记。确认复制完成才发布或恢复。复制或设备状态无法确认时隔离 Worker |
| [启动规划](../../src/distributed/startup_cache.h)，C++ | 按模型实际层数和形状额外预留八份线性状态，活动请求的可写副本已计入状态槽。完整页继续使用已有 KV 池 |

`--prefix-cache-snapshot-interval-tokens` 接受 128 的正整数倍。显式配置后从序列起点计算所有边界，跨过边界的分块在 Worker 内部分段，只有原计划末位置可能采样。省略时沿用按页的首次整页对齐段末保存和默认 16 页周期，也可通过 `--prefix-cache-snapshot-interval-pages` 指定正页数，两个参数互斥。Decode 只登记实际输入模型并完成写入的 Token。恢复时至少重算最后一个输入，因此 2048 的显式间隔在当前 2048 上限下不会形成可用命中。可用 128 或 256 验证短输入。

[后台入口](../../test/distributed/launch_qwen35_process.sh)（Bash）使用 `--prefix-only` 选择[检查脚本](../../test/distributed/run_qwen35_prefix.py)（Python），三种模式分别记录。

- `--fixtures-only` 验证参数和会话收发，使用模拟子进程。
- `--build <已有产物目录>` 调用 [C++ 主机检查器](../../test/distributed/prefix_check.cpp)，目标为 `weaveinfer_prefix_check`。
- 另加 `--model <模型目录> --architecture <实际编译架构>` 运行正式进程入口，覆盖跨块、整页、前缀变化、主动清理、Decode、容量淘汰、短前缀回退和非边界尾段。保存每次实际恢复长度，清空后重新生成作为冷对照，按 exact、top5、top5_near_tie 逐级判定。

<a id="tp-shared-prefix"></a>

### 7.15 单卡共享前缀下的请求退出与续算

[TP-04E2c](../../project/TODO.md#tp-04e2c) 使用稠密 TP1 的正式进程组。先计算并发布 128 个 Token 的完整前缀，再结束发布者。A、B 从相同位置恢复，按 B、A 顺序分别计算两个和一个不同的后缀 Token。分别验证 A 达到长度限制、取消、提交时被定位为计划错误这三种情况。每次都重复结束 A，再由第三个请求领取原始前缀，确认快照未被覆盖。结束探针、清空前缀索引后，B 仍应能继续两步 Decode。最后在同一 Worker 上从头计算 B 作为独立对照。

| 模块和技术 | 验收职责 |
| --- | --- |
| [执行器](../../src/distributed/qwen35_executor.cpp)，C++ 和 CUDA Runtime | 仅在显式进度诊断时，通过 CUDA Runtime 在续写前回读已恢复的每层 KV、卷积窗口和递归矩阵。C++ 单独记录恢复位置和身份，不把恢复算成新的前向 |
| [进程组检查器](../../test/distributed/qwen35_index_check.cpp)，C++ | 逐次检查恢复与归还回执。两请求恢复时共用一页，后缀写入后占三页，A 退出后剩两页。重复结束不能再次扣减引用。清空索引后保留 B 的私有状态和页面，空闲槽保留物理容量 |
| [证据检查](../../test/distributed/run_qwen35_shared_prefix.py)，Python | 核对每层物理页号、快照原始位模式、状态字节数、层序和回收顺序。核对 B 的历史缓存不被改写，按项目三级规则逐请求比较生成结果，保留同输入下的分层张量误差 |
| [后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | 选择 `--shared-prefix-only`，搭配 `--fixtures-only` 验证合成记录判定。设备验证使用 `--build <已有产物目录> --model <模型目录> --architecture <编译架构>`，需要已构建的检查器和 Worker |

模拟证据只验证判定逻辑。设备侧共享须由实际命中的完整页、存储统计和续算结果共同证明。提交前拒绝不覆盖 GPU 执行中发生的设备故障。

<a id="tp-common-prefix"></a>

### 7.16 普通 TP 的共同前缀恢复

[TP-04I](../../project/TODO.md#tp-04i) 对应[图 108](QWEN35_PROCESS_MIGRATION.md#fig-hybrid-common-position)。稠密 Qwen3.5 的普通 TP 进程入口沿用单卡的显式缓存开关、快照间隔和 FP16 Eager 约束。当前请求上限为 2048，页长为 128。各卡使用相同的 16 个整页边界，实际可恢复位置必须小于本次输入长度。即使各卡的物理页号、页池容量、快照淘汰顺序不同，也能按逻辑位置比较。

| 模块和技术 | 职责 |
| --- | --- |
| [会话入口](../../tools/weaveinfer/qwen3_process_session.py)，Python | 传入设备列表、前缀开关和保存间隔，核对进程组、启动与收尾配置及本次恢复的长度 |
| [协调器入口](../../tools/src/tp_generate.cpp)和[公共生成流程](../../src/distributed/process_generation.cpp)，C++ | 按副本下发一致的加载选项。请求初始化时给出允许恢复的输入范围及本轮新增页额度，候选集合留在 Worker |
| [缓存索引](../../src/distributed/worker_prefix.h)和[位置选择](../../src/distributed/prefix_positions.h)，C++ | 逐个检查所有匹配位置，排除输入不同、缺页、状态不完整和新增页超额的候选。每个位置持有一个本地只读条目引用，选择完成前不领取页 |
| [Worker](../../src/distributed/executor_worker.cpp)和[公共通信模块](../../src/distributed/worker_collective.h)，C++、CUDA Runtime 和 NCCL | 单卡在本地选择。多卡仅在初始化允许恢复时，同流借用当前空闲的词表汇总区，传入每位置一个字节的 0/1 标记。各卡一次逐元素最小值归约得到交集，完成回读和错误检查后才能复用该区域。未命中的卡也参加，不新增逐轮查询或逐层同步 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ 和 CUDA Runtime | 选交集中最大的位置，引用本卡对应的 KV 整页，复制本卡线性状态。空交集从头计算。通信失败或无法确认实际恢复时隔离故障，不采用单卡结果 |
| [控制回执](../../src/distributed/executor_protocol.h)和[调度器](../../src/distributed/generation_round.cpp)，C++ | 逐卡核对恢复位置、共享页数、逻辑页数和槽位。全组一致后才更新公共进度。缺失或矛盾的回执不能进入续算 |

例如两卡分别持有第 2、6 页和第 2、4 页处的完整快照。归约后仅第 2 页标记有效，两卡各自恢复前 256 个 Token。第 4 页不能仅凭第一张卡保存了第 6 页的快照推断可用。

[后台入口](../../test/distributed/launch_qwen35_process.sh)（Bash）用 `--tp-prefix-only` 调用[多卡检查脚本](../../test/distributed/run_qwen35_tp_prefix.py)（Python）。三种范围分开记录。

- `--fixtures-only` 验证 TP2、TP4 会话的设备顺序、传参、清理、回执与拒绝路径。
- `--build <已有产物目录>` 使用 [C++ 主机检查器](../../test/distributed/prefix_check.cpp)模拟各卡标志取交集，核实离散位置、空交集、异常与逐卡回执判定。
- 增加 `--model <模型目录> --architecture <编译架构>` 在两个可见设备上实际加载模型，比较命中、部分命中、清空和淘汰后的输出与同组冷启动请求。该组不强制制造两卡不同的淘汰时序，不能单独作为离散交集的设备验收。

<a id="tp-kv-room"></a>

#### KV 页追加前的本卡预检

[第 8.5.3 节](QWEN35_PROCESS_MIGRATION.md#kv-page-capacity)和[第 8.6.2 节](QWEN35_PROCESS_MIGRATION.md#kv-demand-eviction)区分当前空闲页与可安全回收页。Qwen3.5 稠密进程开启驻留前缀后，按下列次序执行。

1. [执行器](../../src/distributed/qwen35_executor.cpp)用 C++ 校验整批计算范围，按去重后的活动页与各请求的尾页余量计算当前计划还需要的页数。没有新增页时直接使用已有页。
2. [公共前缀索引](../../src/distributed/worker_prefix.h)用 C++ 检查本卡各层 K、V 池的预期领页顺序。空闲页充足且无传输时只核对栈顶。仅在所有池都能提供相同页号时继续，任一池不足不淘汰，页序或归属不可信时隔离。各卡分别执行，没有额外的通信轮次。
3. [公共页池](../../src/fastllm.cpp)用 C++ 在池锁内试算和复核。活动引用、在途传输以及不能成为叶子的祖先均不可回收。按最近使用顺序仅移出当前计划所缺的叶子，先归入空闲池再由原有分配器领取，移除失效的状态快照。已确认执行范围由调度器负责，按空闲量缩短 Prefill 和跨卡预算联动单独验收。

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--kv-room-only`。[Python 判定器](../../test/distributed/run_kv_room.py)的 `--fixtures-only` 只验证合成证据。[C++ 主机用例](../../test/distributed/worker_kv_room_check.cpp)使用 `--build <已有产物目录>` 调用 `weaveinfer_kv_room_check`。实际设备写入、跨卡通信与模型输出仍由正式进程用例验证。

<a id="tp-prefill-limits"></a>

#### 加载回执、最小合法分块与短尾块

[第 8.4 节](QWEN35_PROCESS_MIGRATION.md#prefill-chunk-limits)在普通 TP 文本入口按以下顺序执行。Qwen3.5 稠密文本目前允许单个 Token，不要求页对齐。128 对齐仅用于检查受限执行器的调度规则。

| 环节和实现 | 职责 |
| --- | --- |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)与 [Worker](../../src/distributed/executor_worker.cpp)，C++ | 声明中间块最小长度、结束位置对齐粒度及尾块下限。接收输入和执行整批前核对边界，沿用既有 CUDA 算子 |
| [加载协议](../../src/distributed/executor_protocol.h)与[跨卡核对](../../src/distributed/weight_validation.cpp)，C++ | 在 KV 容量之后携带可选的 PFR1 扩展。各卡下限取最大值，对齐取最小公倍数。全部缺省时按旧文本处理，拒绝不完整的多卡上报、零值、溢出和异常帧 |
| [分块规则](../../include/distributed/prefill_limits.h)与[启动选档](../../include/distributed/startup_schedule.h)，C++ | 根据普通对齐点及允许恢复的页边界计算最坏情况下的最小合法步长 L。单块上限需覆盖 L，每轮预算需覆盖其余名额各一步 Decode 和这一个 Prefill 步。若首次加载发现冲突，确认卸载后仅重算自动项，显式冲突报错 |
| [预算](../../include/distributed/generation_budget.h)、[单请求和预排](../../src/distributed/process_generation.cpp)与[组批](../../src/distributed/generation_round.cpp)，C++ | 先检查实际剩余输入能否作为尾块一次完成，再选最大合法中间块。普通 Decode 仍只追加一个位置。等待保护、增长预留、撤回、抢占试算和阻塞诊断使用同一输入边界 |

例如一个请求需处理 260 个位置，中间块结束位置按 128 对齐，尾块至少 8 个位置。首轮预算 256 时只算 128，避免只剩 4 个位置。下一轮需等到至少有 132 个位置可用，才一次完成尾块。命中整页前缀时限制恢复上限，以便为实际输入留出合法尾块。当前余量不能保证任意更短命中都能推进时，从零起点按该请求实际需求试算。

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--prefill-limits-only`。[Python 模拟与证据检查](../../test/distributed/run_prefill_limits.py)通过 `--fixtures-only` 核对 19 组正常或拒绝轨迹及 12 份损坏证据。[C++ 主机检查](../../test/distributed/prefill_limits_check.cpp)需另行构建后运行 19 项，覆盖实际协议、预算、启动重选和单请求及常驻调度。[分片复核](../../test/distributed/qwen35_validation.cpp)另在 TP2 和 TP4 核对约束交集。主机用例使用模拟设备回执，真实生成仍需设备验收。

<a id="tp-kv-prefill"></a>

#### 先用空闲页缩块，再按最小一步申请回收

[图 42](QWEN35_PROCESS_MIGRATION.md#fig-kv-prefill-shrink)对应当前普通文本路径。上次实测的空闲量用于控制 Prefill 长度，已确认的总容量和实际占用仍约束硬上限。执行前仍做[本卡预检](#tp-kv-room)。

- [执行器](../../src/distributed/qwen35_executor.cpp)与[公共前缀索引](../../src/distributed/worker_prefix.h)使用 C++ 在批末、结束或抢占归还后读取本卡各池最小空闲量。排除仍受传输保护的页，活动请求重新引用已驻留前缀不扣空闲栈。
- [Worker](../../src/distributed/executor_worker.cpp)、[批次处理](../../src/distributed/executor_batch.h)和[二进制协议](../../src/distributed/executor_protocol.h)使用 C++ 在最后一个实际执行项或首次有效归还回执末尾附加 `KVR1` 和 32 位无符号页数。不改变旧帧的共享页字段。保留逐卡值并取最小值，零是有效值。全组旧帧兼容，缺卡、越界、扩展截断和重复均报错。
- [会话](../../src/distributed/process_generation.cpp)、[组批](../../src/distributed/generation_round.cpp)与[预算](../../include/distributed/generation_budget.h)使用 C++ 核对逐卡上限，按独占尾页和扣除本轮追加、预留及保护的空闲量确定块长。候选预排先扣除尚未反馈的在途增长，实际提交前复核。普通文本无可写位置时，只在 Token 和可回收额度均允许时安排最小一步。普通 Decode 保持单步。清空闲置会话的缓存或卸载后丢弃旧快照。

[前缀回载预算](../../project/TODO.md#tp-04l18b)沿用上述 C++ 模块和同一条初始化应答。Worker 确认前缀后附带直接可分配的页数，协调器先逐卡核对空闲量与已恢复页数之和不超过各自上限，再取最小空闲量。已领取前缀从可回收总量中扣除一次，不能从更新后的空闲量中再次扣减。尚未发出的计划仍须预扣追加页，随初始化已执行的独立批次只计入一次。撤销重试时采用重试完成后的实测量，不用更早的批末回执覆盖。

[后台脚本](../../test/distributed/launch_qwen35_process.sh)（Bash）使用 `--kv-prefill-only`。[合成轨迹与判定器](../../test/distributed/run_kv_prefill.py)（Python）使用 `--fixtures-only`，[主机检查器](../../test/distributed/kv_prefill_check.cpp)（C++）使用 `--build <已有产物目录>` 调用 `weaveinfer_kv_prefill_check`。主机案例使用合成执行器回执，不能代替 GPU 验收。

<a id="tp-host-prefix"></a>

#### Qwen3.5 稠密进程的主机前缀副本

[GPU 页预算](../../project/TODO.md#tp-04l18b)在首次续算前按实际恢复结果更新。以两个完整页为例，若第一张卡只有第一页驻留、第二张卡两页均驻留，则第一张卡只申请一个目标页，第二张卡不申请。两张卡都从位置 256 续算，已恢复部分不消耗本轮计算 Token。

| 模块与实现语言 | 责任和使用边界 |
| --- | --- |
| [入口](../../tools/weaveinfer/process_tp.py)和[配置](../../tools/weaveinfer/hicache.py)，Python | 通过 `--enable-hierarchical-cache` 显式启用，沿用本机容量快照和进程数。单独指定快照间隔不会建立主机目录。当前支持写穿与选择性写穿，拒绝延迟写回和未接入的服务指标 |
| [进程入口](../../tools/src/tp_worker.cpp)与[执行服务](../../src/distributed/executor_worker.cpp)，C++ | 向本卡执行器提供进程级主机预算，生命周期覆盖模型加载到卸载。每次加载新建目录 |
| [公共主机前缀](../../src/distributed/worker_host_prefix.h)和[候选位置](../../src/distributed/prefix_positions.h)，C++ | 逐页校验从起点开始的完整 Token、驻留页和缺口来源，缺少中间 KV 页时停止扩展。主机与显存位置合并后只执行一次原有协商，同一位置优先显存。先领取驻留页，再预检并分配缺口，失败时撤销本次领取 |
| [本卡缓存目录](../../src/hicache_store.cpp)和[分页寻址](../../src/hicache_paged.cpp)，C++ 与已有 CUDA 传输后端 | C++ 负责主机槽位、LRU 或 ARC、分量范围与引用保护。传输后端复制完整页和状态。首条路径在快照边界排空写穿，回载完成后才注册目标页，设备访问未确认则隔离。无主机额度不产生可恢复副本 |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ 与 CUDA Runtime | 以本卡线性层顺序核对 FP16 卷积历史、递归状态和转置标记，重新分配独立可写状态。选择性写穿在再次直接命中显存时也登记访问。清缓存或卸载一并清理主机目录 |

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)通过 `--host-prefix-only` 选择[独立检查](../../test/distributed/run_host_prefix.py)。Python 用 `--fixtures-only` 验证入口和记录判定。提供已有构建目录时运行 [C++ 主机检查器](../../test/distributed/prefix_check.cpp)的五个协商案例。再提供模型和编译架构时，TP2 通过真实前向占用页池，逐卡核对实际缺口、恢复长度、续算页表和清空后的冷对照。仅状态回载案例另对照原始逐层二进制内容。性能、磁盘回载和更长上下文单独验收。

<a id="tp-kv-pressure"></a>

#### TP2 驻留页压力与独立淘汰验收

[稠密执行器](../../src/distributed/qwen35_executor.cpp)使用 C++ 和原有 CUDA 预热、显存评估及分页分配流程。在前缀缓存和索引诊断同时开启时，检查器通过 `WEAVEINFER_QWEN35_TEST_KV_PAGES` 按 Rank 指定每个物理池的页数上限。每个上限必须满足最低上下文保障，只能收紧启动预算。实际容量不足时不得把配置值当作实测值。每段前向后单独记录各层 K、V 池容量、空闲量、未引用缓存页、累计淘汰数及在途传输数。

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--tp-kv-pressure-only`。[Python 用例](../../test/distributed/run_tp_kv_pressure.py)用 `--fixtures-only` 验证合成记录，设备验收使用 `--build <已有产物目录> --model <模型目录> --architecture <编译架构>`。先保存整页前缀，随后发送不共享前缀的新请求，逐层比对实际追加页与旧页的交集，再清空缓存，以同样的模型、并行、采样和输入参数生成对照。举例，16 页和 18 页的两张卡同时保留 14 页时，首块最多安排 256 个位置。后续再需一页时仅 16 页的卡淘汰一个叶子。该用例只检查正确性，不用诊断耗时评价性能。

<a id="tp-prefix-retry"></a>

#### 选定共同位置后有卡无法领取

[TP-04L18d](../../project/TODO.md#tp-04l18d) 对应[图 109](QWEN35_PROCESS_MIGRATION.md#fig-common-restore)。先区分明确失效与结果不可信。协商前已淘汰的快照从本卡候选中排除。协商后若能确认本卡尚未领取任何页，且选中位置的页索引已失效，允许缩短范围。通信失败、进度矛盾、设备复制失败或归属不明仍隔离。常规命中没有额外消息。

| 模块及实现 | 处理顺序 |
| --- | --- |
| [缓存索引](../../src/distributed/worker_prefix.h)与[稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++、CUDA Runtime | 领取前校验索引，先领整页后复制私有卷积和递归状态。撤销时确认本卡设备停止访问，逐池核对引用，销毁本次上下文，再次核对引用。保留原请求、输入和仍有效的共享快照，不登记本代已结束 |
| [公共协议](../../src/distributed/executor_protocol.h)与[进程组](../../src/distributed/process_group.cpp)，C++ | 仅在各卡选中位置相同、至少一卡明确报告领取失效时，沿原截止时间发新序号。DCL1 报告未持页的失败位置，RST2 携带原请求键、撤销位置和受限页预算，不重传输入。恢复上限降至该位置前一个页边界，按原规则重新求交集。上限为零时只清理，首次输入从零开始 |
| [Worker](../../src/distributed/executor_worker.cpp)，C++ | 校验代次、旧位置和未执行条件，保留采样槽、随机流和停止条件。失效上下文禁止执行。若重准入时已下发其他请求的独立批次，先收全并核实该批结果，只重试前缀恢复 |
| [调度器](../../src/distributed/generation_round.cpp)，C++ | 只按最终确认的共同长度和逐卡来源计费。独立批次产生的共享来源先核对物理增长。复用前缀不扣计算量，按实际剩余页和 Token 预算决定首块大小 |

[后台入口](../../test/distributed/launch_qwen35_process.sh)（Bash）使用 `--tp-retry-only`。三种验收分别记录。

- `--fixtures-only` 使用 [Python 判定器](../../test/distributed/run_qwen35_tp_retry.py)核对合成记录，拒绝遗失的撤销证据、错误进度、失效上下文执行及错误的 Decode 输入。
- `--build <已有产物目录>` 使用 [C++ 主机检查器](../../test/distributed/prefix_check.cpp)核对控制帧、缩短上限、通信失败不重试及[图 41](QWEN35_PROCESS_MIGRATION.md#fig-kv-prefix-budget)的 6144 Token 预算算例。该算例仅验证公共预算算法，当前设备路径仍限制为 2048 个位置。
- 另加 `--model <模型目录> --architecture <编译架构>` 通过 Python 正式 TP2 会话构造已发布快照。只有开启索引诊断时才允许逐卡指定领取前淘汰位置。核对两卡各次选择、清理后的逐卡回执、实际续算页号和首块，分别对照清空缓存后的生成。覆盖根卡、非根卡、双卡同时失效、完全重算及连续两次失效。

<a id="tp-prefix-eviction"></a>

### 7.17 两卡独立淘汰后的共同续算

[TP-04I](../../project/TODO.md#tp-04i) 的设备用例在普通 TP2 常驻会话中先发布快照，再用第二个请求恢复。清空索引后，让第三个请求从头计算同一输入，逐请求按项目三级规则比较输出。设备报告按实际 TP 组大小标记，合成检查单独归入 [TP-04Id](../../project/TODO.md#tp-04id)。

| 模块和技术 | 职责 |
| --- | --- |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)和[前缀索引](../../src/distributed/worker_prefix.h)，C++ | 仅在多卡前缀已启用且指定 `WEAVEINFER_QWEN35_INDEX_TRACE_DIR` 时允许通过 `WEAVEINFER_QWEN35_TEST_EVICT_SNAPSHOT` 逐卡指定一次淘汰位置。零表示跳过。成功发布后移除该位置的线性状态快照，保留 KV 页和活动引用。分别记录实际淘汰、归约前后的标志和选定位置 |
| [多卡判定器](../../test/distributed/run_qwen35_tp_eviction.py)，Python | 核对请求标识及代次、各卡淘汰回执、候选集合和共同位置，再检查第一次续算起点、后续完整计算范围、各层 KV 物理页和 Decode 输入。物理页号仅在本卡比较。覆盖唯一交点、多个交点、输入边界、交集为空和单卡无候选 |
| [后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | 选择 `--tp-eviction-only`。搭配 `--fixtures-only` 检查合成记录。设备验证搭配 `--build <已有产物目录> --model <模型目录> --architecture <编译架构>`，实际使用两张卡和原有 NCCL 归约路径 |

以 769 个输入 Token、间隔 256 为例，两卡各自发布 256、512、768 三份快照。第一张卡淘汰 512，第二张卡淘汰 768。两卡应从第 257 个 Token 开始续算。即使输出一致，缺少实际淘汰记录或任一卡从头计算也不能通过这个用例。诊断开关默认关闭，不指定归约结果，也不替换模型计算。

<a id="tp-restore-handoff"></a>

### 7.18 初始化与多卡重新准入期间的服务事件

[TP-04W2](../../project/TODO.md#tp-04w2) 需要区分选定共同位置和各卡已成功恢复。常驻服务把初始化交给已有的进程组通信线程。控制线程继续接收新请求、处理排队取消和时限，只有完整回执才能启用本代前缀。同组独立批次的下发条件见[下一节](#tp-restore-peers)。

| 模块和技术 | 职责 |
| --- | --- |
| [公共生成会话](../../src/distributed/process_generation.cpp)和[逐轮调度](../../src/distributed/generation_round.cpp)，C++ | 先登记各卡分配在途，再等待原事务的完成通知。收到新事件时不重入组批。各卡应答通过身份、位置、共享页和用量核对后才允许续算，异常时隔离。无异步交接能力的调用仍走同步路径 |
| [等待队列](../../include/distributed/admission_queue.h)，C++ | 固定本轮的末尾登记序号，交接期间新到的请求下轮参与选择。按已处理项的排序键重新定位后继，允许下一项在交接期间被取消或到期。保护对象变化时停止沿用旧的预留 |
| [预算](../../include/distributed/generation_budget.h)，C++ | 若初始化成功前请求已取消或到期，确认已领的物理页、名额和模型状态槽，不使用迟到的快照，不扣未提交的 Token。按正常结束流程归还，归还确认前不释放占用 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++ | 模拟四个 Worker。两个请求首轮分别处理 1535 和 511 个位置，在第二轮填满 16 页。第三轮两个请求均需新增页，抢占后准入的请求。按原 UUID 和新代次恢复 512 个位置，核对第 513 个位置的续算与两步已有输出。覆盖恢复期间取消、超时、缺卡和恢复位置不一致 |
| [报告检查](../../test/distributed/run_request_deadline.py)，Python，及[后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | 使用 `--deadline-only --fixtures-only` 检查 20 项原有协议及 10 项新增合成报告。用 `--deadline-only --build <已有产物目录>` 执行原有 10 项主机调度检查和新增 5 项 TP4 检查。分别保存正常续算、停止后归还及异常隔离证据 |

五个 TP4 主机用例均在等待第二代初始化时撤销排队后继、登记新请求并令一条排队请求到期。到期回执必须先于恢复确认。三个正常返回的用例继续核对原队列中另一请求的输出和新请求的准入轮次。缺卡或恢复位置不一致时不得提交依赖该前缀的计算。主机用例不验证实际设备并行或 NCCL 执行。

<a id="tp-restore-peers"></a>

### 7.19 多卡恢复期间下发独立批次

按[图 109](QWEN35_PROCESS_MIGRATION.md#fig-common-restore)，请求 B 重新准入时，若 A 已经取得资源并排入本轮，某张卡确认本卡恢复后便可接收 A 的任务。B 必须等所有卡确认相同的恢复位置，才能从该位置继续。A 需要跨卡结果时仍遵循模型原有的通信依赖。

| 模块和技术 | 职责 |
| --- | --- |
| [调度器](../../src/distributed/generation_round.cpp)与[进程后端](../../src/distributed/process_generation.cpp)，C++ | 常驻多卡服务在第二代及后续代次尝试恢复前缀时，提交已核算的独立请求。诊断拆帧、已撤销的候选、没有独立任务时沿用原流程。独立行只提交、扣账一次，交接期间取消的行丢弃结果，按原规则归还资源 |
| [通信线程](../../src/distributed/process_group.cpp)与[协议](../../src/distributed/executor_protocol.h)，C++ | 两帧都编码成功后再发初始化，按每条连接的有效初始化回执发送相同的独立批次。使用同一接收循环立即核对先到的计算回执，将本卡行进度交给原凭据。初始化仍在途时沿用初始化时限，收齐后切换到首次下发独立批次时确定的时限。共同位置冲突立即按原卡号报错。批次排除依赖前缀恢复的 UUID。两帧占用连续的不同序号，期间不插入其他指令。两组回执均通过校验后才交付。序号、位置、用量或进度异常时隔离整组，不补发 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++ | 通过四对本地套接字调用正式收发流程。按 2、0、1、3 顺序确认初始化，每张卡先收到独立任务并交回可验证的进度，才允许下一张卡确认。分别验证正常返回、取消恢复请求、取消独立请求、末卡位置不一致、末卡批次序号过期 |
| [报告检查](../../test/distributed/run_request_deadline.py)，Python，及[后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | 用 `--deadline-only --build <已有产物目录>` 运行本节五项和前节十五项主机检查。核对提前收到任务的三张卡、两个请求的结束原因或故障归属。`--fixtures-only` 不执行 C++ 套接字检查 |

主机检查只证明下发顺序和回执处理。设备验收还需在 TP4 延迟一张卡，核对其他卡实际推进了独立计算，恢复请求在全组确认前没有读取共同状态。性能收益需另行实测。

<a id="tp-retry-batch"></a>

#### 独立批次已提交时发生恢复重试

[四卡检查器](../../tools/src/tp_check.cpp)通过 C++ 非阻塞套接字驱动正式通信和调度。初始化与独立批次使用序号 51、52，只有确认各卡选中 512 且出现明确失效，才用 53 发起[缩短恢复](#tp-prefix-retry)。第二次失效时用 54 继续缩短。成功与异常路径均检查没有多余指令。独立批次序号错误时不得发送任何重试。

| 请求有 513 个待恢复输入位置，每轮预算为 2048 个 Token、16 页 | 重新计算 | 独立请求计算 | 剩余 Token | 剩余页 |
| --- | ---: | ---: | ---: | ---: |
| 恢复到 256 | 257 | 1 | 1790 | 10 |
| 两次失效后从头计算 | 513 | 1 | 1534 | 10 |
| 恢复到 256 时已取消，暂未归还 | 0 | 1 | 2047 | 13 |
| 复用独立请求新发布的两页 | 257 | 256 | 1535 | 11 |

四卡缩短恢复用例中，独立请求先占一页，计算回执还有 15 页。重试再恢复两页，初始化回执还有 13 页。两份回执各自按产生时的占用核对，继续安排恢复请求时只用后者，见[逐卡页余量](#tp-resident-room)。

若第二次选中的最后一页也失效，[稠密执行器](../../src/distributed/qwen35_executor.cpp)在撤销引用后重新统计余量，不再查找快照。[Worker](../../src/distributed/executor_batch.h)和[控制协议](../../src/distributed/executor_protocol.h)按原 C++ 页容量扩展传递最新值，普通无前缀初始化不带该扩展。[调度器](../../src/distributed/generation_round.cpp)先检查重试回执是否保留独立批次已上报的空闲量和安全可用量，再更新请求和额度。例中独立请求占 1 页，其余卡中有卡仍持有原前缀 4 页，安全余量为 11 页。撤销至零后安全余量回到 15 页，直接空闲量仍可为 11 页。重算 513 个位置需 5 页，剩余 10 页。末次缺少已启用的容量信息时隔离，不重放独立批次。

[Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--tp-retry-batch-only`。[Python 判定器](../../test/distributed/run_tp_retry_batch.py)通过 `--fixtures-only` 检查 36 项合成记录，逐项核实下发与进度交接顺序，见 [TP-04W2d](../../project/TODO.md#tp-04w2d)。改用 `--build <已有产物目录>` 运行 [TP-04W2e](../../project/TODO.md#tp-04w2e) 的 10 项主机用例。另覆盖独立请求取消、恢复位置冲突和两个阶段的旧序号回执。该组不执行 GPU 计算。

<a id="tp-recompute-first"></a>

### 7.20 抢占后从零重算的首块

[图 19](QWEN35_PROCESS_MIGRATION.md#fig-worker-overlap)适用于已经确定从头重算的请求。常驻 TP 服务重新准入时，如果本次初始化明确不申请前缀，协调器可将首个 Prefill 分块加入[上一节](#tp-restore-peers)的第二帧。即使没有其他请求，先完成分配的卡也可先收到任务。若还需协商前缀，即使最终命中长度为零，也要按共同恢复流程确认本次起点。

| 模块和技术 | 职责 |
| --- | --- |
| [请求生命周期](../../include/distributed/request_lifecycle.h)和[指令检查](../../include/distributed/executor_command.h)，C++ | 保留 UUID、原提示词和已接受的输出。仅在新代次、从位置零开始、输入历史及采样步匹配时允许登记首块。登记不代表任何卡已完成计算 |
| [调度器](../../src/distributed/generation_round.cpp)，C++ | 沿用候选实际可用的 Token 和 KV 页，以及原分块上限。已发出的首块即使在等待中取消也保留本轮扣账，确认实际占用后归还，迟到的结果不交付。诊断需要完整词表时保留原逐帧路径 |
| [通信线程](../../src/distributed/process_group.cpp)和[本卡执行入口](../../src/distributed/executor_worker.cpp)，C++ | 发送前再次检查首块。各卡初始化成功后按连接发送同一批次，沿用本卡执行器、设备采样和原有集合通信。协调器核对两帧回执后才提交结果，未启用新的 GPU 算子 |
| [主机检查器](../../tools/src/tp_check.cpp)，C++ | 两个请求各输入 1023 个 Token，第二轮写满 16 页。下一轮抢占后准入的请求。再次准入时按 0、3、1、2 的顺序确认，前三卡须在末卡确认前收到首块。另检查非法首块与部分确认 |
| [报告检查](../../test/distributed/run_tp_recompute.py)，Python，及[后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | 用 `--tp-recompute-only --fixtures-only` 核对 32 个合成报告，包含首块交接顺序和进度缺失。用 `--tp-recompute-only --build <已有产物目录>` 执行六项收发和五项保护检查 |

抢占时已有两个输出，重算的历史共 1025 个位置。完整首块只采样第 3 步。若上限为 1023，首块不采样，后续 2 个位置处理完才采样第 3 步。取消后只保留已交付的两步。主机检查使用合成 Token，设备仍需按 [TP-04W1](../../project/TODO.md#tp-04w1) 验证实际本地计算与必要的跨卡等待。

<a id="tp-prefix-references"></a>

### 7.21 活动请求的共享前缀引用

[共享页预算](QWEN35_PROCESS_MIGRATION.md#kv-prefix-budget)要求同一物理页只扣一次。假设 A 持有三个完整页，B 复用了全部三页，C 复用了前两页。A 归还时仍有三个页被引用。接着 B 归还，只剩 C 的两页受保护。各次归还需要核对实际仍被引用的范围，不能沿用最初领取时的数字。

| 模块和技术 | 职责 |
| --- | --- |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)和[本卡 Worker](../../src/distributed/executor_worker.cpp)，C++ | 复用已有页表与只读范围校验。因为每对活动请求仅允许共享从零开始的连续整页，选择本卡重叠最长的活动请求即可覆盖所有共享页。核对来源代次及已确认范围 |
| [公共协议](../../src/distributed/executor_protocol.h)，C++ | 初始化实际复用活动页时使用 SHR2，附加一个来源 UUID 和代次，共 24 字节。按连接编号保存来源，物理页号不离开本卡。无重叠和解除引用沿用原格式。仍能解码 SHR1 计数，但调度器不接受缺少来源的非零共享初始化。协调器与 Worker 需使用匹配的构建版本 |
| [引用记录](../../include/distributed/prefix_references.h)和[调度器](../../src/distributed/generation_round.cpp)，C++ | 按卡和逻辑位置继承来源键。来源请求归还或以新代次重新准入不影响其他持有者。完成一批后按物理进度登记完整页数，取消导致输出丢弃也需登记。归还时核对各卡仍被其他请求持有的页数，再扣减重复引用。独立快照及其淘汰仍由本卡管理 |
| [主机检查器](../../test/distributed/prefix_check.cpp)和[设备检查器](../../test/distributed/qwen35_index_check.cpp)，C++ | 主机检查共享链、不同卡的不同来源、重复归还、错代和协议错误。单卡设备检查在原共享流程中核对首次复用及首个持有者退出后的新来源 |
| [多卡前缀检查](../../test/distributed/run_qwen35_tp_prefix.py)，Python，及[后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | `--tp-prefix-only --build <已有产物目录>` 运行原有 17 项及新增 14 项主机用例。单卡设备检查仍用 `--shared-prefix-only`。入口合成报告不验证 C++ 账目 |

本节只提供活动引用证据。评估抢占名单时仍须核对受限卡的各个必需页池，不能直接把逻辑页数当作预计回收量。

<a id="tp-preemption-plan"></a>

### 7.22 缺页时先试算抢占名单

按[第 8.6.4 节](QWEN35_PROCESS_MIGRATION.md#kv-preemption-count)，只有运行请求在本轮都无法取得最小计算量时才试算。假设 D 可以归还 4 页，C 可以再归还 8 页。保留请求缺 1 页时只选 D，缺 10 页时需要 D 和 C。若两张卡的余量分别只能满足不同请求，仍不能确认有请求可以继续执行。

| 模块与技术 | 职责 |
| --- | --- |
| [请求生命周期](../../include/distributed/request_lifecycle.h)和[生成调度](../../src/distributed/generation_round.cpp)，C++ | 复核本代各卡已在用、没有未完成的前向或采样、输入与已交付历史可用于重算、仍能递增代次。按当前路径的一个输入位置试算最小分块或 Decode，只有写不进尾页才产生新页需求 |
| [页池上限](../../include/distributed/generation_budget.h)和[活动引用](../../include/distributed/prefix_references.h)，C++ | 每卡各层 K、V 采用相同页表、同规格单池上限，故每张卡保留一个等价约束。实际占用取逻辑页合计减去重复引用。候选归还量只含名单外没有其他持有者的页，原始持有者退出后也须检查继承的引用。无活动引用且允许淘汰的页仍由本卡按需回收 |
| [抢占名单](../../include/distributed/kv_preemption.h)，C++ | 在独立的逐池余量上试算。按优先级数值从大到小、最近准入在先选取能补足缺口的请求。仅归还状态槽的请求先跳过，每次持有者变化后重新判断。至少留下一个请求，首次满足同一个请求的全部页需求即停止 |
| [正式调度入口](../../src/distributed/generation_round.cpp)，C++ | 完整名单可行才执行首项。若期间发生取消或到期，先处理正常收尾并重算。每次实际归还后重新核算，不能预支后续名单的页。无解时试算保持请求和分配不变，再进入[单步诊断](#kv-progress-check)。实际归还证据不完整时仍隔离会话 |
| [检查器](../../tools/src/tp_preemption_check.h)与[主机入口](../../tools/src/tp_check.cpp)，C++ | 18 项直接检查逐池试算，4 项通过正式连续调度入口注入 TP4 主机回执。模拟加载上限刻意缩小到 4 页或 1 页，后续控制和执行回执走逐卡编解码。覆盖共享页下的 FCFS 和优先级、末卡仍占用、无解后区分单请求超限与会话故障 |
| [报告检查](../../test/distributed/run_tp_preemption.py)，Python，及[后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | `--tp-preemption-only --fixtures-only` 核对 28 份合成报告，`--tp-preemption-only --build <已有产物目录>` 单独运行 22 个主机用例。真实设备的回收顺序和重算输出仍需另验 |

当前常驻路径的最小合法计算只追加一个位置，单次新增量至多一页。跨池不同缺口和多项名单由独立主机输入覆盖。异构页表、分层缓存回载或外部锁定页接入时，须提供各自的池上限、最小需求和可回收证据。无解后的原因分类见 [TP-04L21n](../../project/TODO.md#tp-04l21n)。

<a id="kv-progress-check"></a>

### 7.23 抢占无解后的单步诊断

[运行中请求全部缺页](QWEN35_PROCESS_MIGRATION.md#kv-progress)时，先检查归还和抢占能否恢复计算。试算无解后，只有已经确认的单请求增长超限才触发该请求的错误收尾。例中每页 128 个位置，每卡限制最紧的池共 4 页。

| 已计算位置 | 本池实际占用 | 下一位置的判断 |
| ---: | ---: | --- |
| 384 | 3 页 | 第 4 页可用，仍能继续 |
| 384 | 4 页 | 单独执行只需 4 页，当前被其他请求占用，不能报超限 |
| 511 | 4 页 | 可使用独占尾页的最后一个位置 |
| 512 | 4 页 | 若已产生输出且还要下一步，需第 5 页。即使只保留本请求也无法继续 |

| 模块与技术 | 职责 |
| --- | --- |
| [常驻页池](../../include/distributed/generation_budget.h)与[调度器](../../src/distributed/generation_round.cpp)，C++ | 按卡核对下一输入位置和物理占用，先检查全部请求的已确认进度。账目矛盾、进度不可信和缺失回执走故障处理。若仅暂时不足又没有可等待的归还来源，保留分配并报告无进展，不反复空转 |
| [常驻服务](../../tools/src/tp_generate.cpp)，C++ | 已经产生输出的请求增长超限时以 ERROR 收尾，归还确认后保留已交付步骤和准入事实，其他排队请求可继续。回收失败时沿用故障隔离。只有首次输入超限才走现有的入队前容量拒绝路径 |
| [会话适配](../../tools/weaveinfer/qwen3_process_session.py)，Python | 核对请求、步骤、停止条件及已确认的单池上限。普通自回归第一个无法追加的位置应满足输入数加已采样数等于容量加一。证据矛盾时隔离，不发布输入超限提示 |
| [同步生成](../../src/distributed/process_generation.cpp)，C++ | 初次准入仅检查完整输入。后续每步先按加载上限检查下一输入位置，再试算动态余量和 MTP 增量。普通 TP 取各卡共同上限，EP 看本代归属卡。即使关闭前缀缓存也不下发超限计算。已交付的 Token 保留，出错请求确认归还后允许会话复用 |
| [主机检查器](../../tools/src/tp_preemption_check.h)，C++ | `--kv-progress-only --build <已有产物目录>` 检查 8 项单步诊断及 3 项同步生成边界。模拟 TP4 最小池仅 1 页，输入 127 个位置后可再写入 1 个位置，第三次采样所需输入超限。覆盖关闭缓存、仅报告立即可用页和同时报告安全余量。小容量加载回执由检查器注入 |
| [模拟协调器](../../test/distributed/qwen35_entry_fixture.py)和[会话检查](../../test/distributed/run_kv_progress.py)，Python，及[后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash | `--kv-progress-only --fixtures-only` 覆盖 TP1、TP4、流式部分输出和错误证据。只验证接收方，不能据此推断实际设备允许超出模型上下文 |

模型上下文限制仍独立生效。生产配置若已确保整个可用上下文都能常驻，正常输入不会触发本节的单步超限。

<a id="tp-model-features"></a>

### 7.24 加载时确认各卡能力

同一轮普通 TP 计算只能使用本次加载后各卡都支持的能力。协调器沿用加载应答，按 Rank 保留原始列表，按 Rank 0 的顺序计算交集。响应到达的先后顺序不影响结果。启动后不为能力确认补发逐轮查询。

| 模块与技术 | 运行边界 |
| --- | --- |
| [模型执行器](../../src/distributed/qwen35_executor.cpp)与 [GPU Worker](../../src/distributed/executor_worker.cpp)，C++ | Qwen3.5 稠密文本执行器上报文本、贪心、分块和抢占归还。按配置追加显存前缀、主机前缀。公共采样模块根据本卡在采样组中的职责及工作区是否就绪追加采样能力。非根卡接收广播，只有采样卡执行最终抽样 |
| [二进制编解码](../../src/distributed/executor_protocol.h)，C++ | 加载回执的分片、容量和分块约束之后追加 CAP1。用小端 uint32 编码数量和每个名字的字节长度。每卡 1 至 64 个不同名称，每个 1 至 64 字节，小写字母开头，后续允许小写字母、数字和下划线。帧总长仍受 1 MiB 限制。低层可解析省略该段的旧帧 |
| [整组核对](../../src/distributed/weight_validation.cpp)与[公共生成会话](../../src/distributed/process_generation.cpp)，C++ | 稠密公共加载要求所有卡报告基础能力，有分块限制时检查分块能力，多槽检查抢占归还。前缀开关与指令一致，主机前缀要求全组一致。缺报或矛盾时定位 Rank 和设备，沿用加载失败卸载或隔离流程。仅正温度请求需要随机采样，缺少时在入队或执行前单独拒绝。卸载后清除能力 |
| [协调器](../../tools/src/tp_generate.cpp)，C++ 与[会话适配](../../tools/weaveinfer/qwen3_process_session.py)，Python | 单次和常驻报告携带 model_features，含 ranks 和 common。Python 核对每卡配置、交集和卸载前后快照。未请求主机缓存且旧版会话始终省略该段时仍可连接。兼容模型的专有协议保持独立 |
| [兼容执行器](../../src/distributed/qwen3_executor.cpp)、[Worker](../../tools/src/tp_worker.cpp) 与[进程组](../../src/distributed/process_group.cpp)，C++ | Qwen3 和 Qwen2 MoE 普通生成在启动时约定加载回执追加 CAP1。每卡报告文本、单请求及主机端分数，按实际模型和开关追加请求身份、设备采样、MoE、单请求 Decode 图和前缀缓存。各卡集合须一致，名称可乱序。专用专家组和独立权重检查沿用各自原有回执 |
| [兼容入口](../../tools/weaveinfer/qwen3_process_chat.py)和[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)，Python | 按本地配置核对模型类型与卡数，检查根卡顺序和卸载前后逐卡快照。允许旧协调器从始至终省略报告，拒绝显式空值和中途丢失。用[模拟会话](../../test/distributed/test_qwen3_session.py)检查两种模型、错误模型、错卡和卸载丢失 |
| [文本请求准备](../../tools/weaveinfer/qwen3_process_chat.py)，Python | 在调用模板或分词器前检查输入，避免模板忽略图片后仍产生正常文本。HTTP 已在消息校验时拒绝非文本输入。新增模型能力须在对应请求入口明确检查，未知可选名称不会自动开放新输入形式 |

当稠密 Qwen3 全组报告 `request_identity` 且使用主机采样时，[C++ 协调器](../../src/distributed/qwen3_generation.cpp)通过公共计算行传递请求 UUID、资源代次、计算区间和生成步。首帧另带容量及提示词，Decode 仅追加上一步选中的 Token。[Worker 适配器](../../src/distributed/qwen3_compat.h)在模型执行前核对本地进度，回载取消后保留身份直至收尾。公共结束帧传递已经裁决的原因，迟到的错误代次不得释放当前资源。无活动请求时允许重复确认最近一次相同的带身份收尾。旧指令与新指令不能在同一活动请求上混用。PD 和无状态诊断保留原路径。

[后台入口](../../test/distributed/launch_qwen35_process.sh)使用 Bash。用 `--model-features-only --fixtures-only` 运行 [Python 检查](../../test/distributed/run_model_features.py)，分别检查 20 个会话场景和 7 个文本入口场景。使用 `--model-features-only --build <已有产物目录>` 运行 [C++ 主机检查](../../test/distributed/qwen35_validation.cpp)，其中 20 例检查分片、能力帧、磁盘依赖、交集和回滚，2 例检查拒绝及继续准入。设备验收沿用 [C++ 多卡执行](../../test/distributed/qwen35_group_check.cpp)和 [Python 主机缓存回载](../../test/distributed/run_host_prefix.py)，分别核对前缀关闭和主机缓存启用时的真实应答。

<a id="compat-release-evidence"></a>

#### Qwen3 与 Qwen2 MoE 兼容入口的逐卡归还证据

[C++ 协调器](../../tools/src/tp_generate.cpp)在生成结束和卸载后分别返回逐卡占用。每条记录对应启动列表中同一位置的 Worker，表示本次请求已解除占用。其他请求及仍由前缀缓存持有的资源可以继续使用，无需追加全组查询。

- [Python 单次入口](../../tools/weaveinfer/qwen3_process_chat.py)按启动设备顺序核对 Rank、设备号和唯一 PID。生成与卸载两份记录须各自齐全，活动标记为假，Token 数、容量和显存字节数为零。兼容协议将字节数编码为双精度数，仅该字段兼容浮点零。任一证据异常都不能交付成功结果。
- [Python 常驻客户端](../../tools/weaveinfer/qwen3_process_session.py)沿用相同的类型与占用检查。生成回执绑定就绪时的成员。旧协议卸载帧可省略成员列表，若返回则必须与就绪时一致。发现矛盾后关闭会话并回收模拟或原生子进程。
- [单次入口回归](../../test/distributed/run_qwen35_tp_generate.py)用 Bash 后台选项 `--tp-generate-only --fixtures-only` 启动 [Python 模拟进程](../../test/distributed/qwen35_entry_fixture.py)。[常驻会话回归](../../test/distributed/test_qwen3_session.py)使用本地套接字检查错误回执及进程回收。验收范围见 [TP-04Q11h](../../project/TODO.md#tp-04q11h) 和 [TP-04Q11i](../../project/TODO.md#tp-04q11i)。C++ 执行与设备资源释放另行实测。

<a id="compat-device-sampling"></a>

#### Qwen3 与 Qwen2 MoE 普通 TP 的设备采样

本次加载启用能力报告且有效词表不超过 250000 时，各卡分配工作区后一起报告 `request_identity`、`gpu_sampling` 和 `random_sampling`。缺项、各卡不一致或分配失败均中止加载。主机分数能力仍供旧协议使用。未协商设备采样的旧组、超出当前设备词表上限的模型和借用已加载组的调用仍走原主机路径。

| 模块及实现 | 当前职责 |
| --- | --- |
| [生成协调器](../../src/distributed/qwen3_generation.cpp)与[兼容协议](../../src/distributed/qwen3_request_protocol.h)，C++ | 按加载结果选择整组采样位置。设备首帧带提示词、容量和固定采样参数。后续只传公共执行行。校验请求身份、代次、步号及各卡 KV 进度，按启动页长计页，不占混合注意力状态槽。仅根卡上报结果，显式诊断才附带分数 |
| [Worker](../../tools/src/tp_worker.cpp)与[采样适配](../../src/distributed/compat_sampling.h)，C++ | Qwen3 稠密使用注册的执行器，Qwen2 MoE 普通 TP 使用原有专家前向。两者在本卡复用词表汇总、采样和结果广播。每次请求独立维护随机流及已接受历史。回载取消也要按原身份收尾，解除图引用后才能释放固定缓冲区 |
| [词表汇总](../../src/distributed/vocabulary_logits.h)、[采样](../../src/distributed/executor_sampling.cu)与[嵌入](../../src/distributed/qwen3_layer.cu)，C++、CUDA C++、NCCL | C++ 按实际分片组织 NCCL 汇总及结果广播。CUDA C++ 在 Rank 0 执行重复惩罚、贪心或随机采样。每卡回读单个 ID 供校验和历史登记，Eager 与 Graph 的下一次嵌入直接读取本卡 FP32 槽。此路径仍逐步同步确认，不含提前提交或多请求混排 |
| [服务核对](../../tools/weaveinfer/qwen3_process_chat.py)与回归，Python | 模拟会话核对模型族、能力缺失及卸载快照。[Qwen3 常驻](../../test/distributed/run_qwen3_session.py)和 [Qwen2 MoE 候选版](../../test/distributed/run_qwen2_moe_compat.py)在支持范围内同时核对加载能力和每个成功请求的 `gpu_sampling_steps`。该值仅在收到并核验整组设备应答后增加，仍须验证实际输出和取消后的复用 |

Qwen3 兼容入口的 C++ 协调器分别报告空输入、零生成长度和超出上下文。前两项拒绝时须无执行步、无活动缓存，原组仍可接单。[Python 常驻测试](../../test/distributed/run_qwen3_session.py)按各卡实际页长构造跨页请求，对照冷启动、命中后重算末位置和取消后流式复用。固定种子的生成序列与单卡强制回放的分数分开核对。[Decode 测试](../../test/distributed/run_qwen3_decode.py)使用固定输入步骤，单独记录有限值超差、形状异常和非有限值。分层回载取消使用[独立观测进程](../../test/distributed/run_hicache_cancel.py)，Python 从 Makefiles 或 Ninja 提取构建参数，仅替换观测进程的 C++ 分页对象。正式 Worker 及其依赖保留原样。

**Qwen3 兼容入口的初始化与应答检查**。C++ [执行器](../../src/distributed/qwen3_executor.cpp)在恢复前检查请求容量、物理页和输入词表，避免把非法输入归为全组恢复失败。初始查询可以尚未建池，首次有效前向后逐卡确认页长和容量。请求级错误说明错误归属，旧协议仍按通信约定结束失败组。

[Python 前缀回归](../../test/distributed/run_qwen3_prefix_cache.py)的 `--check-order` 仅在独立结果目录按原 Ninja 参数编译观测 Worker，正式二进制保持不变。它在首批前后走执行器原接口，验证非法指令不推进状态。[C++ 检查入口](../../tools/src/tp_decode_check.cpp)从活动组尝试生成并核对原请求，另起一组检查首个回调之后的过期应答。只修改测试进程的回复序号，设备计算、NCCL 和协调器沿用原路径。

<a id="qwen3-resident-batch"></a>

#### Qwen3 稠密常驻多请求

[协调进程](../../tools/src/tp_generate.cpp)在显式指定 `--model-type qwen3 --devices 0,1 --max-batch 2` 时使用公共调度和批次协议。单卡相应指定 `--devices 0`。[Python 会话](../../tools/weaveinfer/qwen3_process_session.py)通过 `qwen3_batch=True` 选择该路径，按设备数、模型身份、逐卡能力和预热结果核对启动应答。原有单活动请求入口保留，服务默认选择不变。

| 模块及实现 | 运行约束 |
| --- | --- |
| [Worker](../../src/distributed/executor_worker.cpp)和[稠密适配器](../../src/distributed/qwen3_batch_executor.cpp)、[公共批次执行器](../../src/distributed/compat_batch_executor.cpp)，C++ | 各卡预读本地分片，借用本卡归约器。以最大分块预热，按本卡预算扩展页池。请求按 UUID、代次和上下文绑定，整批先核对区间、步号和增量页。抢占按提交点归还，新代次重算已接受历史。解除引用后验证页数，重复回收返回原回执 |
| [页表](../../src/distributed/qwen3_paged_cache.cuh)与[层执行](../../src/distributed/qwen3_layer.cu)，C++、CUDA C++ | 每请求各层独立持有 K/V 页引用。允许分块 Prefill 与 Decode 混排，当前按行调用 Eager 前向，逐行同步后复用工作区。中间块只追加 KV。需要采样的行紧凑写入设备端 FP32 分片，交公共 Worker 汇总和采样，下一步从本卡结果槽读取 Token |
| [后台入口](../../test/distributed/launch_qwen35_process.sh)与[回归](../../test/distributed/run_qwen3_batch.py)，Bash、Python | `--qwen3-batch-only --fixtures-only` 只检查会话和模拟协调器。实机用同一套件指定构建目录、模型目录和架构，分别核对 TP1 三请求生成及 TP2 跨页混排，逐请求比较单独与并发运行的输出和调度证据 |

当前显式路径限普通 TP、常驻 FP16、Eager、每页 128 个 Token、单请求最多 2048 个位置、词表不超过 250000、并发上限 16。实际额度取决于启动规划。未开放前缀复用、权重卸载、PD、MTP 或图回放。调度器可同时持有多个请求，尚未融合多行 GPU 前向，吞吐收益待测。验收范围见 [TP-04B18b～d](../../project/TODO.md#tp-04b18b)。

<a id="compat-resident-tp"></a>

#### Qwen2 MoE 常驻普通 TP 与两种兼容模型的加载核对

[协调进程](../../tools/src/tp_generate.cpp)通过 `--model-type qwen2_moe` 和显式设备列表选择普通 TP 批次模式。[Python 会话](../../tools/weaveinfer/qwen3_process_session.py)对应 `qwen2_moe_batch=True`，启动前须匹配本地模型配置。两个批次开关均默认关闭。既有 Qwen2 MoE 专家并行、前缀和图回放仍使用原入口。此处沿用[稠密常驻路径](#qwen3-resident-batch)的 FP16、Eager、并发、页长和上下文限制。

| 模块及技术 | 职责和边界 |
| --- | --- |
| [Qwen2 MoE 适配器](../../src/distributed/qwen2_moe_batch_executor.cpp)、[Qwen3 稠密适配器](../../src/distributed/qwen3_batch_executor.cpp)，C++ | 两套模型分别核对架构和本卡切片，各自声明执行能力及回执池。专家路径要求路由专家和共享专家均有本卡通道，拒绝 EP 分片。稠密路径拒绝读取器自动识别的专家模型 |
| [公共执行和回收](../../src/distributed/compat_batch_executor.cpp)，C++ | 共享调度行核对、页表、工作区预算、设备结果交付与代次回收。保留原普通 TP 的权重文件读取器和层接口。每卡常驻临时额度由启动预算扣除权重、K/V 池和常驻分数区后确定，按实际预热峰值限制扩容 |
| [层执行](../../src/distributed/qwen3_layer.cu)，CUDA C++、NCCL | 普通 TP 使用既有模型各自的前向分支。Qwen2 MoE 使用专家路由、共享专家和中间通道归约。跨请求按计划行序复用工作区，各行拥有独立的 KV 历史。旧入口的工作区上限不变 |
| [全组加载确认](../../src/distributed/weight_validation.cpp)，C++ | 两类模型均由协调器按原始 TP 规模和 Rank 重读权重索引，检查源名、行列范围和顺序，核对词表、逐层 K/V 容量及必要能力。完整组校验失败时发起卸载。部分卡容量不足仍须先检查其他卡的回执 |
| [后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash、[Python 组批回归](../../test/distributed/run_qwen2_moe_batch.py)、[C++ 加载契约](../../test/distributed/compat_batch_check.cpp) | 选择 `--qwen3-batch-only` 或 `--qwen2-moe-batch-only`。追加 `--fixtures-only` 仅验证 Python 会话。只给 `--build` 时使用预先构建的 `weaveinfer_compat_batch_check` 核对 TP2 分片与卸载。追加 `--model` 和 `--architecture` 后用真实模型检查 TP1 三请求 Decode 与 TP2 跨页混排 |

验收拆为 [Qwen3 加载](../../project/TODO.md#tp-04b18e)、[Qwen2 MoE 会话](../../project/TODO.md#tp-04b19d)、[专家分片加载](../../project/TODO.md#tp-04b19e)、[TP1](../../project/TODO.md#tp-04b19f) 和 [TP2](../../project/TODO.md#tp-04b19g)。两套模拟会话均不读取 C++ 权重索引，也不证明真实生成和回收。

<a id="compat-service-batch"></a>

#### 兼容模型的服务入口与重建

普通进程 TP 在现有服务命令上追加 `--tp-backend process --tp 2 --tp-compat-batch --max-batch 2` 即可选择常驻组批。独立 HTTP 入口使用 `--devices 0,1 --tp-compat-batch --max-batch 2`。两者都按模型目录识别稠密 Qwen3 和 Qwen2 MoE。开关默认关闭，原有线程、单请求及自动选择专家并行的行为保持不变。

- Python [并行配置](../../tools/weaveinfer/parallel_config.py)仅在显式组批且未指定专家组时选择普通 TP。显式 EP、线程模式、P/D、前缀或分层缓存、非默认读线程、权重卸载、Graph、MTP 和自定义规约均不适用于这条路径。
- Python [模型工厂](../../tools/weaveinfer/process_tp.py)和[独立 HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)将选定架构、并发、每轮预算及准入配置交给常驻会话。普通副本由[监督器](../../tools/weaveinfer/process_dp.py)沿用首次启动的配置和设备映射，重新校验新组身份及能力后再接单。
- C++ 协调器负责组批、请求状态和 Worker 重建。C++ 与 CUDA C++ 执行器负责权重、前向、设备采样及资源归还。原生范围和限制沿用[兼容模型普通 TP](#compat-resident-tp)。
- Python [稠密](../../test/distributed/run_qwen3_batch.py)和[专家](../../test/distributed/run_qwen2_moe_batch.py)套件各增加 9 项入口回归。通过真实进程间通信模拟协调器断开、回收、设备检查、替换和并发结果反序返回。测试在监听前直接向服务持有的模型提交请求，未走网络或真实 GPU。分项见 [TP-04B18f](../../project/TODO.md#tp-04b18f) 和 [TP-04B19h](../../project/TODO.md#tp-04b19h)。

<a id="tp-control-retry"></a>

### 7.25 归还和按卡查询的有界重试

[进程组](../../include/distributed/process_group.h)提供异步指定卡查询，原同步入口仍可用。通信线程按连接完成本次事务，调用者只收到一次结果或异常。正常推理无需增加状态查询。重试仅对公共协议的普通归还和只读查询开放。每个操作可分别通过 C++ 启动配置 `releaseRetry`、`queryRetry` 指定间隔和补发次数，二者均为零时沿用原帧。总时限取本组 `operationTimeoutMs`，由首次发送起算。启用时总时限须短于 60 秒回收记录保留期，最后一次补发必须早于总截止时刻。设计中的 10 秒间隔、两次补发和 30 秒总时限仅用于评估。

| 模块与技术 | 行为和边界 |
| --- | --- |
| [重试参数](../../include/distributed/control_retry.h)和[通信线程](../../src/distributed/process_group.cpp)，C++、非阻塞 Unix 流套接字 | 已确认的连接停止参与本次收发，继续监视进程退出。每次补发使用更大的指令序号，保留各卡读到的半帧。已到总时限、断连、帧损坏或进程退出时交给原故障路径，禁止恢复未确认资源额度 |
| [回执记录](../../src/distributed/control_replay.h)和 [Worker 入口](../../tools/src/tp_worker.cpp)，C++ | 同一会话下的首发与幂等补发都携带 RTY1、首次非零序号和原始控制体。最后一次机会可用于[归还记录核实](#release-recovery-query)。重复帧须逐字节匹配。Worker 只执行一次，重取时返回原始回执，保留当时的共享引用和页数。下一事务到达同一连接后可以清除短期帧副本。模型内按代次保留的归还记录独立于该副本 |
| [控制接收](../../src/distributed/process_protocol.h)和[进程组](../../src/distributed/process_group.cpp)，C++ | 任一次有效确认均可完成本卡操作。对其他已发送序号保留记录，无需在成功路径等齐重发应答。在后续单卡、整组或关闭操作中只消费同卡、同会话、已登记序号且内容一致的迟到副本。冲突或未知应答仍触发隔离。连接按序传输，后续事务的应答到达后可撤销之前的记录 |
| [后台入口](../../test/distributed/launch_qwen35_process.sh)，Bash 和[报告核对](../../test/distributed/run_control_retry.py)，Python | `--control-retry-only --fixtures-only` 独立检查 20 份模拟报告。缺失参与卡、额外发送、查询广播、错过时限或执行失败均不得判为成功 |
| [主机连接检查](../../test/distributed/control_retry_check.cpp)，C++ | `--control-retry-only --build <已有产物目录>` 调用已构建的 `weaveinfer_control_retry_check`，16 例用四对 Unix 套接字覆盖丢失、先后顺序、截断到半帧再续读、断连及超时。其中一例按候选时限实际等待。另 11 例核对策略、只允许两种操作及拒绝冲突重放，3 例核对在途归还、错代和历史冲突 |
| [稠密多卡检查](../../test/distributed/qwen35_group_check.cpp)，C++ 与真实 GPU Worker | 对 TP2、TP4 显式使用候选配置，核对查询、未命中、归还和继续计算。正常回执成功不能证明丢失应答时的设备行为 |

[进行中反馈与最终回执](#tp-release-progress)由同一连接跟踪。同副本可在[归还期间交错下发独立计算](#tp-release-batch)。仅在原会话仍有效时允许按卡核实归还记录。重试不适用于加载、创建、批次计算、抢占释放、清缓存或卸载。尚未改变服务默认配置。

<a id="tp-release-history"></a>

### 7.26 本卡已完成回执的保留与清理

[各卡回执索引](../../src/distributed/release_history.h)由 C++ 实现。每个模型实例独立计时，只有核对设备访问和资源归属成功后才登记。索引键为内部 UUID 和资源代次，值为具体归还凭证、可选抢占边界和本卡单调时刻。索引不持有请求对象、缓存页或设备地址。保留期沿用 [60 秒候选值](../../include/distributed/control_retry.h)，启用补发时与总超时使用同一校验上限。

| 模块与技术 | 职责 |
| --- | --- |
| [Qwen3](../../src/distributed/qwen3_executor.cpp) 和 [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ | 各自核对本卡占用。重复归还借用原回执，不能延长保留期或再次释放。记录缺失时检查活动 UUID 和代次，拒绝陌生或过时的请求。登记失败时隔离本实例，清理线程无权解除隔离 |
| 本卡后台线程，C++ | 空表休眠，有记录时等待最近到期时刻。逐条清理，已有借用时等最后一次归还借用再删除，不耽误后续条目。卸载摘除旧索引，存量借用仍可读，退出唤醒线程。计时和清理不调用 GPU 或跨卡通信 |
| [活动表核销](../../src/distributed/executor_batch.h)与[通信重放](../../src/distributed/control_replay.h)，C++ | 复制回执后即可结束借用。只核销同代且上下文相符的活动项，旧代确认不得覆盖当前空闲量。同一控制事务的补发使用独立保存的响应字节 |
| [主机契约检查](../../test/distributed/release_history_check.cpp)，C++ | `--release-history-only --build <已有产物目录>` 运行 11 例。10 例覆盖空闲清理、读者跨期、重载、编号复用、代次和实例隔离等，另 1 例在 30 秒读取并实测 60 秒保留期 |
| [报告校验](../../test/distributed/run_release_history.py)，Python | `--release-history-only --fixtures-only` 核对 10 份模拟报告的字段、时间及异常判定。没有调用主机计时线程，无法证明设备实际归还 |

主机和设备验收分别见 [TP-04S17](../../project/TODO.md#tp-04s17)。其他架构、未知资源的故障恢复与公共请求对象的销毁分别跟踪。

<a id="tp-request-delivery"></a>

### 7.27 请求对象销毁与终态交付

[公共生成会话](../../include/distributed/process_generation.h)由 C++ 控制线程独占请求记录。执行计划、Worker 回执和下一轮候选都使用值副本。生成和结束回调只在本次调用中借用数据。交付完成指结果或通知已转给服务通信线程，网络对端无需先读完，也无需等待[本卡回执过期](#tp-release-history)。

| 模块与技术 | 移交和故障边界 |
| --- | --- |
| [等待及同步生成](../../src/distributed/process_generation.cpp)，C++ | 排队取消或到期先确认无占用。带回调时即使从未准入也交付一次，抢占后仍保留原输出。直接取消且无回调时由返回值通知。同步生成在结果或异常已独立保存、确认终态后清除原对象，归还异常保留隔离信息 |
| [连续批处理](../../src/distributed/generation_round.cpp)，C++ | 正常收尾及抢占归还期间结束都须核实所有参与卡。已结束的原对象脱离调度集合，留在控制线程唯一的交付位置直到回调返回。回调异常时保留到会话退出，不能再次调度或重复归还。缺卡时仅走异常通知 |
| [消息交接](../../tools/src/tp_generation_queue.h)和[服务通信](../../tools/src/tp_service_io.h)，C++ | 原提交消息保留到响应移交。完整响应进入发送队列后才撤销会话序号、内部 UUID 与取消关联。单项兼容入口保留原响应字段 |
| [主机测试](../../test/distributed/request_delivery_check.cpp)，C++ 与[报告核对](../../test/distributed/run_request_delivery.py)，Python | 用已有产物执行 `--request-delivery-only --build <目录>`。12 例使用双卡内存回执驱动正式调度和收尾，核对回调期间对象存续、完成后能否卸载、取消、超时、输出、异常、缺卡和重复归还次数。另由[抢占回载检查](../../tools/src/tp_check.cpp)核对等待取消先于重载完成 |

真实服务与逐卡延迟验收见 [TP-04S16](../../project/TODO.md#tp-04s16)。

<a id="tp-release-progress"></a>

### 7.28 归还进行中的逐卡反馈

普通归还可以直接完成、返回进行中后再完成，或在任一阶段报错。只有已核对的最终回执能恢复该请求本代的额度。抢占释放仍使用独立计划。对应[协议](../../project/TODO.md#tp-04q9e)和[设备跟踪](../../project/TODO.md#tp-04s22)分开验收。

| 模块与技术 | 处理边界 |
| --- | --- |
| [稠密执行器](../../src/distributed/qwen35_executor.cpp)，C++ 调用 CUDA Runtime | 先匹配本卡已完成的历史。执行流空闲时沿用原归还路径，否则在本线程流记录事件并由原句柄查询。事件就绪后仍须核实设备访问和实际页归属。查询错误保留上下文并隔离 |
| [执行服务](../../src/distributed/executor_worker.cpp)与[本卡活动表](../../src/distributed/executor_batch.h)，C++ | 保存原指令和完成句柄。未完成前保留采样槽和活动项，禁止对该请求继续计算。核对本代上下文凭证后只撤销一次。无效应答和设备错误进入故障路径 |
| [Worker 事件循环](../../tools/src/tp_worker.cpp)和[控制重放](../../src/distributed/control_replay.h)，C++ | 一条连接跟踪一次普通归还，不另起归还线程。没有输入时也继续检查。首次未完成回显原序号和消息体，同一事务在途补发只登记序号。最终回执补入重放记录，归并的所有序号使用同一结果 |
| [控制协议](../../src/distributed/process_protocol.h)和[进程组](../../src/distributed/process_group.cpp)，C++ | 追加 `ReleasePending` 帧，既有编号不变。按原会话、首发序号、连接和完整消息体核对，无补发配置时仍支持进度。每张卡最多一次进度，暂停该卡补发并保存已发送范围。其他卡仍可按时补发。最终结果须来自该连接真正发送过的序号，进度不延长总时限 |
| [主机检查](../../test/distributed/release_progress_check.cpp)，C++ 和[报告核对](../../test/distributed/run_release_progress.py)，Python | `--release-progress-only --build <已有产物目录>` 驱动 4 例完成句柄、11 例双连接和 9 例增量接收检查。`--fixtures-only` 单独检查 26 份模拟报告 |

[C++ 控制线程](../../src/distributed/generation_round.cpp)按[原事务的逐卡事件](../../include/distributed/scheduler_wake.h)核实普通归还。显式配置补发时，首次补发前仅将没有收到反馈的卡标为 `UNKNOWN`，原结束原因与占用保持不变。迟到的在途报告可以转为 `DRAINING`。原序号或已发送的补发序号返回经核验的最终零占用回执后，才允许[本代结清](../../include/distributed/request_lifecycle.h)。组故障会撤销本次核实资格。已确认的卡不重复归还。请求查无记录、进度通知和单卡完成均不能恢复整组额度。

幂等补发使用原指令的回执记录。[异常核实](#release-recovery-query)通过执行器查询本代归还记录。两者都不重新执行回收，不增加正常查询或改变默认重试配置。[C++ 调度检查](../../test/distributed/kv_release_check.cpp)覆盖单卡、多卡、超时和同时下发独立计算时的核实。断连后不向新组查询旧代资源，旧组仍按[故障回收](#idle-group-failure)单独核实。

Worker 进度检查允许处理其他活动请求的普通计算、只读查询和心跳。常驻调度器可在[轮末下发独立计算](#tp-release-batch)并在[确认后逐批追加](#release-stream)，最终归还保留设备同步。端到端交错执行及其收益尚未验证。无新数据时，事件循环在归还进行中以 1 毫秒的轮询超时检查进度。原归还完成后不再轮询。

<a id="release-recovery-query"></a>

#### 归还确认缺失时按卡核实

常驻执行器默认关闭归还重试。显式设置 `--release-retry-limit 2 --release-retry-interval-ms 10000` 可评估[候选参数](QWEN35_PROCESS_MIGRATION.md#ipc-retry-candidates)。两个值须为正整数，次数乘间隔严格小于 30000 毫秒。[Python 服务适配](../../tools/weaveinfer/qwen3_process_session.py)传递参数并核对启动应答，[C++ 协调器](../../tools/src/tp_generate.cpp)独立校验，沿用 30 秒总时限。组重建次数另行配置。

1. [C++ 通信线程](../../src/distributed/process_group.cpp)仅跟踪未确认的参与卡。若连接健康且始终无反馈，上例第 10 秒幂等补发，第 20 秒以最后一次重试机会查询本次归还。仅允许一次重试时只补发。已报告进行中的卡继续等原操作，部分初始化回滚仍用原凭证。
2. [C++ Worker](../../tools/src/tp_worker.cpp)按[原会话和首发序号](../../src/distributed/control_replay.h)匹配带 REL1 标记的只读查询，校验请求 UUID、资源代次和原因。若查询与进行中反馈交错，只订阅原回收句柄的最终回执。
3. [C++ 执行器适配](../../src/distributed/executor_worker.cpp)要求本卡已核销活动记录，并通过统一状态接口读取[本代模型回执](../../src/distributed/release_history.h)。Qwen3.5 稠密、MoE 及兼容执行器各自持有回收历史。回执须与首次结果一致，查询不续期。查无记录、抢占记录或回执冲突都不能解锁额度。断连、超时仍走隔离与故障处理，禁止向新组追认旧组资源。

[常驻入口模拟](../../test/distributed/run_resident_load.py)核对参数和握手。[回执历史](../../test/distributed/release_history_check.cpp)与[连接重试](../../test/distributed/control_retry_check.cpp)分别检查本代查询和协议匹配，需编译后单独运行。设备故障注入与参数定值仍待验证。

<a id="ep-release-owner"></a>

#### Attention DP/EP 的定向归还

每个请求只在一张 Attention 卡上保有上下文。即使归属卡是 Rank 1，该请求的生命周期仍只有一个资源记录。[进程组通信线程](../../src/distributed/process_group.cpp)用 C++ 在原连接上跟踪本代归还，首次补发前和收到在途回执时都交接真实 Rank。[调度线程](../../src/distributed/generation_round.cpp)用 C++ 核对本代归属、请求 UUID 和资源代次，按唯一参与槽更新状态，诊断仍报告真实 Rank。重取和在途都不增加可用页，最后一份零占用回执随原事务交付。其他卡无需回应。抢占释放、只读查询与旧组退出核实仍沿用原规则。

[主机连接检查](../../test/distributed/release_progress_check.cpp)和[调度检查](../../test/distributed/expert_group_check.cpp)使用 C++ 覆盖直接归还、首次补发与迟到进度交错、非零 Rank、错卡、代次不符、重复和过早归还。[Python 入口](../../test/distributed/run_expert_capacity.py)通过 `--expert-capacity-only --build <已有产物目录>` 分别调用两种检查器，`--fixtures-only` 只检查模拟报告。见[协议](../../project/TODO.md#tp-04ab1a)、[调度](../../project/TODO.md#tp-04ab1b)和[判定](../../project/TODO.md#tp-04ab1c)。

<a id="tp-release-inbox"></a>

### 7.29 回收期间接收独立指令

[Worker 控制线程](../../tools/src/tp_worker.cpp)在检查原完成句柄期间调用[进程协议](../../src/distributed/process_group.cpp)的 C++ 增量接收函数。每次读取一段可用数据，复用协调器的定长头、长度上限和短读处理。大于套接字缓冲区的合法帧可以边发送边消费。提前提交批次的窥读逻辑仍只查看完整帧。

- 下一帧先收齐时，按原会话、序号和在途保护规则分发，后续继续检查归还。
- 归还先完成时，立即发送原确认。尚未读入字节则返回空闲接收，已读入部分字节则保留原进度直到收齐，不再访问回收句柄。
- 消息损坏、断连或设备检查失败时进入故障处理，不把半帧交给执行器。

[C++ 主机测试](../../test/distributed/release_progress_check.cpp)用 4 KiB 请求发送缓冲和 1 MiB 消息体施加压力，另以只读查询在三个位置截断并检查后续心跳。[Python 报告校验](../../test/distributed/run_release_progress.py)分别核对收包长度、原任务完成标志、检查次数及故障。详见[主机用例](../../project/TODO.md#tp-04s22a)和[模拟报告](../../project/TODO.md#tp-04s22b)。

<a id="tp-release-batch"></a>

### 7.30 归还 A 时推进独立批次

[收尾期间独立执行](QWEN35_PROCESS_MIGRATION.md#nonblocking-cleanup)覆盖常驻生成在轮间或轮末的一次普通归还和一批已准入的续算。仍由原有三个协调线程和各卡控制线程执行，不改变消息格式。验收分为[主机交错](../../project/TODO.md#tp-04s1a)、[报告判定](../../project/TODO.md#tp-04s1b)及[实际 GPU 执行](../../project/TODO.md#tp-04s1)。

| 模块与技术 | 职责及边界 |
| --- | --- |
| [调度控制](../../src/distributed/generation_round.cpp)，C++ | 正常结束、取消或超时时，当活动项占用已确认，且等待队列为空或缺少新请求准入所需的名额、状态槽或安全页时，按原续算顺序重算一轮。占用包括 A 的页、状态槽和并发名额，只下发其他活动项。分块、Token 及页预算沿用原约束。未取得合法分块、诊断和其他不满足条件的场景沿用单独归还 |
| [常驻后端](../../src/distributed/process_generation.cpp)与[进程组](../../src/distributed/process_group.cpp)，C++ | 各卡分别在核对归还进行中或最终确认后接收同一有序批次。批次序号越过所有可能的归还补发，仅尚未反馈的卡可以补发归还。归还仍在途时沿用原截止时间，归还确认后按[当前批次的首次下发时间](#release-stream)限制等待，每批只发送一次。错误时隔离，未确认资源不得复用 |
| [两项结果的交接](../../include/distributed/release_window.h)，C++ | 一项收齐必要回执即可通知调度器，计算先完成可交付 B 的有效 Token，归还先完成可交付 A 的终态。后到的错误不重复结束已交付的请求。两项均经核对后按各卡最后完成的操作重建空闲页下限 |
| [主机用例](../../test/distributed/release_batch_check.cpp)，C++ 与[证据校验](../../test/distributed/run_release_batch.py)，Python | 后台入口 `--release-batch-only --build <已有产物目录>`。用模拟 Worker 和真实套接字验证实际调度与输出，`--fixtures-only` 单独运行合成报告检查 |

每次调度调用至多在收尾处开启一个归还与计算交错的窗口。轮间先收到取消或超时并完成独立续算时，本次直接返回，禁止再按相同预算下发普通批次。等待期间可处理服务消息、到期及取消，不在独立批次上叠加提前提交。有空槽且已有排队项时保留正常准入流程。同一窗口内[连续多批推进](#release-stream)已接入，实际设备重叠仍需核对。

[请求记录](../../include/distributed/process_generation.h)在 C++ 调度器内单独保存各卡确认的实际占页位置。初始化恢复后按恢复长度登记，整批校验通过后即使输出因取消作废也按实际计算位置更新。被撤销且未执行的行不增加占用。抢占归还确认后清零。多个终止项同时存在时均保留占用，续算跳过全部终止项。详见[主机用例](../../project/TODO.md#tp-04s1c)与[报告检查](../../project/TODO.md#tp-04s1d)。

<a id="http-cancellation"></a>

### 7.31 按单次提交取消 HTTP 请求

对应[目标定位及响应](QWEN35_PROCESS_MIGRATION.md#cancel-interface-details)。范围为单个服务实例，保留原聊天和取消路径。

| 模块与技术 | 职责及验证边界 |
| --- | --- |
| [HTTP 入口](../../tools/weaveinfer/qwen3_process_server.py)，Python | 服务端生成 UUID。提交时若需要立即拿到标识，可在 HTTP/1.1 上发送 `X-Request-Receipt: 1`。服务接收后发送 102 中间回执，包含 `X-Request-ID`、`X-Submission-ID`。最终 JSON 或 SSE 响应头也携带这两个字段。客户端或代理不支持 1xx 时省略该选项，断连仍按本次请求处理 |
| [取消定位](../../tools/weaveinfer/qwen3_process_server.py)，Python 和标准库 SQLite | DELETE 路径携带外部 ID，可用 `X-Submission-ID` 指明本次提交。按完成顺序保留最近 4096 对标识，不保存请求内容。单实例临时索引为每个已结束的外部 ID 记录是否复用，随实例关闭释放。索引失效时旧式查询返回 503，精确查询仍可用。查找与受理在同一条件锁内完成 |
| [并发会话](../../tools/weaveinfer/tp_session_io.py)，Python 与[服务命令接收](../../tools/src/tp_service_io.h)，C++ | 普通 TP 通过原序号与 UUID 通知取消。已转发的提交等原生回执后再收尾，重复取消不重复通知。未转发的旧队列项由入口直接撤销。普通 DP 交接见[下一节](#dp-identity)，旧协议的跨进程身份另行核对 |
| [HTTP 取消回归](../../test/distributed/run_http_cancellation.py)，Python | 后台使用 `--http-cancellation-only --fixtures-only`，验证真实套接字和模拟执行端。见[本机检查](../../project/TODO.md#tp-04s3f)及[旧入口兼容](../../project/TODO.md#tp-04s3g)。多卡延迟清理另按[异步受理](../../project/TODO.md#tp-04s3b)验收 |

<a id="dp-identity"></a>

### 7.32 普通 DP 预约与请求身份

[普通 DP](../dp/README.md) 的三种策略沿用同一提交标识，避免负载预约和延迟分词改变请求归属。

- [Python 入口](../../tools/weaveinfer/qwen3_process_server.py)在副本选择前交接本次 UUID。直接调用[副本池](../../tools/weaveinfer/process_dp.py)时由预约入口在选卡前分配。池内调度序号、各副本的协议序号均与 UUID 独立。重复活动 UUID 不推进轮转游标。同一预约只允许一个调用者消费。
- [Python TP 适配](../../tools/weaveinfer/process_tp.py)把预约标识传给普通生成和流式生成。[并发会话](../../tools/weaveinfer/tp_session_io.py)把同一标识交给 [C++ 协调器](../../tools/src/tp_service_io.h)，取消按会话序号与 UUID 一起匹配。旧版不支持复用协议的会话仍按原数据报路径执行。
- [Python 模拟协调进程](../../test/distributed/test_qwen3_session.py)记录真实套接字中的生成与取消请求。使用 `--dp-identity-only --fixtures-only` 运行[身份回归](../../project/TODO.md#tp-04ta)，[空闲副本和旧入口](../../project/TODO.md#tp-04tb)另测。未更改 GPU 前向或采样。

<a id="moe-round-identity"></a>

#### Qwen2 MoE 联合轮次的请求身份

[Python 入口](../../tools/weaveinfer/qwen3_process_server.py)把本次提交的 UUID 交给 [Attention DP/EP 会话](../../tools/weaveinfer/qwen_moe_process_session.py)。直接调用时由会话分配。活动槽和排队请求共同去重，取消仍在轮次边界执行。卡号用于定位本卡 KV，轮次序号用于关联通信，同一卡先后处理的请求各有自己的 UUID。

1. [C++ 协调器](../../tools/src/moe_generate.cpp)通过 `round_request_identity=1` 声明支持。Begin 绑定，Decode、End 必须沿用原标识。带标识请求不能与无标识的活动动作混排。同轮重复标识在下发前拒绝。
2. [C++ 进程组](../../src/distributed/process_group.cpp)使用动作高位标记附加的 16 字节 UUID。[Worker](../../tools/src/tp_worker.cpp)解码后由 [CUDA C++ 层执行器](../../src/distributed/qwen3_layer.cu)在本卡主机侧校验，收尾同步并归还页后清除绑定。原有 Eager、图回放和专家通信顺序保持不变。
3. Worker 应答携带相同 UUID，包含无分数的 End。协调器校验所有卡后再交付设备采样结果或执行兼容主机采样，Python 再按卡核对整轮身份，错配时隔离进程组，禁止交付该轮 Token 或确认回收。
4. 未声明能力的旧协调器保留原帧，UUID 仅在 Python 侧保留。P/D 传输键继续独立使用。兼容协议不提供端到端身份确认。

[Python 回归](../../test/distributed/test_moe_request_identity.py)覆盖取消、复用、重复、非法标识、错位回执和旧帧。[C++ 主机检查](../../test/distributed/compat_batch_check.cpp)由 `--qwen2-moe-batch-only` 的构建目录模式调度，另有 5 个 EP 槽绑定用例。主机检查、模拟轮次与实际设备执行分开验收，见 [TP-04Tc](../../project/TODO.md#tp-04tc)～[TP-04Te](../../project/TODO.md#tp-04te)。

<a id="moe-round-sampling"></a>

#### Qwen2 MoE 联合轮次的本卡采样

此处对应 Attention DP/EP，单个请求的 Attention 为 TP1。专家层继续使用原 NCCL 组，采样仅使用请求所属卡的完整词表。普通 TP 使用[分片汇总与结果广播](#compat-device-sampling)。

| 模块与语言 | 职责和边界 |
| --- | --- |
| [服务会话](../../tools/weaveinfer/qwen_moe_process_session.py)，Python | 依据就绪能力传递请求身份及从 1 开始的生成步。首步带提示词和固定参数。普通续算不携带主机 Token，教师强制诊断显式提供输入。先检查整轮回执、采样步和输出，再交付各卡结果 |
| [协调器](../../tools/src/moe_generate.cpp)、[进程组](../../src/distributed/process_group.cpp)及[轮次协议](../../src/distributed/moe_round_protocol.h)，C++ | 各 Worker 在模型加载时确认完整词表宽度，宽度不一致或采样区分配失败则启动失败。有效词表不超过 250000 时发布设备能力。宽度超过此上限但仍能装入带 UUID 的兼容帧时明确报告主机参考路径。旧会话和 P/D 保留原输入及主机分数协议 |
| [Worker](../../tools/src/tp_worker.cpp)及[本卡采样适配器](../../src/distributed/moe_round_sampling.h)，C++ | 每卡独立管理结果槽与排序区，计入本卡 512 MiB 工作区。保留原 EP 的 32 位 MT19937 抽样序列，重复惩罚仅使用本请求输出。检查请求身份、生成步和分数引用归还。End 同步回收后清除历史并撤销结果槽的读取资格 |
| [前向](../../src/distributed/qwen3_layer.cu)与[公共采样](../../src/distributed/executor_sampling.cu)，CUDA C++ | 前向交付本卡 FP32 词表行，采样在图外执行。Eager 直接读取本卡结果槽，图回放前在设备上转换到固定输入。正常生成仅回传选中的 ID 和控制字段，诊断才读回原始分数。当前按轮确认，未启用跨轮提前提交 |

[会话模拟](../../test/distributed/test_moe_round_sampling.py)和[协议主机检查](../../test/distributed/compat_batch_check.cpp)分别覆盖会话和二进制帧。[兼容对照](../../test/distributed/run_qwen2_moe_compat.py)核对新旧入口结果，[完整前向回归](../../test/distributed/run_qwen_moe_full.py)核对实际设备步、输入来源和逐步输出。验收范围见 [TP-04O5a](../../project/TODO.md#tp-04o5a) 至 [TP-04O5d](../../project/TODO.md#tp-04o5d)。

<a id="moe-round-state"></a>

#### Qwen2 MoE 联合轮次随结果回报状态

- [C++ Worker](../../tools/src/tp_worker.cpp)完成本卡计算或收尾后，沿用独立查询的编码返回本卡 KV 用量、完整前缀目录、图和通信计数。该操作只读取已有状态。[CUDA C++ 前向](../../src/distributed/qwen3_layer.cu)及 NCCL 通信次序保持不变。
- [C++ 进程组](../../src/distributed/process_group.cpp)在全组加载确认 EPD2 后启用[轮次状态扩展](../../src/distributed/moe_round_protocol.h)。结果与状态共用原会话和指令序号。临时帧包含原结果、可容纳的完整状态、结果长度、状态长度和 EPS1 标记。逐卡校验原结果、状态和实际动作。首次计算须达到提示词末尾，续算须保持容量和起始位置并恰好增加一个位置，空闲和收尾均不得持有活动请求。确认整轮后才更新已知状态。
- 新协调器配 EPD1 Worker 时沿用独立查询。诊断分数和目录合计超过 1 MiB 时，Worker 只附状态长度，协调器按原截止时间补查整组，核对各卡长度和已经收到的状态。最大兼容词表无法留出尾部空间时预先选择查询。截断、状态错位或超时均使本轮失败，禁止重发计算。升级时先更新协调器或同版部署。独立 P/D 调用沿用原协议。
- [C++ 常驻入口](../../tools/src/moe_generate.cpp)使用本轮已确认的状态生成响应，启动、清理和卸载仍显式查询。轮次计时包含状态核验。[Python 会话](../../tools/weaveinfer/qwen_moe_process_session.py)按步记录状态来源，旧响应缺少该字段时不推断来源。该改动减少正常路径的控制查询次数，吞吐和延迟仍待实测。
- [主机协议用例](../../test/distributed/compat_batch_check.cpp)随 `--qwen2-moe-batch-only` 执行。[Python 模拟](../../test/distributed/test_moe_round_sampling.py)与[双版本设备对照](../../test/distributed/run_qwen2_moe_compat.py)分开验收，见 [TP-04O5e](../../project/TODO.md#tp-04o5e) 至 [TP-04O5g](../../project/TODO.md#tp-04o5g)。

<a id="dp-isolation"></a>

### 7.33 普通 DP 协调进程失联与请求隔离

对应[协调进程故障恢复](QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)。普通 DP 保留各自的协调器和 GPU 组，单个连接失效时其余副本继续服务。

- [Python 副本池](../../tools/weaveinfer/process_dp.py)使用一个服务线程观察各会话的连接事件，停服时主动唤醒退出。[会话适配](../../tools/weaveinfer/qwen3_process_session.py)检查组长退出、连接挂断和[唯一读者](../../tools/weaveinfer/tp_session_io.py)的失败状态，检测不消费应答，也不提前回收组长。失联后撤销本地前缀目录和路由资格，等调用者归还执行位后在调度锁外清理进程组。断连和清理完成分别记录。
- [Python 服务](../../tools/weaveinfer/qwen3_process_server.py)向失联副本上结果不明的请求返回 503，已开始的 SSE 流只补中断事件。副本池仅[改派确认未发送的预约](#dp-presubmit)，保留 UUID、时限和取消关系。无独立健康副本时停止接单。故障检测与改派均在入口侧，原生 C++ 调度与 GPU 计算保持原路径。
- 普通 DP 的[Python 副本池](../../tools/weaveinfer/process_dp.py)先排除失联与 Worker 组不可用的副本。轮转和前缀策略优先选空闲副本，负载策略比较所有健康副本。下一次扫描从本轮首个可选副本的下一编号开始，保留评分优先和同分轮转。该逻辑只选择请求归属，副本内的准入和组批仍由 C++ 调度器负责。见[四副本轮转](../../project/TODO.md#tp-04s10d)。
- [Python 故障回归](../../test/distributed/run_dp_isolation.py)使用 `--dp-isolation-only --fixtures-only`，覆盖进程退出、套接字断连、清理、改派和实际客户端输出。见[故障模拟](../../project/TODO.md#tp-04s10a)与[兼容回归](../../project/TODO.md#tp-04s10b)。独立 Worker 故障、原生资源确认及重建验收另列。

<a id="dp-presubmit"></a>

#### 预约副本到登记生成帧前的故障交接

- 轮转和前缀路由在 HTTP 入口接收并分词后才选卡。[Python 副本池](../../tools/weaveinfer/process_dp.py)在预约时根据同一次状态检查决定选卡、等待重建或拒绝。全部副本重建时，新请求返回 503，已接收的请求仍可在原时限内等待，取消或超时后禁止再提交。见[预约时失联模拟](../../project/TODO.md#tp-04at6b)。
- [Python 会话读者](../../tools/weaveinfer/tp_session_io.py)在同一把锁下登记生成请求、标记在途请求和关闭新生成入口。收到隔离事件后立即暂停登记，完成新组校验后才重新开放。[会话适配](../../tools/weaveinfer/qwen3_process_session.py)仅在确认未登记且未尝试写入时给出[允许改派的错误](../../tools/weaveinfer/worker_recovery.py)。开始写入后，即使没有收到 Token，也按原有在途故障规则处理。
- [Python 副本池](../../tools/weaveinfer/process_dp.py)归还执行位，由同一调用者持原预约重新选择健康副本。保留 UUID、DP 编号、等待起点、截止时间和取消信号。所有副本正在重建时允许等待，取消、超时、重建失败或已交付流式内容后不再提交。一次预约只结算一次。C++ 协调器的在途恢复和 GPU 计算路径保持不变。
- [提交边界回归](../../test/distributed/run_dp_presubmit.py)用 `--dp-presubmit-only --fixtures-only` 检查模拟协调器实收帧、客户端输出和预约结算。见 [TP-04AT6a](../../project/TODO.md#tp-04at6a)。原生故障注入仍按 [TP-04AT6](../../project/TODO.md#tp-04at6) 和 [TP-04AT7](../../project/TODO.md#tp-04at7) 验收。

<a id="dp-recovery"></a>

### 7.34 单副本 HTTP 与普通 DP 新会话重建和恢复路由

[第 19.3 节](QWEN35_PROCESS_MIGRATION.md#coordinator-recovery)的自动重启次数和间隔尚未指定项目默认值。[Python 入口](../../tools/weaveinfer/util.py)和[并行配置校验](../../tools/weaveinfer/parallel_config.py)要求成对显式设置，见[使用说明](../dp/README.md)。不影响首次启动失败的整体清理规则。

- [单副本 HTTP](../../tools/weaveinfer/qwen3_process_server.py)与正式服务工厂在显式启用协调器重建时复用同一 Python 副本池，只有一个目标。独立入口按逻辑卡号规划，常规命令沿用 TP 卡数和列表语义。未配置时保留原始单会话路径。控制进程仍在时的 Worker 重建由 C++ 负责，两个层级的尝试次数独立。
- [Python 进程组清理](../../tools/weaveinfer/tp_process_utils.py)在限时回收失败时保留原组长对象。副本监督任务先发布隔离和失败，再对本任务持有的原组在锁外最多补收 5 秒。仅等待退出，不重新发送信号或恢复接单资格。旧组迟到退出不能消除首次超时，补收仍失败时追加原因。关闭服务时等待已有监督任务退出。
- [Python 副本池](../../tools/weaveinfer/process_dp.py)在独立任务中检查旧进程组和登记的 Worker 均已退出。等待间隔结束后，按首次启动时的逻辑卡号、UUID 与环境，并行调用[一次性设备检查](#idle-group-failure)。检查超时、失败或清理不明时保持隔离，停服可中断检查。全部通过才计入重启次数，复用原配置和每副本设备映射创建新的 [TP 适配器](../../tools/weaveinfer/process_tp.py)及会话。等待间隔、清理、加载与握手在调度锁外完成，其他副本可以继续服务。
- [Python 会话](../../tools/weaveinfer/qwen3_process_session.py)复用正式 C++ 启动和就绪协议。握手后核对模型配置、设备、进程组、能力、缓存和负载，再原子更新路由与就绪记录。负载回调按会话实例核验。失败时先清理候选组，清理不明或次数耗尽则保持隔离。停服解除启动等待，禁止再发布新会话。
- [HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)在全部副本重建时拒绝新请求，保留可确认未交付的原请求、UUID、时限和取消关系。已提交且结果未知的请求报告中断，已完成结果保持不变。
- [单副本专项](../../project/TODO.md#tp-04at3c)覆盖保留、取消、超时、重建失败、已提交、流式中断、已完成和独立入口选卡。[常驻会话模拟](../../test/distributed/run_qwen35_dp.py)核对 Qwen3.5 稠密 TP2 和 MoE 单卡在新会话中再次生成。
- [重建测试](../../test/distributed/run_dp_recovery.py)使用 `--dp-recovery-only --fixtures-only`，以真实子进程和模拟握手核对[重建流程](../../project/TODO.md#tp-04at3a)、[配置约束](../../project/TODO.md#tp-04at5a)。没有变更 C++ 模型执行和 CUDA 算子。原生多卡就绪、权重、通信、预热与显存释放仍待实机验收。

<a id="expert-coordinator-recovery"></a>

#### Qwen3.5 MoE 单副本 HTTP 协调进程重建

- [Python 模型工厂](../../tools/weaveinfer/util.py)在显式配置协调进程重建时，将 Attention TP=1、DP=EP 为 2 或 4 的常驻专家组交给[副本池](../../tools/weaveinfer/process_dp.py)。池中只有一个路由目标，组内请求归属仍由 C++ 协调器决定。没有指定重建参数时沿用原入口。Qwen2 MoE 联合轮次不接受此配置。
- [Python 会话适配器](../../tools/weaveinfer/process_tp.py)使用首次规划的完整设备列表、设备顺序与负载或轮转策略。原组清理及逐卡身份验证通过后，按初始配置启动整个专家组。仅在全部 Worker 和能力核验通过后更新 HTTP 就绪信息。已交付且结果不明的请求返回中断，禁止重放。协调进程仍存活时的[组内重建](#expert-worker-recovery)不消耗协调进程重建额度。
- 权重加载、请求调度、专家通信和推理仍走现有 C++ 协调器与 CUDA C++ 执行路径。[专项](../../test/distributed/run_expert_coordinator.py)通过 `--expert-coordinator-only --fixtures-only` 验证 [HTTP 与进程监督](../../project/TODO.md#tp-04at3d)。[设备用例](../../project/TODO.md#tp-04at3e)用已有构建和微型权重分别核对 EP2、EP4 的恢复前后输出与进程归属。

<a id="resident-load"></a>

### 7.35 常驻副本的 KV 页负载反馈

- [C++ 批次调度](../../src/distributed/generation_round.cpp)核对整批进度和用量后统一更新占页记录。[C++ 协调器](../../src/distributed/process_generation.cpp)逐请求按页取整，扣除共享前缀的重复引用。已提交未确认的增长不参与统计，归还也须确认后才能减记。
- [C++ 常驻服务](../../tools/src/tp_generate.cpp)在握手时给出各卡容量。订阅后首个实际执行的批次立即反馈，后续运行事件相隔至少 100 毫秒，最多 4095 次，结束事件另发。使用[已有 JSON 写队列](../../tools/src/tp_generation_queue.h)，不新增全组查询。版本 2 的 complete 只结束该请求的事件流，free_pages 包含可回收空间，不能取代准入预算。
- [Python 会话](../../tools/weaveinfer/qwen3_process_session.py)按请求校验事件顺序，[协议校验](../../tools/weaveinfer/tp_load.py)核对最小容量、各卡有效占用一致和最大压力。[Python 副本池](../../tools/weaveinfer/process_dp.py)按会话和接收时刻过滤迟到回调。兼容协议仍要求完成时完全空闲。
- [C++ 调度器](../../src/distributed/generation_round.cpp)保留预检拒绝行的原有占用，仅对实际执行行发出运行通知。若三个请求的首块都被拒绝，三者均无运行通知和 Token。每项按原流程归还后各自收到序号为 0 的完成通知。已有计算进度的请求后续遇到拒绝时，仍沿用此前序号。Python 继续拒绝占用为零的运行通知。
- [主机专项](../../test/distributed/input_rejection_check.cpp)通过 `--resident-load-only --build <已有产物目录>` 核对整批首块被拒绝的情况，混合批次另由[输入拒绝检查](#batch-input-rejection)覆盖。见 [TP-04AHb1](../../project/TODO.md#tp-04ahb1)。
- [Python 模拟](../../test/distributed/run_resident_load.py)由 --resident-load-only --fixtures-only 启动。分别核对[负载协议](../../project/TODO.md#tp-04aha)、[预检拒绝后的会话复用](../../project/TODO.md#tp-04aha1)与[原生页核算](../../project/TODO.md#tp-04ahb)，后者需单独核实原生执行和资源归还。

<a id="dense-dp"></a>

### 7.36 Qwen3.5 稠密普通 DP 入口与分组

- [Python 模型工厂](../../tools/weaveinfer/util.py)按[普通 DP 设备规划](../../tools/weaveinfer/parallel_config.py)拆分有序逻辑卡号。[副本池](../../tools/weaveinfer/process_dp.py)逐组发起启动，核对模型配置、组内 TP 规模、常驻批处理、容量、取消和流式能力，默认负载策略另需版本 2 页统计。任何副本首次启动失败均关闭整个池。重建仅替换失联组。
- [Python TP 适配器](../../tools/weaveinfer/process_tp.py)沿用文本配置和真实设备顺序，按分配的设备列表启动独立的 [C++ 协调器](../../tools/src/tp_generate.cpp)。组内复用 [Qwen3.5 C++ 执行器](../../src/distributed/qwen35_executor.cpp)及其 CUDA 计算路径，组间不交换权重和 KV。未改动算子、MoE 入口或默认后端。
- [启动与请求模拟](../../test/distributed/run_qwen35_dp.py)使用 --qwen35-dp-only --fixtures-only，核对[入口与分组](../../project/TODO.md#tp-04ahc)。真实加载另需核对[逐副本分片覆盖](../../project/TODO.md#tp-04ah)和实际生成。策略适用范围见[普通 DP 说明](../dp/README.md)。

<a id="dense-dp-batch"></a>

### 7.37 稠密普通 DP 的同副本并发转交

- [Python 文本入口](../../tools/weaveinfer/process_dp.py)按分词器实例复用 [TP 适配器](../../tools/weaveinfer/process_tp.py)的锁。首次启动和重建发布副本时只绑定锁引用。输入分词与增量、最终解码使用相应实例的锁，[HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)共用分词器时也沿用同一把锁。独立分词器可并行工作，等待原生生成和流消费者时不占锁。见 [TP-04AHd1](../../project/TODO.md#tp-04ahd1)。
- [Python HTTP 入口](../../tools/weaveinfer/qwen3_process_server.py)在全组支持并发时使用已有的直接转发路径。所有副本共用未结束请求上限，透明传递服务 UUID、经过授权的优先级和共同支持的原始截止时间。线程创建失败或提交前拒绝时撤销预约。
- [Python 副本池](../../tools/weaveinfer/process_dp.py)对每张预约分别记账。等待数是入口尚未交接的预约数，运行数是已取得执行资格并等待收尾的调用数。按预约号归还，同一副本最后一项收尾后才允许维护或重建。已移交的调用在失联时中断，不向其他副本重放。
- [Python TP 适配器](../../tools/weaveinfer/process_tp.py)复用本组并发会话和取消协议。请求的最低驻留量、准入顺序、每轮资源与混合批次仍由各组 [C++ 调度器](../../src/distributed/generation_round.cpp)决定。兼容副本保留单请求串行交接。
- [Python 并发模拟](../../test/distributed/run_qwen35_dp_batch.py)通过 --qwen35-dp-batch-only --fixtures-only 运行，见[转交回归](../../project/TODO.md#tp-04ahd)。真实多副本组批和生成另列[原生执行](../../project/TODO.md#tp-04ahe)。

<a id="dense-dp-native"></a>

### 7.38 稠密副本的分片和原生组批验收

[Python 验收入口](../../test/distributed/run_qwen35_dp_native.py)接入[后台启动器](../../test/distributed/launch_qwen35_process.sh)的 `--qwen35-dp-native-only`。加 `--fixtures-only` 检查[证据判断和目录隔离](../../project/TODO.md#tp-04ahf)。实机模式使用已有进程产物、未量化稠密模型和四张可见卡，分别启动 DP2×TP1、DP2×TP2，独立记录加载和生成结论。

- [分片检查](../../project/TODO.md#tp-04ah)开启 `WEAVEINFER_GENERATION_PROGRESS_TRACE=1`。[C++ 加载检查](../../src/distributed/qwen35_checkpoint.cpp)在各卡权重源区间全部通过核验后，记录两张词表的实际有效区间、绑定方式和分片数。Python 按模型配置独立复算起止行，逐组检查组员身份、无重叠完整覆盖和相同 Rank 布局。此记录不验证逐元素数值。
- [组批检查](../../project/TODO.md#tp-04ahe)通过正式服务模型工厂并发生成四个请求，要求每个副本的 C++ 调度预算与多请求成功回执吻合。再将相同输入逐一送回原副本，以 [Rank 0 的采样记录](../../src/distributed/executor_worker.cpp)按 UUID 和步号对照回调及输出，逐请求按项目三级规则检查。结束后核对活动页、在途数和进程退出。HTTP 交接仍由[入口专项](../../project/TODO.md#tp-04ahd)检查。
- [Python TP 适配器](../../tools/weaveinfer/process_tp.py)仅在指定诊断目录时按副本和会话分目录保存。使用 Worker 本地分数记录，保持组批路径。诊断含额外数据搬运，不用于计时。

<a id="idle-group-failure"></a>

### 7.39 空闲会话故障与进程回收

- [C++ 进程组](../../src/distributed/process_group.cpp)在同一把交接锁下关闭故障组的收件队列、标记组故障并登记首个原因，锁外立即通知控制线程。进程身份保留到有界回收结束后更新，控制线程仍须在重建前加入通信线程并核实旧进程退出。强制回收未按时完成会阻止该会话自动重建，后续清理可以继续收尾。预热重试也遵守此限制。只有 pidfd 通知却未取得退出状态时也禁止自动重建。
- [C++ Worker](../../tools/src/tp_worker.cpp)提供两条恢复路径共用的设备检查。原协调器存活时按首次握手 UUID 启动临时进程，协调器退出时由 Python 按首次设备清单直接启动。每卡一个进程，核对 UUID 后通过 CUDA Runtime 创建新上下文、分配并写回读出 4 字节显存，校验内容，释放显存并销毁本次上下文。检查不加载权重、不加入通信组、不使用旧地址，控制模式不触碰 GPU。
- 检查进程共享一次检查时限，全部成功退出才允许创建替代组。C++ 在通信初始化前再次核对各 Rank 的 UUID。小额显存读写只验证基本可用性，新组仍须重新完成资源规划、模型加载与预热。[实机故障注入](../../test/distributed/run_worker_recovery.py)按原会话核对旧组退出证据及完成检查的卡数。
- [C++ 服务通信](../../tools/src/tp_service_io.h)沿用本副本的调度通知。空闲时进程组故障直接唤醒服务读取，不取走下一条命令。在途事务因本次隔离只额外唤醒一次，继续处理取消、时限和逐卡归还，仍以原事务的最终应答或异常为准。新生成命令留在服务队列，新组就绪后再按新容量准入。新组单独登记，正常关闭不发故障通知。[常驻协调器](../../tools/src/tp_generate.cpp)保留故障原因，未启用重建时按原失败路径关闭连接。
- [Python 后台入口](../../test/distributed/run_session_io.py)在 `--session-io-only` 主机模式使用已有的 [C++ 控制检查器](../../tools/src/tp_check.cpp)和 Worker，核对[故障通知、回收与独立组隔离](../../project/TODO.md#tp-04ar1a)和[事务等待中的隔离](../../project/TODO.md#tp-04l3g3)。该控制模式不加载模型，设备资源和重建验收分别见 [TP-04AR1](../../project/TODO.md#tp-04ar1) 和 [TP-04AR2](../../project/TODO.md#tp-04ar2)。

<a id="idle-worker-rebuild"></a>

### 7.40 协调进程存活时的空闲组重建

[公共 C++ 重建控制](../../include/distributed/worker_recovery.h)由每个协调进程独立持有。[原生常驻入口](../../tools/src/tp_generate.cpp)显式同时指定 --worker-restart-limit 正整数和 --worker-restart-interval-ms 非负整数时启用，两者均不超过有符号 32 位整数上限。未指定参数不自动重建，项目默认次数和间隔仍待确定。控制协议和外层协调器重启各自独立计数。

1. 首阶段只在没有在途、等待或待清理请求时响应组故障。[服务线程](../../tools/src/tp_service_io.h)保留原有连接、命令序号和取消关联，控制线程报告旧组不可用，安全回收后等待指定间隔，关停可打断等待。
2. 每次尝试按原设备顺序重新创建整个通信组。按首轮成功的并发、Token 和分块配置加载模型。逐卡复核运行时、设备、权重分片、功能声明及页容量。新建执行器和缓存池，禁止恢复旧组缓存引用。
3. 每次创建都消耗一次额度，包括握手、加载或能力检查失败。先回收本次所有进程，再判断能否重试。重建成功后累计次数不清零。新组就绪事件携带累计尝试序号和新组成员，初始启动记录保留原身份。次数耗尽或回收不确定时报告错误并停止。
4. [C++ 控制专项](../../tools/src/tp_check.cpp)由 [Python 重建检查](../../test/distributed/run_session_rebuild.py)通过 `--session-rebuild-only --build` 指向已有产物，单独核实 7 项重建、清理和次数用例，见 [TP-04AR2a](../../project/TODO.md#tp-04ar2a)。在途请求分类、真实权重重载和服务路由分别验收。

<a id="worker-recovery-service"></a>

### 7.41 空闲 Worker 组恢复与服务路由

[原生 C++ 协调器](#idle-worker-rebuild)控制本组重建。常驻稠密 Qwen3.5 的 Python 服务入口在单副本和普通 DP 模式下按原值转交上述两个显式参数。缺一项、值越界或选择不支持的后端时拒绝启动。默认入口和默认重建策略保持原样。

1. [Python 会话读者](../../tools/weaveinfer/tp_session_io.py)按接收顺序处理组事件和生成应答。组事件独立于请求编号。收到隔离事件先暂停提交，[单副本状态](../../tools/weaveinfer/process_tp.py)也随即显示恢复中。新组通过校验后再解除暂停。两次状态变更都在释放提交表锁后通知副本监督线程，空闲副本无需等待新请求或健康查询即可更新路由。见[通知顺序模拟](../../project/TODO.md#tp-04ar4a1)。旧组的有效结果可以在重建后交付给慢回调，旧组身份不能用于新结果。
2. [Python 协议校验](../../tools/weaveinfer/worker_recovery.py)核对协调器、累计尝试序号、启动记录和能力。[会话适配器](../../tools/weaveinfer/qwen3_process_session.py)复核旧成员退出、新成员所属进程组及逐卡空闲容量。保留首次握手，后续组事件另存于 worker-events.jsonl。重建失败或协议不符时终止该会话并唤醒监督线程。
3. [Python 副本选择](../../tools/weaveinfer/process_dp.py)逐副本刷新组身份、前缀和负载，隔离期间只向其他可用副本派发。全部不可用时新请求返回 HTTP 503。协调进程存活且正在重建时不并行启动外层协调器重建。
4. [Python 后台专项](../../test/distributed/run_worker_recovery.py)使用 --worker-recovery-only --fixtures-only，模拟协调器更换真实子进程。验收范围见 [TP-04AR4a](../../project/TODO.md#tp-04ar4a)。实机加载和在途恢复另验。

<a id="expert-worker-recovery"></a>

#### Qwen3.5 MoE 专家组重建

- [Python 并行校验](../../tools/weaveinfer/parallel_config.py)和[模型工厂](../../tools/weaveinfer/process_tp.py)允许常驻 Qwen3.5 MoE 以 Attention TP=1、Attention DP=EP 为 2 或 4 显式设置 `--worker-restart-limit` 和 `--worker-restart-interval-ms`。保留负载选卡或轮转策略。Qwen2 MoE 旧联合轮次和 PD 不在本项范围内。专家组的[协调进程重启](#expert-coordinator-recovery)由 Python 服务监督。
- [C++ 协调进程](../../tools/src/tp_generate.cpp)沿用原整组重建流程。任一专家卡故障会影响整个专家组，旧组退出并通过设备检查后按原拓扑重载。[C++ 请求交接](../../src/distributed/generation_round.cpp)保留排队顺序和时限，允许重算的 Prefill 重新选择归属卡，已输出的 Decode 不重放。重建前后的占用分别按各自的逐卡容量核对。各卡模型加载与 CUDA C++ 专家计算路径不变。
- [Python 入口专项](../../test/distributed/run_expert_entry.py)复用[故障交接检查](../../test/distributed/run_worker_recovery.py)。`--expert-entry-only --fixtures-only` 用模拟协调器验证[请求与组事件](../../project/TODO.md#tp-04ar4c)。使用已有二进制的设备模式新增[双卡与四卡实测](../../project/TODO.md#tp-04ar4d)，仅向用例自身创建并核实父进程和进程组的末卡 Worker 注入退出，核对旧组回收、设备复查、新组身份与恢复前后相同输入的生成结果。

<a id="worker-recovery-device"></a>

### 7.42 空闲组重建的设备验收

[Python 检查器](../../test/distributed/run_worker_recovery.py)通过[后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--worker-recovery-only`，设备模式需要已有产物目录、模型目录和编译架构。仅在 Linux 支持 pidfd 时对本用例启动的专用进程注入故障。固定进程句柄后再次核对父进程、进程组和成员身份，禁止向外部服务发信号。

- [单卡及双卡](../../project/TODO.md#tp-04ar4b)先完成一轮生成，再让末卡退出。C++ 协调器负责整组替换和模型重载，Python 在故障期间检查拒绝接单，恢复后复用原连接提交相同请求。
- [普通双副本](../../project/TODO.md#tp-04s10c)检查另一组能在重建期间持续生成，随后检查恢复组重新进入负载路由。用例显式选择重建间隔以观察隔离窗口，不设产品默认值。
- Python 分别保存逐步输出、最终 Token、解码文本、候选证据、成员与清理记录。每个请求按 exact、top5、top5_near_tie 依次判断，身份或清理异常单独判失败。模拟模式只验证脚本与服务交接。

<a id="worker-request-handoff"></a>

### 7.43 Worker 组重建成功后的请求交接

常驻 Qwen3.5 稠密进程后端启用[整组重建](#worker-recovery-service)后，仅在服务连接仍有效且进程组确认失败时交接请求。协议校验、调用方回调等局部异常不得触发旧批次重发。

1. [C++ 生成调度](../../src/distributed/generation_round.cpp)隔离旧组未核实的资源。[控制线程](../../tools/src/tp_generate.cpp)在组切换期间保留原始提交、输出记录和负载序号。旧组全部退出、新组配置和各卡容量核验通过后才接管原队列、等待保护和绝对时限，重新执行准入检查。
2. 未生成且原始输入完整、服务确认未交付的 Prefill 使用[原 UUID 的新执行记录](../../include/distributed/request_lifecycle.h)，资源代次递增，从输入起点重算。已输出的抢占重排请求、Decode 和输出情况不明的请求交付中断。收尾中的请求保留原原因，单独记录发生清理故障的代次。
3. [Python 会话读者](../../tools/weaveinfer/tp_session_io.py)只为隔离时已登记的请求接受恢复回执。[会话适配器](../../tools/weaveinfer/qwen3_process_session.py)核对新组身份、资源代次和交付进度，保存请求级故障记录。[HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)将生成中断映射为 503，不把部分输出当作成功。
4. [C++ 调度检查](../../project/TODO.md#tp-04as1a)、[Python 模拟协调器](../../project/TODO.md#tp-04as3a)和真实设备分别验收。重建期间及时处理取消与到期、最终失败时逐请求反馈分别见 [TP-04AS6](../../project/TODO.md#tp-04as6) 和 [TP-04AS7](../../project/TODO.md#tp-04as7)。

[C++ 调度器](../../src/distributed/generation_round.cpp)对在途和已抢占重排的请求复用同一重算判定。先核对结束原因、执行阶段、生成计数、本地输出、原始输入长度和资源代次，再按原提交号查询服务交付记录。仅在本地证据与服务的未交付确认均满足时保留重算资格。新组仍须重新准入。[主机对照](../../project/TODO.md#tp-04as2d)只改变保留输入长度或本地输出，另用 [Python 模拟协调器](../../test/distributed/qwen35_entry_fixture.py)核对同一 UUID 收到旧组终帧时的隔离行为。

**生成中断与收尾的区别。** C++ 调度器在每个已接受的 Token 上裁决停止条件。若最后一步已命中 EOS、指定停止 ID 或生成长度上限，随后发生的组故障只能影响收尾，须保留原结束原因。仍能继续生成的请求才可能收到生成中断回执。取消和超时保持原有的同一步裁决优先级。

[Python 会话适配器](../../tools/weaveinfer/qwen3_process_session.py)依据原始请求及逐步记录核对中断回执。流式与非流式都要核对最后一步。回执与已确定的结束条件冲突时，隔离会话，禁止用错误的中断结果继续服务。[在途恢复用例](../../test/distributed/run_inflight_recovery.py)覆盖三种停止条件的合法收尾、矛盾回执以及可继续生成的非流式对照，见 [TP-04AS3c](../../project/TODO.md#tp-04as3c)。

<a id="worker-final-failure"></a>

### 7.44 重建最终失败时交付请求错误

- [C++ 调度器](../../src/distributed/generation_round.cpp)在旧组无法安全回收或尝试次数耗尽时提供尚未交付的提交快照。[协调器](../../tools/src/tp_generate.cpp)核实原输出步数，将序号、UUID、原代次、准入事实、执行阶段和收尾原因随最终故障一次发出。只报告已知进度，不重发 Token，不恢复旧组额度。
- [Python 服务读者](../../tools/weaveinfer/tp_session_io.py)先[核对整组记录](../../tools/weaveinfer/worker_recovery.py)，再分发给本连接中仍在等待的每个调用者。重复记录、串号、步数或停止原因矛盾导致整帧拒绝。未见调度记录且没有输出的提交只报告未确认，不猜测执行或清理状态。
- 流式提交按最后收到的 Token 核对 EOS、指定停止和长度，沿用[正常生成](../../tools/weaveinfer/qwen3_process_chat.py)的优先顺序。已命中停止条件的请求不能再报告为解码中断。保留原先已裁定的取消、超时和错误。非流式提交只核对步数和停止条件是否允许该原因，不能由故障记录推断 Token。见 [TP-04AS7b](../../project/TODO.md#tp-04as7b)。
- [Python 会话](../../tools/weaveinfer/qwen3_process_session.py)保留已转交的流式片段并关闭失败会话。[副本池](../../tools/weaveinfer/process_dp.py)附加原路由信息，不重试已下发请求。HTTP 入口返回 503，隐藏内部进程与失败细节。
- [专项](../../test/distributed/run_recovery_failure.py)使用后台入口的 --recovery-failure-only --fixtures-only，模拟错序故障记录、并发唤醒、旧组回收失败、耗尽尝试次数、协议拒绝及健康副本继续生成。[原生故障注入](../../project/TODO.md#tp-04as7)仍需单独验收。

<a id="worker-recovery-stop"></a>

### 7.45 等待重建时处理取消与到期

[旧组回收](#idle-worker-rebuild)确认前，服务连接继续接收取消，原绝对时限继续计时。旧组回收无法确认时沿用[最终失败规则](#worker-final-failure)，不交付虚假的归还成功记录。

1. [C++ 控制线程](../../src/distributed/generation_round.cpp)在重试间隔、新组启动和装载期间处理取消及超时。首次排队项按原索引结束。待重算 Prefill 先核实旧代归还，再为原提交建立无设备分配的等待记录，在该记录上裁决取消或到期。Decode 中断和已经收尾的旧请求保留原原因。
2. [C++ 启动流程](../../include/distributed/worker_recovery.h)在仍有保留提交时，将单次建组和装载交给[临时异步任务](../../tools/src/tp_service_io.h)。任务不修改原请求。控制线程按取消、装载结束凭据和最近截止时间唤醒，返回前收回启动任务。空闲恢复及正常计算保持原有线程分工。
3. [C++ 回执](../../tools/src/tp_generate.cpp)使用旧组冻结身份。只证明该请求不再持有设备资源，连接可继续接收组事件。未核验新组前不发布空闲负载、不恢复接单。[Python 会话](../../tools/weaveinfer/qwen3_process_session.py)核验[停止凭据](../../tools/weaveinfer/worker_recovery.py)、原始 UUID、取消发送记录及原时限。停止的提交不进入新组，也不会再次收到整组终止错误。
4. 后台专项 --recovery-failure-only 分别提供[模拟服务检查](../../project/TODO.md#tp-04as6a)和[C++ 主机检查](../../project/TODO.md#tp-04as6b)。真实进程退出、权重重载及设备资源安全见 [TP-04AS6](../../project/TODO.md#tp-04as6)。

<a id="inflight-recovery-device"></a>

### 7.46 在途 Worker 故障的设备验收

[后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--inflight-recovery-only` 专项分别在 Qwen3.5 稠密模型 TP1、TP2 下使用 Eager、关闭前缀缓存。只允许在专用测试会话中运行，禁止指向已有服务。

- [Python 检查器](../../test/distributed/run_inflight_recovery.py)经正式入口生成无故障对照，在同一连接的下一次提交中注入一次故障。[注入器](../../test/distributed/run_worker_recovery.py)核对专用协调器和目标子进程身份后，使用 pidfd 定向终止该 Worker。重建后再次提交独立请求，核验 Worker 更换及关闭结果。
- [C++ 调度器](../../src/distributed/generation_round.cpp)通过[进度记录](../../src/distributed/process_generation.cpp)提供原提交 UUID、资源代次、前向区间及采样事件。分块阶段须有部分完成证据，新代从零连续覆盖输入。[长输入用例](../../project/TODO.md#tp-04as2c)还须在首代已完成 4096 个输入位置、尚未采样时触发故障。解码阶段须明确中断，已发片段逐步核验，禁止把片段当作完整生成。注入过晚或证据缺失均判失败。
- 完整生成逐请求按 exact、top5、top5_near_tie 顺序验收。附加 `--fixtures-only` 仅运行[模拟进程与合成轨迹](../../project/TODO.md#tp-04as2a)，不覆盖[分块重算](../../project/TODO.md#tp-04as2b)或[解码中断](../../project/TODO.md#tp-04as3b)设备验收。

[Python 混合请求专项](../../test/distributed/run_mixed_recovery.py)使用同一后台入口的 `--mixed-recovery-only`，通过正式 HTTP 服务提交流式和非流式请求，启用前缀缓存和一次 Worker 组重建。按 UUID 关联 C++ 调度进度、两条原生中断回执与 HTTP 响应。流式请求仅交付已确认前缀和一次错误，非流式请求只返回错误。两个请求不得在新组重放。分别在故障前和重建后提交相同的独立对照，核对实际输出及 Worker 身份。见 [TP-04AS3d](../../project/TODO.md#tp-04as3d)。

<a id="startup-weights"></a>

### 7.47 本卡独立准备权重

按[本地加载条件](QWEN35_PROCESS_MIGRATION.md#worker-local-load)，先接 Qwen3.5 稠密文本进程后端。原有控制检查、旧协议和其他模型不借用该模型的分片实现。

1. [C++ 协调器](../../tools/src/tp_generate.cpp)在创建和重建[进程组](../../src/distributed/process_group.cpp)时传入快照绝对路径和执行器注册键。[C++ Worker](../../tools/src/tp_worker.cpp)绑定本卡并发送身份后，立即启动本地异步读取。控制线程继续参加通信组初始化，不等待另一张卡的读取进度。
2. [执行服务](../../src/distributed/executor_worker.cpp)持有预读任务。[C++ 稠密读取器](../../src/distributed/qwen35_checkpoint.cpp)检查模型配置、[分片索引](../../src/distributed/checkpoint_index.h)和本卡区间，按目标顺序预读可完整容纳的原始分段。每个 Worker 最多暂存 16 MiB 原始权重，不占 GPU 页池。大段留到正式加载，预读线程不操作 CUDA 或 NCCL。
3. [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)收到正式加载指令后才消费本卡任务，复核路径、模型、设备、Rank 和组规模，使用实际容量规划。文件号、大小及时间戳在交接和发布分片回执前分别核验，异常按加载失败处理。已读分段直接交给原转换和复制流程。首轮暂存在装载结束或失败时释放，容量重试重新建计划。整组仍需通信就绪、加载、预热与分片核对通过才接单。
4. [Python 后台专项](../../test/distributed/run_startup_weights.py)经公共启动脚本的 \`--startup-weights-only\` 选择。附加 \`--fixtures-only\` 仅验[合成时序](../../project/TODO.md#tp-04m1a)，指定已有构建目录可验[主机交接](../../project/TODO.md#tp-04m1b)。设备模式另指定模型与架构。[延迟启动器](../../test/distributed/delayed_weight_worker.py)在三卡预读证据齐备后才原位启动 Rank 2，逐卡检查读取、建组和正式装载时序。与同配置正常 TP4 启动的实际生成按 exact、top5、top5_near_tie 逐级比较，设备结果见 [TP-04M1](../../project/TODO.md#tp-04m1)。

<a id="communicator-startup"></a>

### 7.48 通信组初始化与成员核验

- [C++ 协调器](../../src/distributed/process_group.cpp)按连接就绪顺序接收首帧，在组内编号对应的连接上核对设备、进程、会话与能力。每张卡独立保留未读完的消息，启动错误帧最多 4096 字节。身份全部有效才创建通信组标识。握手及建组共用原启动时限。
- [C++ Worker](../../tools/src/tp_worker.cpp)在 NCCL 建组后调用[公共校验](../../src/distributed/worker_collective.h)，核实当前设备、通信组实际设备、组规模和 Rank。创建归约服务前后检查本卡异步错误，失败时中止本组。纯控制检查不调用 CUDA 或 NCCL。整个过程不增加逐层或每轮同步。
- [Python 专项](../../test/distributed/run_communicator_startup.py)使用后台入口 `--communicator-startup-only`，分别提供[协议夹具](../../project/TODO.md#tp-04q17a)、[原生控制检查](../../project/TODO.md#tp-04q17b)及[单卡绑定故障](../../project/TODO.md#tp-04q17c)。[正常及延迟启动](#startup-weights)逐卡比对通信成员和服务握手中的 Rank、设备与 PID，分别验证可用性与生成结果。成员检查不替代通信算子的准确性验证。

<a id="communicator-shutdown"></a>

### 7.49 通信组正常关闭

1. [C++ 协调器](../../src/distributed/process_group.cpp)关闭提交入口，通知未出队的任务撤销。已出队事务沿用原截止时间，完成后才向全组发送关闭命令。各连接独立接收回执，继续核验重试尾帧、会话和序号。已回复的进程可以先退出，所有成员都要核对回执和退出情况。半帧、超时或错误回执无法证明正常退出。
2. [C++ 执行服务](../../src/distributed/executor_worker.cpp)在解除通信组借用前检查活动请求和未完成的归还，复用模型卸载与显存核对。[C++ Worker](../../tools/src/tp_worker.cpp)检查 NCCL 异步错误，确认本卡流完成并卸载兼容路径资源，再释放规约工作区、销毁通信句柄，最后回复。失败进入[故障处理](QWEN35_PROCESS_MIGRATION.md#ipc-collectives)，不以退出代替正常释放。
3. [CUDA C++ 规约模块](../../src/distributed/process_allreduce.cu)在普通 NCCL 路径只等待本卡流。共享显存规约先确认组内所有卡结束访问，再各自关闭导入的 IPC 映射，确认所有映射关闭后才释放本卡导出的存储。两次跨卡确认仅用于共享映射的生命周期。
4. [后台入口](../../test/distributed/launch_qwen35_process.sh)增加 `--communicator-shutdown-only`。[Python 检查器](../../test/distributed/run_communicator_shutdown.py)用 `--fixtures-only` 核对[协议与合成轨迹](../../project/TODO.md#tp-04q18a)，用 `--build` 调用[已构建的 C++ 检查器](../../tools/src/tp_check.cpp)执行[主机关闭测试](../../project/TODO.md#tp-04q18b)。再指定 `--architecture` 时运行两项 TP2 真机规约，无需模型。预热一次，正式自检中 Rank 0 提交后才关闭入口，Rank 1 在已拒绝新工作后才提交。逐卡核对 FP32 输出、后端与计数，保留数值告警。规约失败、证据缺失、释放乱序或进程未回收均为功能失败。该时序控制仅用于固定输入通信自检。
5. [TP4 模型入口](../../test/distributed/run_startup_weights.py)在常规启动与延迟启动两组真实生成结束后，按启动时的成员身份核对[四卡释放记录](../../project/TODO.md#tp-04q18d)。设备记录需显式启用诊断，正常请求不附加控制往返。
6. [Python 模拟进程](../../test/distributed/control_exit_worker.py)用同目录替换发布完整 PID。检查同伴退出时处理读取状态期间被父进程回收的情况，空快照须重查，权限或格式错误不能算已退出。[双进程夹具](../../test/distributed/test_control_exit_worker.py)在关闭专项中逐卡记录命令、原始输出、退出码及是否请求清理，供区分意外断连与预期退出。

<a id="worker-sum"></a>

### 7.50 普通 TP 的层内归约

- [CUDA C++ 通信模块](../../src/distributed/process_allreduce.cu)统一提交 FP16、FP32 原地 SUM。Qwen3 稠密层沿用 FP32，按已选配置和元素上限使用共享显存或 NCCL。[Qwen3.5 的 C++ 适配器](../../src/distributed/fp16_sum.h)在加载时校验本卡通信组，查表、注意力输出及 MLP 下投影沿用 FP16 和同流 NCCL。单卡查表只校验输入。模型执行器仍决定各次调用和结果消费顺序。
- [C++ Worker](../../tools/src/tp_worker.cpp)只在显式设置 `WEAVEINFER_WORKER_SUM_TRACE_DIR` 时启用[短请求诊断](../../tools/src/tp_sum_trace.h)。仅支持多卡 Eager，按进程号和指令序号分别保存布局与原始向量，每卡复用 32 MiB 页锁定主机存储。CUDA Runtime 在计算流上依次复制本卡贡献和全组结果，每条诊断命令结束时等复制完成再落盘。禁止将这些数据发送给协调器，禁止截断超限记录。此模式用于功能验证，不能用于测速。
- [Python 专项](../../test/distributed/run_worker_sum.py)通过[后台启动器](../../test/distributed/launch_qwen35_process.sh)的 `--worker-sum-only` 进入。[模拟模式](../../project/TODO.md#tp-04q16a)添加 `--fixtures-only`，设备模式指定已有构建目录、编译架构和模型目录，分别运行 [Qwen3](../../project/TODO.md#tp-04q16b) 和 [Qwen3.5](../../project/TODO.md#tp-04q16c) 稠密快照。对相同三个输入位置和三步生成，核对同一命令各卡贡献之和、各卡输出、精度、形状、实际后端和调用次数。默认双卡按原精度相加。`--world 4` 用 FP64 累加后一次转换为输出精度，另行统计各卡输出与 Rank 0 的差异，区分归约顺序的影响和卡间结果不一致。张量非零误差记 WARNING，缺失或非法证据判失败。模型最终输出另与 TP1 逐请求分级比对。

<a id="forward-plan"></a>

### 7.51 协调器下发与本卡逐层执行

- [C++ 通信线程](../../src/distributed/process_group.cpp)在上一节的短请求诊断开启时，按连接记录已发出的控制帧类型、区间、字节数、进程与序号。诊断不传输激活或逐层等待回执。退出帧不参与核对。
- [C++ Worker](../../tools/src/tp_sum_trace.h)按前向指令绑定[线程内的记录流](../../src/distributed/worker_forward_trace.h)，与归约记录一同落盘。[Qwen3 的 CUDA C++ 执行器](../../src/distributed/qwen3_layer.cu)记录各层的实际提交顺序，[Qwen3.5 的 C++ 执行器](../../src/distributed/qwen35_executor.cpp)复用混合注意力前向的层序。提交记录不能单独证明设备计算成功。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--forward-plan-only`，加 `--fixtures-only` 运行[合成证据检查](../../project/TODO.md#tp-04m2a)。设备模式按上一节分别指定 [Qwen3](../../project/TODO.md#tp-04m2b) 或 [Qwen3.5](../../project/TODO.md#tp-04m2c) 模型目录、已有构建目录和架构。[Python 检查器](../../test/distributed/run_forward_plan.py)先检查归约张量和生成结果，再按各卡指令序号核对三次前向，允许跨卡日志交错。额外逐层指令、区间不符或层序不完整均失败。该检查限于双卡单请求 Eager，不能替代混合批次或计算图验收。

<a id="linear-limit"></a>

### 7.52 Qwen3.5 稠密线性注意力分片检查

- [C++ 配置解析](../../src/distributed/qwen35_config.cpp)校验 V 头能否按 K 头分组。[C++ 本卡分片器](../../src/distributed/qwen35_checkpoint.cpp)在读取文件索引之前核对 TP 规模，计算各卡首尾边界，检查本卡至少取得一个完整 K 头和对应的全部 V 头。常规加载和启动预读都先做这项检查。协调器按同一规则核对已加载的各卡权重回执，不增加卡间等待。
- [Python 专项](../../test/distributed/run_linear_limit.py)经[后台启动器](../../test/distributed/launch_qwen35_process.sh)使用 `--linear-limit-only`。添加 `--fixtures-only` 检查[合成证据](../../project/TODO.md#tp-04c3b1)。指定已有构建目录 `--build` 则调用 [C++ 主机读取器](../../test/distributed/qwen35_weight_check.cpp)检查[双卡各自的拒绝顺序](../../project/TODO.md#tp-04c3b2)。另加 `--architecture` 后，使用[正式生成入口](../../tools/src/tp_generate.cpp)验证[整组拒绝](../../project/TODO.md#tp-04c3b3)，无需下载模型。
- 负向夹具同时提供非法分组和损坏的分片索引，必须先报告实际 TP 规模、K 头数与分组原因。合法的等分和非均分读取继续通过 `--partition-only` 对照手工区间和源文件字节。

<a id="dense-gate-up"></a>

### 7.53 Qwen3.5 稠密本卡 Gate 与 Up

1. [C++ 模型前向](../../src/models/qwen3_5.cpp)在进程 TP 的 Down 投影前调用[本卡门控入口](../../include/models/qwen3_5_projection.h)，检查连续 FP16 输入、同卡的 Gate 与 Up 行、无偏置和输出缓冲区。保留[公共 CUDA 算子的路径选择](../../src/devices/cuda/cudadevice.cpp)。当前 [CUDA C++ 融合实现](../../src/devices/cuda/linear/fastllm-linear-fp16.cu)支持 1 至 7 个输入位置，8 个及以上由公共算子分步执行。该边界只适用于本专项的稠密 FP16 配置。
2. 在 7.50 的双卡 Eager 诊断上显式设置 `WEAVEINFER_WORKER_MLP_TRACE=1`。[C++ Worker](../../tools/src/tp_sum_trace.h)仅在计算指令内绑定[算子观察器](../../include/devices/cuda/linear_swiglu_trace.h)，按实际分支记录融合或分步、形状和之前的归约次数。同流复制输入与门控结果，复用页锁定区尾部。归约从头部写入，两端不得重叠。命令结束后共用完成确认，记录只用于功能检查。
3. [后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--mlp-only`。添加 `--fixtures-only` 核对[合成数据](../../project/TODO.md#tp-04c4a1)。设备模式指定构建目录、实际架构和稠密模型目录，运行[正式双卡入口](../../project/TODO.md#tp-04c4a2)及[本卡拒绝检查](../../project/TODO.md#tp-04c4a3)。[Python 与 NumPy](../../test/distributed/run_qwen35_mlp.py)按原始权重的全局行号分别计算两次投影，分步路径先将两份中间值舍入为 FP16，再核对各通道门控。对照值采用 FP32 累加，非零误差保留为 WARNING，实际路径不符、证据缺失或非有限值判失败。生成结果单独执行三级验收。

<a id="dense-output"></a>

### 7.54 同一输入下的完整 MLP 对照

- [C++ 模型前向](../../src/models/qwen3_5.cpp)在 Down 投影前后将本卡隐藏状态借给[本次执行的可选回调](../../src/distributed/qwen35_executor.cpp)。[C++ Worker](../../tools/src/tp_sum_trace.h)在 7.53 的诊断模式下同流复制，按命令、层号、实际归约次数关联数据。复用同一块有界的页锁定存储，设备完成后按记录区间分别写出门控与残差，层间不增加同步。
- [专项入口](../../test/distributed/launch_qwen35_process.sh)使用 `--mlp-output-only`。[Python 检查器](../../test/distributed/run_qwen35_mlp_output.py)在 `--fixtures-only` 下使用 NumPy 检查[合成证据](../../project/TODO.md#tp-04c4b1)。指定构建、架构与模型后沿用 7.53 的三个[正式双卡生成用例](../../project/TODO.md#tp-04c4b2)。推理进程退出后，测试用 PyTorch 在单卡对同一份实际归一化输入进行全宽 FP32 投影，保留 FP16 的门控、输出及分步投影舍入边界，保存各层结果。该参考计算只用于验收。
- 独立核对本卡激活乘对应列、完整 MLP 与归约输出、以及加残差后的张量。参考计算引入的非零误差记录为 WARNING。缺失或不同步的证据、两卡收到不同的归约结果、实际归约结果未恰好与残差相加一次均判功能失败。最终生成另行对照。

<a id="dense-norm"></a>

### 7.55 普通 TP 本卡归一化

- [C++ 模型前向](../../src/models/qwen3_5.cpp)沿用 CUDA C++ 归一化算子。在注意力前、MLP 前和 LM Head 前，通过[执行器](../../src/distributed/qwen35_executor.cpp)借用的诊断回调记录实际 FP16 输入输出和 FP32 权重。全注意力层分别记录 Q、K 向量，线性层记录 V 头共用向量。末次原地归一化前先保留选中的末行。
- [C++ Worker](../../tools/src/tp_sum_trace.h)仅在多卡 Eager 归约诊断下开启 `WEAVEINFER_WORKER_NORM_TRACE=1`，与门控专项互斥。复用 7.53 的同流异步复制、命令级完成确认和容量限制，保存逐次归约计数。正常执行不绑定观察器。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--norm-only`。追加 `--fixtures-only` 运行 [NumPy 合成检查](../../project/TODO.md#tp-04c5a1)。[Python 设备专项](../../test/distributed/run_qwen35_norm.py)在正式进程退出后，独立解析原始模型文件，除线性 V 权重外均按 FP32 加一，逐卡核对实际权重。用嵌入归约结果和每次投影归约后的残差确定输入，再用单卡 PyTorch FP32 复算[完整隐藏向量归一化](../../project/TODO.md#tp-04c5a2)，结果舍入为 FP16。张量参考计算的非零误差记 WARNING。权重加载或数据依赖错误、记录缺失和额外归约均判失败。另按 7.51 检查协调器指令与生成结果。此项不覆盖逐头归一化输出。

<a id="head-norm"></a>

### 7.56 按全局头号核对 Q、K 和线性 V

- [C++ 模型前向](../../src/models/qwen3_5.cpp)通过指令内回调提供本卡投影、旋转后的 Q、线性 V 的门控输入和实际输出。保留 CUDA C++ 的融合路径。门控前若数据尚未转置，按头借用有效前缀并跳过填充。[进程执行器](../../src/distributed/qwen35_executor.cpp)在缓存校验通过后从真实页表读取本轮每个位置的 K，覆盖直接写页的 Decode。
- [C++ Worker](../../tools/src/tp_sum_trace.h)在已有多卡 Eager 归约诊断下设置 `WEAVEINFER_WORKER_HEAD_TRACE=1`，与 7.53、7.55 的额外采集模式互斥。记录层号、阶段、已提交归约次数和连续 FP16 形状。借用视图只用于同流复制，沿用有界缓冲区和原命令完成确认。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--head-norm-only`，追加 `--fixtures-only` 运行 [NumPy 合成检查](../../project/TODO.md#tp-04c5a3)。[Python 设备专项](../../test/distributed/run_qwen35_head_norm.py)使用单卡 PyTorch 和全宽权重对照各卡的 Q、K 和 Z 投影，再基于实际投影和门控前输入逐头复算归一化、部分旋转位置编码和 SiLU 门控。逐头报告误差，数值偏差保留 WARNING，证据不完整或布局、执行位置错误判失败。分别核对[普通分片](../../project/TODO.md#tp-04c5a4)和[复制 K 头](../../project/TODO.md#tp-04c5a5)，保留生成对照。

<a id="executor-failure-wire"></a>

### 7.57 公共执行器终止错误回执

- [C++ 执行器边界](../../src/distributed/executor_result.h)保留[本地错误与可选来源](../../include/distributed/executor_command.h)。[Worker](../../src/distributed/executor_worker.cpp)区分重复请求、资源代次冲突、槽位耗尽及恢复状态异常。预热容量反馈和可独立处理的只读查询未命中继续使用专用应答。
- [C++ 工作进程](../../tools/src/tp_worker.cpp)在当前连接没有未写完的帧时发送[结构化终止错误](../../src/distributed/executor_failure.h)。帧头关联会话和指令号，延迟归还沿用首发号。正文按小端编码，含 EFR1、Rank、操作、17 种错误码之一、5 种作用域之一和可选字段掩码。请求键、底层有符号错误码和本卡占用分别可选。请求范围必须有键，缺失占用不能解释为零。正文最多 4096 字节，必要时只缩短末尾诊断文本。
- [C++ 协调器](../../src/distributed/process_group.cpp)按连接和原始计划核对错误，包括[提前批次](../../src/distributed/executor_window.h)和交错归还。收到可信的终止错误时，异步调用方可读取结构字段。若进程退出先于完整应答，只记录可核验的诊断。格式不可信、半帧或进程退出均按故障隔离，禁止用失败帧确认归还、采样或自动重发。此处仅处理终止路径，单请求可恢复错误需独立证明其余结果有效。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--executor-failure-only`。追加 `--fixtures-only` 用 [Python](../../test/distributed/run_executor_failure.py) 独立构造与检查 17 个合法输入和 8 个异常输入。提供已构建的 [C++ 主机检查器](../../test/distributed/executor_failure_check.cpp) 后，同一组报文经正式编解码、混合批次关联和本地错误解包，核对逐字节回编码和准确拒绝原因。真实进程故障验证单列。

<a id="executor-request-identity"></a>

#### 请求键与批次预检错误

- [C++ 公共接口](../../include/distributed/model_executor.h)区分同一分配重复初始化、同一 UUID 代次不符、其他请求占用。适用于 [Worker](../../src/distributed/executor_worker.cpp)、[Qwen3.5 稠密](../../src/distributed/qwen35_executor.cpp)、[Qwen3.5 MoE](../../src/distributed/qwen35_moe_executor.cpp)、[兼容批次](../../src/distributed/compat_batch_executor.cpp)及 [Qwen3 单请求](../../src/distributed/qwen3_executor.cpp)。旧回执可重放归还，不能据此再次初始化已经归还的代次。只读未命中使用操作范围，按原查询键返回。
- [C++ 批次预检](../../src/distributed/executor_batch.h)先检查每行请求键，再核实进度、采样步和 Decode 输入。未知请求返回 REQUEST_NOT_FOUND，代次冲突返回 GENERATION_MISMATCH，位置或此前输出不符返回 INVALID_STATE。不发布部分采样槽映射。错误附带原计划的请求键，不能借用新代次的占用或把缺失占用记为零。预检失败不构成可以单卡跳行、自动重发或释放资源的凭据。
- [主机检查](../../project/TODO.md#tp-04b12c)覆盖尾行拒绝和跨进程关联。[MoE 设备检查](../../project/TODO.md#tp-04b12d)在真实抢占和重入之间注入迟到指令，Python 沿用单卡与专家组的输出判读。

<a id="begin-rejection"></a>

### 7.58 首次初始化预检拒绝

- [C++ 连续调度](../../src/distributed/generation_round.cpp)在终态回执中区分申请与准入。首次预检被拒、[分配失败且零占用](#begin-allocation)或[部分成功后已回滚](#begin-partial)时，请求未获得执行资格，[协调服务](../../tools/src/tp_generate.cpp)返回 `admitted=false`。已经裁定的取消或超时保持原原因。[抢占后重新申请失败](#reentry-allocation)仍返回 `admitted=true` 并保留已交付的 Token。槽位暂满且请求仍可等待时不交付终态。
- [C++ Worker](../../src/distributed/executor_worker.cpp)只在第一代、尚未调用模型初始化时处理重复 UUID、活动代次冲突或非法输入。沿用原指令的[拒绝帧](../../src/distributed/executor_failure.h)，只证明本次没有新分配。同名的已有请求保留原有资源。一般容量不足、前缀回退、重算及不明的模型内失败均不得套用此证明。[首次私有分配失败](#begin-allocation)须单独提供零占用证据。首次预检明确没有空槽的处理见[第 7.62 节](#initial-slots)。
- [C++ 协调器](../../src/distributed/process_group.cpp)用已有初始化回执核对所有参与卡的身份、代次、范围和错误码，不追加查询或同步。收齐一致证据后，[同步生成](../../src/distributed/process_generation.cpp)或[连续批处理](../../src/distributed/generation_round.cpp)解除本次分配待确认标记，不发归还或扣除计算预算。已裁决的结束原因保持不变，同次裁决错误优先。成功与拒绝混杂、超时或来源不可信时隔离。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--begin-rejection-only`。[Python](../../test/distributed/run_begin_rejection.py) 的 `--fixtures-only` 只核对合成证据。`--build` 指向已有产物，运行 [C++ 主机协议和调度检查](../../test/distributed/begin_rejection_check.cpp)。追加 `--model` 与 `--architecture` 进入真实进程专项，使用可见设备 0 和 1。单卡检查未注册类型的终止与隔离。TP1 和 TP2 各用重复身份与越界 Token 检查旧请求仍可 Decode，并核对两个采样位置与对应词表的贪心结果。

<a id="model-lifetime"></a>

### 7.59 独立卸载与原进程重载

- [C++ 协调器](../../src/distributed/process_group.cpp)将[卸载操作](../../src/distributed/executor_protocol.h)放在公共控制帧头，线上正文长度为零。加载回滚也走该帧。正常卸载前停止接单并完成请求收尾，卸载和关闭进程分两步执行。
- [C++ Worker](../../tools/src/tp_worker.cpp)仅在本卡把卸载帧转换为执行器操作。[本卡执行器管理](../../src/distributed/executor_worker.cpp)在修改状态前拒绝重复加载及仍有活动请求的卸载。所有参与卡在原指令上[一致确认忙碌](../../src/distributed/executor_failure.h)后，保留原模型和请求。应答不齐、部分成功、卸载中途出错或回滚不确定均隔离，禁止自动重发。空闲卸载在本卡执行器和托管资源清理后确认，后续加载创建新实例。
- [C++ 执行器](../../src/distributed/executor_worker.cpp)清理前明确报告未支持该操作时，由 [Worker](../../tools/src/tp_worker.cpp)返回操作拒绝帧。[进程组](../../src/distributed/process_group.cpp)按指令、会话和连接逐卡校验。仅全部为无请求、无资源变更信息的操作级不支持时，[生成控制](../../src/distributed/process_generation.cpp)保留原组并向调用方报告拒绝。应答混合、缺失或清理中途失败仍隔离。用 [Python 跨模型用例](../../test/distributed/run_model_contract.py)核对原请求后续生成和各卡实收的混排帧。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--model-lifetime-only`。追加 `--fixtures-only` 用 [Python](../../test/distributed/run_model_lifetime.py) 验证合成报文和重载记录。用 `--build` 指向已有产物运行 [C++ 主机检查](../../test/distributed/model_lifetime_check.cpp)。再提供 `--model` 与 `--architecture` 使用可见设备 0 和 1，分别在单卡和双卡执行[忙碌后续算](../../project/TODO.md#tp-04q3c)、[重载隔离](../../project/TODO.md#tp-04b5a)和卸载后心跳检查。C++ 以实际返回的各行分数复核贪心采样，Python 核对两轮进度记录、词表、逐卡 PID 和关闭结果。

<a id="executor-pending"></a>

### 7.60 公共 Worker 跟踪本卡在途操作

- [C++ 完成记录](../../src/distributed/executor_pending.h)对初始化、批次和抢占释放先探测一次。立即完成直接核对，未就绪时保留原句柄、原指令、提交映射及分数引用。不重发模型操作，不传递本地指针。模型提交错误与完成错误均按原操作反馈。
- [C++ Worker 事件循环](../../tools/src/tp_worker.cpp)在无新指令时也检查本地事件，未就绪时可续写上一帧、推进已在途的独立归还、预取允许的后继计划并接收迟到撤销。连接只有部分数据时不等待收齐才检查设备。当前每卡跟踪一条初始化或批次，可与一条独立普通归还并存。后继帧的接收不会重入模型。
- [C++ 活动表](../../src/distributed/executor_batch.h)在完成时重新核对初始化槽位、批次身份和释放上下文。[执行服务](../../src/distributed/executor_worker.cpp)保留提前批次的原始排列与执行前跳过的行，普通批次按完成结果采样。仍有在途任务时禁止卸载。发生故障时模型和托管缓冲存活至进程隔离。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--executor-pending-only`。追加 `--fixtures-only` 运行 [Python 合成检查](../../test/distributed/run_executor_pending.py)，用 `--build` 指向已有产物运行 [C++ 主机检查](../../test/distributed/executor_pending_check.cpp)。合成和主机范围见 [TP-04B11](../../project/TODO.md#tp-04b11)。Qwen3.5 稠密执行器的普通初始化仍可同步完成，前向末段跟踪见[下一节](#forward-completion)。

<a id="forward-completion"></a>

### 7.61 Qwen3.5 稠密批次的末段完成

- [C++ 缓存进度](../../src/distributed/qwen35_cache_state.h)在原地写入前禁止续算。全注意力 KV、卷积历史及递归状态的逐层写入均已提交后，仅记录待确认位置。原提交线程确认 CUDA 流已结束、嵌入检查和实际布局校验通过后，才允许按该位置续算。中途失败保留旧位置供诊断，禁止据此复用已改写的状态。
- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)使用 CUDA Runtime 非阻塞查询每线程流，沿用现有 CUDA C++ 模型算子。批次末项的末段保留分数张量和拼接源，完成时核对请求、代次、上下文、起点与采样步。按完整调度区间一次提交总进度和页增量，随后 Worker 才可消费采样行。跨快照的前序段、需复用工作区的前序项以及逐层、缓存读回诊断保留同步。故障时隔离实例，禁止重放。
- [C++ 公共事件循环](../../src/distributed/executor_pending.h)在原线程继续处理允许的通信。旧请求归还需要核对整张卡的共享页池，须等本卡末段确认，避免核销尚未稳定的页表。没有增加跨卡屏障。这里不承诺多批同时执行或任何吞吐收益。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--forward-completion-only`。[Python 证据检查](../../test/distributed/run_forward_completion.py)用 `--fixtures-only` 验证回执识别。指定 `--build` 检查[已有的 C++ 主机产物](../../test/distributed/forward_completion_check.cpp)。再指定 `--model` 和 `--architecture` 时调用[正式进程重载用例](../../test/distributed/model_lifetime_check.cpp)，逐卡核对两轮 Prefill、Decode 的缓存位置和贪心采样。仅在观察到查询未就绪后成功完成时记录延迟路径命中，实际范围见 [TP-04B11f](../../project/TODO.md#tp-04b11f) 至 [TP-04B11j](../../project/TODO.md#tp-04b11j)。

<a id="initial-slots"></a>

### 7.62 首次申请没有空闲请求槽位

- [C++ Worker](../../src/distributed/executor_worker.cpp)在首次申请进入模型前检查实际采样槽。仅槽位已满且未调用模型时以请求级 BUSY 回应。[C++ 公共回执](../../include/distributed/executor_command.h)复用原事务，所有参与卡确认同一身份和原因才可暂缓。缺卡、成功和拒绝混杂、部分分配、前缀回退、重算或笼统的资源错误不得推断为无占用。
- [C++ 生命周期](../../include/distributed/request_lifecycle.h)在连续调度的首次申请期间保留等待状态并跟踪在途分配，确认成功才能进入运行。若申请期间已取消或到期，成功的分配转入归还，明确没有占用的申请直接完成收尾。此时不触发抢占，也不发送多余归还。
- [C++ 连续调度](../../src/distributed/generation_round.cpp)将明确未占槽的请求放回[原等待索引](../../include/distributed/admission_queue.h)，保留 UUID、代次、优先级、原序号、累计等待、截止时间和原有保护。本轮不扣计算预算，已有任务继续计算。普通归还或抢占释放经全部核验后才重新评估等待项。若没有任何已知持有者，按组级资源账目异常处理，禁止空转。独立调用者收到明确忙碌回执，自行决定何时重新发起申请。
- [Python 合成回执检查](../../test/distributed/run_begin_rejection.py)通过后台入口的 `--begin-rejection-only` 和 `--fixtures-only` 运行。[C++ 主机及真实进程检查](../../test/distributed/begin_rejection_check.cpp)分别验证原顺序、取消、无归还来源和单槽 TP1、TP2 的原进程续算与重新申请。用例总数为 17 个合成、26 个主机、7 个设备，验收各自独立。见 [TP-04S4e](../../project/TODO.md#tp-04s4e) 至 [TP-04S4h](../../project/TODO.md#tp-04s4h)。

<a id="batch-input-rejection"></a>

### 7.63 单卡批次中独立拒绝未执行的输入

- [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)在 C++ 中先核实全批身份、上下文、位置及采样步。普通单卡多请求批次可以独立拒绝超出输入或合法分块范围的 Prefill 行，以及中间块要求采样或末块遗漏采样的行。拒绝行不提交设备计算、不新增页、不写缓存、不占分数行。例子中 A、B、C 都要采样，B 越界时 A、C 分别使用第 0、1 行分数，仍写自己的结果槽。
- [公共批次项](../../include/distributed/model_executor.h)用 C++ 按本代完整输入长度检查分块末位置和采样标记，覆盖抢占重算历史。[单卡兼容执行器](../../src/distributed/compat_batch_executor.cpp)也复用此规则。代次、已确认位置或采样步序号不符时，继续中止本批，禁止把不可信的行映射交给 CUDA C++ 前向和采样。
- [Worker](../../src/distributed/executor_worker.cpp)和[批次完成处理](../../src/distributed/executor_batch.h)用 C++ 逐项检查请求级错误类别、未写入声明、原始代次与原占用。完整校验后只采样成功行。拒绝行不消耗随机数。全部被拒绝时不读取分数。末行被拒绝也能携带批末可用页数。
- [进程通信](../../src/distributed/executor_protocol.h)保留成功帧格式。拒绝项以小端标记 `BRI1`、原计划、词表大小、已有占用、带长度的诊断和可选末项页数表示，固定语义为请求级 `INVALID_ARGUMENT`。仅[普通批次入口](../../src/distributed/process_group.cpp)启用单卡解码。多卡、提前续算、复合窗口或结果不明仍按原故障边界处理。
- [C++ 连续调度](../../src/distributed/generation_round.cpp)核实整批后对被拒绝的请求保留旧进度，按已裁定的终止原因收尾，新发现的拒绝记为错误。原资源经归还确认后才重新计入可用量。只对实际执行的行报告[运行负载](#resident-load)，同批其他请求继续交付。
- [Python 证据检查](../../test/distributed/run_input_rejection.py)和[C++ 主机及设备检查](../../test/distributed/input_rejection_check.cpp)由后台入口 `--input-rejection-only` 分别执行。合成帧 24 项，主机 23 项，单卡进程 3 项。验证范围见 [TP-04B10b](../../project/TODO.md#tp-04b10b) 至 [TP-04B10e](../../project/TODO.md#tp-04b10e)。

<a id="request-reference-query"></a>

### 7.64 共享前缀退出后的逐卡核查

- [C++ 进程组](../../src/distributed/process_group.cpp)通过 `QueryRequestReferencesAsync` 明确指定 UUID 和资源代次。通信线程在同一事务内向参与卡发出已有的只读查询，按连接接收应答。仅显式诊断时收齐该组结果。正常生成、归还及额度更新不调用该接口。
- [稠密执行器](../../src/distributed/qwen35_executor.cpp)按代次查询时用 C++ 核对各层的 K、V 页池、请求持有的只读前缀、私有尾页和线性层状态。若已无活动请求，仍检查零引用页和可淘汰页。额外残留或无法解释的引用按资源未知处理。查询不清除缓存，不提交 CUDA 计算。
- [Worker 活动表](../../src/distributed/executor_batch.h)与执行器对同一代次交叉核实。[C++ 应答汇总](../../src/distributed/executor_protocol.h)分别报告本代仍持有、UUID 不存在、同 UUID 的其他代次。未计算过但仍占槽也算持有。出现部分卡仍持有时保留来源和进度。消息缺失、通信异常或两份记录冲突时隔离，禁止用未命中代替归还确认。
- [Python 后台检查](../../test/distributed/run_request_references.py)使用 `--request-references-only`。19 份合成输入由[C++ 检查器](../../test/distributed/request_references_check.cpp)另行解码和回编码，主机另测 6 种页池关系。TP1、TP2、TP4 进程各测一次共享恢复、私有追加、退出、同伴续算和前缀再领取。入口及验收范围见 [TP-04L3p](../../project/TODO.md#tp-04l3p)。

<a id="prefix-token-budget"></a>

### 7.65 已恢复位置和副本计算预算

- [C++ 同步生成](../../src/distributed/process_generation.cpp)和[连续组批](../../src/distributed/generation_round.cpp)在登记恢复位置前[核对快照间隔](../../include/distributed/process_generation.h)。显式 Token 间隔从首份快照起生效，零位置允许从头计算。对按页配置保留首次整页保存规则。只校验最终实际恢复位置，协商中的尝试上限仍可逐页缩短。回执冲突时隔离未确认的资源，禁止基于该位置继续计算或交付。
- [C++ 进程调度器](../../src/distributed/generation_round.cpp)按各卡共同确认的恢复位置生成执行区间。命中上限只约束尝试恢复的范围。实际恢复 128 个位置的 1152 Token 输入还要计算 1024 个位置，TP1、TP2、TP4 每个副本均计 1024。
- [C++ 单轮预算](../../include/distributed/generation_budget.h)分别记录计算量和驻留量。页长 128 时，上例占用 9 页，其中 1 页来自缓存。提交前撤销只退本次计划的 1024 个位置和 8 个新页，已领的 1 页、请求名额和模型状态槽保留到归还确认。
- [Python 证据校验](../../test/distributed/run_prefix_budget.py)使用后台入口 `--prefix-budget-only`。[C++ 检查器](../../test/distributed/prefix_budget_check.cpp)在主机核对混合预算及逐卡回执，设备模式通过两个真实请求先发布再复用一页，按加载回执核对余量并按实际词表分数复核贪心输出。合成、主机和进程验收分别见 [TP-04L12e](../../project/TODO.md#tp-04l12e) 与 [TP-04L13c](../../project/TODO.md#tp-04l13c)。
- [快照间隔的 3 个主机用例](../../project/TODO.md#tp-04s26c5)分别核对两条入口的异常隔离及按页配置的首次恢复。抢占重入的主机用例按每 128 个位置保存，覆盖 1024 回退到 896。重入设备用例仍按 1024 保存。

<a id="capacity-recheck"></a>

### 7.66 进程组重建后的容量复查

<a id="replacement-execution"></a>

**先核对执行条件，再移交请求。** [C++ 协调器](../../tools/src/tp_generate.cpp)在每次重建尝试内调用[公共生成流程](../../src/distributed/generation_round.cpp)，核对并行规模、词表大小、公共及逐卡能力、预测上限、Prefill 最小块长、对齐和尾块下限以及逻辑页长。条件不符时不发布就绪，按原有重建上限处理。[队列交接](../../include/distributed/process_generation.h)在移动原请求前复用此检查。检查只读已有回执，不增加跨卡等待。KV 页数按新组实际容量复查。

[C++ 主机检查](../../test/distributed/capacity_recheck.cpp)在六种不兼容条件下确认旧请求仍能由下一次兼容重建接手。[Python 入口](../../test/distributed/run_capacity_recheck.py)沿用 `--capacity-recheck-only`，模拟协议及主机执行分别记录，见 [TP-04AR4e](../../project/TODO.md#tp-04ar4e)。

1. [C++ 常驻协调器](../../tools/src/tp_generate.cpp)保留模型能力、设备、页长和最低容量校验。新组就绪事件在 `kv_capacity.rank_pages` 中按 Rank 携带本次装载确认的单池上限，同时报告共同上限和空闲量。上限来自新组自己的装载回执，正常调度不新增 Worker 查询。
2. [C++ 请求调度](../../src/distributed/generation_round.cpp)交接原队列及符合重算条件的无输出请求。接手时先核对持久取消标记和原绝对时限，覆盖最后一次恢复轮询后的事件。取消和到期同时可见时按取消收尾，二者均不进入新组准入复查，不附带容量拒绝证据。已写入的终态保持不变。普通 TP 按参与卡的共同上限、EP 按可选归属卡中的最大上限判断是否缩容。只有上限下降才逐请求复查完整输入，EP 在实际准入时重新选择可用归属卡。满足上限的请求保留原序号、优先级、保护资格和期限。超限项直接从等待状态收尾，未执行的计算不申请 GPU 页。已有输出的中断请求沿用原处理。
3. [C++ 应答](../../tools/src/tp_generation_queue.h)复用首次拒绝的输入长度、最低页数和上限。曾准入但还没有输出的恢复项另带本次等待代次和新组序号，保留原准入事实。[Python 服务](../../tools/weaveinfer/qwen3_process_session.py)由唯一接收线程绑定容量快照。负载帧和新组准入使用收到帧时的当前容量。若旧组已裁决增长超限，归还期间发生故障，C++ 协调器会在新组就绪后以 `cleanup` 补交原终态。这类回执的增长上限取自上一个已核实的就绪组，EP 仍按当时的归属卡取值。每次成功换组只保留上一份快照，已转交的应答持有自己的引用，慢回调无需读取最新状态。见 [TP-04L24c3](../../project/TODO.md#tp-04l24c3)。[组事件校验](../../tools/weaveinfer/worker_recovery.py)要求逐卡数据、共同上限与新组空闲快照一致。旧版未给逐卡证明时只能沿用原容量。
4. 后台入口 `--capacity-recheck-only` 分开执行 [Python 会话模拟](../../test/distributed/run_capacity_recheck.py)和 [C++ 主机调度检查](../../test/distributed/capacity_recheck.cpp)。当前 Qwen3.5 稠密入口上下文限制为 2048，启动至少保障 16 页。长输入的复查拒绝在主机调度和模拟协议中构造。实机只验证实际可达的容量交接和生成，不为制造超限而降低启动保障。验收见 [TP-04L24c](../../project/TODO.md#tp-04l24c)。

<a id="rank-release"></a>

### 7.67 归还进度与整组完成

- [C++ 进程组](../../src/distributed/process_group.cpp)按可读连接校验会话、实际下发序号、请求身份、代次和零占用。普通归还、抢占释放和穿插一批独立计算时，已核实的非末卡回执可先交接。进行中通知、查询与补发尾帧均不生成归还记录。
- [C++ 通知凭据](../../include/distributed/scheduler_wake.h)在本副本交接锁内传递值。独立批次先完成时，后续归还事件转到第二个凭据。[服务通信](../../tools/src/tp_service_io.h)复用原条件变量，单卡事件只唤醒控制线程，不能使事务提前成功。
- [C++ 控制线程](../../src/distributed/generation_round.cpp)取走记录后在锁外更新[本代生命周期](../../include/distributed/request_lifecycle.h)，同一卡只归还一次。末卡必须通过整组核对，之后才更新共享引用、页池和名额。失败时保留已归还的卡，其他占用按未知处理。开启原有生成进度跟踪后可观察 `WEAVEINFER_RANK_RELEASED`，仅包含提前登记的卡。
- [Python 报告核验](../../test/distributed/run_release_batch.py)分别检查合成和实际主机证据。[普通归还](../../test/distributed/release_progress_check.cpp)与[独立批次](../../test/distributed/release_batch_check.cpp)使用 C++ 本地套接字和正式编解码。按 [TP-04L3g](../../project/TODO.md#tp-04l3g) 和 [TP-04L3h](../../project/TODO.md#tp-04l3h) 分别验证独立通知与汇总条件。

<a id="kv-release-progress"></a>

### 7.68 常驻 KV 页归还与独立续算

1. [C++ 预算](../../include/distributed/generation_budget.h)沿用每张卡各必需池等量增长的约束。先检查 Token、最低合法分块和已有尾页，再核对最近一次各卡共同空闲量并扣除本轮已安排的新增页。仅将同副本正在归还的另一个请求未写满的一页作为可预期的空闲来源。完整页可能继续由前缀索引或其他请求持有。
2. [C++ 调度](../../src/distributed/generation_round.cpp)在普通归还与独立计算交错时，若该尾页恰能补足追加的最低缺口，暂缓这一项，其他可执行项仍可提交。已有空闲页足够时立即继续。整页、没有空闲量证据或一页仍不足时沿用原容量判断及安全淘汰规则。试算不预支容量。
3. 当前每次交错只关联一个实际归还事务。[进程组](../../src/distributed/process_group.cpp)用既有绝对时限约束归还与补发。控制线程仍交接请求、取消、时限和逐卡确认。整组归还后按实际回执复核，仍无空闲页时按正常调度重新评估，不能再等已结束的归还。通信超时按资源状态未知处理。独立调度等待上限尚未指定，异构页池另行覆盖。等待中追加更多批次见[连续调度](#release-stream)。
4. 后台入口 `--kv-release-only` 由 [Python](../../test/distributed/run_kv_release.py)核对合成报告或调用已有 [C++ 主机检查器](../../test/distributed/kv_release_check.cpp)。主机模拟回执与正式多卡验收分别记录，见 [TP-04L21k](../../project/TODO.md#tp-04l21k) 和 [TP-04L21l](../../project/TODO.md#tp-04l21l)。

等待队列非空时，[C++ 调度器](../../src/distributed/generation_round.cpp)先计入全部活动占用，含正在归还的请求。按普通组批顺序扣除运行请求本轮计算和下一步增长预留，再按[队列策略](../../include/distributed/admission_queue.h)试算等待项。保护对象与有限跳过的范围沿用原规则，首块大小包含重算历史并遵守最小合法分块。只要有一个等待项能放下，留给普通组批处理。试算不出队、不初始化、不发布预算，实际归还后重新核算。只要有一张参与卡连一页可安全分配的空间都没有，或已确认状态槽用尽，就允许其他活动请求利用自己的尾页继续计算。安全页包含可淘汰页，不能仅凭空闲栈为空跳过普通组批。未确认归还的页不计入余量。

例如 A 归还、B 续写尾页、C 等待且有一个空名额。两卡安全页余量为 1、0 时 B 可与 A 归还交错。余量为 2、1 时，若 B 下一步要用一页，或 C 首块需要两页，B 也可以继续。若 C 的全部输入仅一个 Token，按合法尾块核算，在满足增长预留后有一页就可留给普通组批复核。Bash 入口 `--kv-release-waiting-only` 由 [Python](../../test/distributed/run_kv_release_waiting.py) 校验报告，同一个 C++ 主机检查器驱动五种场景，分别见 [报告验收](../../project/TODO.md#tp-04l21l1)和[主机验收](../../project/TODO.md#tp-04l21l2)。

<a id="tp-resident-room"></a>

#### 普通 TP 逐卡核对活动页与回执余量

[C++ 调度器](../../src/distributed/generation_round.cpp)按各请求的驻留长度分别向上取整，扣掉活动请求之间重复引用的整页。每张卡的已确认占用加上该卡回收后可用页数不得超过本卡容量。仅上报空闲量的旧回执按空闲量核对，未启用扩展时沿用原流程。不额外查询 Worker。

- **初始化与计算**。恢复只增加新领取的页。普通批次按各行实际保留的长度累计增长，诊断拆帧逐帧核对。若独立批次先于[恢复重试](#tp-retry-batch)完成，该批回执不扣后来恢复的页，重试回执须计入先完成的增长。
- **归还与续算**。归还只扣该请求不再与其他请求共用的页。交错期间按回执当时可确认的最低占用检查，调度仍保留尚未确认归还的预算。窗口结束后，[C++ 交接记录](../../include/distributed/release_window.h)逐卡选取归还与最后一批计算中较晚的回执，核实最终占用后再使用共同余量。任一卡多报即停止使用该副本的可疑容量。

以两张卡各有 16 页为例，A 归还一页，B 从 128 个位置增长到 129 个位置。先归还的卡可以先报 15 页，续算后最多报 14 页。另一张卡先续算，归还后也最多报 14 页。若这张卡最后报 15 页，即使两卡最小值仍是 14，也必须拒绝。

[双卡 C++ 主机用例](../../test/distributed/kv_release_check.cpp)复用 `--kv-release-waiting-only`，增加以上合法交错、末帧空闲量虚高、回收后总量虚高、普通批次和单独归还多报五种情形。[Python 报告校验](../../test/distributed/run_kv_release_waiting.py)用 `--fixtures-only` 检查完成数、故障归属和进度，不执行 C++。分别见[报告判定](../../project/TODO.md#tp-04l21l3)与[主机调度](../../project/TODO.md#tp-04l21l4)。

<a id="tp-direct-room"></a>

#### 单请求同步生成的逐卡余量

[C++ 单请求入口](../../src/distributed/process_generation.cpp)复用普通 TP 的逐卡容量检查。开启前缀缓存时，恢复和计算回执必须报告一个请求槽，逻辑页数按实际保留的 Token 位置向上取整。同步入口没有其他活动请求，不能填报与其他请求共享的页。计算回执通过逐卡校验后才能推进进度和交付 Token，归还确认后才可按零占用使用余量。若归还回执不可信，已经交付的 Token 不撤回，当前会话隔离，禁止复用。

例如四张卡各有 16 页，每页 128 个位置。单请求处理完 2048 个位置时，每张卡的空闲页和回收后可用页都应为零。即使全组最小值为零，任一卡多报一页也会触发隔离。[C++ 主机回归](../../test/distributed/kv_prefill_check.cpp)通过正式编解码注入四类错误。[Python 驱动](../../test/distributed/run_kv_safe.py)用 `--kv-safe-only` 核对计算、交付、归还次数与隔离状态，详见[单请求验收](../../project/TODO.md#tp-04l20c2)。仅运行 `--fixtures-only` 不覆盖这些主机用例。

<a id="tp-kv-safe"></a>

### 7.69 按各卡回收后的可用页数安排计算

- [本卡物理页池](../../src/fastllm.cpp)和[公共前缀索引](../../src/distributed/worker_prefix.h)使用 C++。每个必需 K、V 池在一次持锁期间分别统计空闲页、可以安全移出的缓存页。受传输保护的空闲页、仍有引用的页及不能移出的祖先页均排除。无传输且整棵树均无活动引用时直接使用缓存页计数。先扣本池活动占用，再按执行器逻辑上限裁剪。统计不淘汰缓存，实际写入前仍由本卡逐池预检并确认。
- [稠密执行器](../../src/distributed/qwen35_executor.cpp)在前缀初始化、批次或归还确认后发布同一时点的两项容量。[Worker](../../src/distributed/executor_batch.h)和[二进制协议](../../src/distributed/executor_protocol.h)使用 C++。KVR2 回执按顺序写入空闲页数和含空闲页的回收后总量。各项分别在卡内及 TP 组内取最小值，保留各卡原始值。保留全组旧帧读取路径，同次操作中缺卡、混用版本、总量低于空闲量或超过本卡容量均报错。新格式需协调器和 Worker 同步升级。
- [C++ 调度预算](../../include/distributed/generation_budget.h)取静态上限扣除实际占用后的剩余量与回收后总量的较小值。对后一项只扣快照后计划新增的页。前缀恢复按真实引用记账，已提交的追加随新回执结清，撤回时仅取消尚未提交的增量。新请求另扣增长预留和等待保护。最小分块需要 4 页，空闲 2 页、可回收 1 页时暂缓，另有可写尾页的请求可以继续。可回收增至 2 页才允许按最低需求执行。
- [常驻调度器](../../src/distributed/generation_round.cpp)按卡试算抢占，归还与计算交错时采用各卡最后完成的操作。动态不足不能改变首次入队时的容量上限。当前同步轮次中，无在途归还且空副本仍无候选能推进时报告资源异常，避免空转。未来异步传输的独立完成通知及异构池布局不在本项内。
- [Bash 后台启动器](../../test/distributed/launch_qwen35_process.sh)的 --kv-safe-only 配合 --fixtures-only 检查 [Python 合成记录](../../test/distributed/run_kv_safe.py)。使用 --build 指向已有产物时分别执行 [C++ 物理页池](../../test/distributed/worker_kv_room_check.cpp)和 [C++ 协议与调度](../../test/distributed/kv_prefill_check.cpp)用例，按 [TP-04L17b](../../project/TODO.md#tp-04l17b) 和 [TP-04L20c](../../project/TODO.md#tp-04l20c) 记录。真实多卡淘汰量和吞吐量须另行测量。

<a id="tp-kv-inventory"></a>

### 7.70 从已初始化的 KV 页池确定本卡上限

- [稠密执行器](../../src/distributed/qwen35_executor.cpp)按层计划列出需要 K、V 的全注意力层。初次建池和按启动预算调整页数后，[C++ 容量核对](../../src/distributed/startup_cache.h)逐层检查两池的标识、页数与存储字节数。缺池、重复、层号不符或任一池不足时加载失败。当前稠密执行器另要求池的物理页数和页号分配顺序一致。
- 对同规格、同需求的池，本卡仅上报各池可用上限的最小值。仅扣除仍计入物理页数的固定不可用页。稠密路径目前池内固定页为零。运行中占用、可淘汰页和下一步增长预留只改变当轮预算。[C++ 副本调度器](../../include/distributed/generation_budget.h)继续复用加载时各卡的上限。异构需求需另传逐池数据。
- [Bash 启动器](../../test/distributed/launch_qwen35_process.sh)的 --kv-inventory-only 通过 [Python](../../test/distributed/run_kv_inventory.py)核验回执。--fixtures-only 只检查合成报告。已有产物路径调用 [C++ 主机检查器](../../test/distributed/qwen35_index_check.cpp)，比较含 20 页固定保留的 1000 页与预先扣除后的 980 页，并检查四卡最小容量和临时无可用页的边界。见 [TP-04L23a](../../project/TODO.md#tp-04l23a)。

<a id="tp-kv-demand"></a>

### 7.71 同规格 KV 池逐请求计算追加量

1. [C++ 页需求](../../include/distributed/kv_page_demand.h)由[调度预算](../../include/distributed/generation_budget.h)和[稠密执行器](../../src/distributed/qwen35_executor.cpp)共用。按每个请求追加前后的完整历史页数之差求新增页数，再在本卡求和。当前每层 K、V 均需相同的增量。已持有页数必须与本代进度吻合，未满尾页不能标为只读共享。拒绝的输入不参与追加量计算。
2. [C++ 页池预检](../../src/distributed/worker_prefix.h)在前向前只读核对所有池空闲页号及领取顺序。禁用前缀时仅使用空闲页。开启前缀时复用原来的安全淘汰和传输保护。任一池不足不能从另一池借用。只写独占尾页时无需领页。各卡本地检查，不增加全组查询。
3. [C++ 分层回载](../../src/distributed/worker_host_prefix.h)从共同恢复页数中扣除本卡直接复用部分，实际领取和跟踪记录使用同一数量。每页 128 个位置，恢复 32 页、追加 2048 个位置，直接复用时新取 16 页。已有 12 页时先回载 20 页，再追加 16 页。无论命中多少，输入 8192 个位置的最低完整驻留量都为 64 页。以上长度用于页数试算，未扩大当前正式入口的上下文上限。
4. [Bash](../../test/distributed/launch_qwen35_process.sh)的 --kv-demand-only 配合 --fixtures-only 检查 [Python 报告判定](../../test/distributed/run_kv_demand.py)。[C++ 主机用例](../../test/distributed/worker_kv_room_check.cpp)使用已有检查器，覆盖逐请求取整、两层四池、只读页与回载计数。正式设备分配与生成另验。见 [TP-04L15b](../../project/TODO.md#tp-04l15b)。

<a id="tp-restore-rollback"></a>

### 7.72 前缀恢复期间的部分分配回滚

- [CUDA C++ 分配接口](../../include/devices/cuda/worker_restore.h)在[显存池](../../src/devices/cuda/fastllm-cuda.cu)中按原池的页外缓冲规则分配新建的 FP16 卷积历史及递归矩阵。仅前缀恢复主动选择该接口。明确缺显存时允许撤销本次恢复，不清空其他空闲缓冲。设备不匹配、捕获期间调用、禁止分配、CUDA 异常或无法确认的访问由故障路径处理。其他张量及普通前向沿用原分配路径。
- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)从显存或主机目录领取前缀页后，先申请全部私有状态，再发起复制。分配缺额发生在复制前。仅在失败路径确认本卡设备访问结束，核对未发布上下文与所有活动请求的各池引用，撤销该上下文的页引用和已申请的状态，再次核对归属。任何一步不确定时保留隔离，不反馈可复用额度。
- [C++ 组内恢复协议](../../src/distributed/executor_protocol.h)沿用已选位置不可用的应答。没有持页且进度为零的失败卡保留上下文槽，其他卡不能提前使用旧位置的结果。各卡按原资源代次撤销本次初始化、确认归还，缩短范围重新协商。仅最终共同位置和最新空闲量进入准入账目。此处不处理普通前向已经写入状态后的故障。
- [Python TP2 入口](../../test/distributed/run_qwen35_tp_eviction.py)和[逐卡核验](../../test/distributed/run_qwen35_tp_retry.py)通过 --tp-retry-only 检查首卡、另一张卡和两卡均在取得一份卷积历史后拒绝递归分配的场景。诊断开关只允许在多卡前缀索引跟踪中使用。核对每卡实际撤销页数、私有缓冲数量、上下文及冷启动生成对照。模拟记录和注入故障均不能替代真实显存不足的验证。见 [TP-04S19](../../project/TODO.md#tp-04s19)。

<a id="host-restore-rollback"></a>

### 7.73 主机回载前的分配失败与组内重试

- [C++ 进程执行器](../../src/distributed/qwen35_executor.cpp)只在开启逐卡索引诊断时记录恢复来源、解除的引用总数和其中新领的回载目标页数。显存直接命中、仅从 CPU 恢复线性状态的新增目标页数均为零，按来源区分。另在进入主机加载前记录请求、资源代次、上下文、恢复位置及目标页数。
- [Python 常驻入口](../../test/distributed/run_host_prefix.py)配置 TP2、16 或 18 页的逐卡容量及压力请求。[核验脚本](../../test/distributed/run_host_rollback.py)检查单卡或双卡分配失败时，失败卡没有发起主机加载，另一卡已经完成的恢复也未执行前向。撤销上下文后从零续算，逐卡核对实际输入、物理页范围、Decode 与冷请求的生成对照。已有显存恢复用例另查来源。
- [Bash 启动器](../../test/distributed/launch_qwen35_process.sh)的 --host-rollback-only 支持合成记录和已有设备产物两种模式。见 [TP-04S19c](../../project/TODO.md#tp-04s19c)。当前压力请求先于故障请求结束，尚需单独核对其他活动请求的共享引用。

<a id="tp-cancel-row"></a>

### 7.74 多卡在途批次只取消一个请求

- [C++ 调度器](../../src/distributed/generation_round.cpp)在普通执行、归还伴随续算及恢复重试中，对照运行集合逐行确认 UUID、资源代次、已执行范围和全组占用。已经提交的三行保留原通信顺序。取消行仍计实际占页，停止交付并退出下一轮，按原代次完成归还。打开 WEAVEINFER_GENERATION_PROGRESS_TRACE 时，额外按卡记录已丢弃行的已确认位置、页数和槽位，正常服务不增加消息或同步。
- [C++ 检查器](../../test/distributed/tp_cancel_check.cpp)在第二轮已提交、控制线程还未消费回执时发出取消。三个请求各有 128 个输入，首轮占三页，第二轮跨页后实际占六页。部分卡归还时仍保留六页，取消行交付终态时剩四页。主机检查用正式编解码生成可控的回执，设备检查由正式进程组执行，再在原组上分别独立运行同伴请求。
- [Bash 入口](../../test/distributed/launch_qwen35_process.sh)使用 --tp-cancel-only，配合 --fixtures-only 检查合成记录，或使用已有构建产物进行主机及模型检查。[Python 判定](../../test/distributed/run_tp_cancel.py)在设备模式核对根卡采样的两步与实际交付的一步，分别对齐同伴的四个输出和独立生成结果，按 exact、top5、top5_near_tie 逐级判定。未在通信线上模拟 HTTP 取消，未通过增加跨卡等待控制时序。见 [TP-04S5](../../project/TODO.md#tp-04s5)。

<a id="batch-sample-failure"></a>

### 7.75 普通多请求批次的采样故障隔离

- [C++ 批次完成逻辑](../../src/distributed/executor_batch.h)在第一行采样前核对整批。每个成功追加的请求必须持有一个状态槽，原有页数须匹配起点，共享前缀只能覆盖完整页。新增页数等于追加后所需页数减去原有页数。追加不得改变状态槽、额外字节或归还资源。任一行不符即停止交付并隔离故障 Worker，禁止消耗本卡本批采样随机数或回填活动表。[候选验证](../../include/distributed/executor_command.h)还须在接受判定后核对最终保留的页数。
- [CUDA C++ 采样](../../src/distributed/executor_sampling.cu)沿用贪心及随机采样的非法分数标记。只有设备回读和流同步成功，且多卡已通过同一广播取得标记时，才允许在当前行停止后续采样。CUDA 或集合通信报错沿用进程组故障处理。
- [C++ 参考采样](../../src/distributed/process_sampling.cpp)在应用重复惩罚后检查有效分数。原始分数有限时，负分乘以大于 1 的系数、正分除以小于 1 的系数仍可能溢出。根卡仅捕获分数非有限的专用异常，将 -1 写入设备槽并参加原广播。各卡同步并回读标记后，才能按同一行处理采样失败。参数、历史、显存和通信故障不转成分数错误。
- [C++ Worker](../../src/distributed/executor_worker.cpp)与[批次完成逻辑](../../src/distributed/executor_batch.h)仅在独立多请求批次中保留真实前向占用，废弃所有行的输出。提前续算、共享缓存、诊断拆帧、归还窗口和未能确认的资源变化不适用。已写入的请求禁止重试和抢占，仍可按原代次归还。
- [C++ 编解码](../../src/distributed/executor_protocol.h)仅在失败时发送 BSF1，保留失败行号、原计划和本卡占用，不传 Token。各卡必须报告相同的失败行和执行位置。[进程组](../../src/distributed/process_group.cpp)对缺卡、部分成功或错代次按原故障路径处理。[请求调度](../../src/distributed/generation_round.cpp)在整批确认后保留已有终止原因，其他批内请求按错误收尾，归还确认前继续计入页预算。批外请求可继续执行。
- [Bash 启动器](../../test/distributed/launch_qwen35_process.sh)使用 --batch-isolation-only。[Python](../../test/distributed/run_batch_isolation.py)的 --fixtures-only 只检查独立构造的帧，[C++ 主机检查器](../../test/distributed/batch_isolation_check.cpp)使用正式完成入口、协议和调度器，模拟采样及进程通信。模型设备故障与实际复用仍需单独验收，见 [TP-04S6](../../project/TODO.md#tp-04s6)。
- [Python 采样器专项](../../test/distributed/run_sample_failure.py)由 Bash 的 `--sample-failure-only` 入口启动。第一行末列覆盖 NaN、正负无穷和两个有限 FP32 极值。有限极值只在本请求的历史中出现一次，分别用 2 和 0.5 触发乘法与除法溢出。第二行属于另一个无历史的请求，使用独立随机流。[C++ 检查器](../../test/distributed/vocabulary_logits_check.cpp)复用通信组和工作区，经过正式分片汇总、采样和结果回读。TP1、TP2、TP4 均验证 GPU 贪心和随机采样，TP2、TP4 还验证 CPU 根卡广播。检查原始分数未被改写、首请求在所有卡上收到失败标记、第二个请求输出正确。合成记录只验证报告判定，设备结果及真实模型调度另验。

<a id="batch-peer-failure"></a>

### 7.76 TP2 已收到部分计算结果时的成员故障

- [C++ 进程组](../../src/distributed/process_group.cpp)逐连接区分“帧头已解析”和“整帧已接收”。成员退出时，即使只差正文最后一个字节，也不发布本批次。已确认退出时附带实际 Rank、PID、原指令序号及退出状态。完整错误帧仍按原会话、指令和请求归属核对。旧组关闭提交入口，唤醒控制线程，未发批次不再下发，回收旧进程后才可尝试重建。
- [C++ 主机专项](../../test/distributed/batch_peer_check.cpp)走正式通信线程和异步批次接口。[Python 对端](../../test/distributed/batch_peer_worker.py)仅模拟组初始化及执行应答。先让一张卡完成，再放行另一张卡的故障。在途批次须报错、排队批次须以未下发结束、后续提交须拒绝。正常对照必须返回两个实际 ID 和两份逐卡占用。主机模式还核对故障通知和子进程回收。
- [Bash 启动入口](../../test/distributed/launch_qwen35_process.sh)的 --batch-peer-only 由[Python 验证脚本](../../test/distributed/run_batch_peer.py)管理两种测试。--fixtures-only 通过真实子进程验证报文与退出行为，--build 指向已有 C++ 主机产物。两种模式均无 GPU 和实际权重，结构化 CUDA 和 NCCL 错误帧只用于验证故障传播。设备接单及重建另验，见 [TP-04S7](../../project/TODO.md#tp-04s7)。

<a id="batch-collective-check"></a>

### 7.77 批次结果交付前的通信状态检查

- [C++ 公共 Worker](../../src/distributed/executor_worker.cpp)借用本卡已经初始化的通信组。[批次完成入口](../../src/distributed/executor_batch.h)在前向完成且分数就绪后核对一次，本批提交过采样时在写回请求进度前再核对一次。纯中间分块只查一次，单卡不查。非有限分数标记也依赖广播，通信异常时不得进入局部采样失败路径。任何已写的设备结果槽随故障组隔离，不尝试回滚设备计算或复用随机流。
- [C++ 通信检查](../../src/distributed/worker_nccl.h)区分 NCCL 查询自身的错误和通信组已报告的异步错误，记录原生错误码。分数汇总、Token 广播、前缀交集和启动容量归约在提交失败时同样停止交付。沿用原有设备完成条件，不增加集合通信或协调器轮询。本卡查询只反映当前已知故障，仍依赖指令超时和进程退出监测处理无响应。兼容入口在发送计算结果前也检查本地组状态。
- [Python 测试入口](../../test/distributed/run_batch_peer.py)的 --build 模式另含 7 个 [C++ 主机用例](../../test/distributed/batch_peer_check.cpp)，通过回调模拟本卡通信状态，核对采样次数、错误作用域及活动表。--fixtures-only 仍只验证 14 个双进程对端用例。真实多卡故障验收见 [TP-04S8](../../project/TODO.md#tp-04s8)。

<a id="forced-worker-stops"></a>

### 7.78 受影响进程组的强制回收记录

- [C++ 进程组](../../src/distributed/process_group.cpp)仅向本组尚未退出的成员通过 pidfd 发送终止信号。强制回收完成或超时后按原会话逐卡保存 Rank、设备、PID、发信结果、回收标识、可取得的 waitpid 状态及是否曾超时。外部已回收时不推测退出码。后续重试不能抹去超时，禁止据此自动重建。
- [C++ 常驻协调器](../../tools/src/tp_generate.cpp)在重新启动前或最终退出时将快照按卡写入标准错误，每条以 WEAVEINFER_WORKER_STOP 开头。signal_errno 为零只表示已发信，退出状态由 exit_code 或 signal 记录。保持原来的服务协议。退出后还需核实新组设备与资源安全，进程记录不代表 NCCL 正常销毁。
- [Python 恢复检查](../../test/distributed/run_worker_recovery.py)和[在途检查](../../test/distributed/run_inflight_recovery.py)按故障前的成员逐项核对日志。模拟模式使用独立 Python 子进程，设备模式读取 C++ 原生日志。独立服务副本不得产生本次故障的回收记录。主机、模拟及设备验收分列于[待办主表](../../project/TODO.md#tp-04s8b)。

<a id="worker-device-failure"></a>

### 7.79 设备失败与清理状态

- [C++ Worker](../../tools/src/tp_worker.cpp)在已有健康检查点查询本卡 CUDA 流。未完成表示仍有在途工作，其他查询错误阻止就绪或心跳成功。故障沿用原进程组隔离与重建条件。正常关闭的规约和释放日志各输出完整单行，供逐卡顺序检查。
- [C++ 失败处理](../../src/distributed/executor_result.h)在执行器边界保留原生码，清理同步失败时只补缺失的码。访问安全未知时禁止复用。NCCL 错误保持组级分类。Qwen3.5 稠密执行器分别处理加载、恢复、前向提交、延迟完成和卸载，Qwen3 稠密执行器独立保留底层错误。CUDA C++ 的公共规约、采样及 Qwen3 层调用在各自原有检查点提供设备或通信诊断，C++ 词表汇总区保留拷贝错误码。不改变算子、权重或通信顺序。
- [Python 验收入口](../../test/distributed/run_batch_peer.py)在 --build 模式另行核对 7 个 [C++ 错误交付用例](../../test/distributed/batch_peer_check.cpp)。只核对错误分类与协议归属，设备故障后的全组停止、资源安全和新组重新接单另见 [TP-04S9](../../project/TODO.md#tp-04s9)。

<a id="worker-stop-order"></a>

### 7.80 在途事务的结束事件优先级

- [C++ 常驻入口](../../tools/src/tp_generate.cpp)在启用和关闭重建时都可读取本地已发布的组故障。仅启用重建时登记服务输出核对回调，关闭重建时继续走原有清理失败报告和退出流程。
- [C++ 控制线程](../../src/distributed/generation_round.cpp)在等待 Worker 事务期间，先处理不占设备资源的等待请求。若本次复核活动请求时已知组故障，继续收取逐卡归还和原事务结果，不让同次或更晚的取消和超时先写入原因，也不再用这些活动项的过期时限唤醒。控制线程取得原异常后沿用已有故障分类。更早锁定的原因保留，已有输出的请求禁止重算。此检查不查询远端 Worker。
- [Python 入口](../../test/distributed/run_tp_cancel.py)的 --build 模式调用 [C++ 主机检查器](../../test/distributed/tp_cancel_check.cpp)，核对六种事件顺序下的等待、故障分类和原请求交付。主机用例与 GPU 进程验证分列于[待办主表](../../project/TODO.md#tp-04s11a)。

<a id="worker-resource-owner"></a>

### 7.81 本卡资源的持有和最终回收

| 本卡资源 | 负责模块与使用边界 |
| --- | --- |
| 模型权重及模型专有状态 | [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)用 C++ 持有模型实例。请求持有各自的卷积历史和递归状态，收尾只销毁该代上下文。权重保留到模型卸载。 |
| KV 页与共享前缀 | C++ 页池持有物理页，缓存索引保留可复用前缀。执行器对各层键值池核实本请求的页表与使用权，按代次归还或解除引用。 |
| 采样槽及上下文索引 | [公共 Worker](../../src/distributed/executor_batch.h)用 C++ 在本卡登记，普通归还与抢占均在确认后解除。相同编号可以分属不同池，同池同编号不能同时绑定两个请求。前缀重试可更换本请求上下文，不能把自己当作共享来源。 |
| 历史确认 | [本卡回执索引](../../src/distributed/release_history.h)仅保留 C++ 元数据。归还与解引用两份清单中同一池的同一个分配记录只能出现一次。不能核销其他请求的上下文，解除后仍共享的页数不能超过本代持有页数。 |

[Python 检查入口](../../test/distributed/run_release_history.py)在 --build 模式运行 [C++ 主机用例](../../test/distributed/release_history_check.cpp)。[TP-04S12a](../../project/TODO.md#tp-04s12a)检查资源身份和回执，连续请求的模型复用还需真实设备验证。未改变 CUDA C++ 算子或通信消息格式。

<a id="page-ownership-replay"></a>

### 7.82 独占尾页复用与共享前缀解除

- [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)用 C++ 在确认本卡设备访问结束、核实页池后记录本代使用权。各层 K 和 V 的同号页构成一项。上下文与可写页列入归还清单，冻结的前缀页列入解除清单，另计仍有活动持有者的页数。销毁请求上下文后再核对各层实际引用，成功才登记回执。物理编号只在本卡解释，历史回执不重复操作页池或刷新预算。
- [C++ 设备检查](../../test/distributed/request_references_check.cpp)在一个常驻模型实例内让 A、B 领取相同前缀，A 退出后 C 复用其尾页。重发 A 的归还指令并核实各卡占用。B 和 C 均继续生成，随后在同一实例上按相同前缀条件分别运行独立对照。只在显式索引诊断下导出首次归还清单，沿用原 CUDA C++ 前向和采样路径。
- [Python 设备入口](../../test/distributed/run_request_references.py)通过 --request-references-only 逐卡核对页表、解码输入、重复归还后的持有者和缓存再次领取，再按每条请求自己的采样记录依次执行 exact、top5、top5_near_tie。独立的 [Python 模拟检查](../../test/distributed/run_page_ownership.py)通过 --page-ownership-only --fixtures-only 只验证证据判定。验收范围分列于[主表](../../project/TODO.md#tp-04s14a)。

<a id="dense-state-slots"></a>

### 7.83 Qwen3.5 稠密模型的本卡专用状态槽

- [C++ 状态池](../../src/distributed/qwen35_state_slots.h)在模型加载时按本卡请求上限建立空闲表。卷积历史与递归矩阵同生共用，成对领取。各卡独立选择本地槽号，执行计划仍以请求 UUID、代次和上下文标识关联，不要求各卡槽号相同。
- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)为每次初始化绑定独占槽。前缀重试先核实旧槽的使用已结束，再换上下文。恢复或首次前向才按需申请 FP16 张量，逐层核对窗口和矩阵的实际占用，分别与本卡单槽预算比对。公共 KV 页池继续负责物理页。收尾确认设备访问结束后解除页引用，清除本代逻辑状态。完整的线性层分配留给[下一次领取](#dense-resident-slots)。
- [进程前向入口](../../src/models/qwen3_5.cpp)用 C++ 借用槽内逐层描述符，沿用 CUDA C++ 算子。状态槽不新增跨卡通信。未改变线程后端入口、MoE 实现或公共协议。
- [Python 检查器](../../test/distributed/run_page_ownership.py)核对每张卡两槽交替、前缀恢复进度和剩余占用。模拟证据见 [TP-04S18a](../../project/TODO.md#tp-04s18a)。[正式设备用例](../../test/distributed/request_references_check.cpp)通过 C++ 进程组执行，以[逐请求生成对照](../../test/distributed/run_request_references.py)和首次归还记录共同验证 [TP-04S18b](../../project/TODO.md#tp-04s18b)。跨卡延迟场景单独保留。

<a id="batch-workspace"></a>

### 7.84 多行采样分数的本卡工作区

- [C++ 工作区](../../src/distributed/batch_workspace.h)在执行器内按容量选择最小可用区域。每次借用独立计数，旧弱引用不能访问新批次。需要增长时只回收空闲区域，仍超预算则本次不提交。独占提交线程管理区域，消费者可持有输出别名。
- [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)按启动时已预留的最大采样行数限制总容量。多行结果按本卡词表宽度拼成 FP32 矩阵，在准备 KV 页前取得区域，首行产生后按需申请设备存储。CUDA Runtime 在当前流内逐行复制。单行沿用模型直接输出，中间 Prefill 不占拼接区。
- 末段提交持有区域至执行流确认，输出视图持有至[公共 Worker](../../src/distributed/executor_worker.cpp)完成必要的跨卡汇总和采样。取消或结束一条请求不会提前解除整批占用。卸载前核对访问已结束。稠密前向仍按批串行提交，此项没有开启并发前向或改变 CUDA C++ 算子。
- [主机用例](../../test/distributed/forward_completion_check.cpp)用 C++ 向量模拟设备存储，覆盖异步持有与非重叠写入。[Python 模拟检查](../../test/distributed/run_forward_completion.py)与[设备入口](../../test/distributed/run_qwen35_batch.py)共用记录判定。设备用例还需核对混排和独立执行的实际输出。验收按 [TP-04S27](../../project/TODO.md#tp-04s27) 分列。

<a id="worker-graph"></a>

### 7.85 公共图操作与本卡固定存储的保护

- [公共图管理器](../../src/distributed/worker_graph.h)用 C++ 管理本卡一个规格的预热、捕获、提交、完成与失效。模型在更新固定输入前检查流和占用，确认设备与通信完成后才能交付结果。借出的输出视图具有本次回放独立的引用计数。存在读者或设备任务时不得再次写入或销毁图。
- [CUDA Runtime 适配](../../src/distributed/worker_cuda_graph.h)管理原图和可执行实例。捕获体抛错时结束捕获并保留原错误。提交结果不明时禁止重复计算，销毁失败时停止释放固定缓冲区，沿用 Worker 隔离流程。
- [既有进程层执行入口](../../src/distributed/qwen3_layer.cu)用 CUDA C++ 准备模型输入和页表，向公共机制提供本卡前向，保持原有捕获时机、集合通信与回执。普通 TP 的兼容协议在请求收尾清理图，已有 Attention DP/EP 的图保留至卸载。公共管理器不依赖这些模型代码。
- [C++ 主机检查器](../../test/distributed/worker_graph_check.cpp)通过模拟运行时验证生命周期。[Python 检查入口](../../test/distributed/run_worker_graph.py)复核调用序列，模拟模式沿用现有会话测试。验证分列在 [TP-04AJ1](../../project/TODO.md#tp-04aj1)。暂未在 Qwen3.5 进程执行器中启用图，不能据此认定加载阶段捕获、动态选图或跨卡回放已通过。

<a id="decode-graph-plan"></a>

### 7.86 普通 Decode 批次选图与统一下发

- [C++ 规格检查](../../src/distributed/decode_graph_plan.h)复用加载能力报告。每个预热完成的规格声明 decode_graph_N，能隔离尾行的规格另报 decode_graph_pad_N。先按本次加载的槽位上限核对各卡报告，再由[加载校验](../../src/distributed/weight_validation.cpp)取交集。缺少共同补齐能力时仍可精确匹配。
- [协调器通信线程](../../src/distributed/process_group.cpp)在加载确认后保存交集，卸载和重建时清空。启用图时按实际行数精确优先，再选最小兼容规格。组配置 graphPadding 关闭时只选精确图。Prefill、混排、诊断、缺少可用规格以及可撤销的提前续算尾批使用 Eager。回收或恢复期间下发的独立批次沿用同一规则。
- [C++ 协议](../../src/distributed/executor_protocol.h)对图批次在普通真实行后追加 DGR1 和图行数。各卡接收相同顺序，空位只在尾部，不携带伪请求身份。旧 Eager 消息不变。[GPU Worker 控制逻辑](../../src/distributed/executor_worker.cpp)只核对下发规格，禁止自行换图、删行、降级或重发。设备规格由[稠密单卡执行器](#dense-single-graph)预热后上报。此处未更改 CUDA 算子。
- [Python 检查](../../test/distributed/run_decode_graph_plan.py)验证会话报告和原生结果。C++ 检查覆盖[协议与选图](../../test/distributed/decode_graph_plan_check.cpp)和[双卡能力交集](../../test/distributed/qwen35_validation.cpp)。验收范围见 [TP-04AK1](../../project/TODO.md#tp-04ak1)。

<a id="dense-single-graph"></a>

### 7.87 稠密单卡的单行普通 Decode 图

- [C++ 生成入口](../../tools/src/tp_generate.cpp)的 Qwen3.5 稠密 FP16 路径可显式指定 `--cuda-graph 1`，限定单设备、128 Token 页和 2048 位置。默认保持 Eager。单行指一条普通 Decode，即使当前有多个活动请求也以本轮真实行数选图。Prefill、混排、逐步分数诊断和不匹配的批次在提交前使用 Eager。
- [Worker 启动](../../tools/src/tp_worker.cpp)把本组开关交给 [C++ 公共执行入口](../../src/distributed/executor_worker.cpp)，加载时核对模型已发布的规格。[稠密执行器](../../src/distributed/qwen35_executor.cpp)在页池初始化后执行捕获，归还临时页并核查引用后重新读取预算。调整页池前销毁图，重建后重新捕获。最终准备成功才发布 `decode_graph_1`。启动时无法捕获按失败处理。
- [模型实现](../../src/models/qwen3_5.cpp)用 C++ 调用 CUDA Runtime 和既有 CUDA C++ 查表、全注意力、卷积及递归算子。单卡专用工作区持有固定输入、位置、页表和中间结果。每次提交前按顺序核对固定地址、重填实际元数据。FP16 卷积历史与 VK 布局递归矩阵在请求槽和图专用区之间同流复制，不绑定请求地址。FP32 分数归本轮输出所有。流完成、缓存写入顺序及实际布局确认后再推进进度。失败时按 Worker 故障处理，禁止本卡重发。
- [Python 验收](../../test/distributed/run_qwen35_graph.py)由[后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--qwen35-graph-only` 运行。设备模式对同一输入分别独立启动 Eager 和图模式。启用 `WEAVEINFER_QWEN35_GRAPH_TRACE_DIR` 回读图固定区的 Token、位置、页表和插入位置，结合采样记录核对上下步归属及卸载回放总数，逐请求执行生成三级比对。该诊断会增加数据回传，仅用于准确性与路径检查。模拟模式 `--fixtures-only` 只检查证据判定。见 [TP-04AJ2](../../project/TODO.md#tp-04aj2) 与 [TP-04AJ3](../../project/TODO.md#tp-04aj3)。

<a id="dense-graph-entry"></a>

### 7.88 单行图的 Python 入口与会话校验

- [模型工厂](../../tools/weaveinfer/process_tp.py)将 `--cuda-graph` 交给[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)。`run`、`chat`、`serve` 和 `server` 仍需显式选择进程后端。普通 DP 的开关由各副本分别传递。Qwen3.5 稠密图支持每副本 TP1 和[多卡 TP](#dense-tp-graph-entry)，未开启时仍运行 Eager。[服务入口](../../tools/weaveinfer/qwen3_process_server.py)在传递请求身份时沿用稠密模型语义，执行模式不改变 UUID。
- [单次与交互入口](../../tools/weaveinfer/qwen3_process_chat.py)使用同一开关。Python 校验模型类型、设备身份、启动与卸载报告中的模式和本卡规格。常驻会话同时校验重建时的能力一致性和请求结果的执行模式。C++ 仍按[普通 Decode 选图规则](#decode-graph-plan)决定每一批如何执行。会话报告中的 `decode_cuda_graph` 表示已启用图能力，核对实际回放须使用[设备证据](#dense-single-graph)。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--qwen35-graph-entry-only`。该 [Python 专项](../../test/distributed/run_qwen35_graph_entry.py)检查命令下发、服务监听前健康状态、单步生成和进程回收。设备模式下单步生成只需 Prefill，应有捕获和卸载记录且回放次数为零。模拟模式还覆盖伪造模式、规格缺失和卸载证据异常。见 [TP-04AJ2a](../../project/TODO.md#tp-04aj2a) 和 [TP-04AJ2b](../../project/TODO.md#tp-04aj2b)。

<a id="graph-exact-entry"></a>

### 7.89 关闭普通 Decode 图的批次补齐

- [Python 参数](../../tools/weaveinfer/util.py)默认允许安全补齐。[工厂](../../tools/weaveinfer/process_tp.py)、[单次与交互](../../tools/weaveinfer/qwen3_process_chat.py)、[HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py)可对支持公共图的执行器同时指定 `--cuda-graph --no-cuda-graph-padding`。[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)使用 `cuda_graph=True, cuda_graph_padding=False`，启动、重建和关闭时核对布尔回执。未开启图或走旧专有协议时拒绝关闭补齐。
- [C++ 协调器](../../tools/src/tp_generate.cpp)接收原生参数 `--cuda-graph-padding 0`，将组配置交给[选图逻辑](../../src/distributed/process_group.cpp)。关闭时只允许实际请求数精确匹配的规格。默认允许补齐也需要所有参与卡具备隔离能力。单行和双行精确规格均不声明尾行隔离能力。
- [检查入口](../../test/distributed/run_qwen35_graph_entry.py)复用 `--qwen35-graph-entry-only`。分别检查默认值与显式关闭、启动前拒绝不兼容选项、原生回执缺失或变化。检查范围见 [TP-04AK3a](../../project/TODO.md#tp-04ak3a) 和 [TP-04AK3b](../../project/TODO.md#tp-04ak3b)。多行批次的实际选择仍由 [TP-04AK3](../../project/TODO.md#tp-04ak3) 验收。

<a id="dense-pair-graph"></a>

### 7.90 稠密单卡双请求 Decode 图

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)开启普通 Decode 图且启动容量至少为两槽时，分别预热单行与双行图。各规格独占固定张量，临时 KV 页必须归还，重建池前统一销毁。最终核验后才上报 `decode_graph_2`。协调器按本轮真实计算行数选择规格。两行普通 Decode 只提交一次图，缩至一行改用单行图。
- [C++ 模型层](../../src/models/qwen3_5.cpp)通过 CUDA Runtime 从真实采样槽收集设备 Token，按本轮顺序重填位置和各行的实际页表。复用已有 CUDA C++ 的批量查表、全注意力、卷积和递归算子。线性状态按请求拷入图专用 FP16 张量，回放后按相同映射回写。输出按原顺序交给公共采样模块。图工作区和输出租约分别计入启动预算。
- [C++ 进度管理](../../src/distributed/qwen35_cache_state.h)在提交前同时撤销各行旧位置的可用性，只有设备完成、每层写入完整且所有行布局有效时才一起推进。图内失败则隔离本卡，不允许部分交付。诊断按请求导出各自页表切片，插入位置为追加后的尾页有效长度减一。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--qwen35-batch-graph-only`。[C++ 检查器](../../test/distributed/qwen35_index_check.cpp)单独核验整批位置失效与确认，设备模式通过正式进程组依次执行 127 和 128 Token 的两条输入、两轮换序解码和单请求续算。[Python 检查器](../../test/distributed/run_qwen35_batch_graph.py)读取实际回放次数、输入、页表、回执、采样和分数，按请求与相同计划的 Eager 结果逐级比较。`--fixtures-only` 仅检验报告判定。分项见 [TP-04AK1c](../../project/TODO.md#tp-04ak1c)、[TP-04AK1d](../../project/TODO.md#tp-04ak1d)、[TP-04AK1e](../../project/TODO.md#tp-04ak1e)。

<a id="dense-four-graph"></a>

### 7.91 稠密单卡四行图及三请求补齐

- [C++ 协调器](../../src/distributed/process_group.cpp)将关闭补齐的配置传给 [GPU 工作进程](../../tools/src/tp_worker.cpp)和[公共执行入口](../../src/distributed/executor_worker.cpp)。选图和接收指令时都要核对能力。关闭后保留精确四行图，三行走 Eager。
- [稠密执行器](../../src/distributed/qwen35_executor.cpp)在容量至少为四槽时捕获四行图。开启补齐且每池可用页数大于已承诺的最低容量时，各全注意力层 K、V 池单独持有相同末页号，将可分配页数减一后上报。预留页不参与请求分配、前缀命中和淘汰。物理存储统计仍包含该页，计算空闲量时仅扣除一次。余量不足时只声明精确规格。卸载时先确认设备访问结束，销毁图后归还末页。
- [C++ 模型实现](../../src/models/qwen3_5.cpp)使用 CUDA Runtime 和原有 CUDA C++ 算子。补齐时真实行只读写本请求状态，尾行输入、位置、卷积与递归中转区先清零，全注意力只使用专属页的第一个位置。回放后只复制前三行 FP32 分数与对应状态，公共采样器只接收三个真实请求。再次切到完整四行时，第四条请求使用自己的状态和设备输入。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--qwen35-graph-padding-only` 使用[C++ 进程组检查器](../../test/distributed/qwen35_index_check.cpp)执行 4 → 3 → 4。第四个请求退出，新请求在第三轮加入。[Python 验收](../../test/distributed/run_qwen35_graph_padding.py)分别运行精确模式和允许补齐模式，核对真实输入与补齐页、请求回执、贪心采样参数和结果槽，逐请求比较生成和同输入的三种缓存。设备用例需要实测容量至少多出一页，不能以 Eager 代替补齐回放。模拟和主机检查分别见 [TP-04AK2a](../../project/TODO.md#tp-04ak2a)、[TP-04AK2b](../../project/TODO.md#tp-04ak2b)，随机采样见[四行图随机流检查](#dense-four-random)。

<a id="dense-four-random"></a>

### 7.92 四行图随机流检查

- [C++ 进程组检查器](../../test/distributed/qwen35_index_check.cpp)复用 4 → 3 → 4 的独立上下文。第二个请求保持贪心，其余四个按请求指定不同种子。在同一配置下对比关闭补齐和开启补齐的实际采样。第四个请求归还后，第五个请求复用其结果槽并从自己的第一步开始。
- [Python 验收](../../test/distributed/run_qwen35_graph_padding.py)在 `--qwen35-graph-padding-only` 设备模式中增加 `random_four`。每次执行包含 16 次真实采样，其中 12 次抽取随机数。逐步核对请求、资源代次、上下文、输入与输出槽位，复算独立随机流，并按本次 FP32 分数核对选中 Token 与 CPU 参考值。贪心请求及补齐行不得产生抽样记录。
- 同一请求跨配置按生成三级规则比较，同输入历史下另核对三类缓存。模拟证据校验和设备执行分别见 [TP-04AK2e](../../project/TODO.md#tp-04ak2e) 和 [TP-04AK2d](../../project/TODO.md#tp-04ak2d)。

<a id="dense-tp-graph"></a>

### 7.93 稠密 TP 组的 CUDA Graph 预热与执行

- [C++ 生成入口](../../tools/src/tp_generate.cpp)和[工作进程](../../tools/src/tp_worker.cpp)允许显式启用进程 TP 普通 Decode 图。使用预先校验的稠密 FP16 分片和本副本 NCCL 组。默认开关保持关闭。自定义归约和逐层诊断仍不能与本路径组合。
- [执行器](../../src/distributed/qwen35_executor.cpp)和[公共启动归约](../../src/distributed/worker_collective.h)使用 C++、CUDA Runtime 和 NCCL。各卡完成常规预热后，先确认是否有卡报告容量不足，避免同组其他卡独自进入捕获。初次捕获使用最低页数，之后按包含图开销的本地预算逐轮取每池页数的组内最小值。所有卡使用同一目标作出保留或重建决定。重建时先销毁图，再替换页池、按相同顺序重新捕获。复核只能维持或收缩。仅在启动期进行这些确认，普通推理沿用已加载的能力交集。
- [Qwen3.5 稠密模型](../../src/models/qwen3_5.cpp)由 C++ 组织固定地址和回放，CUDA C++ 算子负责本卡计算。与进程 Eager 相同，词表分片查表和每层注意力、MLP 输出投影均在当前流调用进程组 FP16 SUM，投影先求和再加残差。按本卡头数维护缓存，输出本卡词表分数。分数汇总、公共采样和结果广播保留在图外。已提交的图失败后禁止本地重算。
- [Python 专项](../../test/distributed/run_qwen35_tp_graph.py)通过 `--qwen35-tp-graph-only` 在同一 TP 组对照 Eager 和 Graph，分别覆盖短输入、跨页、分块及只做 Prefill。逐卡检查启动页数收敛、共同能力、回放次数、设备输入、各自页表和退出回执，使用 Rank 0 汇总的分数核对生成结果。模拟范围见 [TP-04AL1b](../../project/TODO.md#tp-04al1b)，设备范围见 [TP-04AL1c](../../project/TODO.md#tp-04al1c)、[TP-04AL1d](../../project/TODO.md#tp-04al1d)。逐次通信张量的对照另见 [TP-04AL3](../../project/TODO.md#tp-04al3)。

<a id="dense-tp-graph-entry"></a>

### 7.94 多卡图的 Python 入口及能力核验

- [Python 单次入口](../../tools/weaveinfer/qwen3_process_chat.py)与[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)使用指定的设备序列和图参数。确认启动报告中的实际槽数，逐卡核对图规格及补齐所依赖的精确规格。共同能力须等于按 Rank 0 顺序计算的交集，单卡私有能力不进入共同计划。检查不需要新增一次状态查询。
- 常驻会话检查回收时的逐卡能力与启动快照是否一致。[服务入口](../../tools/weaveinfer/qwen3_process_server.py)保留相同开关语义。Python 负责配置及回执，选图和回放仍分别由 C++ 协调器和 GPU Worker 执行。
- [Python 验收](../../test/distributed/run_qwen35_tp_graph_entry.py)使用 `--qwen35-tp-graph-entry-only`，按 TP2 和 TP4 分别验证单次生成、run、chat、serve 和 server，包含关闭补齐的路径。单 Token 请求只经过 Prefill，这组用例核对进程身份、能力、结果和卸载，不计作 Decode 实测。详见 [TP-04AL1e](../../project/TODO.md#tp-04al1e)、[TP-04AL1f](../../project/TODO.md#tp-04al1f)、[TP-04AL1g](../../project/TODO.md#tp-04al1g)。

<a id="dense-tp-graph-order"></a>

### 7.95 多卡解码批次缩小与补入

- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)仅在显式开启多卡图诊断时，按 Worker 分目录记录多请求前向完成后的图规格、真实行数和逐行身份、位置。普通前向的图规格为零。诊断时等待本卡末项完成后再写文件，正常调度不增加查询或屏障。
- [C++ 进程组检查器](../../test/distributed/qwen35_index_check.cpp)在 TP2、TP4 各以相同输入执行两种模式。首轮四行回放后移除 D，把 C、A、B 重新排列。关闭补齐时三行执行普通前向，开启时第四行使用独立页。补入 E 后以 B、C、A、E 再次精确回放。每轮从批次回执核对各卡占用，仅在全部请求结束后逐卡检查归零。
- [Python 验收](../../test/distributed/run_qwen35_tp_graph_padding.py)由后台启动器的 --qwen35-tp-graph-padding-only 选择。核对每张卡的实际输入、页表、补齐元数据和回放次数。允许不同卡的物理页编号不同。分别执行全贪心和混合随机采样，对照根卡的逐步采样记录及结果槽，按请求比较两种模式。模拟范围见 [TP-04AL2a](../../project/TODO.md#tp-04al2a)，设备范围见 [TP-04AL2b](../../project/TODO.md#tp-04al2b) 和 [TP-04AL2c](../../project/TODO.md#tp-04al2c)。单卡延迟下的独立推进仍需单独验证。

<a id="dense-tp-graph-sum"></a>

### 7.96 单行解码图的逐次归约验证

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)仅在指定 WEAVEINFER_QWEN35_DECODE_SUM_DIR 后开启[本卡观察器](../../src/distributed/qwen35_decode_sum_trace.h)。加载时为每卡分配独立的页锁定主机缓冲区。按实际调用顺序保留查表、各层注意力和 MLP 输出投影的 FP16 输入及归约结果，形状均为 [1,1,H]。
- [CUDA C++ 公共归约](../../src/distributed/process_allreduce.cu)仍在前向流上执行 NCCL SUM。普通前向通过同一观察器逐次提交异步拷贝，图路径仅在单行捕获时记录拷贝节点。临时前缀及预热不记作回放。重建 KV 池后重新捕获并更新代次。每轮覆盖旧记录，复用已有的本卡完成确认后才写文件，销毁图后释放页锁定内存。诊断有额外搬运开销，不用于性能比较。
- [Python 专项](../../test/distributed/run_qwen35_tp_graph_sum.py)通过 --qwen35-tp-graph-sum-only 对照同组普通前向和图回放。按请求身份、位置、卡号及捕获代次验证证据。每次将各卡贡献按 FP64 求和后转 FP16，分别比较各卡输出。两路径的输入前缀一致时再按序比较贡献和结果，分歧后记录跳过的位置。缺失、非有限、身份或形状错误判失败，专属张量偏差记录告警，与生成三级判定分开。见 [TP-04AL3a](../../project/TODO.md#tp-04al3a)、[TP-04AL3b](../../project/TODO.md#tp-04al3b)、[TP-04AL3c](../../project/TODO.md#tp-04al3c)。

<a id="dense-tp-graph-peer"></a>

### 7.97 末卡延迟与收到计划后图失效

- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)仅在多卡图诊断目录已指定且显式启用 WEAVEINFER_QWEN35_TEST_GRAPH_PEER 时注入。在单行、已确认位置为 1 的 Decode 中，末卡暂缓 500 毫秒，其他卡按原有计划准备输入。delay 恢复正常前向，missing 让末卡在本地可用性检查时报告图失效，保留现有隔离和进程组中止流程。
- [C++ 模型执行路径](../../src/models/qwen3_5.cpp)在正式 CUDA Graph 提交前后记录两种事件。就绪表示输入准备指令已经提交且通过地址检查，提交返回不代表设备计算完成。验证其他卡能在末卡恢复前到达提交位置，允许集合通信仍有依赖。失效场景不销毁在用图，不要求其他卡在被中止前已从提交调用返回。
- [Python 验收](../../test/distributed/run_qwen35_tp_graph_peer.py)通过 --qwen35-tp-graph-peer-only 启动正式生成入口，分别运行 TP2 和 TP4。延迟后按正常生成标准比对。注入失效时检查原始错误、上一确认位置、不可复用标志、首个已接受的采样、无额外回放或普通前向重试、整组退出回执。模拟见 [TP-04AL2d](../../project/TODO.md#tp-04al2d)，设备验证见 [TP-04AL2e](../../project/TODO.md#tp-04al2e)、[TP-04AL2f](../../project/TODO.md#tp-04al2f)、[TP-04AL5a](../../project/TODO.md#tp-04al5a)、[TP-04AL5b](../../project/TODO.md#tp-04al5b)。

<a id="dense-tp-graph-fallback"></a>

### 7.98 多卡无兼容图时整批回退

- [C++ 进程组检查器](../../test/distributed/qwen35_index_check.cpp)使用五个请求槽，分别构造关闭补齐的三行批次和超过四行捕获范围的五行批次。先核对共同规格和下发前的选图结果，再通过正式批次接口执行一次 Prefill、倒序和正序各一次 Decode。结束后逐卡核对请求槽和 KV 页归零。
- [Python 专项](../../test/distributed/run_qwen35_tp_graph_fallback.py)通过 --qwen35-tp-graph-fallback-only 在 TP2、TP4 对照显式 Eager 与开启图后回退。各卡须按原排列收到完整批次，图回放计数均为零。按各卡的实际头数核对输入、进度、KV、卷积及递归状态，根卡核对采样和结果槽。生成采用三级比较，同一历史的张量差异单独记录，重复推进、历史覆写和证据缺失判失败。见 [TP-04AL4a](../../project/TODO.md#tp-04al4a)、[TP-04AL4b](../../project/TODO.md#tp-04al4b)、[TP-04AL4c](../../project/TODO.md#tp-04al4c)。

<a id="mtp-load"></a>

### 7.99 进程 MTP 配置与加载协商

- Python [模型入口](../../tools/weaveinfer/process_tp.py)、[单次生成](../../tools/weaveinfer/qwen3_process_chat.py)和[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)沿用 --mtp。省略和零沿用普通解码。正数表示每请求每轮候选上限，按无符号 32 位数传递。旧协议不支持时拒绝。重建、关闭和加载时都核对原始配置、逐卡报告和有效上限。
- [C++ 协调器](../../tools/src/tp_generate.cpp)在首次启动、容量重试及故障重建时使用同一上限。[加载协议](../../src/distributed/executor_protocol.h)仅在开启时于分块配置后、前缀配置前追加 MTP1 及上限。重复、零值、乱序、截断及误用于其他指令的配置均拒绝。
- [C++ Worker](../../src/distributed/executor_worker.cpp)把预测列为加载必需能力。执行器需要确认当前路径支持预测并报告 mtp 和唯一的 mtp_max_N。各卡通过 CAP1 报告各自的 N。[公共检查](../../include/distributed/mtp.h)在求交前逐卡验证，[生成控制](../../src/distributed/process_generation.cpp)取原始配置和各卡上限的最小值。候选上限不提高基本解码的启动门槛。尚未提供预测网络的执行器不得声明已启用，也不得忽略正数配置。
- [Python 参数和回执检查](../../test/distributed/run_mtp_capability.py)与[C++ 主机协议检查](../../test/distributed/mtp_capability_check.cpp)通过 --mtp-capability-only 分开执行。对应 [TP-04AM6a](../../project/TODO.md#tp-04am6a)、[TP-04AM6b](../../project/TODO.md#tp-04am6b)。实际权重、预测、验证和回退另行验收。

<a id="mtp-batch-plan"></a>

### 7.100 多 Token 预测批次计划与输入映射

- [C++ 批次协议](../../src/distributed/executor_protocol.h)保留 ExecuteBatch 原有行顺序、请求代次及位置。含预测时追加 MVR1，逐行给出候选数 K。预填充和普通解码行填零，整批没有预测时省略扩展。验证行的主模型位置数须为 K+1，步号对应首个待提交输出。禁止误用普通解码图或提前提交未知起点的续算。
- [C++ 进程组](../../src/distributed/process_group.cpp)在下发前核实本次加载的共同上限。[Worker](../../src/distributed/executor_worker.cpp)重新核对本卡能力，[批次输入](../../src/distributed/executor_batch.h)按 UUID、代次和位置找到本地上一步结果槽，按验证位置累加偏移。贪心和[随机验证](#mtp-random-review)共用计划格式和缓存提交边界。执行器未声明预测能力时不会收到验证行。
- [C++ 主机检查器](../../test/distributed/mtp_plan_check.cpp)通过[Python 启动器](../../test/distributed/run_mtp_plan.py)的 --mtp-plan-only 运行，核对混排、换序、普通帧兼容及非法计划拒绝。见 [TP-04AM4a](../../project/TODO.md#tp-04am4a)。此项验证计划传递到执行器的输入边界，候选生成、批量验证及结果回传单列。

<a id="mtp-greedy-output"></a>

### 7.101 贪心验证、缓存提交与逐 Token 交付

- [C++ 模型接口](../../include/distributed/model_executor.h)由执行器提供 K 个全局候选 ID、主模型 K+1 行分数及本卡前缀提交回调。所有参与卡须使用一致的候选序列。模型负责实际缓存恢复和归还，回调返回恢复后的总占用。
- [C++ Worker](../../src/distributed/executor_batch.h)在采样前核对整批行号、步号、代次和验证页增量。严格接受连续匹配的前缀，首次不同采用主模型结果，全部匹配时再取一行，遇到停止 ID 立即终止本请求。整批采样及通信检查通过后才提交各项缓存。回退或占用确认失败禁止发布进度。
- [C++ 批次回执](../../src/distributed/executor_protocol.h)按验证行附加 VMR1，核对起点、候选数、实际保留长度与匹配数。末个 ID 沿用普通结果字段，仅根卡额外发送此前的有效输出。[请求生命周期](../../include/distributed/request_lifecycle.h)将计划上界收缩至实际保留区间，[协调端](../../src/distributed/generation_round.cpp)核对停止边界并逐个交付。普通行线格式不变。
- [C++ 主机检查器](../../test/distributed/mtp_output_check.cpp)配合 [Python 运行器](../../test/distributed/run_mtp_output.py)的 --mtp-output-only，构造确定的分数选择及缓存回调，核验跨页、混排、停止位置、故障和多卡回执。见 [TP-04AN6a](../../project/TODO.md#tp-04an6a)。调度扩展、真实设备候选预测与混合缓存快照另行验证。

<a id="mtp-random-review"></a>

#### 随机 MTP 的拒绝采样与补采样

**接入范围。** 2026-12-30 用户确认 [TP-04AN8](../../project/TODO.md#tp-04an8) 纳入 M2。沿用 MTP 的显式开关和候选上限。正温度请求可在 Qwen3.5 稠密单卡、普通 TP 及 MoE 单卡上参与预测。Attention DP/EP 的限制不变。

**静态反例。** 设词表只有 A、B，温度为 1，Top-K 为 2，Top-P 为 1，无重复惩罚。主模型在首个验证位置给 A、B 的概率分别为 0.6 和 0.4，候选固定为 A。线程后端的 [Typical Acceptance 参数 qwen3_5.cpp:134](../../src/models/qwen3_5.cpp#L134-L135) 使[接受阈值 fastllm-cuda.cu:13858](../../src/devices/cuda/fastllm-cuda.cu#L13858-L13869)至多为 0.09。A 每次都通过检查，[提交逻辑 qwen3_5.cpp:14913](../../src/models/qwen3_5.cpp#L14913-L14941)直接输出 A，概率变成 1。只调整拒绝后的补采样无法纠正这个偏差。

**公共采样规则。** 贪心请求继续严格匹配。对随机请求，令 `p` 为按普通 Decode 的采样参数和有效历史处理后的主模型分布，`q` 为同一前缀下实际生成候选的分布。随机候选按 `q` 抽取。若候选由贪心选择，`q` 在该候选处为 1，其余为 0。

1. 依次验证候选 `x`，以 `min(1, p(x) / q(x))` 的概率接受。合法候选满足 `q(x) > 0`。
2. 首次拒绝时，对词表中每个 Token 计算 `max(p - q, 0)`，归一化后抽取一个替代 Token。本轮在此结束，按[缓存回退规则](QWEN35_PROCESS_MIGRATION.md#mtp-cache-rollback)撤销无效后缀。两分布相同时全部接受，无需归一化零残差。
3. 全部接受且未停止时，从主模型第 K+1 行采样。逐个检查停止条件，丢弃的后缀不得推进已提交的生成步或缓存。

**公共执行路径**

| 模块 | 实现与边界 |
| --- | --- |
| C++ 协调器 | [连续调度 generation_round.cpp:251](../../src/distributed/generation_round.cpp#L251)和[同步生成 process_generation.cpp:939](../../src/distributed/process_generation.cpp#L939)按每个请求的预测就绪额度、生成长度、页和 Token 余量确定 K。仅验证行消耗新增的主模型预算 |
| C++ Worker | [executor_worker.cpp:269](../../src/distributed/executor_worker.cpp#L269)按请求代次、结果槽和生成步绑定候选回调。[executor_batch.h:19](../../src/distributed/executor_batch.h#L19)用同一请求种子的步内序号 0、1、2 分别产生主模型或补采样、候选和接受用的随机数。预测在副本上预读，按实际输出步推进，抢占后从已接受长度重建 |
| C++ 模型执行器 | [稠密 qwen35_executor.cpp:2814](../../src/distributed/qwen35_executor.cpp#L2814)与 [MoE qwen35_moe_executor.cpp:164](../../src/distributed/qwen35_moe_executor.cpp#L164)各自执行预测网络，按顺序将分数交给公共采样器。预测使用此前输出与当前候选前缀，验证使用此前输出与本轮已接受前缀 |
| CUDA C++ 公共采样与 NCCL | [executor_sampling.cu:172](../../src/distributed/executor_sampling.cu#L172)在重复惩罚、温度、Top-K、Top-P 处理后按全局 ID 保留实际候选概率，执行接受判断及补采样。普通 TP 由 Rank 0 选择并广播候选和最终 ID，各卡按相同的连续前缀更新本卡状态 |
| C++ 回执与缓存 | [executor_batch.h:634](../../src/distributed/executor_batch.h#L634)核对验证序列与设备候选一致。[executor_batch.h:506](../../src/distributed/executor_batch.h#L506)沿用逐位置提交规则。发生拒绝时该候选的残差为零，补采样 ID 必然不同。回退完成后才发布进度 |

[预热阶段 executor_worker.cpp:735](../../src/distributed/executor_worker.cpp#L735)仅在采样卡按请求槽数乘以模型实际候选上限预留 FP64 词表行，每行字节数向上对齐到 256。行由当前请求独占，验证时原地写入残差。容量不足以保留候选分布时，先重新核算基础采样空间。启用普通抽样回放诊断或没有分布空间时，采样卡将随机请求的下一轮预测额度置零。普通 TP 按各卡回执最小值执行，原采样参数保持不变。候选已参与计算后若出现无效概率或设备故障，按失败处理，禁止重发该步。

**检查入口。** Bash 后台入口的 `--mtp-plan-only` 和 `--mtp-budget-only` 覆盖随机流恢复、两种调度入口及未就绪回退。`--logits-only` 由 C++ 检查器在单卡、TP2、TP4 上验证相同分布、按概率比接受、支持集不相交和残差补采样。[Python 正式进程用例 run_mtp_random.py:21](../../test/distributed/run_mtp_random.py#L21)通过 `--mtp-random-only` 检查全词表、截断加重复惩罚和剩余长度不足三个场景。稠密模型指定 `--world 1`、`2` 或 `4`，MoE 指定 `--world 1`。模拟报告检查单独使用 `--fixtures-only`。

**验证范围。** 用固定分布核对相同分布、支持集不相交、首位拒绝、中途拒绝、全接受、提前停止及回退后的生成步和缓存。确认正式入口实际执行了随机 MTP，再用多组种子对照普通 Decode 的条件频率。分布一致不要求两条路径在同一种子下逐 Token 相同。统计判据待验收前确定，吞吐和延迟单独测量。

<a id="mtp-scheduler-budget"></a>

### 7.102 逐请求预测额度与主模型预算

- [C++ Worker](../../src/distributed/executor_batch.h)在提交本代前缀及采样进度时，同时记录模型已对齐的下一轮候选上限。它须对本轮所有可能保留的位置都成立。每张卡独立检查本卡额度。[批次回执](../../src/distributed/executor_protocol.h)只在额度为正时附加 MRD1，协调器取所有参与卡的最小值，缺失按零处理。普通解码后也重新评估，不继承抢占前的值。
- [C++ 协调端](../../src/distributed/generation_round.cpp)先安排基本解码、预填充和首块，再按执行顺序分配余量。[预算账本](../../include/distributed/generation_budget.h)只追加 K 个验证位置，优先使用尾页及已空闲页，并更新本请求的下一步增长预留。已开始验证的未匹配后缀仍计入本轮计算。提交前取消才撤回完整计划。启动下限沿用最大并发数减一加最小合法预填充长度。
- [同步生成入口](../../src/distributed/process_generation.cpp)复用同一账本和结果校验。逐请求上限同时受用户配置、执行器能力、回执、长度和剩余资源限制。预测验证支持贪心与[随机采样](#mtp-random-review)，完整分数诊断沿用普通解码。验证结果确认前不提前提交后继批次。多卡恢复与首块并行且恢复页数还未确认时，保留恢复额度。
- [C++ 预算检查器](../../test/distributed/mtp_budget_check.cpp)和 [Python 运行器](../../test/distributed/run_mtp_budget.py)通过 --mtp-budget-only 检查主机侧预算、主模型计数、连续生成和真实协议帧的多卡合并。模拟回执只用于驱动公共调度，不代表设备预测资源已可用。见 [TP-04AP1a](../../project/TODO.md#tp-04ap1a)。

<a id="mtp-dense-weights"></a>

### 7.103 Qwen3.5 稠密预测层的权重布局

- [C++ 文本配置](../../src/distributed/qwen35_config.cpp)只在显式启用预测时要求一层稠密预测网络，层数与可连续预测的候选数分开处理。[C++ 加载计划](../../src/distributed/qwen35_checkpoint.cpp)将 15 个预测源张量组装为 12 个目标。输入投影按 [H, 2H] 和各归一化参数完整复制，预测层的全注意力和 MLP 按本卡头及通道切分，沿用同版的 QKV 与 Gate/Up 融合顺序。主干层序列、输入词表与输出头的绑定保持不变。
- 预读时未获得预测开关的 Worker 收到正式配置后重新核对文件身份和源计划，只复用仍然匹配的预读数据。协调器据配置复核每张卡实际读取的分片。[C++ 设备装载](../../src/distributed/qwen35_weights.cpp)沿用 FP16 投影与 FP32 归一化的分配和容量检查。只有预测前向、状态与验证都已接通的执行器才能声明可执行能力。
- [Python 权重夹具](../../test/distributed/run_mtp_weights.py)通过 --mtp-weights-only 独立枚举文件区间和目标数据。[C++ 权重检查器](../../test/distributed/qwen35_weight_check.cpp)分别支持主机原始字节和 CUDA 单卡回读指定分片。后者不执行多卡计算。验收拆分见 [TP-04AM5a](../../project/TODO.md#tp-04am5a)、[TP-04AM5b](../../project/TODO.md#tp-04am5b)、[TP-04AM5c](../../project/TODO.md#tp-04am5c)。

<a id="mtp-dense-process"></a>

### 7.104 Qwen3.5 稠密单卡预测、验证和混合缓存回退

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)在 FP16 单卡 Eager 路径按加载选项启用一层预测网络。线性注意力 K 头宽度须为 128，卷积窗口为 4。序列算子最多支持 6 个位置，本执行器最多预测 5 个候选，实际数量还受用户上限和本轮调度预算约束。按并发上限和候选上限同时预留临时窗口、递归矩阵、独立预测 KV、隐状态和分数空间。关闭时不创建预测历史。多卡执行见第 7.106 节，图执行独立验收。
- [同版 C++ 模型](../../src/models/qwen3_5.cpp)在 Prefill 中将归一化隐状态与后继 Token 配对，分块边界仅使用已知提示词。待采样的位置保存末行隐状态，下一步直接读取本卡结果槽中的 X。后续候选依次依赖前一次预测的 ID 和隐状态。预测层暂时追加的后缀只用于本条预测链。普通 Decode 也按位置维护预测历史。缺少停止条件、恢复的前缀缺少预测历史或无法保存本轮随机候选分布时使用普通解码。
- 主模型一次前向验证同一请求的 X 和 K 个候选。[CUDA C++ 算子](../../src/devices/cuda/fastllm-cuda.cu)为每个可回退位置写入 FP16 卷积历史和递归矩阵。[Worker 完成流程](../../src/distributed/executor_batch.h)按本批紧凑分数行采样，确认输出后由[进程缓存位置](../../src/distributed/qwen35_cache_state.h)提交有效前缀。若保留 M 行，部分接受时恢复下标 M−1 的两份快照，只释放整页无效的独占 KV。全部接受时直接使用完整主模型状态。预测层根据保留的真实隐状态重建对应后缀。最后一个新输出留到下一轮，页容量在所有保留操作结束后读取。
- [Python 对照检查](../../test/distributed/run_mtp_process.py)通过 --mtp-process-only 分开检查模拟证据和正式生成。设备检查使用相同提示词、分块和缓存策略，核对真实候选、采样槽、页数、主模型及预测位置和逐级 Token 比对。--mtp-output-only 另行检查 C++ 主机提交、回退失败与回执。各层设备张量一致性和性能另行验证，见 [TP-04AO7](../../project/TODO.md#tp-04ao7)。

<a id="mtp-cache-evidence"></a>

### 7.105 MTP 与普通 Decode 的逐层缓存对照

- [C++ 进程执行器](../../src/distributed/qwen35_executor.cpp)在各层状态校验完成、位置提交前导出实际消费的 ID、完整有效 KV、卷积历史和递归矩阵。只有显式指定诊断目录才回读设备数据。验证发生截断时使用实际保留的长度。
- [Python 对照工具](../../test/distributed/run_mtp_cache.py)通过 --mtp-cache-only 调用[同一正式生成入口](../../test/distributed/run_mtp_process.py)，分别启用和关闭预测。逐侧核对采样身份、区间、输入和原有 KV 的逐位稳定性。以相同输入历史的提交末端对齐，按逻辑 K、V 轴还原转置的递归矩阵。各张量独立记录误差、非零差异数和首次差异，数值告警与三级生成检查分开。输入分歧后跳过异历史对照，没有任何可比验证步时证据不足。
- 仅在实际拒绝候选、保留后的状态和后续至少一步均有同历史对照时，记录回退续算覆盖。自然生成未出现拒绝时保留未覆盖标记，不能据此通过 [TP-04AO7](../../project/TODO.md#tp-04ao7)。模拟记录和设备对照分别见 [TP-04AO7a](../../project/TODO.md#tp-04ao7a)、[TP-04AO7b](../../project/TODO.md#tp-04ao7b)。

<a id="mtp-tp-eager"></a>

### 7.106 稠密 TP 的预测和验证

- [公共 C++ Worker](../../src/distributed/executor_worker.cpp)在启用预测时向执行器绑定本地候选选择回调。每卡在结果区尾部预留一个 FP32 临时槽并计入启动预算。预测与最终采样按执行顺序独占词表汇总区。临时槽与所有请求的上轮输出分开，回调返回时已确认该步广播，下一次预测可复用。
- [Qwen3.5 稠密 C++ 模型](../../src/models/qwen3_5.cpp)在各卡读取分片 Embedding，按本地头执行预测注意力。Attention 输出和 MLP Down 的局部乘积均沿用主模型的 FP16 规约，各自只加一次残差。按本地头数为每个活动预测上下文预留独立 KV，首次写入直接分配完整部署长度，避免扩容时旧分配和新分配同时存在。
- [公共 CUDA C++ 采样](../../src/distributed/executor_sampling.cu)按全局词表 ID 执行贪心选择或[随机拒绝采样](#mtp-random-review)。预测层与主模型每次选择均由 Rank 0 计算并经 NCCL 广播。各卡独立比较相同候选与同一主模型输出，逐个判断停止条件。仅根卡返回有效输出，各卡确认接受数、实际保留位置和资源占用，协调器核对后才能推进。
- [稠密 C++ 执行器](../../src/distributed/qwen35_executor.cpp)仅在显式启用诊断时回读各卡验证结束后的设备槽。[Python 对照工具](../../test/distributed/run_mtp_tp.py)通过 --mtp-tp-only 在相同的 TP2 或 TP4 组上对照两次 Eager 生成，核查实际候选、末次输出、各卡页数、预测 KV 长度和三级生成结果。关闭 EOS 以保持固定长度，停止词、逐层张量和图回放独立验收。见 [TP-04AQ3a](../../project/TODO.md#tp-04aq3a)、[TP-04AQ3b](../../project/TODO.md#tp-04aq3b)。

<a id="mtp-graph-fallback"></a>

### 7.107 MTP 验证的 Eager 回退与普通解码回放

- [C++ 选图规则](../../src/distributed/decode_graph_plan.h)把普通单步图限定在全批 K 均为零、每行只消费一个位置的 Decode。当前尚未发布主模型验证图。只要计划中有候选，整个 TP 组保留各请求的 K、顺序和范围，按原计划执行 Eager 验证。即使所有行长度相同，也不能套用同请求数的普通图。已下发的图若失效仍按故障中止。
- [稠密执行器](../../src/distributed/qwen35_executor.cpp)允许同时配置 MTP 和普通解码图。预算只允许普通解码时，[C++ 模型](../../src/models/qwen3_5.cpp)在图外使用本卡真实输入推进该请求的预测 KV。普通图回放成功后从固定 FP16 缓冲区按真实行提取归一化隐状态，确认复制完成后才提交进度及下一轮可预测上限。填充行和没有预测历史的请求均跳过。CUDA C++ 前向和设备采样沿用现有实现。
- [主机计划检查](../../test/distributed/mtp_plan_check.cpp)补齐等长验证、不等长验证和普通解码共用同一张三行普通图能力的边界。[Python 对照工具](../../test/distributed/run_mtp_graph.py)通过 --mtp-graph-only 在 TP1、TP2、TP4 上检查各卡回放、实际设备输入、预测 KV 和生成结果。每个输入位置必须恰好由一次验证保留或一次普通回放覆盖。证据判读与设备验收见 [TP-04AQ6a](../../project/TODO.md#tp-04aq6a)、[TP-04AQ6b](../../project/TODO.md#tp-04aq6b)。主模型验证图的捕获和匹配仍按 [TP-04AQ4](../../project/TODO.md#tp-04aq4)、[TP-04AQ5](../../project/TODO.md#tp-04aq5)独立推进。

<a id="mtp-stop-evidence"></a>

### 7.108 预测验证中的逐 Token 停止对照

- [Python 设备对照](../../test/distributed/run_mtp_stop.py)通过 --mtp-stop-only 选择 TP1、TP2 或 TP4 组。先在关闭 EOS 和预测的普通进程入口生成 12 个 Token，选定从指定位置起首次出现且早于长度上限的一个 ID。随后两侧重新启动，各自按相同提示、停止 ID 和原长度上限独立生成。缺少可用停止 ID 时保留证据并报告失败。
- [公共 Python 比对](../../test/distributed/generation_alignment.py)要求两侧在指定位置首次命中 EOS，逐步核对采样文件、完整词表分数和三级生成结论。原有定长和首步停止检查保持独立。[验证记录检查](../../test/distributed/run_mtp_process.py)按原计划的长度上限确定候选数量，按实际输出确定保留范围。若停止词本身就是匹配候选，接受数包含该词。[多卡检查](../../test/distributed/run_mtp_tp.py)按实际保留终点定位末次输出，逐卡检查设备槽，防止多取一个 Token。
- 沿用进程后端 C++ 停止与回收流程及 CUDA C++ 采样。模拟判读见 [TP-04AN7a](../../project/TODO.md#tp-04an7a)，设备对照见 [TP-04AN7b](../../project/TODO.md#tp-04an7b)。设备运行只记录实际命中的停止分支，长度与上下文边界仍由 [TP-04AN7](../../project/TODO.md#tp-04an7) 单独跟踪。

<a id="tp-ahead-window"></a>

### 7.109 普通 TP 提前一轮 Decode

- [C++ 常驻调度](../../src/distributed/generation_round.cpp)复核每行的请求、代次、全部参与卡的已知资源状态和副本预算。只在本轮全体都有采样输出且下一轮均可单步 Decode 时提前提交。初始分配及抢占重算均保留停止 ID 和原期限。开启 MTP 时继续等待实际保留范围。
- [C++ 通信线程](../../src/distributed/executor_window.h)向同组连接发相同的两轮计划，按就绪顺序读取，首轮通过整组核对后即可交付。提前计划与随后撤销都引用原始续算行号。[回执协议](../../src/distributed/executor_protocol.h)逐卡核对身份、位置、跳过掩码和用量，只有根卡回传 Token。整组校验失败时隔离该组。
- [C++ GPU Worker](../../src/distributed/executor_worker.cpp)在前一轮本卡样本就绪后复核设备结果槽，合并撤销、到期和 EOS。此时各卡可能收到不同的撤销消息。[CUDA Runtime 与 NCCL](../../src/distributed/worker_collective.h)借用上一步已用完的词表汇总区，对每个原始行的一个有效标记取最小值。包括本卡全部跳过的情况，所有参与卡得到相同排列后才能执行依赖这些行的集合通信。只在已提交的多卡续算中协商一次，普通首轮不增加屏障。
- 开始协商后到达的撤销由协调器在交付前复核。已执行的失效行仍要确认本卡占用和收尾，不推进输出。首轮按已确认的共同规格选图，续算行可能缩减，沿用 Eager 路径。
- [Python 后台入口](../../test/distributed/run_tp_window.py)通过 --tp-window-only 区分 [C++ 主机协议](../../project/TODO.md#tp-04o2f)、[合成记录判读](../../project/TODO.md#tp-04o2g)与[常驻设备对照](../../project/TODO.md#tp-04o2h)。排队记录只能证明提前接收，性能收益须另行测量。

### 7.110 副本启动选档与最小分块重试

- [C++ 协调器](../../tools/src/tp_generate.cpp)把同一副本的有序设备快照传给[公共选择器](../../include/distributed/startup_schedule.h)。每张卡按自身型号和总显存分别选档，再分别取并发数与每轮预算的最小值。独立副本各自计算。显式配置优先，硬件初值仍须通过本组各卡实际加载和预热。
- [C++ 生成流程](../../src/distributed/process_generation.cpp)加载后核对一个最小 Prefill 块和其余槽各一步 Decode 的总预算。若要重算，协调器记录执行器要求的最小块长，先调整自动项，再按原设备重建。后续工作区不足时不越过这个下限。显式参数冲突或重复报告相同缺口时停止重试。
- [Python 服务适配](../../tools/weaveinfer/qwen3_process_chat.py)按回执顺序核对调整原因、组内进程身份和最低预算，不从错误字符串解析块长。推理轮次不新增状态查询。后台入口 --replica-schedule-only 分别覆盖 [C++ 选择](../../project/TODO.md#tp-04ae2a)、[模拟应答](../../project/TODO.md#tp-04ae2b)和[启动实测](../../project/TODO.md#tp-04ae2c)。

<a id="mtp-rounds"></a>

### 7.111 常驻多请求的预测预算与逐卡恢复

- [C++ 调度器](../../src/distributed/generation_round.cpp)沿用先基本计算、再追加预测的顺序。开启进度诊断时，按请求记录每次追加 K 个验证位置后的余额。普通批次、重算首块与归还期间的独立续算均先报告基本任务。提交前撤回按完整宽度退账，执行后拒绝候选只修正保留位置。
- [C++ 协调入口](../../tools/src/tp_generate.cpp)把预测事件写入现有诊断流。记录不增加 Worker 指令或 GPU 同步。[主机检查](../../test/distributed/mtp_budget_check.cpp)用同一请求的余额差核对下发的候选数，整批再核对提交总量。
- [Python 后台检查](../../test/distributed/run_mtp_rounds.py)使用 --mtp-rounds-only。按会话内序号、UUID、上下文和生成步关联预算、实际提交与各卡保留记录。逐请求确认真实输入、接受前缀和缓存位置，对照同一常驻会话的独立和并发输出。分别记录[模拟判读](../../project/TODO.md#tp-04ap1b)与[正式设备对照](../../project/TODO.md#tp-04ap1c)。

<a id="tp-disk-prefix"></a>

### 7.112 稠密 Qwen3.5 进程的磁盘前缀回载

- [Python 启动配置](../../tools/weaveinfer/hicache.py)默认关闭磁盘层。开启分层缓存后，同时提供 `--hicache-disk-dir` 和 `--hicache-disk-bytes`，指向已有的本机绝对目录并限制实例在本机写入的缓存数据总字节数。沿用写穿或选择性写穿，保留 CPU 驻留层。[C++ 启动解析](../../src/hicache.cpp)按本机 Worker 总数均分，普通 DP 使用所有副本的总卡数。不能用磁盘空间增大 GPU 常驻容量或降低请求最低需求。
- [C++ 磁盘目录](../../src/distributed/worker_disk_prefix.h)只在本卡本次模型加载期间有效。临时文件创建后立即解除目录项，完整页与快照分别按完整 Token 历史和位置检索。只备份已经完成写穿的对象。文件按容量循环写，先撤销重叠索引再写入，全部写完才发布。清空时撤销目录并截断文件，卸载或进程退出时关闭。损坏检测只用于临时文件的意外错误。此路径使用同步文件读写，未验证延迟收益，不提供重启复用。
- [C++ 公共前缀恢复](../../src/distributed/worker_host_prefix.h)优先使用显存和 CPU，按需从磁盘读入[共用主机预算的槽位](../../src/hicache_store.cpp)。预算锁仅用于取得槽位，读文件不持锁。缺页、短读、校验失败或中转空间不足时不发布该对象。KV 段遇缺口停止延长，快照缺失时仍可检查其他完整位置。模型布局留在执行器进程内，不从磁盘读取指针。
- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)沿用同一次 TP 恢复位置协商。已驻留页借用引用，CPU 与磁盘来源只为缺少的物理页领取一次目标页。线性状态按共同位置恢复到请求私有空间。[CUDA C++ 传输](../../src/devices/cuda/hicache_transfer.cu)沿用现有主机到设备路径，完成后才更新恢复进度。
- [Python 后台入口](../../test/distributed/run_disk_prefix.py)使用 `--disk-prefix-only`。分别跟踪[模拟启动与记录判定](../../project/TODO.md#tp-04l18b4a)、[原生文件与中转预算](../../project/TODO.md#tp-04l18b4b)和[实际 TP2 恢复](../../project/TODO.md#tp-04l18b4)。真机用异前缀挤出种子副本，逐卡检查来源、页表和同位置快照，并对比清空后的生成。若压力未触发预期的磁盘读取，该用例失败。

<a id="tp-lm-head"></a>

### 7.113 输出词表分片和采样分数的逐列核对

- [C++ 权重加载](../../src/distributed/qwen35_checkpoint.cpp)核对每张卡的实际输入和输出词表区间、隐藏维度及权重绑定。稠密进程继续采用连续有效行切分。共享权重时使用同一段输入表，独立输出权重使用同一组全局行号。
- [C++ Worker](../../src/distributed/executor_worker.cpp)仅在指定采样记录目录且设置 `WEAVEINFER_TRACE_VOCAB_SHARDS=1` 时，在已有同步采样完成后用 CUDA Runtime 读取本卡原始 FP32 有效列。每份记录附带请求、代次、上下文、生成步、Rank、有效范围、步长和本卡收到的 Token。常规路径不回读本地分数，不更改集合通信和采样次序。[词表汇总](../../src/distributed/vocabulary_logits.h)沿用 NCCL AllGather 和 CUDA 设备拷贝去除填充。
- [Python 判读](../../test/distributed/run_lm_head.py)从实际加载回执独立复算区间，在每个生成步逐位核对本卡分数和 Rank 0 完整词表的对应列。搬运造成位模式变化、缺少任意卡、步号错配或混入填充均为功能故障。生成结果另按每请求三级规则判定。
- [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--lm-head-only`。仅提供 `--fixtures-only` 时检查[合成证据](../../project/TODO.md#tp-04af1)。指定已有产物、模型和架构时分别检查[实际 TP2、TP4](../../project/TODO.md#tp-04af)。诊断增加设备回读和文件写入，不能用于性能计时。

<a id="kv-residency"></a>

### 7.114 完整历史的最低驻留量与入队判定

- [C++ 协调器](../../src/distributed/process_generation.cpp)在请求进入等待队列前，用实际输入长度除以每页 Token 数并向上取整，逐卡对照必需页池上限。开启 `WEAVEINFER_GENERATION_PROGRESS_TRACE=1` 时记录 UUID、输入长度、最大输出数、页大小、最低页数、共同上限和超限判定。服务上下文长度另行校验。
- 当前稠密路径的全注意力层仍需完整历史。GPU 共享页、CPU 及磁盘备份改变本轮新增或回载的页数，完成 Prefill 时都要具备全量页。分块只改变增长过程。沿用 CUDA C++ 前向和 C++ Worker 的逐层页表记录，无新增跨卡查询。
- [Python 验证](../../test/distributed/run_kv_residency.py)使用 [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh) 的 `--kv-residency-only`。配合 `--fixtures-only` 验证[合成证据](../../project/TODO.md#tp-04l22d1)。使用已有产物和模型时，TP2 分别核对页边界、输出上限、分块累计和异构卡容量。分层场景在命中前插入超限请求，要求拒绝不产生前向记录，随后复用原会话核实缓存来源，并与清空后的结果逐请求对照。设备诊断不用于计时。

<a id="tp-rank-draining"></a>

### 7.115 将逐卡在途回收进度交给控制线程

- [Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)通过 C++ 和 CUDA Runtime 检查执行流及事件。仍有在途访问时保留原上下文。[Worker](../../tools/src/tp_worker.cpp)继续使用现有进行中通知，首次检查已经完成则直接发送最终确认。
- [C++ 通信线程](../../src/distributed/process_group.cpp)先核对连接、会话、原指令序号和完整请求体，冻结本卡补发，再通过[同一事件队列](../../include/distributed/scheduler_wake.h)投递在途通知。普通回收和与独立计算交错的回收都适用。单卡和多卡都可以在事务完成前唤醒控制线程。
- [调度控制线程](../../src/distributed/generation_round.cpp)按请求、代次和卡号更新[生命周期](../../include/distributed/request_lifecycle.h)。在途只进入 `DRAINING`，不恢复预算。收到已核实的零占用时依次确认 `QUIESCENT`、`RELEASED`。末卡由整组结果确认。断连时保留已确认归还，隔离未确认的卡。诊断开关开启时，[C++ 常驻入口](../../tools/src/tp_generate.cpp)分别记录在途与独立归还。
- [C++ 回收进度检查](../../test/distributed/release_progress_check.cpp)在另一卡尚未回复时先取走在途事件。[交错批次检查](../../test/distributed/release_batch_check.cpp)覆盖单卡、两卡、四卡、多卡同时在途、直接归还、错序和超时。Python 分别核对[回收](../../test/distributed/run_release_progress.py)和[交错批次](../../test/distributed/run_release_batch.py)报告。使用原有的 `--release-progress-only`、`--release-batch-only` 后台入口，合成证据和实际主机运行分别验收。

<a id="tp-rank-progress"></a>

### 7.116 控制线程接收早到的计算进度

- [C++ 通信线程](../../src/distributed/process_group.cpp)按就绪顺序核对连接、会话、指令和消息类型。[批次协议](../../src/distributed/executor_protocol.h)在多卡异步计算中立即解码先到卡的完整消息体。回执只在原计划和原事务内保留，整组到齐后按 Rank 移入汇总。末卡直接随整组解析。单卡、同步调用和全组采样失败沿用原有结果路径。
- [交接区](../../include/distributed/scheduler_wake.h)按卡通知，携带请求 UUID、代次、起点、本卡完成位置、占用和跳过标记，不传递采样结果或可用额度。[服务事件等待](../../tools/src/tp_service_io.h)和[调度控制线程](../../src/distributed/generation_round.cpp)在同一副本处理，核对词表与本卡逻辑页数。仅整组结果通过一致性校验后才能推进请求、发布 Token 或恢复预算。
- [提前计算](../../src/distributed/executor_window.h)的首批和续算分别交接。恢复期间的独立批次不能替代前缀协商。归还与计算交错时按当前未完成的凭据投递。[常驻入口](../../tools/src/tp_generate.cpp)仅当开启进度诊断时记录逐卡行。正常路径不增加跨进程指令、设备同步或集合通信。
- [C++ 主机检查](../../test/distributed/tp_window_check.cpp)用本地套接字在根卡暂停回包时取出同一批次的进度，覆盖行序变化、跳过与过期帧。[交错回收检查](../../test/distributed/release_batch_check.cpp)在 TP4 下先等控制线程核对 Rank 3 进度，再允许其余卡回包，并核对异常归属及整组交付。后台入口分别使用 `--tp-window-only` 和 `--release-batch-only`。仅 [Python 合成报告](../../test/distributed/run_release_batch.py)通过不能证明真实接收时序或性能。

<a id="tp-moe-ep-shards"></a>

### 7.117 Qwen3.5 MoE 在 Attention TP=1 下的本卡权重

- [MoE 专用 C++ 读取器](../../src/distributed/qwen35_moe_shard_loader.cpp)独立校验未量化的文本层和完整专家集合。[计划](../../include/distributed/qwen35_moe_shard_loader.h)以 EP 组内编号确定本卡专家。每层可用独立矩阵或按专家打包的三维矩阵，同层禁止混用。按首维截取打包专家，保留 Gate/Up 和 Down 的原始轴序。分离矩阵按全局编号过滤。其他卡的专家只检查元数据。
- 每卡完整读取输入和输出词表、两类注意力、归一化、路由器、配置中存在的稠密 MLP、共享专家及其门控。绑定的输出若未单独存放，复用输入矩阵。视觉和 MTP 权重不进入本次文本计划。只复用[公共 C++ 索引](../../src/distributed/checkpoint_index.h)和[区间读取](../../src/distributed/weight_loading.cpp)，不调用其他模型的专有实现。
- [C++ 分片检查入口](../../tools/src/tp_shard_check.cpp)显式指定 `--model-type qwen3_5_moe` 时使用该读取器，`--world-size` 和 `--rank` 代表 EP 组大小及组内编号。指定 `--output` 才实际读出原始字节。未指定模型类型时保留已有入口行为。
- [Python 专项](../../test/distributed/run_qwen35_moe_shards.py)通过后台启动器的 `--qwen35-moe-shards-only` 入口运行。`--fixtures-only` 检查证据审计器，`--build` 指向已有产物时核对实际 C++ 读取、错误原因和退出码。EP4 分别核对 7 个专家在四个 Rank 上的归属和每份文件字节。主机读取、Worker 设备加载和多卡生成分开验收，尚未开放 MoE 生成入口。

<a id="tp-moe-device-weights"></a>

### 7.118 Qwen3.5 MoE 本卡权重传输与常驻布局

- [C++ 权重对象](../../src/distributed/qwen35_moe_weights.h)独占本卡权重分配。[布局与加载](../../src/distributed/qwen35_moe_weights.cpp)在读取前核对每个源片的主机上限和转换后的显存总额，每个设备目标起点按 256 字节对齐。共享词表沿用同一个地址。FP16 前向中归一化、卷积核、线性注意力的 A_log 和 dt_bias 以 FP32 常驻。
- 对打包专家去掉长度为一的专家轴。对独立的 Gate 和 Up，两个源片直接写入同一矩阵的上、下半段。两种文件布局得到相同的本地二维接口。C++ 读取线程按源文件交替领取任务，通过[公共传输](../../src/distributed/weight_transfer.cpp)转换精度并使用 CUDA Runtime 的线程独立复制流。最后一个写入者完成后才发布地址。失败时先结束所有读取任务，再释放分配。
- [C++ 设备检查](../../test/distributed/qwen35_moe_device_check.cpp)在逻辑设备零上逐个模拟 EP 身份，回读原始设备内容，检查单次预算不足、非有限值、重复卸载和按精确预算重载。[Python 对照](../../test/distributed/run_qwen35_moe_device.py)按源分片独立换算精度、核对逐元素字节、完整覆盖范围与词表别名。使用后台启动器 `--qwen35-moe-device-only`，模拟模式只检查证据，设备模式指定已有产物目录和架构。此项不验证同时运行多卡或模型生成。

<a id="tp-moe-routes"></a>

### 7.119 Qwen3.5 MoE 稀疏层的路由和原卡回传

- [C++ 层绑定](../../src/distributed/qwen35_moe_block.h)只借用本卡设备权重和 EP 组。输入为已归一化的 FP16 隐藏行，输出为加残差前的前馈结果。调用方按相同容量准备工作区，本卡可有零行。请求、页表、卷积历史和递归状态不进入此接口。
- [CUDA C++ 实现](../../src/distributed/qwen35_moe_block.cu)在归属卡计算路由分数，以 FP32 执行 Softmax 和 Top-K，同分优先较小专家号。按模型配置决定是否将选中概率重新归一化。NCCL AllGather 交换定长隐藏行和专家号，无效行隐藏值清零、编号为负一。每张卡只计算自己的专家，为其他专家返回零。ReduceScatter 按原卡和原行回传每条路径的结果，归属卡依照入选顺序加权，并在本地计算可选共享分支。权重和各类缓存不跨卡搬运。
- 各步使用调用者的 CUDA 流。非有限路由分数设置设备故障标记，本行不选专家，仍完成本轮通信。调用者在批次完成边界核对标记。当前实现采用固定容量工作区和固定顺序的点积，尚未验证吞吐或图回放。
- [C++ 检查程序](../../test/distributed/qwen35_moe_routes_check.cpp)每个进程绑定一张卡，验证工作区不足时在通信前拒绝。[Python 对照](../../test/distributed/run_qwen35_moe_routes.py)用独热向量和已知投影推导每个路由位置的结果。后台启动器 `--qwen35-moe-routes-only` 可运行模拟证据，指定已有构建目录和架构时验证 EP1、EP2、EP4，需四张可见设备。编号、越界、缺失及故障标记错误按功能失败处理，单独统计有效行的数值误差。层级检查不覆盖完整生成和请求缓存隔离。

<a id="tp-moe-layers"></a>

### 7.120 Qwen3.5 MoE 层序、状态编号和设备参数绑定

- [MoE 配置与层计划](../../include/distributed/qwen35_moe_shard_loader.h)由[专用 C++ 读取器](../../src/distributed/qwen35_moe_shard_loader.cpp)解析。先核对头分组、投影宽度、位置编码和归一化参数。显式层序优先，否则按全注意力周期展开。稠密前馈名单和稀疏间隔独立于注意力类型。
- [C++ 本卡模型](../../src/distributed/qwen35_moe_model.cpp)持有常驻权重并建立[逐层只读视图](../../src/distributed/qwen35_moe_model.h)。每层选择全注意力或线性注意力，再选择本地稠密前馈或已核对通信组的稀疏前馈。全注意力和线性注意力各自从零分配层内状态下标。例如线性、全、线性、全四层依次使用线性状态 0、KV 层 0、线性状态 1、KV 层 1。请求的页号与状态槽留在各自上下文。
- [多进程 C++ 检查](../../test/distributed/qwen35_moe_routes_check.cpp)改由完整模型绑定后调用第一层的稀疏前馈，并导出每层实际绑定。[Python 专项](../../test/distributed/run_qwen35_moe_routes.py)核对各卡顺序、类型、下标和稠密前馈例外。[主机读取专项](../../test/distributed/run_qwen35_moe_shards.py)另检查冲突的位置参数、奇数旋转宽度和不兼容的头数。此步不代表已执行所有注意力层。

<a id="tp-moe-cache"></a>

### 7.121 Qwen3.5 MoE 本卡缓存的分配与回收

- [C++ 缓存对象](../../src/distributed/qwen35_moe_cache.h)由本卡执行线程独占。[实现](../../src/distributed/qwen35_moe_cache.cpp)分别为每层 K、V 建立公共分页池，每个请求按槽独占线性注意力各层的卷积历史和递归矩阵。按实际 FP16 布局核算常驻字节，整个批次预检页数，提交前可以撤销增量。
- 首次使用槽时由 CUDA Runtime 在原流上清零线性状态。开始访问后禁止撤销和归还，直到本卡事件完成才一次性确认该请求的连续进度。失败时冻结该代次，事件结果未知时隔离资源。归还同时核对请求 UUID、代次和上下文句柄。Worker 卸载前必须确认本卡已停止访问。
- [C++ 进程检查](../../test/distributed/qwen35_moe_routes_check.cpp)在专家计算前后回读各层的设备标记，检查换序跨页、重复占用、超额预留、在途归还、失败冻结及复用槽清零。[Python 判读](../../test/distributed/run_qwen35_moe_routes.py)按 Rank 独立推算状态和页数，沿用后台启动器的 `--qwen35-moe-routes-only`。该检查覆盖缓存隔离，完整模型生成及前缀快照复用另行验证。

<a id="tp-moe-full"></a>

### 7.122 Qwen3.5 MoE 本卡批次位置映射和分页全注意力

- [C++ 批次映射](../../src/distributed/qwen35_moe_cache.cpp)按本卡请求的 UUID、上下文句柄和代次核对追加位置、行范围、在途状态与流。一次异步上传各行位置、各层 KV 页对和线性状态区间，按本卡有效行构造。每个在途批次独占映射直至设备访问结束，禁止按换序后的行号寻找历史。
- [CUDA C++ 全注意力](../../src/distributed/qwen35_moe_full.cu)使用[本模型 cuBLAS 接口](../../src/distributed/qwen35_moe_math.cuh)执行 FP16 投影、FP32 累加。每个头按配置完成 Q/K 归一化、部分旋转和分组查询。按请求的绝对位置限制可见范围，在线计算 Softmax 后做门控及输出投影。当前支持头宽至 256，超限显式拒绝。上游负责层前归一化和残差。
- [C++ 设备检查](../../test/distributed/qwen35_moe_attention_check.cpp)和 [Python 参考](../../test/distributed/run_qwen35_moe_attention.py)使用后台启动器 `--qwen35-moe-attention-only`。模拟模式只验证标量参考和证据判读，设备模式需指定已有产物及架构。对同一请求逐步或分块追加，检查跨页历史与每轮投影输出，保留原始张量及差异统计。

<a id="tp-moe-linear"></a>

### 7.123 Qwen3.5 MoE 本卡线性注意力与跨轮递归

- [本卡线性注意力](../../src/distributed/qwen35_moe_linear.cu)沿用本模型 C++ 批次位置表和 cuBLAS 投影。CUDA C++ 按通道推进因果卷积，窗口从旧到新保存未卷积的 QKV。每个键头共用一次归一化结果，按值头独立计算衰减和更新率。键头宽度上限为 256。
- 每个请求按连续位置更新自己的 FP16 递归矩阵，布局为值头、键通道、值通道。当前步先用 FP32 更新值计算输出，为下一位置保存时再舍入。卷积窗口、矩阵与批次顺序无关。输出按值头归一化，使用实际增益和 SiLU 门控，投影后交给上层处理残差。
- [C++ 单卡检查](../../test/distributed/qwen35_moe_attention_check.cpp)与[Python 矩阵参考](../../test/distributed/run_qwen35_moe_linear.py)使用后台启动器 `--qwen35-moe-linear-only`。每轮核对投影输出、卷积窗口和完整递归矩阵。模拟检查不替代设备验证，设备模式显式选择线性路径。

<a id="tp-moe-forward"></a>

### 7.124 Qwen3.5 MoE 多轮混合前向

- [模型前向](../../src/distributed/qwen35_moe_forward.cu)用 CUDA C++ 做词表查找、层前归一化、残差和输出行选择，按配置逐层调用本模型的线性或全注意力。稠密前馈例外层仅在本卡执行，稀疏层使用 NCCL 交换隐藏行、专家编号及计算结果。空闲卡跳过本地计算，仍执行相同顺序的专家交换。
- [C++ 批次映射](../../src/distributed/qwen35_moe_cache.h)给出每行 ID 或本卡设备结果槽的引用。分块中间步骤可以不申请分数，其他请求按批次顺序收集各自末行。cuBLAS 完成投影，输出为连续 FP32 全词表行。工作区按全组约定容量预检，逐层复用，故障标记随本轮保留。采样、进度确认和结果发布由调用者负责。
- [C++ 进程组检查](../../test/distributed/qwen35_moe_forward_check.cpp)与 [Python 单请求对照](../../test/distributed/run_qwen35_moe_forward.py)通过后台启动器 `--qwen35-moe-forward-only` 验证两层小模型。逐轮回读分数与进度，覆盖混排、换序、交替空闲、独立输出权重、共享专家和稠密前馈例外。分数张量按张量规则单列偏差，服务生成另按逐请求 Token 规则验收。

<a id="tp-moe-executor"></a>

### 7.125 Qwen3.5 MoE 单卡统一执行器

- [Worker 工厂](../../src/distributed/executor_worker.cpp)以精确模型类型选择专用读取器和执行器。[C++ 执行器](../../src/distributed/qwen35_moe_executor.cpp)先绑定权重、KV 页池和每槽状态，再执行真实的短前向。公共预算只抵回已建 KV 数据，扩容时扣除新增页映射并先销毁旧池。
- C++ 在提交前检查每行的请求代次、输入区间、资源需求和采样步。CUDA C++ 与 cuBLAS 复用整模型前向，设备事件完成后才能确认追加。公共 Worker 持有 FP32 分数视图期间禁止下一批覆盖。抢占只在已计算位置和已接受步数均匹配时执行，历史回执不能释放新代次。
- 当前注册范围为单卡文本、FP16 Eager、每页 128 个位置、每请求至多 2048 个位置。单卡可分别或同时开启[贪心 MTP](#moe-mtp)和 [GPU 前缀缓存](#moe-prefix)。单卡可显式启用[普通 Decode 图](#moe-graph)和 [MTP 验证图](#moe-verification-graph)，分层缓存见[本卡分层备份](#moe-prefix-tiers)。
- [Python 判读](../../test/distributed/run_qwen35_moe_executor.py)使用独立逐请求参考。后台启动参数 `--qwen35-moe-executor-only --fixtures-only` 仅检查报告逻辑。设备验收使用预先构建的 `weaveinfer_qwen35_moe_executor_check`，同时检查 C++ 回收行为和四行原始分数，图模式还检查五行追加分数。

<a id="tp-moe-native"></a>

### 7.126 Qwen3.5 MoE 单卡加载核验与原生生成

- [专有读取器](../../src/distributed/qwen35_moe_shard_loader.cpp)在 C++ 中逐一检查专家来源、连续编号和对应矩阵范围。打包权重报告首轴区间，独立矩阵以 `experts.[0,N)` 记录专家编号和相同的行列范围。每层每种投影保留一条，不放宽公共二进制帧大小限制。
- [C++ 协调器](../../src/distributed/weight_validation.cpp)从模型目录重新读取索引，逐条核对本卡回执。在完整分片、词表和缓存能力确认前禁止接单。加载失败走已有卸载与隔离流程。
- [进程生成入口](../../tools/src/tp_generate.cpp)传入 `--model-type qwen3_5_moe` 和单个显式设备后复用公共调度、GPU 采样和回收。默认返回 `qwen35_moe_process_tp1_eager`。普通多卡 TP、分层缓存、前缀与 MTP 同开、多卡 EP 与图、前缀或 MTP 的组合在创建进程组前拒绝。稠密版本、旧入口及默认后端保持原有选择。
- [Python 检查](../../test/distributed/run_qwen35_moe_generate.py)以 `--qwen35-moe-generate-only` 区分模拟、已构建主机和已构建设备三种模式。主机检查对照原文件，设备检查使用 CUDA C++ 正式前向和公共 GPU 采样，与 Python 独立重算的自由生成轨迹逐级比对。

<a id="tp-moe-entry"></a>

### 7.127 Qwen3.5 MoE 单卡 Python 入口

- [Python 模型工厂](../../tools/weaveinfer/process_tp.py)在显式进程模式识别未量化的 Qwen3.5 MoE 文本配置。用 `--tp-backend process --tp 1` 选择单卡 Eager，支持 `run`、`chat`、`serve`、`server`。默认后端保持原样。多卡 TP 仍在启动前拒绝。单卡可选[分层前缀缓存](#moe-prefix-tiers)。单卡 MTP 还需校验执行器的预测上限。
- [单次请求](../../tools/weaveinfer/qwen3_process_chat.py)和[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)从本地配置固定模型类型和预期后端，校验启动与重建回执、批处理能力和会话退出。[服务层](../../tools/weaveinfer/qwen3_process_server.py)按请求 UUID 关联生命周期。Python 只做分词、配置和协议适配，C++ 负责调度和资源管理，CUDA C++ 负责 MoE 前向和公共 GPU 采样。
- [C++ 权重读取公共参数](../../src/distributed/weight_transfer.h)从各 Worker 环境解析读取线程数，默认 2，范围 1 到 32。稠密与 MoE 专有加载器分别使用该值，各自解释权重布局。
- [Python 验证](../../test/distributed/run_qwen35_moe_entry.py)通过 `--qwen35-moe-entry-only --fixtures-only` 检查入口参数和进程协议。使用已有构建目录及架构参数时运行单卡生成和服务就绪检查，不打开网络端口。

<a id="moe-graph"></a>

#### Qwen3.5 MoE 单卡 Decode 图

- **配置与选择**。Python [模型工厂](../../tools/weaveinfer/process_tp.py)和[会话入口](../../tools/weaveinfer/qwen3_process_chat.py)支持 `--tp-backend process --tp 1 --cuda-graph`。启动时核对 `qwen35_moe_process_tp1_decode_graph` 和逐卡能力。MoE 执行器按已确认槽数捕获 1 至 4 行精确规格，槽数超过 4 时再捕获一档[普通 Decode 图](#moe-decode-padding)。C++ 调度器对混排、Prefill 和未命中规格在执行前选择 Eager。EP 仍拒绝图模式。
- **设备执行**。C++ [MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)用[公共图管理](../../src/distributed/worker_cuda_graph.h)捕获 [CUDA C++ 前向和 cuBLAS 投影](../../src/distributed/qwen35_moe_forward.cu)。临时请求槽归还后记录启动显存。C++ [批次映射](../../src/distributed/qwen35_moe_cache.cpp)为每个图规格固定每层页表跨度。扩物理页池时保留映射地址，每批重新填入实际 Token 槽、位置、KV 页以及卷积和递归状态指针。状态上传和采样均在图外执行。
- **确认与卸载**。设备事件和状态回读均成功后才累计回放。未消费的分数视图继续持有本卡实例。拒绝在途覆盖和提前卸载，正常退出先销毁所有图，再释放本卡工作区。已提交的回放失败时隔离本卡。
- **验收**。[单卡生成](../../test/distributed/run_qwen35_moe_graph.py)使用 `--qwen35-moe-graph-only`。模拟只验证图生命周期记录。设备模式在相同输入下分别检查 Eager 与 Graph 的回放次数、完整输出、独立参考与三级对照。[执行器检查](../../test/distributed/qwen35_moe_executor_check.cpp)使用扩池后的同一实例，验证两行换序、更新输入、转为单行和错误规格拒绝。[Python 判读](../../test/distributed/run_qwen35_moe_executor.py)逐行重算完整词表分数。

<a id="moe-decode-padding"></a>

#### MoE 单卡普通 Decode 的批次补齐

- [C++ 执行器](../../src/distributed/qwen35_moe_executor.cpp)预热时新增一档普通图，取请求槽数和 8 的较小值。至少有 6 个槽且允许补齐时，才公布该档的补齐能力。[公共选择器](../../src/distributed/decode_graph_plan.h)优先匹配真实行数。例如 8 个槽下，5 至 7 行可使用 8 行图，关闭补齐时这三种批次走 Eager，8 行仍精确回放。此档位沿用已有映射和分数区，性能与预热成本待实测。MTP 验证仍只允许精确规格。
- [C++ 映射表](../../src/distributed/qwen35_moe_cache.cpp)按图的物理行数布置位置、页表跨度和线性区间。真实行紧凑排在前面。尾部填入无页标记与空区间，既不领取请求槽也不借用其他请求的页。进入下一轮前仍等待本批完成事件和分数借用解除。
- CUDA C++ 的[输入嵌入](../../src/distributed/qwen35_moe_forward.cu)将补齐行置零。[全注意力](../../src/distributed/qwen35_moe_full.cu)在访问页表前跳过补齐行并清零上下文。[线性注意力](../../src/distributed/qwen35_moe_linear.cu)在构造状态地址前清零临时卷积和递归输出。图内保留物理分数行，图外只向公共采样器交付真实行。补齐不产生采样、进度或归还记录。
- [设备检查](../../test/distributed/qwen35_moe_executor_check.cpp)通过公共选图器和同一个模型实例执行 8 → 5 → 6 → 7 → 8 行换序，核对未参批请求进度、有效分数行与最终归还。[Python 判读](../../test/distributed/run_qwen35_moe_executor.py)按各请求自己的历史重算 42 行分数，独立核对开启与关闭补齐时的实际回放次数。后台参数为 `--qwen35-moe-executor-only`。离线加 `--fixtures-only` 仅检查[报告判读](../../project/TODO.md#tp-04ak2f)，[补齐执行](../../project/TODO.md#tp-04ak2g)与[关闭补齐](../../project/TODO.md#tp-04ak2h)须用已编译产物在 GPU 上验证。

<a id="moe-verification-graph"></a>

#### Qwen3.5 MoE 单卡 MTP 验证图

- **规格与选择**。在单卡贪心预测配置中同时设置 `--mtp 4 --cuda-graph`。C++ [公共调度与选图](../../src/distributed/decode_graph_plan.h)匹配本轮请求数和每请求位置数。一个真实输入加四个候选需要宽度 5，普通 Decode 的宽度为 1。当前按可用槽位捕获 1 到 4 请求的最大验证宽度。上限为四个候选时，多请求额外捕获宽度 3。变长批次、混排和未捕获的规格在提交前使用 Eager。
- **捕获与回放**。C++ [MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)用临时槽预热，确认验证位置并归还槽后发布规格。只捕获 [CUDA C++ 主模型前向及 cuBLAS 投影](../../src/distributed/qwen35_moe_forward.cu)。每批在图外先完成预测和[本卡映射更新](../../src/distributed/qwen35_moe_cache.cpp)，回放后按实际接受位置提交主模型状态和预测历史。设备确认后分别累计各规格次数。执行中失败不重复提交。
- **验收范围**。Python [图专项](../../test/distributed/run_qwen35_moe_graph.py)使用 `--qwen35-moe-graph-only`。模拟只检查记录。五项单请求设备用例对照 Eager、Graph 和独立参考，覆盖不同预测上限、整段接受、跨页拒绝和普通解码。三项[常驻并发用例](../../test/distributed/run_generation_rounds.py)在同一实例分别独立和并发生成，按请求校验采样行，从调度记录核对两种宽度对应的回放次数。没有实际覆盖目标批次时不能判通过。

<a id="moe-prefix"></a>

#### Qwen3.5 MoE 单卡 GPU 前缀复用

- Python [模型工厂](../../tools/weaveinfer/process_tp.py)透传配置，[会话](../../tools/weaveinfer/qwen3_process_session.py)核对启动回执。使用 `--tp-backend process --tp 1 --prefix-cache true --prefix-cache-snapshot-interval-tokens 128`。间隔也可按页指定，两种单位互斥。普通 DP 的每个单卡副本单独缓存。按前缀选副本还需要原生前缀目录，单独开启本卡缓存不提供该目录。
- C++ [MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)在 FP16 预热前计入 8 份混合状态快照的显存，每个上下文最多保留 4 份。支持[本卡分层备份](#moe-prefix-tiers)和[贪心预测组合](#moe-prefix-mtp)。多卡专家组按[请求归属卡](#expert-prefix)复用。
- C++ [MoE 缓存](../../src/distributed/qwen35_moe_cache.cpp)只在已确认的 Prefill 段末或 Decode 步末发布整页。按 Token 配置时要求命中指定间隔。一次 Prefill 跨多个边界时先预检整批容量，中间段按原位置保存，末段按原批序采样。共享页按物理页扣容量，按每个引用者分别预留页表空间。按页配置时允许首个完整边界，后续按绝对位置检查间隔，缺省为 16 页。通过 CUDA Runtime 在本卡执行流复制卷积历史与递归状态，复制成功后才登记快照或确认恢复进度。
- C++ [公共前缀索引](../../src/distributed/worker_prefix.h)按预算和 Token 内容选择最长可复用位置，保留至少一个输入位置继续前向。逐层核对 K、V 页并增加引用，请求仅写入自己的后续页和私有状态。清除索引不会收回仍在使用的页，最后一个请求解除引用后才恢复可用额度。
- [入口用例](../../test/distributed/run_qwen35_moe_entry.py)分别检查页间隔、Token 间隔、前缀变更未命中、Decode 补齐整页、单块跨两次保存和第二页变更后回退至第一页。设备执行需比较清缓存前后的真实输出。[主机用例](../../test/distributed/worker_kv_room_check.cpp)覆盖两个请求同时引用、发布者退出、清除索引和逐次归还。Python 模拟仅检查协议、路由和报告判定。

<a id="moe-prefix-tiers"></a>

#### 单卡 MoE 从主机或磁盘恢复混合前缀

- Python [进程入口](../../tools/weaveinfer/process_tp.py)在显式单卡 MoE 下接受 `--prefix-cache true --enable-hierarchical-cache`。可同时设置已有的 `--hicache-disk-dir` 和 `--hicache-disk-bytes`。使用普通写穿或选择性写穿。按主机预算分配，各实例的磁盘目录索引独立。保留对写回和指标的限制。多卡专家组见[分层缓存](#expert-prefix-tiers)。[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)逐卡核对启动及重建后的能力。
- C++ [Worker 注册表](../../src/distributed/executor_worker.cpp)在单卡 Eager 和 Graph 模式下都注册 MoE。[执行器](../../src/distributed/qwen35_moe_executor.cpp)在预热扩池完成后绑定最终页池。每次加载单独建立快照布局标识，每次请求按资源代次持有主机层访问记录，仅保存提示时排除抢占重算的已生成部分。
- C++ [MoE 缓存](../../src/distributed/qwen35_moe_cache.cpp)只备份已确认的完整 KV 页和同位置的卷积窗口、递归矩阵。选择性写穿需要另一请求复用，GPU 命中也登记。由[公共分层目录](../../src/distributed/worker_host_prefix.h)管理引用、磁盘中转和 CUDA Runtime 传输。复制结束后才允许覆盖源状态或公布恢复位置。清空时同步清除三层索引，活动请求继续持有自身引用。
- 按完整页从长到短选择。相同位置优先显存，主机层缺失时才读磁盘。逐层保护已有 K、V 页，只给缺页分配目标。回载和下一步至少一页必须同时可行。预检不足撤销引用后尝试更短位置，传输结果不明时隔离实例。快照不包含预测层历史，命中后遵循普通 Decode 规则。
- [Python 分层用例](../../test/distributed/run_qwen35_moe_tier.py)通过 `--qwen35-moe-tier-only` 运行。模拟仅验证入口和回执。[主机页池用例](../../test/distributed/worker_kv_room_check.cpp)通过 `--kv-reload-room-only` 单独验证直接页表的领取与撤销。设备模式用 36 个不同前缀挤出原页，检查回载的 KV 和快照来源，再对照清空后重算的输出。执行 Graph 组合用例不代替单独的图回放验收。

<a id="moe-prefix-mtp"></a>

#### 单卡 MoE 同时启用前缀缓存和 MTP

- **入口**。可在单卡进程模式同时指定 `--prefix-cache true --mtp 4`。Python [常驻会话](../../tools/weaveinfer/qwen3_process_session.py)和 [C++ 加载核对](../../src/distributed/weight_validation.cpp)同时检查前缀能力与预测上限。专家并行仍不接受该组合。
- **命中与未命中**。C++ [执行器](../../src/distributed/qwen35_moe_executor.cpp)按每次请求分配区分实际命中和未命中。主模型快照只含完整 KV 页、卷积历史及递归状态。实际恢复时，本代没有预测层 KV 和尾行，下一步候选上限为零，继续普通解码。同批从零计算的请求仍可正常预测。跨快照间隔的 Prefill 在每段执行后更新预测历史。
- **发布与页数**。CUDA C++ [线性注意力](../../src/distributed/qwen35_moe_linear.cu)保存各验证位置的临时状态。采样器确认后，C++ [本卡缓存](../../src/distributed/qwen35_moe_cache.cpp)先选定有效状态并截断页表，再登记实际输入及接受的连续候选。补采样的 Token 要等下轮真正送入主模型才算输入。保留终点符合保存条件时仅复制一份状态。全批完成回退和引用更新后，[公共 Worker](../../src/distributed/executor_batch.h)再读取实际可用及可回收页数。
- **验证**。[入口专项](../../test/distributed/run_qwen35_moe_entry.py)的设备用例覆盖跨 128 和 256 两处边界、全接受落到 128、首候选拒绝退回 128。每次检查恢复位置、预测记录、清空后重算、逐步采样及完整输出。[主机回执](../../test/distributed/qwen35_moe_report_check.cpp)检查两项能力同时出现时的权重和页池报告。

<a id="moe-mtp"></a>

#### Qwen3.5 MoE 单卡多 Token 预测

单卡 FP16 Eager 使用 `--tp-backend process --tp 1 --mtp 4` 显式开启贪心预测，默认关闭。每请求仍限 2048 个位置。该执行器最多支持 4 个候选，取配置与执行器上限的较小值上报。公共调度器按剩余位置和预算缩减本轮数量。普通 Decode 没有候选时仍维护已启用的预测历史。前缀命中后按[恢复规则](#moe-prefix-mtp)执行。多卡 EP 暂不与此路径组合。可同时启用普通单步 Decode 图和独立的 [MTP 验证图](#moe-verification-graph)。

- **入口与加载**。Python 单次请求和常驻会话校验配置及启动回执。[MoE 专有读取器](../../src/distributed/qwen35_moe_shard_loader.cpp)与 [C++ 权重核验](../../src/distributed/weight_validation.cpp)检查独立的一层全注意力、融合矩阵、归一化参数、路由与专家分片。预测使用本模型的词嵌入和输出头。只含主模型的预读计划不能直接发布为支持预测的实例。
- **候选与验证**。[C++ 执行器](../../src/distributed/qwen35_moe_executor.cpp)按请求槽持有预测 KV 和主模型尾行，预热时计入常驻预算。[CUDA C++ 前向与 cuBLAS](../../src/distributed/qwen35_moe_forward.cu)把上一隐藏行与下一真实输入配对，跨 Prefill 分块补齐历史。预测层逐个生成候选，主模型一次验证原始输入和全部候选，公共采样器决定连续接受长度。
- **提交与回退**。[CUDA C++ 线性注意力](../../src/distributed/qwen35_moe_linear.cu)为验证位置保留卷积和递归状态。[C++ 缓存](../../src/distributed/qwen35_moe_cache.cpp)在采样确认后才提交进度，截断时切换到对应状态并归还多余整页。若主模型保留了前 N 个位置，预测 KV 只允许读取前 N−1 个位置，主模型第 N 行留待与下一输入配对。未接受部分在复用前覆盖。
- **验证**。[Python 入口模拟](../../test/distributed/run_qwen35_moe_entry.py)与[生成专项](../../test/distributed/run_qwen35_moe_generate.py)分别使用 `--qwen35-moe-entry-only` 和 `--qwen35-moe-generate-only`。附加 `--fixtures-only` 仅校验模拟与合成参考。主机模式还需运行 [C++ 报告检查](../../test/distributed/qwen35_moe_report_check.cpp)。设备模式通过正式入口比较普通生成、预测生成和独立参考，核对全接受、跨页拒绝、输出预算不足及资源归还。

<a id="tp-moe-dp"></a>

### 7.128 Qwen3.5 MoE 普通 DP 单卡副本

- [Python 工厂](../../tools/weaveinfer/process_tp.py)允许普通 DP 为每个 MoE 副本指定独立设备。`--tp-backend process --dp 2 --tp 1` 建立两个单卡进程组，各自加载全部权重和专家。副本内部仍要求 FP16，按本卡能力启用普通 Decode 图，不启用跨副本专家通信。
- [Python 副本池](../../tools/weaveinfer/process_dp.py)按公共执行协议核对所有成员的模型、后端、KV 容量及并发能力。普通 DP 复用按负载分数和轮询分配。转交后由各副本 C++ 协调器独立准入和组织批次，CUDA C++ 执行本卡前向，故障时只隔离受影响的副本。
- [入口检查](../../test/distributed/run_qwen35_moe_dp.py)使用 `--qwen35-moe-dp-only --fixtures-only` 验证路由和重建。用已有构建目录和架构参数时执行两种专家布局的双卡对照。[HTTP 检查](../../test/distributed/run_qwen35_dp_batch.py)使用 `--qwen35-dp-batch-only --fixtures-only` 验证并发转交和隔离。
- 故障模拟原先在创建文件时就可能触发进程终止，见 `20261228T175705Z_dp_isolation_0d0946d5`。[Python 模拟协调器](../../test/distributed/test_qwen3_session.py)现在完整写入后原子发布请求记录。修正后三次独立运行各 22 项通过。

<a id="tp-moe-ep-receipt"></a>

### 7.129 Qwen3.5 MoE 多卡加载回执与核对

- [C++ MoE 读取器](../../src/distributed/qwen35_moe_shard_loader.cpp)保留单卡回执格式。EP 回执按每层每种投影合并，`[1:7:4]` 表示编号 1、5。打包权重按压缩后的逻辑行数和展平列宽核对，独立矩阵保留各自的行列范围。没有路由专家的卡仅报告复制权重。标记只用于加载回执，不参与文件寻址。
- [C++ 协调器](../../src/distributed/weight_validation.cpp)仅打开一次完整索引，按连接对应的 Rank 和原组大小复算每卡回执，要求多卡明确声明专家并行能力。部分卡容量不足仍检查其他成功回执，防止错误被容量重试掩盖。沿用公共协议和消息上限，未开放多卡生成入口。
- [Python 专项](../../test/distributed/run_qwen35_moe_ep_report.py)用 `--qwen35-moe-ep-report-only --fixtures-only` 校验判读器。指定已有构建目录后使用 [C++ 检查器](../../test/distributed/qwen35_moe_report_check.cpp)核验真实消息和回滚次数，独立于 CUDA 计算。

<a id="tp-moe-ep-executor"></a>

### 7.130 Qwen3.5 MoE 统一执行器的多卡专家通信

- [C++ 模型执行器](../../src/distributed/qwen35_moe_executor.cpp) 在 Attention TP=1 时借用 Worker 持有的 NCCL 专家组。按目录、Rank 和组规模匹配预读索引，逐卡加载复制权重与本卡专家，设备完成时核对本卡通信状态。释放请求不发起集合通信。
- [批次输入](../../include/distributed/model_executor.h) 用 expertRows 表达本轮每卡相同的通信行数。本卡真实 Token 数可小于该值或为零，非 EP 计算与释放均要求零。超出工作区或不足以容纳本卡输入的通信规格在写入前拒绝。各卡仍独立持有本地请求、采样行和缓存。
- [CUDA C++ 前向](../../src/distributed/qwen35_moe_forward.cu) 只对真实位置执行注意力和词表投影。无本地请求的卡仍按相同层序参与路由、专家计算和结果回传，不分配虚拟请求。
- [Python 判读](../../test/distributed/run_qwen35_moe_ep_executor.py) 通过 --qwen35-moe-ep-executor-only 运行，区分模拟记录和 4 组真实设备用例。按卡比较 FP32 张量，记录最大、平均绝对误差与超出 0.005 的元素数，数值超差记 WARNING，缺失、行数错误、非有限值及资源故障判 FAIL。这一步只覆盖执行器，协调器的逐卡批次与服务入口另行接入。

<a id="ep-startup-gate"></a>

#### Qwen3.5 MoE 专家组预热前的容量确认

- [C++ 执行器](../../src/distributed/qwen35_moe_executor.cpp) 各自准备本卡缓存、索引和工作区。在第一次专家前向前，复用 [NCCL 启动归约](../../src/distributed/worker_collective.h) 对一个整数取最小值。固定槽位不足优先于可缩小的工作区不足，同类报告最小失败 Rank。全组就绪才执行 CUDA C++ 预热，单卡与正常推理不增加通信。
- 只有明确的预算不足可以进入[自动降档](../../include/distributed/startup_schedule.h)。权重、设备和通信故障沿用整组隔离路径。未通过时不发布模型，正式加载须待旧进程退出后再试。
- [C++ 设备检查](../../test/distributed/qwen35_moe_executor_check.cpp) 验证单卡受限、两卡限制不同及预算恢复后重新加载。[Python 判读](../../test/distributed/run_qwen35_moe_ep_executor.py) 核对每卡回执、五轮输出和最终资源。分开记录[离线判读](../../project/TODO.md#tp-04c4e21)与[多卡执行](../../project/TODO.md#tp-04c4e22)。

<a id="tp-moe-ep-group"></a>

### 7.131 Attention DP/EP 逐卡控制、通信与采样

- [C++ 进程组](../../src/distributed/process_group.cpp) 显式启用 expertParallel 后才使用本路径。组内统一加载、卸载，按 UUID、代次、归属卡核对单请求初始化、抢占归还和结束，成功确认前不移除归属。普通归还复用有界重试和迟到回执处理。任何卡预热容量不足时及时隔离该组，避免未开始预热的卡使其他卡持续等待专家通信。
- [C++ 批次协议](../../src/distributed/expert_batch.h) 用每卡实际 Token 数的最大值确定本轮通信行数，发送前检查整轮重复归属和尺寸。EPB1 只下发本卡计划。EPR1 回显卡号、组规模、通信行数和实际请求数，空闲卡只报告参加完成。各连接按就绪顺序接收，原始组内编号与本地请求顺序决定输出位置。每卡拥有完整词表，所有卡都返回各自请求的采样结果。
- [C++ Worker](../../src/distributed/executor_worker.cpp) 为当前 Qwen3.5 MoE 的 Attention TP=1 配置独立本地词表和 GPU 采样。只借用 NCCL 组做专家计算，CUDA C++ 仍用公共设备采样路径。本阶段限定 FP16 Eager，拒绝普通 TP 计划混入，不允许使用 Graph、MTP、前缀缓存或提前续算协议。
- [Python 验收入口](../../test/distributed/run_expert_group.py) 用 --expert-group-only 区分模拟、主机和设备模式。设备模式启动已构建的 C++ 进程组和 Worker，每卡独立贪心生成两步。对照按输入独立计算的标量参考，微型模型用十进制 ID 表示词表符号。逐请求按 exact、top5、top5_near_tie 接受，身份、输出形状、资源和退出错误均判失败。

<a id="tp-moe-ep-generation"></a>

### 7.132 Qwen3.5 MoE 专家组接入公共生成流程

- C++ [生成入口](../../tools/src/tp_generate.cpp) 仅在显式指定 `--model-type qwen3_5_moe --devices 0,1 --attention-dp 2 --ep 2` 等匹配拓扑时建立专家组。TP=1、FP16、Eager，支持显式开启本卡设备前缀和分层缓存。禁止隐式多卡、Graph 和 MTP。普通单卡与稠密 TP 沿用原入口。
- C++ [通信线程](../../src/distributed/process_group.cpp) 对统一队列中已准入的请求按活动数选卡，平局轮转，可显式选择 `--dp-routing round_robin`。每代初始化确认后绑定归属，释放确认后解绑。按归属拆分计算计划，未分到请求的卡仍参与专家通信。全部必要回执按原行序交付。
- C++ [生成控制](../../src/distributed/process_generation.cpp) 共用等待、组批、取消和资源生命周期，每请求向唯一持有状态的卡核对占用。整组共用批次槽位上限，[负载报告](../../tools/src/tp_generation_queue.h) 按真实归属分别统计。逐卡独立准入预算见 [7.134](#tp-moe-ep-budget)。未启用提前提交窗口或跨卡前缀恢复。
- CUDA C++ 与 NCCL 沿用已有专家并行前向，各卡独立采样。[Python 验收](../../test/distributed/run_expert_generation.py) 用 `--expert-generation-only` 选择，区分模拟、主机拒绝和 EP2、EP4 实际设备检查，分别保存原始记录和逐级判读结果。

<a id="tp-moe-ep-entry"></a>

### 7.133 Qwen3.5 MoE 专家组显式 Python 入口

- Python [模型工厂](../../tools/weaveinfer/util.py) 依据本地模型架构和显式并行参数分发。[模型会话](../../tools/weaveinfer/process_tp.py) 复用设备规划，显式进程模式下用 `--tp 1 --attention-dp 2 --ep 2` 选择两卡专家组，四卡时两个组规模均为 4。默认按负载选卡，可显式指定 `--dp-routing round_robin`。普通 DP、单卡、稠密 TP 及既有 Qwen2 MoE 保持各自路径。
- Python [会话](../../tools/weaveinfer/qwen3_process_session.py) 向一个 C++ 协调器传递拓扑、路由、批次上限和分块参数。[握手](../../tools/weaveinfer/qwen3_process_chat.py) 核对各卡专家能力、路由及实际组规模，[负载校验](../../tools/weaveinfer/tp_load.py) 允许 EP 卡间活动页数不同。拒绝未支持的 Graph、MTP 与批次不变性选项。
- C++ 负责统一排队、请求归属和逐卡资源管理，CUDA C++ 执行本卡前向与采样，NCCL 进行专家通信。Python 不复制调度状态。[入口检查](../../test/distributed/run_expert_entry.py) 通过 `--expert-entry-only` 选择。模拟与设备独立，服务在监听前检查健康状态，未覆盖网络并发。

<a id="expert-prefix"></a>

#### 专家组的归属卡前缀缓存

适用于 Qwen3.5 MoE、TP=1、Attention DP 与 EP 同为 2 或 4 的 FP16 Eager 组。按[多卡缓存设计](QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout)，启用 `--prefix-cache true` 后，各卡保存本卡完整 KV 页以及同一位置的卷积历史和递归状态。默认路由和轮转路由仍按原规则选卡。相同输入第一次到另一张卡时可以冷启动。可另行开启[本卡分层回载](#expert-prefix-tiers)，不跨卡复制。

- **入口与加载。** Python 传递 Token 或页间隔并核对逐卡能力。C++ [模型加载](../../src/distributed/weight_validation.cpp)核实所有卡启用同一能力，[Worker](../../src/distributed/executor_worker.cpp)仅对实际共享同一输入的 TP 组协商前缀。专家组的初始化和归还只发给归属卡。
- **预算和归属。** C++ [预算](../../include/distributed/generation_budget.h)依据每张卡空闲页、安全可回收页和已排入本轮的增长，先保障首次实际输入。[进程组](../../src/distributed/process_group.cpp)选定归属后只发送该卡可领取的页数。[调度器](../../src/distributed/generation_round.cpp)按本卡活动代次核验共享来源，重复整页只计一次。每卡批末及归还回执更新本卡额度。空闲时清缓存须核对全组回执。
- **执行。** C++ [协调器](../../src/distributed/process_generation.cpp)在下发前把 Prefill 限制到下一快照位置。[MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)拒绝跨边界的专家计划，避免单卡自行增加一次前向。[本卡缓存](../../src/distributed/qwen35_moe_cache.cpp)复用完整页引用，用 CUDA 设备内拷贝恢复独立的线性状态。CUDA C++ 前向和 NCCL 专家通信沿用现有路径。空闲卡参与专家交换，无请求行就不附带页数。

[Python 入口](../../test/distributed/run_expert_entry.py)模拟检查配置与回执。[C++ 主机用例](../../test/distributed/expert_group_check.cpp) `budget_prefix` 检查同卡共享、异卡冷启动、分块和归还。[设备测试](../../test/distributed/run_expert_native.py)在 EP2、EP4 各让同一 129 Token 输入轮转一圈，要求前一圈均从零计算，回到首卡恢复 128 个位置，清空后从零计算。核对实际归属、逐轮通信、完整生成序列与归还。验收范围见 [TP-04C4e23](../../project/TODO.md#tp-04c4e23) 至 [TP-04C4e25](../../project/TODO.md#tp-04c4e25)。

<a id="expert-prefix-tiers"></a>

#### 专家组从本卡主机或临时磁盘缓存恢复

在[本卡前缀](#expert-prefix)基础上设置 `--enable-hierarchical-cache`。主机层支持普通写穿和选择性写穿。同时指定已有绝对目录 `--hicache-disk-dir` 和整机字节数 `--hicache-disk-bytes` 后开启临时磁盘层。沿用单卡 MoE 的策略限制。分层缓存默认关闭，开启后不改变归属选择。

- Python [入口](../../tools/weaveinfer/process_tp.py)传入本机 Worker 总数。[协调进程监督](../../tools/weaveinfer/process_dp.py)沿用初次配置，[会话](../../tools/weaveinfer/qwen3_process_session.py)在首次启动及重建时核对每张卡的缓存能力。
- C++ [预算解析](../../src/hicache.cpp)按本机进程数均分主机和磁盘额度。[Worker](../../src/distributed/executor_worker.cpp)只把本卡预算传给[MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)。预热结束后绑定最终页池。各卡独立持有[主机索引](../../src/distributed/worker_host_prefix.h)和[临时文件](../../src/distributed/worker_disk_prefix.h)。重建恢复配置，不继承旧进程的页号、引用或临时文件。
- C++ [缓存](../../src/distributed/qwen35_moe_cache.cpp)按本卡可领取额度选择完整前缀，复用驻留页并为缺页保留本次输入空间。CUDA Runtime 负责本卡设备与主机之间的数据传输。恢复的 KV、卷积历史和递归状态必须对应同一位置。CUDA C++ 模型前向和 NCCL 专家交换保持原有顺序。

[入口模拟](../../test/distributed/run_expert_entry.py)和[协调进程重建](../../test/distributed/run_expert_coordinator.py)分别核实选项与替换组能力。[设备用例](../../test/distributed/run_expert_native.py)在每张卡写入 36 个不同整页，再回到首卡，检查 EP2 的主机回载和 EP4 的磁盘回载。实际 KV 和状态来源、清空后冷启动、逐请求输出及资源归还缺一不可。见 [TP-04C4e26](../../project/TODO.md#tp-04c4e26) 至 [TP-04C4e29](../../project/TODO.md#tp-04c4e29)。

<a id="expert-prefix-room"></a>

#### 专家卡的可用页回执校验

[进程协调器](../../src/distributed/generation_round.cpp)用 C++ 核对每张归属卡的在用物理页与可用页之和。两者不得超过本卡加载时确认的容量。未参与本批的请求仍占用页，处于传输保护中的页可以暂不可用。无需逐轮查询其他卡。

- 恢复时，在本卡原有占用上只加本次新增的独占页。批次执行时按各请求实际跨过的页边界累加。正常组批核对每卡最后一行，分帧诊断逐次核对。
- 归还时扣掉该请求的页数，再加回仍被其他请求引用的页。例如两项各用两页且共享一页，总占用三页。释放第一项后仍占两页。
- [单请求入口](../../src/distributed/process_generation.cpp)同样按实际进度核对增长。余量矛盾时拒绝该回执，禁止交付未确认批次的输出或复用未确认的归还额度。

[Python 专项](../../test/distributed/run_expert_native.py)通过 `--expert-native-only` 的主机模式调用 [C++ 调度用例](../../test/distributed/expert_group_check.cpp)。覆盖三个边界的错误余量和正常逐帧执行。离线模拟只检查记录判读，详见 [TP-04C4e30](../../project/TODO.md#tp-04c4e30)。

<a id="tp-moe-ep-budget"></a>

### 7.134 Qwen3.5 MoE 专家组逐卡准入预算

- C++ [调度预算](../../include/distributed/generation_budget.h) 由每卡加载容量和已确认的活动占用重建，续算按归属卡扣页，下一步增长只保护本卡。队列以最大的单卡余量试算一个候选，组内仍共用并发、状态槽上限和每轮 Token 额度。单请求初始长度按可独立容纳完整输入的最大单卡容量检查，选卡时再核对每张候选卡。
- C++ [请求调度](../../src/distributed/generation_round.cpp) 生成能容纳最小合法首块的卡列表，[通信线程](../../src/distributed/process_group.cpp) 仅在其中按负载或轮转选取。控制线程核对归属回执再按实际卡容量缩小首块。撤回仅退还未提交的计算，抢占试算只对同卡缺口记入可用页，确认归还后重新建账。选卡列表留在协调进程内。
- Python [负载校验](../../tools/weaveinfer/tp_load.py) 对照每卡初始容量检查空闲页，允许专家组总占用超过最小单卡容量。普通 TP 仍核对等量占用。CUDA C++ 模型前向及 NCCL 专家通信不变。
- [Python 检查入口](../../test/distributed/run_expert_group.py) 沿用 `--expert-group-only`，主机增加 13 个 C++ 预算和调度用例，设备路径验证候选选卡。用 `--expert-entry-only` 单独验证 Python 入口与报告。

<a id="tp-moe-ep-concurrency"></a>

### 7.135 单协调器并发文本提交与专家组 HTTP 接入

- Python [文本入口](../../tools/weaveinfer/process_tp.py) 在 Qwen3.5 稠密或 MoE 执行器声明多请求能力后，分别保护输入分词、增量解码和最终解码。等待原生回执、消费流及回收线程时均不持有分词器锁。解码进度、队列与取消信号由单个流持有，旧单请求协议保留整次调用的互斥。
- Python [HTTP 服务](../../tools/weaveinfer/qwen3_process_server.py) 将同一专家组的请求按各自 UUID 和截止时间直接转交。C++ 协调器负责选卡和生成计划，CUDA C++ 与 NCCL 的设备执行路径保持原有职责。
- [并发回归](../../test/distributed/run_expert_concurrency.py) 通过 `--expert-concurrency-only --fixtures-only` 启动，覆盖单卡稠密和 MoE EP2、EP4 文本请求。HTTP 用例在环回地址验证 JSON、SSE、取消和并发限制。模拟进程收到两项后才逆序回复，第二项先收尾后核对第一项的占页。未执行设备计算。

<a id="tp-moe-ep-native"></a>

### 7.136 专家组常驻并发与逐卡生成证据

- C++ [进程组](../../src/distributed/process_group.cpp) 沿用 `WEAVEINFER_GENERATION_PROGRESS_TRACE=1`。在绑定或归还获得确认后记录内部 UUID、代次、归属卡和资源数。整批核对后按指令序号记录各卡通信行数、本地请求数、输入起止位置、生成步和实际页数，包含零请求的参与卡。
- C++ [Worker](../../src/distributed/executor_worker.cpp) 沿用 `WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR` 保存 CUDA C++ 实际采样行。普通 TP 仅根卡保存，EP 各卡在文件名中附带物理 Rank，避免本地上下文编号重叠。默认不开启诊断。NCCL 专家通信、采样及回执协议不变。
- Python [判读入口](../../test/distributed/run_expert_native.py) 选择 `--expert-native-only`。模拟模式检查判读器。设备模式使用已有构建和微型权重，EP2、EP4 分别验证 load 与 round_robin。通过正式工厂并发提交两个跨页输入，再在原组逐个独立运行。核对批次确实跨卡、空闲卡参与、占用和释放、上下文隔离、流式及最终 Token。按请求使用 exact、top5、top5_near_tie 三级判定。设备实测和性能验证分别保留。

<a id="tp-moe-rejection"></a>

### 7.137 Qwen3.5 MoE 单卡批内输入拒绝

- C++ [MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)沿用 Worker 允许的单卡普通批次范围。按[公共分块与采样边界](#batch-input-rejection)逐项拒绝超出提示词或分块上限、中途要求采样、末块遗漏采样的 Prefill 行，回报原有槽和页。原始偏移、身份、代次、完成位置和采样步仍须逐项核对，失败时整批不提交。
- CUDA C++ 前向与采样继续使用原实现。仅有效项按紧凑偏移传给本卡缓存和设备，回执按原计划顺序交付。单卡全拒绝不提交设备计算。多卡专家组禁止独立删行，空载卡仍参加必要通信。
- [C++ 进程组检查](../../test/distributed/input_rejection_check.cpp)复用正式批次和查询接口。[Python 检查](../../test/distributed/run_qwen35_moe_rejection.py)通过后台入口 `--qwen35-moe-rejection-only` 生成小模型，逐请求对照独立标量参考并保留三级判读。未启用前缀的模拟 21 项与单卡 8 项分别记录在 [TP-04B10f](../../project/TODO.md#tp-04b10f) 和 [TP-04B10g](../../project/TODO.md#tp-04b10g)。

<a id="moe-prefix-rejection"></a>

#### 已恢复完整前缀页时拒绝单行

- 单卡普通批次中，[C++ MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)在预检发现 Prefill 越界或[普通 Decode 容量耗尽](#tp-decode-rejection)时，保留该请求已确认的位置、共享页引用及私有页。仅合法行进入分段前向和快照发布。若整批均被拒绝，仍在末项上报本卡可用页和安全回收后的容量。引用按正常归还回执扣减。身份、代次、页归属不可信时继续中止批次，专家组、图回放和候选验证不独立删行。
- CUDA C++ 沿用原有前向和采样。[C++ 进程用例](../../test/distributed/input_rejection_check.cpp)让三个请求共用首个 128 Token 的页，逐项检查共享来源、批末容量、拒绝前后的进度及释放次序。[Python Prefill 对照](../../test/distributed/run_qwen35_moe_rejection.py)从完整输入逐位置计算参考输出，[Decode 对照](../../test/distributed/run_decode_rejection.py)核对拒绝前后的设备采样槽与真实分数。沿用两个后台入口的独立报告，分见 [TP-04B10l](../../project/TODO.md#tp-04b10l) 至 [TP-04B10n](../../project/TODO.md#tp-04b10n)。

<a id="mtp-graph-plan"></a>

### 7.138 主模型验证图的共同规格与批次计划

- C++ [规格解析与选择](../../src/distributed/decode_graph_plan.h)从已加载的各卡能力中识别 `mtp_graph_B_L`。B 为真实请求数，L 为每请求的 K+1 个主模型验证位置。单卡报告先按本卡槽数和候选上限检查，[进程组](../../src/distributed/process_group.cpp)按已确认的能力交集和最小上限选择。仅精确匹配，混排、变长、无共同规格时仍用原候选按 Eager 验证。
- C++ [批次协议](../../src/distributed/executor_protocol.h)只在含验证候选数的 MVR1 后附加 MVG1 和 L，请求数沿用原批次头。普通图仍用 DGR1。[Worker](../../src/distributed/executor_worker.cpp)在提交前核对本卡规格和全部真实行。已下发的验证图指令与本卡能力不符时报告异常，禁止各卡单独回退。
- Python [服务适配](../../tools/weaveinfer/qwen3_process_chat.py)复核逐卡规格与交集。后台入口 `--mtp-graph-plan-only` 的 Python 模拟与 C++ 主机检查分别见 [TP-04AQ5a](../../project/TODO.md#tp-04aq5a)、[TP-04AQ5b](../../project/TODO.md#tp-04aq5b)。此项只接入计划层，模型未成功捕获并上报验证图时不选择回放。

<a id="mtp-position-confirm"></a>

### 7.139 MTP 缓存确认与等长批次位置

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)在提交主模型前向时显式标明有无候选。[C++ 缓存位置](../../src/distributed/qwen35_cache_state.h)只允许普通前向按整段确认。含候选的前向必须先确定有效输入前缀，再核对 KV 页、卷积历史和递归状态，即使全部接受也要走相同的保留流程。
- 等长批次先检查全部请求及位置，再撤销旧进度的可用性。只有所有层写入完整，单步 Decode 才能立即确认。多位置验证只登记各请求待确认的结束位置，随后按请求独立提交。设备执行失败、状态回退失败时不得沿用已被覆盖的旧状态。
- [Python 后台入口](../../test/distributed/run_mtp_output.py)通过 `--mtp-output-only` 执行 [C++ 主机检查](../../test/distributed/mtp_output_check.cpp)。原有 [39 项回执检查](../../project/TODO.md#tp-04an6a)和新增 [11 项缓存确认检查](../../project/TODO.md#tp-04ao1a)共 50 项。此处只验证位置与逐层写入记录，CUDA Graph 捕获与回放另行验收。

<a id="mtp-verification-slots"></a>

### 7.140 Qwen3.5 稠密进程的 MTP 验证工作区

- C++ [执行器](../../src/distributed/qwen35_executor.cpp)用本卡[有界工作区](../../src/distributed/batch_workspace.h)管理验证槽。在淘汰前缀或提交前向前，为每个验证请求分别取得租约。按已核准的最大宽度预留 FP32 输入和 FP16 隐状态，卷积窗口和递归矩阵按实际触及的回退位置分配，后续不换地址。采样确认与回退持有同一租约，未归还时禁止覆盖和卸载。
- C++ [模型](../../src/models/qwen3_5.cpp)通过 CUDA Runtime 将本卡真实 Token 和候选写入同一行，直接写回归一化隐状态。CUDA C++ 沿用卷积、递归及其快照算子。每轮清空有效写入标记，完成后逐项检查地址和布局。图捕获与页表适配仍单独跟踪，本次不发布验证图能力。
- [Python 常驻会话检查](../../test/distributed/run_mtp_rounds.py)通过 `--mtp-rounds-only` 核对每卡槽号、使用次数与验证步的对应关系。槽号只在本卡内比较。41 项模拟和 9 项设备检查分开运行。新增覆盖见 [TP-04AQ4a](../../project/TODO.md#tp-04aq4a) 和 [TP-04AQ4b](../../project/TODO.md#tp-04aq4b)。

<a id="mtp-verification-pages"></a>

### 7.141 Qwen3.5 稠密进程的 MTP 验证页表与逐位对照

- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)在候选确定后、验证前向之前，按真实输入加候选的总长度为每层 K、V 领取后缀页。保留历史页号，检查目标独占、无在途传输、各层映射一致。验证槽留出固定地址存放查询长度、页数、页表和末页长度。部分领取失败时隔离，主模型的有效进度仍由接受结果决定。
- [C++ 模型](../../src/models/qwen3_5.cpp)一次上传该行的元数据。每个全注意力层的 [CUDA C++ 写页算子](../../src/devices/cuda/attention/fastllm-attention.cu)按同一设备页表和末页长度，从两个连续的 FP16 张量按头、按位置同时写入独立的 K、V 页池。分页注意力复用该表。普通 Prefill 和单步 Decode 沿用原路径。此处尚未捕获验证图。
- 显式启用 [C++ 诊断](../../src/distributed/qwen35_paged_kv.cpp)时，在缩短缓存前导出整个验证段，包括最终拒绝的位置。[Python 检查](../../test/distributed/run_mtp_cache.py)通过 `--mtp-cache-only` 先比对每个源行与物理页中的原始字节，再检查有效前缀和后续执行。模拟与设备验收分见 [TP-04AQ4c](../../project/TODO.md#tp-04aq4c)、[TP-04AQ4d](../../project/TODO.md#tp-04aq4d)。

<a id="mtp-verification-inputs"></a>

### 7.142 Qwen3.5 稠密进程的设备端验证输入

- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)为每个验证槽按核准宽度预算 FP32 输入和绝对位置。上一轮只保留部分候选时，下一轮从实际保留的结束位置开始。只有显式诊断才在采样覆盖之前读取原始输入。
- [CUDA C++ 输入准备](../../src/devices/cuda/attention/fastllm-attention.cu)按值传递短页表和候选编号，同一次提交中读取本卡上一轮的采样结果，生成输入、连续文本位置和分页元数据。[C++ 模型](../../src/models/qwen3_5.cpp)直接借用这两行设备数据。普通单步、非验证 Prefill 和多模态位置的处理保持原样。输入准备位于主模型捕获范围之外。
- [Python 设备对照](../../test/distributed/run_mtp_cache.py)复用 `--mtp-cache-only` 的 6 个进程入口用例，检查本轮真实输入、全部候选及逐位置编号，包含被拒绝的后缀。另有 44 个模拟用例。见 [TP-04AQ4e](../../project/TODO.md#tp-04aq4e)、[TP-04AQ4f](../../project/TODO.md#tp-04aq4f)。

<a id="mtp-verification-scores"></a>

### 7.143 Qwen3.5 稠密进程的验证投影与批次输出

- [C++ 模型](../../src/models/qwen3_5.cpp)按行输出本卡 FP16 词表投影。[执行器](../../src/distributed/qwen35_executor.cpp)为每个验证槽按最大验证宽度核算和分配投影区，核对地址、布局、行范围与批次容量。普通输出仍沿用原有 FP32 路径。
- 验证时复用 [CUDA C++ 转换算子](../../src/devices/cuda/fastllm-cuda.cu)，将本请求全部位置的分数直接转入本批次 FP32 矩阵的对应区间。采样视图持有整批矩阵，验证槽保留至该请求的接受或回退结束。该步骤没有启用验证图。
- [Python 进程测试](../../test/distributed/run_mtp_scores.py)使用 `--mtp-scores-only`。显式诊断时只保存首个包含验证请求的三请求 Decode 批次，在整批写完后核对每卡投影、词表范围、请求顺序和行转换。数值差异按张量规则记录，行错位及证据缺失视为功能错误。生成继续独立执行三级比对。见 [TP-04AQ4g](../../project/TODO.md#tp-04aq4g)、[TP-04AQ4h](../../project/TODO.md#tp-04aq4h)。

<a id="mtp-verification-phases"></a>

### 7.144 Qwen3.5 稠密进程的等长批次预测与验证

- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)只对各行都含候选且验证宽度相同的多请求批次拆分阶段。在本卡按计划顺序完成全部 Eager 预测，再依次执行主模型前向，不引入额外跨卡屏障。其他批次沿用原来的逐项路径。
- [C++ 缓存进度](../../src/distributed/qwen35_cache_state.h)在首个预测之前统一撤销旧进度的可用性。每行独立核对逐层写入，整批完成后各请求分别保留或回退。预测或验证失败时隔离本卡，不发布部分结果。CUDA Graph 验证前向仍待接入。
- [Python 调度记录](../../test/distributed/run_mtp_rounds.py)从提交计划提取等长批次。[Python 专项](../../test/distributed/run_mtp_scores.py)沿用 `--mtp-scores-only`，预算 15 要求出现三请求等长验证，预算 5 按实际计划检查。按卡核对阶段、上下文、代次、采样步、宽度及请求数，并复用原有生成和缓存对照。

<a id="mtp-verification-work"></a>

### 7.145 Qwen3.5 稠密进程的验证前向工作区

- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)用同一份本卡容量表为 20 个 FP16 中间张量计费、分配、逐行复核地址和容量。按加载时核准的最大验证宽度计费一次，使用本卡分片宽度，不乘请求数。卸载时先确认设备访问结束。
- [C++ 稠密模型](../../src/models/qwen3_5.cpp)把各层临时结果写入[前向工作区](../../include/models/qwen3_5.h)。单次只借给一行验证，后续行在本卡流完成后复用。词嵌入、残差和最终归一化直接使用请求独占的隐藏状态，回退时仍可取到每个已确认位置。逐行递归的备用路径将结果写回固定存储。沿用原 CUDA C++ 算子，未开启验证图。
- [Python 进程测试](../../test/distributed/run_mtp_process.py)沿用 `--mtp-process-only`。从模型配置独立核算单卡工作区字节数，检查每次验证的输入宽度、核准容量、复用次数与生成结果。只统计上述张量的逻辑分配，不作为设备峰值或吞吐结论。

<a id="mtp-verification-kv-layout"></a>

### 7.146 Qwen3.5 稠密进程的验证段 KV 布局与直接写页

- [C++ 模型](../../src/models/qwen3_5.cpp)在非融合验证时把已拆出门控的临时区复用为转置后的 Q。保留连续的 K、V 原始布局 `[1,T,H,D]`，融合路径仍提供 `[H,T,D]`。T 表示本次验证宽度，H 和 D 分别为本卡 KV 头数和头宽。普通 Prefill 和 Decode 保持原路径。
- [CUDA C++ 写页](../../src/devices/cuda/attention/fastllm-attention.cu)先核对两份输入的形状、步长和目标池，按头和位置的元素步长读取 K、V，对照设备页表写入 FP16。保留现有跨页、接受和回退边界。
- [C++ 写页诊断](../../src/distributed/qwen35_paged_kv.cpp)按位置读取整行或跨头收集独立参考值。[Python 进程测试](../../test/distributed/run_mtp_process.py)固定两侧相同的融合阈值。[Python 缓存专项](../../test/distributed/run_mtp_cache.py)沿用 `--mtp-cache-only`，按头排列的参考行记录为 -1，按位置排列记录为 -2。尾页恰好填满和从新页开始两例要求融合，其他四例要求按位置写入。核对实际源布局、全部位置的位模式和最终保留的状态。

<a id="mtp-verification-recurrent-rows"></a>

### 7.147 Qwen3.5 稠密进程的逐位置递归验证

- [C++ 模型](../../src/models/qwen3_5.cpp)在序列融合关闭或不可用时，按实际验证宽度 T 借用连续的卷积与 BA 输入行。[CUDA C++ 原单步核](../../src/devices/cuda/fastllm-cuda.cu)按位置递增更新同一个活动状态，每步直接写到本卡 FP16 输出 `[1,T,H,D]` 的对应行。H 和 D 分别是本卡 V 头数与头宽。除最后一行外，更新后按原顺序保存可回退快照。
- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)在每次验证前清零本轮逐位置提交计数，沿用工作区的地址与容量检查。任一步失败后不重复提交，错误交给执行器隔离。视图不持有显存，不改变工作区预算。
- [Python 正式入口测试](../../test/distributed/run_mtp_process.py)使用 `--mtp-process-only`。新增两例通过已有环境开关关闭融合，验证每段实际逐位置提交数等于本轮宽度乘线性层数，并与普通 Decode 做生成对照。脚本含 40 个模拟和 10 个单卡用例。

<a id="mtp-verification-attention-mirror"></a>

### 7.148 Qwen3.5 稠密验证的分页注意力元数据

- [C++ 稠密模型](../../src/models/qwen3_5.cpp)在向本卡提交输入和页表后，通过[公共后端选择器](../../include/devices/cuda/attention/fastllm-attention-backend.h)声明验证段四份主机表与设备表同源，复用本卡预留的注意力输出。只在验证行持有映射期间有效，普通解码默认关闭。
- [C++ 派发](../../src/devices/cuda/cudadevice.cpp)将声明传入[原生 CUDA C++ 分页后端](../../src/devices/cuda/attention/paged/fastllm-paged-attention-native.cu)。单请求多位置路径核对主机镜像与本层 K、V 页号、长度和尾页，免去逐层四次元数据回读。实际收集仍读取同流设备页号，保留分块 cuBLAS 计算。仅设备更新的元数据仍从设备读取。FlashInfer 沿用已有选型和计划机制。
- [C++ 公共检查器](../../tools/src/tp_paged_cache_check.cpp)经真实页池追加与后端选择，对照跨页输出和四类错误输入。[Python 专项](../../test/distributed/run_ft_paged_cache.py)启用 `--cuda` 后总计 16 例，保存原始张量、误差和拒绝记录。此项不代表已捕获验证图或完成 GPU 性能验收。

<a id="mtp-verification-page-graph"></a>

### 7.149 多位置验证图的设备分页计划

- [CUDA 后端分派](../../src/devices/cuda/cudadevice.cpp)使用 C++ 传递图预热条件。[原生分页内核](../../src/devices/cuda/attention/paged/fastllm-paged-attention-native.cu)使用 CUDA C++，同源页表验证图在预热与捕获时都由设备读取历史长度和页号。普通多位置 Eager 仍使用已有分块路径。
- [FlashInfer 分页适配](../../src/devices/cuda/attention/fastllm-attention.cu)使用 CUDA C++，对有独立图所有者的单请求固定宽度查询，复用设备规划内核动态更新分块及合并边界。计划归属由固定元数据地址区分，图销毁后按所有者释放。预热建表或提交失败向调用方返回错误。
- [C++ 检查器](../../tools/src/tp_paged_cache_check.cpp)用公共 Worker 图和正式分页入口，固定四个查询位置，切换 256、128、136 个可见历史位置并改变页序。[Python 用例](../../test/distributed/run_ft_paged_cache.py)独立复算每个位置的均值，保存原始输出和误差，数值超限记录 WARNING。启用 CUDA 共 17 例，额外启用 FlashInfer 共 18 例。此项仅覆盖分页算子，整模型验证图单独验收。

<a id="mtp-verification-one-graph"></a>

### 7.150 Qwen3.5 稠密单请求主模型验证图

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)仅在同时启用预测和计算图时预热单请求规格，宽度为本次候选上限加一。启动前分配验证槽零和共享工作区，已分配部分从待申请预算扣除。每次改变页池前先销毁图和私有注意力计划，重建后重新捕获。完成最终核对才上报共同选图所需能力。
- [模型前向](../../src/models/qwen3_5.cpp)通过 [C++ 捕获上下文](../../include/models/qwen3_5.h)借用固定地址，图内只录制主模型前向。输入和页表由 CUDA C++ 在图外填入，卷积窗口和 VK 递归矩阵在本卡固定中转区与请求间复制。各卡的 FP16 投影、最终隐状态及各前缀快照直接写入本轮独占的租约。验证后沿用原采样、接受和缓存回退流程。
- [公共图生命周期](../../src/distributed/worker_graph.h)约束捕获、回放和销毁。核对捕获时的完整逐层写入记录、页池和槽位地址。本卡设备操作完成且布局通过检查才确认回放。候选不足时保留实际候选执行 Eager，已提交后失败隔离本卡。
- [Python 进程用例](../../test/distributed/run_mtp_graph.py)通过 `--mtp-graph-only` 对照同配置生成，核验每卡加载能力、每次真实执行路径和卸载计数。多请求整批验证图见[下一节](#mtp-verification-batch-graphs)。

<a id="mtp-verification-batch-graphs"></a>

### 7.151 Qwen3.5 稠密进程的等长多请求验证图

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)为本次允许的 1、2、4 请求分别捕获候选上限加一的验证宽度。允许至少四个候选时，两请求和四请求还捕获宽度 3。规格只用于本轮功能接入，最终范围仍待实测。各卡独立持有图，普通解码的补齐规则不适用于验证图。
- [公共选图逻辑](../../src/distributed/decode_graph_plan.h)按各卡交集精确匹配。等长请求先在图外生成所有候选。各卡按本轮请求顺序重建输入、页表和线性状态，再各提交一次整批图。图内按流顺序执行每行主模型前向，复用临时计算区。未合并为一次跨请求矩阵乘法，不据此推断提速。
- [C++ 模型前向](../../src/models/qwen3_5.cpp)沿用现有 CUDA C++ 算子。每行固定存储的地址在捕获与回放时均需核对，输入、投影、隐藏状态和可回退快照保持行间独占。同一行在不同规格间共用固定存储，启动预算只计算一次。失效时先销毁所有图再释放共享的中转区。整批完成后才确认回放，各请求仍独立判断接受范围和回退。
- [Python 后台入口](../../test/distributed/run_mtp_batch_graph.py)使用 `--mtp-batch-graph-only`。复用[真实提交与保留检查](../../test/distributed/run_mtp_rounds.py)对照逐卡预测、验证、回放、槽位及卸载，核对并发与单独生成的实际输出。缺少目标规格的真实批次时测试失败。模拟检查与设备验收独立记录。

<a id="tp-guarded-begin"></a>

### 7.152 普通 TP 请求初始化时传递停止条件

- [C++ 进程组](../../src/distributed/process_group.cpp)允许提前续算和 MTP 随请求上下文向各参与卡传递同一份停止条件。沿用[二进制协议](../../src/distributed/executor_protocol.h)的初始化指令约束，各卡由 [C++ Worker](../../src/distributed/executor_worker.cpp)在分配前检查 EOS 范围。普通多卡查询仍须指定目标卡，专家组维持原有请求归属。
- [Python 用例入口](../../test/distributed/run_tp_window.py)通过 `--tp-window-only` 调用 [C++ 进程组检查](../../test/distributed/begin_rejection_check.cpp)，分别在 TP2、TP4 验证合法初始化、非法停止条件的全组拒绝、原请求的逐卡状态与真实输出。

<a id="mtp-verification-memory"></a>

### 7.153 MTP 验证快照的实际显存统计

- [C++ 批次工作区](../../src/distributed/batch_workspace.h)按底层存储逐个访问借出和空闲区域，共享租约不增加物理份数。[Qwen3.5 稠密执行器](../../src/distributed/qwen35_executor.cpp)在按需查询时核对每层卷积和递归快照的形状、容量和地址，沿用实际缓存分配的去重检查。验证结束后继续统计保留的区域，直到实际释放。此处只统计线性状态，验证投影等工作区沿用启动预算。
- [C++ 工作区检查](../../test/distributed/forward_completion_check.cpp)覆盖只读访问和失败中断。[设备检查](../../test/distributed/qwen35_index_check.cpp)使用正式加载、预填充、变长验证、请求回收和卸载，核对实际保留的位置与生成结果范围。
- [Python 后台入口](../../test/distributed/run_mtp_memory.py)用 `--mtp-memory-only` 分开模拟、主机及单卡执行，沿用[单卡读数核算](../../test/distributed/run_qwen35_memory.py)。首次短验证只占用一对快照，增到四对后缩短仍保留四对。双槽 Graph 捕获预分配八对，规格之间不重复累计。结束请求时清除逻辑占用，验证槽和已使用的请求状态槽均随模型保留。

<a id="dense-resident-slots"></a>

### 7.154 Qwen3.5 稠密模型的常驻线性状态槽

- [C++ 专用池](../../src/distributed/qwen35_state_slots.h)仍按本卡容量限额延迟分配。确认本代访问结束和状态完整后，窗口与矩阵成对归池，清除有效形状、步长和转置标记。再次领取建立新身份。未完成分配的首次申请不作为常驻槽发布。
- [C++ 执行器](../../src/distributed/qwen35_executor.cpp)把借出和空闲两部分的实际分配各计一次。前缀命中后用独立快照覆盖目标，回载失败只撤销该次绑定和新增分配。未命中时[模型前向](../../src/models/qwen3_5.cpp)仍走空形状的首次计算路径，使用原 CUDA C++ 算子初始化或写满窗口和矩阵。KV 页面按原引用计数归还。
- [Python 共享前缀检查](../../test/distributed/run_qwen35_shared_prefix.py)通过 `--shared-prefix-only` 核对恢复、清空索引和独立重算。开启索引诊断时，只输出本卡上下文、槽号和复用地址数量，避免导出实际地址。[普通显存检查](../../test/distributed/run_qwen35_memory.py)补查抢占重入和首轮前取消。[MTP 检查](../../test/distributed/run_mtp_memory.py)区分请求状态槽和验证快照，两个槽池分别计数。

<a id="dense-cache-unload"></a>

### 7.155 稠密模型卸载时逐笔核对缓存归还

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)在本卡请求、在途任务和借出槽清空并同步设备后，登记各层 KV 池、常驻状态槽、前缀和 MTP 验证快照的独占分配。先销毁图并解除引用，按既有顺序销毁持有者，最后逐地址核对。异常时隔离本卡，不发布卸载成功。普通推理不新增设备查询或跨卡等待。
- [C++ 归还记录](../../include/devices/cuda/worker_cache_release.h)只在本次卸载中借用。每块缓存都必须按登记的途径成功归还一次。[CUDA C++ 分配器](../../src/devices/cuda/fastllm-cuda.cu)在调用线程内报告直接释放结果，或在本卡池锁内确认占用转为空闲、容量足够且没有图固定引用及待完成事件。只统计缓存描述符占用的字节，池块余量不计入。池内归还不代表驱动释放。
- [C++ 原进程重载检查器](../../test/distributed/model_lifetime_check.cpp)与 [Python 检查入口](../../test/distributed/run_cache_release.py)通过 `--cache-release-only` 分开核对合成记录、主机逻辑和单卡、双卡实际重载。每轮预期每个全注意力层各有一对 K、V 分配，每个线性层各有一对窗口、矩阵分配。[Python MTP 检查](../../test/distributed/run_mtp_memory.py)分别按 Eager、Graph 额外保留的快照数核对卸载。

<a id="worker-tp-reservation"></a>

### 7.156 多卡启动期间的显存预留与托管分配

- [C++ 显存管理器](../../src/distributed/worker_budget.h)在每笔启动申请前检查设备总量及本卡空闲量。空闲量至少要覆盖尚未申请的托管存储、批次工作区及专用池缺口，已申请部分不重扣。最后一次分配后复查托管总量及剩余预留，读数异常或容量不足时停止发布。
- [C++ Worker](../../src/distributed/executor_worker.cpp)各自申请结果槽、采样工作区和词表汇总区。普通 TP 仅根卡需要排序区，各卡都按词表分片准备汇总区。通过 [CUDA Runtime 接口](../../src/distributed/worker_memory.h)操作绑定设备，不增加卡间等待。核对只覆盖读数时点，不能阻止外部进程后续申请显存。
- [Python 检查器](../../test/distributed/run_qwen35_tp_budget.py)通过 `--tp-budget-only` 选择合成、主机或设备检查。[C++ 主机用例](../../test/distributed/qwen35_index_check.cpp)控制分配之间的余量变化。[C++ 进程组](../../test/distributed/qwen35_group_check.cpp)复用双请求混排的逐卡查询。Python 按头数、词表、预热峰值及各卡实际页数复算，核对 TP2 与 TP4 普通 Eager 启动和运行中读数。

<a id="tp-gpu-utilization"></a>

### 7.157 普通 TP 的逐卡显存比例

- [Python 命令和会话入口](../../tools/weaveinfer/qwen3_process_chat.py)与 [C++ 生成会话](../../src/distributed/process_generation.cpp)沿用同一个比例值，普通 TP 的各卡独立计算上限。比如设置 0.75，24 GiB 和 80 GiB 的两张卡分别获得 18 GiB 和 60 GiB 的预算。
- [C++ 预算管理器](../../src/distributed/worker_budget.h)对默认 90% 使用整数比例。自定义比例按协议实际传递的双精度值拆为整数有效位和二的幂。用 128 位中间结果精确相乘，下取整到字节。安全余量只扣一次，托管申请仍须满足[本卡实际余量](#worker-tp-reservation)。
- [Python 多卡检查入口](../../test/distributed/run_qwen35_tp_utilization.py)使用 `--tp-utilization-only`，复用[入口检查](../../test/distributed/run_qwen35_entry.py)核对各卡预算和实际输出。模拟、[C++ 主机检查](../../test/distributed/executor_contract.cpp)及真实设备验证分开记录。

<a id="mtp-workspace-charge"></a>

### 7.158 MTP 验证工作区的启动预算与常驻核算

- [执行接口](../../include/distributed/model_executor.h)与[稠密执行器](../../src/distributed/qwen35_executor.cpp)使用 C++ 在同一 Worker 内报告工作区字节。Graph 在预热之前分配验证前向张量及固定输入输出，Eager 在确定 KV 页数后分配验证前向张量。卷积及递归快照仍按各自状态池核算。
- [本卡显存管理器](../../src/distributed/worker_budget.h)在预热与加载完成时分别按常驻下限与驱动增量的较大值计费。新分配量从工作区预留和待申请总量同步扣除。相同的常驻总量可重复确认，缩减、超额或溢出均拒绝。保持预热给出的 KV 上限和权重、缓存上限。
- [Worker 加载流程](../../src/distributed/executor_worker.cpp)在提交托管余额前核对执行器的报告，用 C++ 记录预热时常驻、原预留、加载后常驻及剩余预留。首次托管申请到发布期间仍为未落实部分留足空间。
- [C++ 主机检查](../../test/distributed/qwen35_index_check.cpp)覆盖 8 个预算边界。[Python 入口](../../test/distributed/run_mtp_memory.py)通过 `--mtp-memory-only` 分开检查 38 项模拟、10 项主机和 2 项设备场景。单卡按真实配置和已分配的验证槽独立复算，核对首次物理快照与启动额度。范围见 [TP-04AE5b4](../../project/TODO.md#tp-04ae5b4)、[TP-04AE5b5](../../project/TODO.md#tp-04ae5b5)、[TP-04AE5b6](../../project/TODO.md#tp-04ae5b6)。

<a id="tp-paired-receipts"></a>

### 7.159 普通 TP 首轮和提前续算交错接收

- [C++ 进程组](../../src/distributed/process_group.cpp)由原通信线程独占各卡连接。一次监听保留逐卡半帧，首轮先到的卡在尚无续算时暂停读取。计划送出后继续监听该连接，其他卡的首轮回执仍可在途。
- [C++ 续算窗口](../../src/distributed/executor_window.h)按已校验连接、会话及两个已发送的指令号分配回执。两轮分别核对原计划中的请求、代次、生成步、行序和跳过掩码。重复、未发送或跨会话的帧触发原故障处理。原指令号和集合通信顺序不变。
- [C++ 控制线程](../../src/distributed/generation_round.cpp)仍先消费首轮，再复核续算。早到的进度各自归属原交接区，不能提前兑现 Token 或页预算。仅首轮完整校验后才切换下一轮接收时限。保持最多提前一轮的限制。
- [C++ 双连接检查](../../test/distributed/tp_window_check.cpp)由 [Python 入口](../../test/distributed/run_tp_window.py)通过 `--tp-window-only` 组织。共 21 个模拟、19 个原有主机场景、[4 个跨轮场景](../../project/TODO.md#tp-04l3f1)和 6 个设备场景。控制查询与计算、归还同时在途的覆盖范围仍见 [TP-04L3f](../../project/TODO.md#tp-04l3f)。

<a id="batch-target-query"></a>

### 7.160 普通多卡批次等待期间的单卡只读查询

- [C++ 进程组](../../src/distributed/process_group.cpp)在普通 TP 批次等待其余卡回执时，由同一通信线程监听队首的[单卡查询](../../include/distributed/process_group.h)。仅目标连接的本轮回执通过校验后才能发出，其他卡不补发空指令。没有诊断请求时不额外发送查询。
- 组批次保留原指令号，查询单独分配序号、接收位置和截止时间。同一时刻最多穿插一个查询。查询先到便发布独立凭据。批次先到则先交付整批，由原线程继续收齐查询，禁止重复首发或把半帧当作新消息头。协议故障沿用组隔离，查询未命中仅通知查询方。
- 不跨越排队中的写操作。归还窗口见[下一节](#release-target-query)。普通批次和归还支持[有界查询重试](#target-query-retry)。单卡、提前续算和专家并行仍沿用原收发路径。定向查询不参与正常推理的准入和资源归还。
- [C++ 主机检查](../../test/distributed/batch_peer_check.cpp)与 [Python 对端](../../test/distributed/batch_peer_worker.py)按两张卡的身份交替设置放行条件。[Python 入口](../../test/distributed/run_batch_peer.py)通过 `--batch-peer-only` 组织 18 项模拟、32 项主机检查。新增范围见 [TP-04L3f2](../../project/TODO.md#tp-04l3f2) 和 [TP-04L3f3](../../project/TODO.md#tp-04l3f3)。

<a id="release-target-query"></a>

### 7.161 普通 TP 归还期间的定向只读查询

- [C++ 通信线程](../../src/distributed/process_group.cpp)在整组普通归还和抢占归还期间复用[定向查询](#batch-target-query)。目标卡必须已确认最终归还。如果同时下发一批独立计算，还要确认该卡的计算回执。单独的在途通知不能开放查询。定向查询不会恢复调度额度。
- [C++ 控制协议](../../src/distributed/control_replay.h)沿用原指令和重试规则。归还与独立批次并行时，先预留本次补发区间及批次序号，查询取更大的序号，慢卡仍可在原区间内补发。单独归还沿用实际发送顺序。已知重复尾帧仅在序号、会话和原始回执均一致时消费。
- [C++ 主机检查](../../test/distributed/batch_peer_check.cpp)调用正式进程组接口。[Python 入口](../../test/distributed/run_query_release.py)通过 `--query-release-only` 组织 14 项模拟和 14 项主机检查。对调快慢卡，检查普通归还、抢占、独立计算、预留补发号、实际补发尾帧、查询未命中与错误序号。见 [TP-04L3f4](../../project/TODO.md#tp-04l3f4) 和 [TP-04L3f5](../../project/TODO.md#tp-04l3f5)。

<a id="target-query-retry"></a>

#### 多卡等待期间的定向查询重试

[进程组通信线程](../../src/distributed/process_group.cpp)使用 C++ 管理每个只读查询的首发序号、已发送序号、半帧和截止时刻。显式设置 `queryRetry` 后，普通 TP 批次、普通归还、抢占归还及归还与独立批次交错期间，已经答复全部本卡操作的目标连接可处理队首查询。仍在处理本卡操作的连接不接受穿插。查询不跨越写操作或已启动的心跳。

- [监听器](../../src/distributed/control_replay.h)提前唤醒原收包循环，只对目标卡补发同一查询。查询与原事务各自计时，原事务无需等待查询完成。已启动的查询独占本卡读端，不能同时向这张卡发起新的批次。
- 原事务先结束时，通信线程将已读帧头或正文移交给原查询，沿用剩余次数和时限。首个有效回执完成查询，迟到副本须与其一致。查询不能确认资源归还，也不会重发任何计算。
- [双卡对端](../../test/distributed/batch_peer_worker.py)和[协议模拟](../../test/distributed/run_query_release.py)采用 Python，交换快慢卡分别核对 5 种重试情况。[C++ 主机检查](../../test/distributed/batch_peer_check.cpp)另行调用正式通信线程。通过后台入口 `--query-release-only` 分别组织 24 项模拟和 24 项原生检查，验收范围见 [TP-04Q8a](../../project/TODO.md#tp-04q8a)、[TP-04Q8b](../../project/TODO.md#tp-04q8b)。

<a id="release-stream"></a>

### 7.162 等待归还期间按已确认进度连续调度

- [C++ 常驻调度器](../../src/distributed/generation_round.cpp)在首批独立结果确认后复核取消、到期、等待队列和活动项状态。每轮重新建立 Token、页、模型状态槽和并发预算。持续按实际占用保留收尾请求，跳过全部已停止项，按现有顺序安排其他已准入请求。沿用分块、MTP 及逐卡图规格约束。
- [C++ 交接记录](../../include/distributed/release_window.h)借用[一次性计划入口](../../include/distributed/batch_window.h)。每次最多交接一批，不叠加提前提交。末卡完成时取走已受理计划并关闭入口，拒收的计划不推进执行位置。控制线程未选出合法任务时主动关闭入口。单卡只读查询尚未读完时继续由其原读者收帧。
- [C++ 通信线程](../../src/distributed/process_group.cpp)保持原归还时限和补发范围，追加批次使用独立的递增序号，不重发计算。每批从首次向任一卡发送时开始计时，各卡共用该批时限。归还在途时先受原归还截止时间约束，全组确认后停止归还重试和对应的唤醒，仅等待当前计算的剩余时间。举例来说，指令时限为 10 秒，归还开始后第 8 秒发出续算，第 9 秒完成归还，续算的截止时间仍是第 18 秒。归还先确认可交付原请求，独立结果先确认可交付该批输出。失败时唤醒等待者并由原事务反馈原因。只有整组操作完成后才按每张卡的最后一条计算或归还回执更新空闲量与可安全回收后的容量。
- [C++ 主机检查器](../../test/distributed/release_batch_check.cpp)与 [Python 报告校验](../../test/distributed/run_release_stream.py)使用 `--release-stream-only`。主机模式检查真实调度与模拟对端，`--fixtures-only` 检查合成报告。见 [TP-04S1e](../../project/TODO.md#tp-04s1e) 和 [TP-04S1f](../../project/TODO.md#tp-04s1f)。

<a id="batch-heartbeat"></a>

### 7.163 普通 TP 批次执行期间的心跳

- [C++ 进程组](../../src/distributed/process_group.cpp)在普通多卡批次及抢占归还时继续监听自动心跳期限和队首的[显式心跳](../../include/distributed/process_group.h)。最先空闲的卡启动本次全组探测，后续卡逐个在本卡原应答确认后使用同一序号。未确认卡继续监听原批次。每个批次最多交错一次心跳。
- 控制连接只由原通信线程读写。已出队的单卡查询先完成，已发出的心跳先于后续指令完成。半帧按连接保留，已校验的卡不再探测。批次完成后可独立返回计算结果，尚未完成的心跳继续沿用首次发送的时限。只有整组回执均通过会话、序号、类型与空正文校验后才算探测成功。协议故障隔离整组并唤醒等待者。
- [C++ 主机用例](../../test/distributed/batch_peer_check.cpp)用文件事件控制[两个 Python 对端](../../test/distributed/batch_peer_worker.py)先后返回的时机。[Python 检查入口](../../test/distributed/run_batch_heartbeat.py)使用 `--batch-heartbeat-only`，附加 `--fixtures-only` 只验证模拟对端。见 [TP-04L3k1](../../project/TODO.md#tp-04l3k1) 和 [TP-04L3k2](../../project/TODO.md#tp-04l3k2)。

<a id="kv-layer-report"></a>

### 7.164 稠密模型按层报告 K 和 V 池容量

- [稠密执行器](../../src/distributed/qwen35_executor.cpp)在 C++ 中从每个实际页池取得可用上限。重建和捕获后重新核实，计算图确认持有固定页后在对应 K、V 明细和共同上限各扣一次。线性状态、临时占用和动态空闲量不进入静态上限。
- [C++ Worker](../../src/distributed/executor_worker.cpp)在加载时转交[模型信息](../../include/distributed/model_executor.h)中的[逐池明细](../../include/distributed/kv_page_demand.h)。[二进制协议](../../src/distributed/executor_protocol.h)在原容量字段之后可附加 `KPL1`、层数和按模型层号递增的记录，每条包括 32 位层号、64 位 K 页数和 64 位 V 页数。单卡帧只含本卡，整组按连接顺序保存在[加载结果](../../include/distributed/executor_command.h)。
- [C++ 加载校验](../../src/distributed/weight_validation.cpp)拒绝同组部分卡缺失明细，整组旧帧可按原上限处理。[模型层校验](../../src/distributed/qwen35_checkpoint.cpp)独立核对全注意力层集合。[常驻调度器](../../src/distributed/process_generation.cpp)在入队和重建复查时通过[页池快照](../../include/distributed/generation_budget.h)逐卡比较同页长的各个 K、V 上限。各池页数允许不同，动态组批仍按同等需求折算，不增加逐请求查询。
- [Python 模拟与主机入口](../../test/distributed/run_kv_pool_report.py)通过 `--kv-pool-report-only` 分开核对模拟帧与 [C++ 加载检查器](../../test/distributed/qwen35_validation.cpp)。[设备重载检查器](../../test/distributed/model_lifetime_check.cpp)使用正式 Worker。范围见 [TP-04L23j](../../project/TODO.md#tp-04l23j)、[TP-04L23k](../../project/TODO.md#tp-04l23k)、[TP-04L23l](../../project/TODO.md#tp-04l23l)。

<a id="moe-pool-report"></a>

### 7.165 MoE 预热扩池与 EP 归属卡容量

- [MoE 缓存](../../src/distributed/qwen35_moe_cache.cpp)使用 C++ 读取本卡各全注意力层的 K、V 物理上限并核对页长和张量布局。[独立执行器](../../src/distributed/qwen35_moe_executor.cpp)在预热及可选扩池结束后才取得快照。沿用已有 CUDA 页池和流，不修改设备算子。
- [C++ 权重回执校验](../../src/distributed/weight_validation.cpp)按 MoE 层计划核对覆盖范围。两池分别受每槽 16 页的上限约束。预热不足时仍检查其他卡的回执，缺卡时不发全组卸载。
- [C++ 常驻调度器](../../src/distributed/process_generation.cpp)按物理卡保存整组加载结果。当前每卡至少保障 2048 个位置，首次静态检查沿用共同保障值。[组批预算](../../include/distributed/process_generation.h)按卡核算。[续算判断](../../src/distributed/generation_round.cpp)直接向[原容量快照](../../include/distributed/generation_budget.h)指定归属卡，只比较该卡的各个池和实际占用。普通 TP 仍核对所有参与卡。
- [Python 逐卡模拟](../../test/distributed/run_qwen35_moe_ep_report.py)只判读模拟帧。[C++ 加载检查器](../../test/distributed/qwen35_moe_report_check.cpp)、[调度及组内生成](../../test/distributed/expert_group_check.cpp)和[设备扩池检查](../../test/distributed/qwen35_moe_executor_check.cpp)分别验证正式路径。详情见 [TP-04L23m](../../project/TODO.md#tp-04l23m) 至 [TP-04L23q](../../project/TODO.md#tp-04l23q)。

<a id="begin-allocation"></a>

### 7.166 首次请求的私有分配失败与零占用证据

- [公共 C++ Worker](../../src/distributed/executor_worker.cpp)在首次输入缓冲区登记前遇到主机分配失败，或[立即完成句柄](../../src/distributed/executor_pending.h)返回同一身份的请求级分配失败时，仅在确认没有新增占用后发送拒绝帧。原生错误、输入行拒绝、前缀重协商、与计算合并下发的重算或延迟完成仍走故障处理。独立重新申请见[重入失败处理](#reentry-allocation)。
- [稠密执行器](../../src/distributed/qwen35_executor.cpp)在登记主机缓存和设备访问前撤回描述符租约，复核活动槽与实际页归属。[MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)独立撤销本次请求登记和本卡句柄。两者均为 C++，保留模型专有回收路径。不能完成回滚或核对时不发布零占用。
- [拒绝对象](../../include/distributed/executor_command.h)和[二进制回执](../../src/distributed/executor_failure.h)沿用现有可选占用字段。只有资源不足的拒绝必须携带显式零页、零槽、零字节。全体参与卡一致确认后，[调度器](../../src/distributed/generation_round.cpp)只取消本次申请，不重发回收、不增加可用量，正常推进其他请求。回执缺失或占用不明时沿用故障隔离。首次成功与拒绝混合的有限回滚范围见[下一节](#begin-partial)。
- [Python 入口](../../test/distributed/run_begin_allocation.py)选择 `--begin-allocation-only`。合成判读、[C++ 协议和调度检查](../../test/distributed/begin_rejection_check.cpp)、真实 Worker 设备检查分开记录。设备模式同时设置索引诊断目录和 `WEAVEINFER_QWEN35_TEST_DESCRIPTOR`，按 Rank 指定一次失败的上下文序号，零禁用。见 [TP-04S4i](../../project/TODO.md#tp-04s4i) 至 [TP-04S4m](../../project/TODO.md#tp-04s4m)。

<a id="begin-partial"></a>

### 7.167 普通 TP 首次申请部分成功后的定向归还

- [C++ 进程组](../../src/distributed/process_group.cpp)在各代独立初始化中接受成功和资源不足并存。带前缀时还需核对[空交集和双容量证据](#prefix-participation)。先按连接核对会话、序号、身份、槽位和词表。拒绝卡须明确报告本次零占用，其他混合失败、缺失或损坏回执仍隔离。
- 通信线程只向成功卡发送同一代的错误归还。保留全部进程的退出监听，归还沿用原重试上限、在途反馈和尾帧校验。未收齐最终零占用回执前不允许撤销本次占用。未分配卡无需响应归还。
- [C++ 请求级拒绝](../../include/distributed/executor_command.h)只在协调进程内携带按卡归还记录。[协议层](../../src/distributed/executor_failure.h)不允许 Worker 发送组级凭据。[请求生命周期](../../include/distributed/request_lifecycle.h)在[连续调度](../../src/distributed/generation_round.cpp)与[直接生成](../../src/distributed/process_generation.cpp)中分别登记未分配与已停止访问、已归还，不改写先裁定的终止原因。
- [Python 检查入口](../../test/distributed/run_begin_partial.py) 使用 `--begin-partial-only`。[Python 对端](../../test/distributed/batch_peer_worker.py)独立模拟两张卡。[C++ 检查器](../../test/distributed/begin_rejection_check.cpp)分别验证通信、调度和真实 TP2、TP4 设备复用。见 [TP-04S4n](../../project/TODO.md#tp-04s4n) 至 [TP-04S4q](../../project/TODO.md#tp-04s4q)。

<a id="moe-registration"></a>

### 7.168 MoE 归属卡请求登记失败后的槽位复用

- [MoE 本卡缓存](../../src/distributed/qwen35_moe_cache.cpp)以 C++ 核对撤销后的槽、句柄映射和空槽页表。[C++ 执行器](../../src/distributed/qwen35_moe_executor.cpp)核实原有请求的 UUID、代次和上下文后才报告零占用。核对失败时隔离本卡。检查只读取主机元数据，不发起 CUDA 或专家通信。
- 默认关闭故障注入。仅当 `WEAVEINFER_GENERATION_PROGRESS_TRACE=1` 且设置 `WEAVEINFER_QWEN35_MOE_TEST_REGISTER=<rank>:before` 或 `<rank>:after` 时，在指定卡已有一个活动请求且下一个新请求刚取得槽位时触发一次。两个位置分别位于插入活动表之前和之后，均在登记成功回执之前。重算与预热不消费注入。
- [C++ 进程组检查器](../../test/distributed/expert_group_check.cpp)走正式单卡及专家组入口。保留旧请求首步结果，检查登记失败后的本卡查询、槽位重用和清空。后续沿用正式 CUDA C++ 前向和 GPU 采样。[Python 专项](../../test/distributed/run_qwen35_moe_registration.py) 通过 `--qwen35-moe-registration-only` 组织小模型和证据，复用[逐请求生成比较](../../test/distributed/run_expert_group.py)。范围见 [TP-04S4r](../../project/TODO.md#tp-04s4r) 至 [TP-04S4t](../../project/TODO.md#tp-04s4t)。

<a id="prefix-participation"></a>

### 7.169 前缀恢复前的局部拒绝与空上下文归还

- [稠密执行器](../../src/distributed/qwen35_executor.cpp)通过 [C++ 加载信息](../../include/distributed/model_executor.h)声明本卡固定的候选位置数。[公共 Worker](../../src/distributed/executor_worker.cpp)在加载时备好[空候选数组](../../src/distributed/prefix_participation.h)。本卡在前缀求交前明确拒绝初次申请时，仍以全零数组参加同一次 NCCL 求交。其他卡得到空交集，不领取快照。单卡和无恢复上限路径不增加通信，求交失败不重发。
- [C++ 进程组](../../src/distributed/process_group.cpp)仅接受当代首次独立申请中资源不足且有零占用证据的拒绝。其余卡必须确认未领取任何页，未报告快照失效或额外字节占用。只向已分配的卡发归还，每张卡的最终直接可用页及安全可用页必须与它自己初始化时相同。证据缺失或矛盾时隔离，已连同重算或其他批次下发的申请及前缀缩短重试不适用此处理。
- [Python 入口](../../test/distributed/run_prefix_participation.py)通过 `--prefix-participation-only` 分开运行双卡协议模拟、[C++ 主机检查及设备检查](../../test/distributed/begin_rejection_check.cpp)。TP2 和 TP4 设备检查在第三次申请前保留快照与另一个存活请求，核对第四次申请恢复位置及存活请求后续输出。沿用正式 CUDA C++ 前向与采样，未修改算子。见 [TP-04S4u](../../project/TODO.md#tp-04s4u) 至 [TP-04S4x](../../project/TODO.md#tp-04s4x)。

<a id="kv-reload-room"></a>

### 7.170 回载前同时复核目标页和首个追加分块

- [稠密 C++ 执行器](../../src/distributed/qwen35_executor.cpp)根据协商后的完整页边界和本代输入总长求出最小合法追加量。[主机及磁盘回载](../../src/distributed/worker_host_prefix.h)先保护已驻留的页，再把缺失的目标页数交给本卡[公共前缀索引](../../src/distributed/worker_prefix.h)。
- C++ 索引核对本卡所有必需页池的安全可用量。若回载 5 页后还须追加 129 个 Token，每页 128 个位置时须至少有 7 页可用。只有 6 页时保留原缓存、退回刚领取的引用，沿用缩短恢复位置的流程。满足条件时只为 5 页回载补缺，追加页等前向时按实际计划领取。各卡独立检查，不新增集合通信。
- C++ 回载预检拒绝时，先按原池归还所有驻留引用，再清空 K、V 描述符的形状、步长和页池绑定。即使驻留页数为零，也须撤销绑定。这样复用的常驻槽可通过空槽检查，同一请求能按更短的共同前缀重试。未知的页归属仍按故障隔离处理。
- [Python 判读](../../test/distributed/run_kv_reload_room.py)使用 `--kv-reload-room-only`。模拟数据和 [C++ 主机页池检查器](../../test/distributed/worker_kv_room_check.cpp)分开运行。见 [TP-04L20e](../../project/TODO.md#tp-04l20e)、[TP-04L20f](../../project/TODO.md#tp-04l20f)。本项不修改 CUDA C++ 搬运与模型计算。

<a id="tier-reentry"></a>

### 7.171 抢占重入时的分层前缀恢复与输出交付

两个请求分别输入 1024 个不同序列的 Token，每个请求生成两个 Token。128 个位置为一页，每轮为每个请求安排 128 个位置。副本的 16 页用尽后，两者下一步都需要新页。调度器抢占后准入的请求，保留请求继续一步。重新准入时输入长度为 1025，生成进度仍为 1。完整命中 1024 个位置时只需计算最后一个已生成的 Token，随后交付第二个输出。

- C++ [调度器](../../src/distributed/generation_round.cpp)在单独初始化和随批次初始化共用的分配确认处调用[重入校验](../../src/distributed/process_generation.cpp)。核对原请求的新代次、已接受步数、输入边界和最短尾段。沿用初始化回执，无额外全组查询。显式开启 `WEAVEINFER_GENERATION_PROGRESS_TRACE=1` 时记录恢复上限、页预算、实际位置与剩余量。
- C++ [请求生命周期](../../include/distributed/request_lifecycle.h)在收到共同恢复结果且各卡确认分配后确定首步。新代次已接受至少一个输出，且覆盖了最后一次前向的全部位置时，从 `NONE` 直接进入 `DECODE`。最后一个已交付 ID 仍占一个输入位置、扣一个 Token 的预算，只采样下一步。首次准入、抢占前尚无输出或仍缺历史时保留 `PREFILL`，即使重算到最后仅剩一个位置也不提前切换。
- C++ [Worker](../../src/distributed/executor_worker.cpp)从重新准入的输入末尾取已接受 ID，经 CUDA Runtime 写入本代独占的 FP32 采样槽，确认本地拷贝完成再回执。该输入不重放采样，不推进随机流和惩罚历史。[批次映射](../../src/distributed/executor_batch.h)在缩短恢复范围或首步前向完成后清除恢复标记。[稠密](../../src/distributed/qwen35_executor.cpp)与 [MoE](../../src/distributed/qwen35_moe_executor.cpp) 的 C++ 执行器各自核对实际恢复位置和 ID，沿用 CUDA C++ 普通解码，不用旧代的候选预测。
- C++ [主机与设备检查入口](../../test/distributed/prefix_budget_check.cpp)复用正式会话、调度、归还和交付流程。主机通过逐卡协议回执验证四个恢复起点，检查本卡先恢复 1024 再协商至 896 时撤销解码输入。设备通过稠密 [Qwen3.5 执行器](../../src/distributed/qwen35_executor.cpp)及原有 CUDA 计算路径验证两卡均为 16 页时的无备份与主机写穿，以及第二张卡有 17 页时的局部回载。
- 四卡设备检查沿用同一 C++ 调度与 CUDA C++ 前向。页数为 `17,17,17,16` 且关闭主机备份时，前三卡可恢复，末卡缺页，全组从零重算。页数为 `17,16,17,16` 且开启主机写穿时，仅 Rank 1 和 3 各回载一页，全组恢复至 1024。两种规模均在请求全部结束后由检查器逐卡核对活动占用归零，允许缓存保留可复用前缀。正式推理流程不增加查询。
- Bash [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--tier-reentry-only`。Python [报告端](../../test/distributed/run_tier_reentry.py)独立核对每代提交、前向、采样、归还、各卡本地及共同命中位置与回载凭据，并对照上一代的最后一次交付检查每卡实际解码输入。`--fixtures-only` 只验证判定器。主机使用 `--build` 指向已编译产物。设备另需 `--model` 和 `--architecture`，[用例选择](../../test/distributed/run_qwen35_batch.py)默认仅运行 TP2，明确指定 `--world 4` 时仅运行 TP4。磁盘层与更长历史的验证另计。

<a id="prefix-reentry-failure"></a>

### 7.172 重入和前缀缩短重试的本地错误传播

- C++ [公共 Worker](../../src/distributed/executor_worker.cpp)在提交初始化和检查延迟完成时共用[前缀协商记录](../../src/distributed/prefix_participation.h)。重入时槽位不足、重试时旧代上下文不匹配，或主机申请失败时，若本卡尚欠一次求交，以模型加载时预留的全零数组参加原有 NCCL 操作。其他卡得到空交集，错误沿原链路上报。
- 已提交求交后禁止补发。设备错误码、资源状态未知和进程组故障仍走原隔离路径。每代独立申请均须满足[占用证据要求](#reentry-allocation)，才能在拒绝当前请求后继续服务。单卡和无前缀的请求不增加集合通信。
- [C++ 主机检查](../../test/distributed/begin_rejection_check.cpp)通过公共完成句柄核对调用次数与错误类型。[Python 入口](../../test/distributed/run_prefix_participation.py)沿用 `--prefix-participation-only`，16 项模拟、24 项主机和 2 项原有设备检查分开运行。设备检查仅覆盖首次拒绝，多卡重入故障仍需实机验证。
- 回载与抢占的先后顺序沿用[调度器](../../src/distributed/generation_round.cpp)的事务边界。等待初始化回执期间可接收事件，不能重入组批。确认实际恢复量后刷新各卡额度，再按最新占用评估后续请求。

<a id="reentry-allocation"></a>

#### 抢占后独立申请新一代资源失败

1. [C++ 公共 Worker](../../src/distributed/executor_worker.cpp)只对当前代的新申请接收同步零占用证明。[稠密执行器](../../src/distributed/qwen35_executor.cpp)在替换缩短重试参数前区分新申请，[MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)只在尚未开始缓存恢复并已核实登记撤销时报告零占用。两个执行器独立管理各自的状态槽。
2. [C++ 进程组](../../src/distributed/process_group.cpp)逐卡匹配本次 UUID 和资源代次。重入只允许明确的资源不足。全部拒绝时不发归还，部分成功时沿用[定向归还](#begin-partial)和[前缀空交集核对](#prefix-participation)。已提交前向、缩短重试、错代、延迟失败或回收不明时仍隔离。
3. [C++ 调度器](../../src/distributed/generation_round.cpp)通过[生命周期模块](../../include/distributed/request_lifecycle.h)登记每张卡未分配或已归还。失败只终止该请求，保留先前已交付的输出和已裁定的结束原因。新代尚未扣账，调度器不额外增加额度。
4. Python [初始化检查](../../test/distributed/run_begin_allocation.py)核对第二代零占用、旧代应答及两卡互换归还对象。[重入检查](../../test/distributed/run_tier_reentry.py)调用 [C++ 主机调度用例](../../test/distributed/prefix_budget_check.cpp)检查被抢占请求只交付原有 Token，另一个请求正常结束。见 [TP-04S4aa](../../project/TODO.md#tp-04s4aa) 至 [TP-04S4ac](../../project/TODO.md#tp-04s4ac)。

<a id="kv-independent"></a>

### 7.173 独立 K、V 页表的整批预检

- C++ [公共预检](../../src/distributed/worker_page_room.h)逐池核对实际领取区间、页引用、空闲集合、前缀归属和传输保护。独立页表允许同页长的各层容量和物理页号不同。[同页号路径](../../src/distributed/worker_prefix.h)保留领取顺序检查，只复用单页归属判断。
- C++ [Qwen3.5 MoE 缓存](../../src/distributed/qwen35_moe_cache.cpp)按本卡有效请求分别向上取整后汇总。同一池内不能合并独占尾页余量。所有池可用才修改槽位，预领途中异常按原进度撤回增量。[MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)预热和正式提交共用此路径。目标页不足时不进入 CUDA 前向，归属矛盾时仍交给 Worker 隔离。沿用原有 CUDA C++ 设备索引和专家计算。
- Bash [后台入口](../../test/distributed/launch_qwen35_process.sh)增加 `--kv-independent-only`。Python [判读器](../../test/distributed/run_kv_independent.py)可用 `--fixtures-only` 检查报告。指定 `--build` 后调用已有的 [C++ 主机检查器](../../test/distributed/worker_kv_room_check.cpp)核对四个真实页池的独立领取顺序。不同页长的索引计算和异构模型适配不在本项范围内。

<a id="family-features"></a>

### 7.174 加载回执的逐卡能力约束

- C++ [加载校验](../../src/distributed/weight_validation.cpp)在构造共同能力前检查 Qwen3.5 稠密与 MoE 的专家并行标记。首卡容量不足时，以首个成功加载的成员为参照核对主机和磁盘前缀配置。配置冲突使本次加载失败，保持原有整组回收边界。
- Python [进程入口](../../tools/weaveinfer/qwen3_process_chat.py)根据本地选定的执行器、并行方式和已确认槽数复核逐卡能力。多槽要求支持抢占释放，单卡 MoE 和专家组逐卡核对设备、主机和磁盘前缀能力与配置。稠密模型要求磁盘、主机和 GPU 缓存依赖完整。允许各卡保留不进入交集的可选扩展。
- Bash [后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--family-features-only` 使用 [Python 稠密入口用例](../../test/distributed/run_family_features.py)，`--expert-entry-only` 使用 [Python 专家入口用例](../../test/distributed/run_expert_entry.py)。`--fixtures-only` 检查模拟异常回执。前一组指定 `--build` 后通过 [主机驱动](../../test/distributed/run_model_features.py)调用已有的 [C++ 校验程序](../../test/distributed/qwen35_validation.cpp)，核对 TP2 误报和 TP4 降档冲突。

<a id="expert-input-capacity"></a>

### 7.175 EP 输入容量与实际归属卡

- C++ [请求准备](../../src/distributed/process_generation.cpp)和[重建复查](../../src/distributed/generation_round.cpp)按完整输入判断可行性。普通 TP 仍逐卡逐池核对。Attention DP 配合 EP 时，一张卡能独立保存全部输入即可通过静态检查。每张卡以本地必需池的最小容量为准。没有放宽模型长度、槽数或启动保障。
- C++ [等待队列](../../include/distributed/admission_queue.h)逐候选查询[本轮预算](../../include/distributed/generation_budget.h)。仅在静态容量足够的卡中筛选能放入最小首块的卡，交给原有路由。实际只扣本轮计划的页。重算包含已接受的历史，原始入队检查不预扣未来生成量。
- 已绑定请求按当代归属卡诊断增长失败。C++ [服务协调器](../../tools/src/tp_generate.cpp)随 EP 增长超限错误返回逻辑编号 `kv_growth_rank`。[Python 会话](../../tools/weaveinfer/qwen3_process_session.py)从已核实的逐卡总量独立复算。换组时整体替换快照，迟到的消费回调仍使用收到帧时的证据。共同容量与负载统计口径保持不变。
- Bash [后台入口](../../test/distributed/launch_qwen35_process.sh)的 `--expert-capacity-only` 调用 [Python 专项](../../test/distributed/run_expert_capacity.py)。`--fixtures-only` 验证服务判读，指定 `--build` 时驱动 [C++ 调度检查](../../test/distributed/expert_group_check.cpp)。小容量测试使用模拟 Worker，不代表 GPU 实测。

<a id="expert-wait-guard"></a>

### 7.176 等待保护中的独立 EP 页池

- C++ [等待队列](../../include/distributed/admission_queue.h)只在保护对象无法准入时计算逻辑预留。名额、模型状态槽和 Token 继续统一保留。普通 TP 维持共同页约束。
- C++ [预算](../../include/distributed/generation_budget.h)在可以独立容纳保护对象完整历史的卡中选取当前余量最大的一张，仅在试算时扣除一份首块页需求，最多扣至该卡扣除运行项及增长后的余量。其他卡的独立页可用于新请求。[组批](../../src/distributed/generation_round.cpp)每轮重新确定余量，实际分配仍由原路由执行。期间不改归属、不领页、不额外查询 Worker。
- Bash 后台入口 `--expert-capacity-only` 使用 [Python 驱动](../../test/distributed/run_expert_capacity.py)。指定已有构建目录时由 [C++ 程序](../../test/distributed/expert_group_check.cpp)执行 9 个 `budget_guard_` 主机用例。模拟模式仅覆盖原有回执判读。

<a id="lookahead-perf"></a>

### 7.177 队首受阻时的搜索上限对照

- [C++ 主机微基准](../../test/distributed/admission_lookahead_bench.cpp)调用[正式队列](../../include/distributed/admission_queue.h)与[首块预算](../../include/distributed/generation_budget.h)。同一时刻到达 40 个请求，前 6 个和第 10 至 15 个为 1025 Token，其余为 4 Token。两池各有 8、80 页，每页 128 Token，首个合格池模拟归属回执。每轮可准入 8 个新请求，共 8200 个计算位置，本轮完成的申请下一轮全部归还。对照组两池均可用，受阻组前四轮由背景请求占满大池。每轮逻辑时间推进 1 毫秒，保持默认 5 秒等待保护。
- [Python 判读和报告](../../test/distributed/run_lookahead_perf.py)按 FCFS 顺序独立推导每轮应试算和准入的请求。每种负载独立对照 0、8、16、32，受阻组首轮应分别放行 0、3、5、8 个短请求。第 5 轮恢复长请求。检查数按实际调用最低需求试算统计。真实主机执行预热 2 轮，独立采集 7 轮，每轮排空 256 次。仅计准入扫描和扣账，另存逐轮检查与准入顺序。用相同负载零搜索的排空耗时中位数除以当前中位数。报告提供 P95、CV、每秒准入数和按轮计的等待分布。
- [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--lookahead-perf-only`，`--fixtures-only` 只运行合成判读，`--build` 指向已有主机产物目录。CMake 目标 `weaveinfer_admission_lookahead_bench` 需单独构建。微基准未执行 GPU、模型或跨进程通信。模拟通过不产生性能结论，实际请求排队时长和模型吞吐需在同一硬件和模型上另测。

<a id="growth-with-progress"></a>

### 7.178 部分请求仍能推进时的增长诊断

- [C++ 调度器](../../src/distributed/generation_round.cpp)在有运行请求可执行、另一个请求的下一次 Decode 超过原归属池时，复核确认进度与完整历史所需页数。只有普通 TP 的必需池上限或专家组任一合法归属都无法容纳下一位置时，才在该轮将超限请求单独标记为错误。另有可容纳历史的卡时暂不提前裁决。所有请求均无法推进时仍按归还、抢占试算和实际归属诊断的原顺序处理。
- 本轮保持原槽和物理页占用，其他已选行照常提交。超限行不再提交，按原有归还确认交付已接受的 Token 与增长错误。保留既有取消、超时、EOS 和长度结束判定。
- [C++ 主机用例](../../test/distributed/expert_group_check.cpp)通过正式连续生成入口模拟 Worker，检查双卡各自占用、输出顺序、结束原因和回收时机。[Python 用例清单](../../test/distributed/run_expert_capacity.py)通过后台入口 `--expert-capacity-only --build` 调用已有检查器。生产配置若保证完整上下文常驻，则可能无法用普通输入触发此边界。

<a id="session-json"></a>

### 7.179 服务请求与应答的 JSON 校验

- [C++ 公共解码](../../tools/src/tp_session_json.h)检查完整对象、UTF-8 文本和数值范围。合法 JSON 每个字符串外的冒号对应一个字段，逐层统计解析后保留的键数，识别重复键造成的覆盖。检查发生在[常驻消息分发](../../tools/src/tp_service_io.h)、[单次请求读取](../../tools/src/tp_generate.cpp)和[既有 MoE 通道](../../tools/src/moe_generate.cpp)交给业务逻辑之前。各模型保留自己的执行器和请求参数约束。
- [Python 会话收发](../../tools/weaveinfer/tp_session_io.py)在登记前完成请求编码和长度检查。同步与并发响应及[单次报告](../../tools/weaveinfer/qwen3_process_chat.py)都在分发前拒绝重复键、非有限值和非法文本。[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)和[专家会话](../../tools/weaveinfer/qwen_moe_process_session.py)制作本地请求副本时也核对序列化后的字段。长度头、取消标识和提交顺序不变。
- 并发会话按唯一读者完成校验并交付应答的单调时刻判断通信期限。调用者因回调延迟而超过截止时间时，仍按原顺序消费已按时入队的 Token、负载、终帧和故障。队列为空且已到期，或帧交付时已到期，均报通信超时。中间帧不延长时限，C++ 请求自身的执行期限和取消规则不变。
- [C++ 回执编码](../../tools/src/tp_session_json.h)在[单次生成](../../tools/src/tp_generate.cpp)与[常驻会话](../../tools/src/tp_service_io.h)中保留原请求的 `temperature`、`top_p` 和 `repeat_penalty`。小数使用与区域设置无关的双精度往返格式。Python 继续严格核对原请求，避免小温度回传为零或高精度概率被舍入后误报参数不一致。该规则只影响回执，采样计算、Token 事件与诊断数据的精度不变。
- [Python 单次入口](../../tools/weaveinfer/qwen3_process_chat.py)和[常驻入口](../../tools/weaveinfer/qwen3_process_session.py)在提交前通过[公共协议适配](../../tools/weaveinfer/tp_session_io.py)处理上述三个采样参数。超过 json11 整数解析长度（含符号 18 位）时，按 C++ 实际使用的双精度值发送、记录并核对。其余整数保持原值，调用者的请求不变。核对回执时，采样参数允许数值相等的整数与小数，布尔值不得冒充数字，Token ID、种子和计数须保持提交时的类型。
- [C++ 发送端](../../tools/src/tp_service_io.h)在 Token、负载和生成终帧进入发送队列前，按连接内序号找到活动请求并核对 UUID。错误事件不得入队，只有终帧成功入队才解除取消关联。[Python 常驻会话](../../tools/weaveinfer/qwen3_process_session.py)要求握手中的协议版本和模型加载次数均为整数 1。同步路径在每次回调和终帧交付前核对提交序号及随请求提供的 UUID，沿用并发路径的归属规则。旧协议未携带 UUID 时仍以序号匹配。
- [Python 检查](../../test/distributed/run_session_json.py)经 [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--session-json-only`。添加 `--fixtures-only` 运行 35 项 Python 检查（含 4 项回调与收包时限交错、2 项并发请求回显），或用 `--build` 指向已有 [C++ 检查器](../../tools/src/tp_check.cpp)运行 15 项主机检查。其中 2 项验证两个活动请求间的 Token、负载错配及纠正后正常收尾，另有 1 项对照单次回执和常驻帧，再由 Python 解析原始正文核对采样参数。[常驻加载检查](../../test/distributed/run_resident_load.py)使用 `--resident-load-only --fixtures-only`，含 2 项握手类型错误及 3 项同步事件归属检查。[单次生成检查](../../test/distributed/run_qwen35_tp_generate.py)另验文件提交及回显。全模型双向联调独立验收。

<a id="worker-frame-header"></a>

### 7.180 协调器与 Worker 共用的二进制消息头

- [C++ 协议](../../src/distributed/process_protocol.h)与[进程组收发](../../src/distributed/process_group.cpp)沿用第 7 版的 32 字节小端消息头。标识、版本、类型和正文长度各占 4 字节，会话和指令序号各占 8 字节。来源 Rank 由连接确定，请求信息随消息体传递。
- 普通发送与延后写回应答在发出首字节前校验。接收、分段读取和 Worker 提前查看在收齐头部后立即检查，非法帧无需等待正文。有效半帧继续留给同一读者。握手采用更小的正文限制，卸载帧保持空正文。会话必须非零，Hello 的序号为零，启动失败允许用零序号报告错误。正常应答仍由事务检查会话、序号和来源。
- [C++ 主机检查](../../tools/src/tp_check.cpp)使用本地流式套接字对照独立列出的字节，覆盖半帧、握手、非法类型、超长正文及归还期间收帧。[Python 报告入口](../../test/distributed/run_worker_io.py)在 `--worker-io-only --build` 下逐例核对结果和错误原因。新增 15 项待运行，已有三项 Python 模拟仅覆盖连接交接。

<a id="batch-plan-fields"></a>

### 7.181 批次下发前的字段归属与计算范围

- [C++ 公共协议](../../src/distributed/executor_protocol.h)核对单项和多项计算。提示词与容量只在初始化交付，模型路径、模型类型、加载槽数、结束原因和协调器候选卡不能混进执行行。保持原有二进制格式。
- 末块 Prefill 允许首次采样。普通 Decode 从非零位置引用前一步结果，生成步至少为 2，只计算一个位置。MTP 在读取候选数后核对验证宽度 K+1。全批身份明确、仅一条计算范围错误时，下发前由协调器按请求代次报告。在线上收到非法计算行时拒绝执行整批。
- [Python 样本与判读](../../test/distributed/run_batch_plan.py)从独立布局生成消息。[C++ 主机检查](../../test/distributed/group_replies_check.cpp)按字段回显原始 UUID 等数据并核对重编码字节。[Bash 启动](../../test/distributed/launch_qwen35_process.sh)使用 `--batch-plan-only`，模拟 4 项和已有构建下 26 项分别记录。[C++ 图选择检查](../../test/distributed/decode_graph_plan_check.cpp)对无效 Decode 继续核对不选图，同时验证在提交前定位错误行。

<a id="worker-slot-ownership"></a>

### 7.182 完成回调中的本卡采样槽归属

- [C++ 本卡批次映射](../../src/distributed/executor_batch.h)在准备真实行的同时保留 FP32 采样区地址、槽数和按提交顺序排列的目标槽。新快照只由 Worker 保存，不拷贝输入，不随指令传输，也不交给模型。
- [C++ Worker](../../src/distributed/executor_worker.cpp)在完成回调核对分配编号，在推进随机流、写入首个采样结果前检查所有真实行及未调度请求的独占槽。Decode 必须保留本代上步的来源地址和 ID，末块 Prefill 在第一次写入前也须核对目标。普通 TP、提前批次和有本地请求的 EP 走同一检查，空闲 EP 卡不采样。只读取主机记录，不触发设备回读或额外同步。
- [C++ 主机用例](../../test/distributed/qwen35_index_check.cpp)增加 4 项提交后故障注入。[Python 驱动](../../test/distributed/run_decode_mapping.py)按 33 项模拟、16 项主机、1 项单卡实测分别运行。Bash 后台入口选用 `--decode-mapping-only`。

<a id="sampling-admission"></a>

### 7.183 按加载时的共同能力检查采样请求

- [C++ 采样能力判断](../../include/distributed/executor_command.h)根据本次模型的共同能力判断是否支持正温度请求。缺少 `random_sampling` 时明确返回 `unsupported model feature: random_sampling`，温度为零仍走贪心。公共执行器加载时已检查必需能力，旧适配器无报告时保留原参数校验。
- [C++ 生成入口](../../src/distributed/process_generation.cpp)在排队前检查。[C++ 进程组](../../src/distributed/process_group.cpp)在通信线程保存相同判断，在 TP 初始化、EP 选卡及恢复与批次重叠下发前检查。拒绝发生在指令编号和设备事务之前，不触发整组故障恢复。成功卸载或重新启动时清空判定，后续加载重新取交集。该路径没有新增跨卡查询。
- [C++ 主机检查](../../test/distributed/qwen35_moe_report_check.cpp)使用 EP4 权重回执，覆盖全组支持、均不支持、首卡或末卡缺少随机采样能力。[Python 驱动](../../test/distributed/run_qwen35_moe_ep_report.py)复核准入结果和各卡权重范围。Bash 后台入口 `--qwen35-moe-ep-report-only` 分开运行 21 项模拟及已有构建下 22 项主机检查。

<a id="continuation-benchmark"></a>

### 7.184 常规续算的三种调度对照模式

- [C++ 协调服务](../../tools/src/tp_generate.cpp)在首次就绪前解析 `WEAVEINFER_BENCH_CONTINUATION`。显式指定时就绪消息回显 `continuation_mode`，非法模式拒绝启动。未指定沿用现有行为，不新增握手字段。
- [C++ 事件配置](../../include/distributed/process_generation.h)与[正式组批路径](../../src/distributed/generation_round.cpp)仅对照常规续算。`serial` 等本轮回执后再组批，`prepare` 允许回执前试排、回执后复核采用，`submit` 为默认策略，条件满足时允许提前提交一轮。各组共用异步通信、停止检查、分配与归还流程，独立任务与资源回收之间的并发保持相同。
- [C++ 调度检查](../../tools/src/tp_check.cpp)用可控回执验证前两种模式，默认提前提交仍由原窗口用例覆盖。[Python 验收驱动](../../test/distributed/run_generation_budget.py)从 `--round-budget-only` 分别运行 30 项离线判读和 20 项已有构建下的主机检查。收到配置回显仅证明模式选择，实际提前发送、设备时间线和端到端性能需独立取证。

<a id="continuation-latency"></a>

### 7.185 常驻服务中的续算证据和时延对照

- [C++ 请求记录](../../include/distributed/process_generation.h)由控制线程独占。[生成入口](../../src/distributed/process_generation.cpp)记录试排并在终态读取排队票据累计等待纳秒数。[调度轮次](../../src/distributed/generation_round.cpp)区分复核采用、提前批次实际执行、多人同批解码。提前指令被跳过时不计为完成，真实执行后被丢弃的行仍算一次执行。[服务响应](../../tools/src/tp_generate.cpp)仅在显式测量时按请求交付无符号十进制计数。
- [Python 对照](../../test/distributed/run_continuation_perf.py)通过[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)调用 Qwen3.5 稠密 TP1 Eager。固定两条 16 Token 输入，各贪心生成 32 个 Token，空停止列表、关闭前缀缓存与 MTP。每种模式先独立启动诊断会话，核对逐轮计划、两行批次与实际回执，提前组还要有 Worker 提前收到多行指令的记录。
- 新会话关闭逐轮诊断与请求落盘，预热一次后测五轮。每轮从最早发起至两个请求全部返回，含服务通信和调度复核。TTFT 和相邻 Token 间隔取公开流式回调，排队仅含已登记的等待时间。记录原始单调时钟纳秒值、Median、最近秩 P95、总体 CV 和每秒输出数。加速比为串行组耗时中位数除以本组耗时中位数。以串行诊断输出按请求逐轮比较，无候选证据的分歧保留 WARNING 并判整项证据不足。
- [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)选 `--continuation-perf-only`。离线仅加 `--fixtures-only`。实测须提供 `--model`、已有产物目录 `--build` 和编译架构 `--architecture`。[Python 报告](../../test/distributed/run_process_tp.py)保存 JSON、Markdown、CSV、XLSX。实际 GPU 空闲和 CPU/GPU 重叠需另采设备时间线。

<a id="continuation-timeline"></a>

### 7.186 续算候选与设备计算的时间线

- [C++ 试排](../../src/distributed/process_generation.cpp)在核对在途预算后标记候选构造区间，标签来自[本轮在途计划](../../src/distributed/generation_round.cpp)。[Worker 主循环](../../tools/src/tp_worker.cpp)标记接收执行指令到本轮完成反馈的范围，[执行分发](../../src/distributed/executor_worker.cpp)解码后标记普通或提前批次，按行记录 UUID、资源代次、起点、长度及生成步。范围包含主机等待，不能直接作为 GPU 耗时。
- [CMake](../../CMakeLists.txt) 在 CUDA 构建中为 [C++ 跟踪模块](../../src/distributed/continuation_trace.cpp)提供可选 NVTX3 头文件。仅在显式选择续算对照模式且 `WEAVEINFER_CONTINUATION_TIMELINE=1` 时打点，缺少支持时拒绝采集，不增加设备同步或协议字段。[Python 时延对照](../../test/distributed/run_continuation_perf.py)主动清除该标志，三类会话共用相同配置。
- [Python 取证](../../test/distributed/run_continuation_timeline.py)对每种策略单独启动 Nsight Systems，采集一次与 7.185 相同的双请求，保留原始报告、SQLite、逐请求输出和逐帧区间。按 [NVIDIA 导出表说明](https://docs.nvidia.com/nsight-systems/AnalysisGuide/index.html)在同一报告中匹配 NVTX 与本进程的 CUPTI 活动。逐行核对所有生成步及计数，拒绝缺失、错代和跨帧归因。对当前批次核函数的区间并集与相应试排窗口求交，交集为零即该次未观察到重叠。批间空隙从上一批最后一次设备活动到下一批首次设备活动，扣除期间观测到的本 Worker 核函数、拷贝和清零。该值只反映采集范围，不能代表整卡空闲。
- [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)选 `--continuation-timeline-only`。离线加 `--fixtures-only`。设备取证传 `--model`、已有产物目录 `--build`、`--architecture` 和可选的 `--nsys` 可执行文件路径。[报告](../../test/distributed/run_process_tp.py)的通过范围限于输出和时间线证据完整，重叠看实际交集，性能收益单独看 7.185。

<a id="sampling-traffic"></a>

### 7.187 普通 TP 采样广播与单行通信取证

- [C++ 公共 Worker](../../src/distributed/executor_worker.cpp)在 `WEAVEINFER_SAMPLING_TRAFFIC=1` 时记录单行采样完成后的本卡结果、随机流、角色和实际编码长度。只读本轮已有数据，未增加设备回读、同步或控制帧。[C++ 控制协议](../../src/distributed/process_protocol.h)与[收发实现](../../src/distributed/process_group.cpp)共用头长。单请求、非 MTP 的采样步按 UUID、资源代次和生成步关联，普通帧和提前帧分别核对，排除启动、无采样分块、回收和服务端 JSON。
- [C++ 词表汇总](../../src/distributed/vocabulary_logits.h)提供 NCCL AllGather 实际输入宽度，含短分片填充。组内逻辑接收量按每张卡接收其他卡的 FP32 元素数求和。[采样组](../../src/distributed/sampling_group.h)执行 ID 广播时每个非根卡接收一个 FP32 元素。逻辑接收量不含 NCCL 内部算法和链路开销。[CUDA C++ 采样](../../src/distributed/executor_sampling.cu)仍使用原有设备槽，普通 TP 沿用未经验证时的 Rank 0 广播。
- [Python 取证](../../test/distributed/run_sampling_traffic.py)使用[常驻会话](../../tools/weaveinfer/qwen3_process_session.py)在 TP1、TP2、TP4 分别执行贪心、固定种子的随机采样和贪心 Top5。输入 16 个 Token，固定生成 8 步。核对每卡 ID 与实际流式交付严格一致。仅根卡报告 ID。显式请求 Top5 时，协调器从完整词表计算候选，须单列整行分数回传量。控制开销为逐帧头长加消息体长度扣除 ID 和分数数据。[报告](../../test/distributed/run_process_tp.py)保留原始记录。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选 `--sampling-traffic-only`。离线加 `--fixtures-only`。设备取证要求已有 `--build`、`--model`、`--architecture`，可用 `--world` 选择并行规模。开启取证不测性能。CPU 参考回传、各卡独立采样和禁用日志的时延对照仍需分别验证。

<a id="sampling-agreement"></a>

### 7.188 普通 TP 独立采样的逐步一致性诊断

- [C++ 协调入口](../../tools/src/tp_generate.cpp)仅在诊断会话同时打开 `WEAVEINFER_TEST_VERIFY_TP_SAMPLING=1` 和 `WEAVEINFER_SAMPLING_TRAFFIC=1` 时启用核对。限定 Qwen3.5 稠密多卡 Eager，不使用前缀缓存和 MTP。[进程组](../../src/distributed/process_group.cpp)在启动或重建时为所有卡下发同一选项，[Worker](../../tools/src/tp_worker.cpp)在加载前校验。常规部署继续由 Rank 0 采样并广播。
- [C++ 采样组](../../src/distributed/sampling_group.h)为每张诊断卡启用本地计算和独立的请求随机流。[CUDA C++ 采样](../../src/distributed/executor_sampling.cu)按同一全局词表分别计算真实设备 ID，不广播 ID。[C++ Worker](../../src/distributed/executor_worker.cpp)在采样完成后、提交新进度前，临时借用已消费的分数汇总区，用 NCCL AllGather 核对[六个 64 位字](../../src/distributed/sampling_agreement.h)。每条记录包括完整 UUID、资源代次、生成步、抽样整数或贪心哨兵、实际 ID。等本次拷贝和通信结束才能复用缓冲区。存在分歧即按组上报故障，不使用分歧值续算。
- [Python 检查](../../test/distributed/run_sampling_agreement.py)复用[逐卡通信取证](../../test/distributed/run_sampling_traffic.py)，要求每卡独立抽样、核对记录在回执之前、未广播 Token、仍仅根卡回传 ID。逐卡验证随机数和 Token 严格相等。单列核对的逻辑接收字节数，不并入部署通信量。此诊断包含显式同步，不能作为部署性能数据。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--sampling-agreement-only`。离线加 `--fixtures-only`，主机用 `--host-only --build` 指定已有 [C++ 检查器](../../tools/src/tp_sampling_check.cpp)目录。设备模式提供 `--build`、`--model` 和 `--architecture`，可按 `--world` 分别检查 TP2、TP4。各卡一致与模型输出准确性分别验收。

<a id="tp-sampling-reference"></a>

### 7.189 普通 TP 的同输入 CPU 参考采样

- [C++ Worker](../../src/distributed/executor_worker.cpp)仅在指定独占诊断目录时留证。Rank 0 广播路径只记录根卡。独立采样诊断按 Rank 分目录，避免上下文编号相同的记录互相覆盖。[CUDA C++](../../src/distributed/executor_sampling.cu)在采样完成确认前一并回读有效 FP32 分数，先完成回读再复用汇总区。[公共 C++ 参考采样](../../src/distributed/process_sampling.cpp)使用这行分数、本请求参数和实际抽样值，逐步核对 ID，不推进随机流。
- [Python 会话](../../test/distributed/run_sampling_traffic.py)核对后端、采样角色、通信和真实输出。[参考检查](../../test/distributed/run_tp_sampling_reference.py)按 UUID、代次、生成步关联各卡，分别检查槽位、随机流、参数和 CPU 参考。独立采样还核对汇总行是否逐字复制，记录首个不同位置、最大和平均绝对误差、非零差值数量。数值告警单列。复制结果的位模式不同属于通信数据一致性故障，即使本步选择相同也不能通过。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--tp-sampling-reference-only`。离线附加 `--fixtures-only`，设备检查指定 `--build`、`--model` 和 `--architecture`，可用 `--world` 选择 2 或 4。每会话仅一个请求，禁用前缀缓存与 MTP。[报告](../../test/distributed/run_process_tp.py)分列诊断回读量与实际回传量。此处只检查同输入采样，不衡量自由生成准确性或生产时延。

<a id="sampling-perf"></a>

### 7.190 普通 TP 采样的端到端性能基线

- [C++ Worker](../../src/distributed/executor_worker.cpp)在显式设置 `WEAVEINFER_SAMPLING_PROFILE=1` 时，加载阶段报告本卡实际采样、广播及诊断状态。计时期间沿用[CUDA C++ 采样](../../src/distributed/executor_sampling.cu)和组内 NCCL 广播，单卡无广播。未增加逐步日志或同步点。
- [Python 会话](../../test/distributed/run_sampling_traffic.py)统一两组参数。取证组逐步检查通信和输出，计时组关闭故障注入与逐步诊断。两次加载须具有相同的 GPU、CUDA、NCCL、模型能力、KV 容量和调度参数。[性能脚本](../../test/distributed/run_sampling_perf.py)复核每轮输出与诊断序列。若输出分歧且缺少候选证据，本次比较不能通过。
- 每组固定 16 个提示 Token、8 个生成 Token、单并发、Eager、关闭前缀缓存和 MTP。分别测试贪心和固定种子的随机采样。预热一次后独立调用五次，保存原始单调时钟，按完整请求计算中位耗时、最近秩 P95、总体 CV 和生成吞吐量。首 Token 从公开调用开始计算，后续按相邻流式回调的时间差统计。单列取证组单次请求的通信量。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--sampling-perf-only`，离线附加 `--fixtures-only`，实测提供 `--build`、`--model` 与 `--architecture`，可按 `--world` 选择 1、2 或 4。此基线不将带额外通信的逐卡核对和 Worker 内 CPU 复算计作三路性能对照。

<a id="sampling-comparison"></a>

#### 固定负载的三路采样对照

沿用 7.190 的输入、采样参数、预热和正式五轮。在相同设备上分别启动 Qwen3.5 稠密 TP2、TP4 常驻会话。每个规模和采样配置先测部署广播，再测根卡 CPU 参考和各卡独立 GPU 采样。三条路径都执行模型前向、词表汇总、实际采样、设备端续算与流式交付。

- C++ [协调器](../../tools/src/tp_generate.cpp)只在显式对照会话中接受 `WEAVEINFER_BENCH_TP_SAMPLING`。[进程组](../../src/distributed/process_group.cpp)在创建前统一选路，[Worker 入口](../../tools/src/tp_worker.cpp)拒绝与逐步诊断、Graph、前缀缓存及专家并行组合。部署配置不变。
- `cpu` 由 Rank 0 Worker 在 [CUDA C++ 采样流程](../../src/distributed/executor_sampling.cu)中回读 FP32 有效词表，调用 [C++ 参考算法](../../src/distributed/process_sampling.cpp)，再将实际选中的 ID 写回设备槽，通过原 NCCL 广播交给其他卡。每步新增本卡读回量为词表大小乘 4 字节、写回量为 4 字节。协调器仍只收 ID。该路径不测把完整分数经进程通信发回协调器的成本。
- `independent` 仅用于单并发重复生成。[C++ Worker](../../src/distributed/executor_worker.cpp)在计时组预热时逐步核对全组身份、步号、随机数和结果。[本卡基准](../../src/distributed/sampling_agreement.h)仅保存固定输入、参数和核对通过的 ID。后续每次仍在每张卡上重新计算，续算前逐步比对，越界或分歧中止该组。正式样本包含本卡校验开销，无采样结果广播或逐步核对通信。独立取证会话仍执行 7.188 的完整核对。此对照不能授权切换部署默认值。
- Bash [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--sampling-comparison-only`，参数沿用 7.190，可限定 `--world 2` 或 `--world 4`。Python [对照脚本](../../test/distributed/run_sampling_perf.py)和[逐卡判读](../../test/distributed/run_sampling_agreement.py)核对诊断、预热及计时的身份、输出和角色。预热证明的逻辑通信量单列。设备、NCCL、模型配置、容量或输出不匹配时不计算比值。加速比为同组广播基线中位耗时除以被测路径中位耗时。附加 `--fixtures-only` 只验合成数据。另用 `--sampling-agreement-only --host-only` 和已有构建目录核对 [C++ 预热保护](../../tools/src/tp_sampling_check.cpp)。

<a id="tp-decode-mapping"></a>

### 7.191 普通 TP 换序和暂缓后的设备输入

- [C++ Worker](../../src/distributed/executor_worker.cpp)在显式开启 `WEAVEINFER_TRACE_DECODE_SLOTS=1` 时记录本代身份、已校验的源槽、目标槽、预期输入、生成步、抽样值和实际结果。沿用[本卡映射检查](../../src/distributed/executor_batch.h)，启用此标记不额外回读设备或新增跨卡等待。
- [稠密执行器](../../src/distributed/qwen35_executor.cpp)沿用独立的前向索引诊断，在槽位被本轮采样覆盖前通过 CUDA Runtime 读取实际 Decode 输入。[CUDA C++ 采样](../../src/distributed/executor_sampling.cu)沿用根卡选择和 NCCL 广播。
- [C++ 进程组检查器](../../test/distributed/qwen35_index_check.cpp)按 A/B/C、C/A、B、A/C/B、A 新代/B、C/A 新代的顺序提交六批。首批依次使用三个空槽，第二批从槽 2、0 读取。B 恢复时仍读槽 1。A 归还后新代重新执行 Prefill，收到重复的旧代释放指令也不得丢失新代上下文。最后核对各卡请求占用。
- [Python 判读](../../test/distributed/run_tp_decode_mapping.py)分卡对照十三项回执与执行器输入，允许卡间上下文编号不同。普通 TP2、TP4 各测全贪心和混合采样，后者只有根卡的 A、C 使用请求随机流。[后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--tp-decode-mapping-only`，离线附加 `--fixtures-only`，设备运行指定 `--build`、`--model` 和 `--architecture`。本组验证常规 Eager 执行的输入归属，不评价调度策略或模型准确性。

<a id="tp-reply-pressure"></a>

### 7.192 普通 TP 单条连接受阻时的续算

- [C++ 协调器](../../src/distributed/executor_window.h)仅在进度跟踪和回传压力测试同时启用，且明确指定组内卡号时，对多请求提前续算启用单连接停读。[事件循环](../../src/distributed/process_group.cpp)从目标连接首次可读起暂停该连接最多 200 毫秒，保留原有超时、半帧和进程退出检查。其他连接的收件和窗口撤销继续处理。
- [C++ Worker](../../tools/src/tp_worker.cpp)只在受压卡已提前收到多行续算指令时缩小该连接发送缓冲并逐字节发送原帧。仅实际写满才记录受阻。保持原有 CUDA C++ 计算和 NCCL 通信。此检查只证明主机应答待写期间能够续算，不能说明设备拷贝与计算发生重叠。
- [主机检查器](../../test/distributed/tp_window_check.cpp)使用两条真实流式连接。[Python 验证](../../test/distributed/run_tp_reply_pressure.py)按组内卡号和相邻指令序号核对受压卡的排队、写满、待写、完成与排空，并要求同一窗口中至少一张其他卡的续算已在目标首帧收齐之前交付。设备用例还要通过逐卡窗口、逐请求生成和停止条件检查。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)选择 `--tp-reply-pressure-only`。离线判读追加 `--fixtures-only`，双连接检查指定已有的 `--build`，真实 TP2、TP4 再提供 `--model` 与 `--architecture`。仅独立压力会话设置 `WEAVEINFER_GENERATION_PROGRESS_TRACE=1`、`WEAVEINFER_TEST_REPLY_PRESSURE=1` 和 `WEAVEINFER_TEST_REPLY_RANK`。

<a id="tp-startup-capacity"></a>

### 7.193 稠密多卡的单请求最大上下文保障

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)在索引诊断开启时为多卡建池记录标明组内卡号。记录反映实际建池容量。四行 Graph 需要专用页时，逐层取得 K、V 末页引用并确认独占，按[完整历史页池规则](../../src/distributed/startup_cache.h)重算扣除固定页后的可用量，才交给 Worker 发布。复用已有 CUDA C++ 前向与 NCCL 通信，未增加逐轮同步。
- [Python 设备检查](../../test/distributed/run_tp_startup_capacity.py)通过[常驻进程入口](../../tools/weaveinfer/qwen3_process_session.py)加载四槽组，显式收紧各卡上限，使用冷前缀和 2047 个输入位置生成两个 Token。检查每卡完整的层号、局部 KV 头数对应的 FP16 字节数、实际容量和逐步页序，允许各卡有不同的物理页号。每卡最终输入必须是同一请求的第一个采样结果。
- Eager 分别让首卡、末卡只有 16 页。图用例采用组内共同规格，16 页时全部可供请求使用，17 页时分别验证保留末页和关闭补齐。图专项使用 `prepare` 以便唯一的 Decode 通过正常图选择路径提交，要求每卡一次单行回放。此项验证容量与输入归属，三行补齐的实际执行另行验收。
- [后台入口](../../test/distributed/launch_qwen35_process.sh)使用 `--tp-startup-capacity-only`，离线追加 `--fixtures-only`，TP2、TP4 设备运行提供 `--build`、`--model` 和 `--architecture`。

<a id="tp-decode-rejection"></a>

### 7.194 单卡普通 Decode 超出本代容量时的批内隔离

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)与 [C++ MoE 执行器](../../src/distributed/qwen35_moe_executor.cpp)分别按初始化确认的容量预检。仅当当前写入位置恰好到达容量上限、尚未提交该行、原进度与持有资源可核实时，才在普通单卡多请求批次中保留其他合法行。原请求保留原有页和末次采样，拒绝行不分配新页、不前向、不推进随机流。沿用各自现有 CUDA C++ 前向及采样算子。
- [C++ Worker](../../src/distributed/executor_batch.h)在采样前核对请求代次、位置、上一步 ID、步数与原占用。[公共应答](../../include/distributed/executor_command.h)沿用现有单行拒绝帧。拒绝行须单独收尾，不能直接增加可用容量。图回放、跨卡、提前提交窗口及 MTP 验证不允许按此路径删行。原有长度停止和调度预算不变。
- [C++ 进程用例](../../test/distributed/input_rejection_check.cpp)直接提交一条超过本代容量的普通 Decode，检查其他行仍能续算并在原进程退出前分别归还。[Python 用例](../../test/distributed/run_decode_rejection.py)通过后台入口 `--decode-rejection-only` 核对每条请求的阶段、采样步、设备槽和同一份分数的贪心 ID。该项验证证据归属和采样一致性，模型生成准确性单独验收。离线 32 项、主机 15 项、稠密和 MoE 设备各 1 项分列 [TP-04B10h](../../project/TODO.md#tp-04b10h) 至 [TP-04B10k](../../project/TODO.md#tp-04b10k)。

<a id="kv-pool-geometry"></a>

### 7.195 逐卡逐层的物理页长与逻辑容量

- [C++ 加载协议](../../src/distributed/executor_protocol.h)保留原有 KPL1。可选 KPL2 在每层的物理页数后显式传递 K、V 页各自覆盖的位置数。上限已扣除固定预留，正常分配和归还不会修改该快照。
- [C++ 容量校验](../../include/distributed/kv_page_demand.h)要求每个逻辑页恰好能按整数个物理页分配，且最小实际容量精确落在逻辑页边界。以 128 个位置为一个调度单位时，32 个 64 Token 的 K 页和 16 个 128 Token 的 V 页可以共同覆盖 2048 个位置。无法无损换算的配置在加载时失败，不能静默截断或当作某个用户的输入超限。
- [C++ 公共调度](../../include/distributed/generation_budget.h)用完整历史长度在各池独立向上取整。[入队](../../src/distributed/process_generation.cpp)、[重建后容量缩小复查及增长诊断](../../src/distributed/generation_round.cpp)使用同一份快照。TP 要求各卡均可容纳，EP 入队至少有一卡可行，已选择归属后只核对该卡。动态占用和回收仍按已确认的整组逻辑页计量。
- [稠密权重校验](../../src/distributed/qwen35_checkpoint.cpp)和 [MoE 加载校验](../../src/distributed/weight_validation.cpp)各自限定现有执行路径的 128 Token 页长。未修改设备分配、CUDA C++ 算子或启动默认值。非整数映射和独立增长的异构物理池尚无对应的动态记账及设备前向支持。
- [Python 后台判读](../../test/distributed/run_kv_pool_geometry.py)通过 `--kv-pool-geometry-only` 提供离线检查及已有产物入口。[C++ 公共与稠密检查](../../test/distributed/qwen35_validation.cpp)和 [C++ MoE 检查](../../test/distributed/qwen35_moe_report_check.cpp)分别覆盖准入、模型限制和加载失败回滚。验收分列 [TP-04L23v](../../project/TODO.md#tp-04l23v) 至 [TP-04L23y](../../project/TODO.md#tp-04l23y)。

<a id="private-history-rejection"></a>

### 7.196 稠密单卡续算时隔离已丢失的独占历史

- [C++ 稠密执行器](../../src/distributed/qwen35_executor.cpp)在非零起点续算前核对本请求的卷积窗口和递归矩阵。若仅逻辑历史缺失，须在提交前核实整卡活动槽、独占地址、物理容量、KV 页及引用计数。物理归属无法确认时隔离 Worker。正常续算不新增全组查询。
- [C++ 批次处理](../../src/distributed/executor_batch.h)只在允许独立拒绝的单卡普通多请求批次中保留其他行。历史缺失的请求不进入 CUDA C++ 前向和采样，保留原进度和占用，禁止同代续算、前缀重试和抢占复用。图回放、跨卡集合通信、提前提交和候选验证不能通过删行改变执行计划。
- [C++ 二进制协议](../../src/distributed/executor_protocol.h)使用 BRS1 区分独占历史缺失和 BRI1 输入错误。[协调进程](../../src/distributed/generation_round.cpp)在交付任何结果前核对整批，按原规则处理取消、超时及独立归还。只有归还确认后才恢复可用额度。
- [Bash 后台入口](../../test/distributed/launch_qwen35_process.sh)通过 `--history-rejection-only` 调用 [Python 判读](../../test/distributed/run_history_rejection.py)。[C++ 用例](../../test/distributed/input_rejection_check.cpp)检查主机协议和调度，设备用例分别在分块 Prefill 之间和首个 Token 生成后清除第二个请求的一层递归矩阵形状。验收分列 [TP-04B10o](../../project/TODO.md#tp-04b10o) 至 [TP-04B10q](../../project/TODO.md#tp-04b10q)。
