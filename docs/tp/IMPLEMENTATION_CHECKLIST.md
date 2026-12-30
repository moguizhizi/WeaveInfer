# TP 功能实现清单

[正式路径对照](#migration-audit) · [全项目迁移依赖](#process-entry-inventory) · [分片查表](#tp-01)

本文件维护 TP 的模块、职责边界与验收范围。
[项目 TODO](../../project/TODO.md#tp-checklist) 保留编号和当前状态汇总。
**实现、验证、验收分别判断；当前验收状态只在 TODO 主表维护。**
架构与数据流见 [TP 框架说明](README.md)，测试约定见
[分布式测试说明](../../test/distributed/README.md)。

## 1. 功能模块与实现职责

下表以普通进程 TP、稠密 Qwen3 为主要依据；线程后端单独标注，不扩大为所有模型支持。
“已接入”表示已有正式代码路径，实际验收按模型和配置单列。

| 功能模块 | 当前实现与职责 | 实现语言 / 技术 | 验收与后续事项 |
| --- | --- | --- | --- |
| 执行后端 | 已接入默认线程后端和进程后端，二者资源管理独立；见 [README.md:25](README.md#L25) | Python 配置与会话适配；C++ 常驻线程、协调器与 worker | 按模型、后端分别确认覆盖 |
| Embedding 与归一化 | 当前复制完整权重。进程路径见 [qwen3_shard_loader.cpp:189](../../src/distributed/qwen3_shard_loader.cpp#L189)，线程 Qwen3 见 [qwen3.cpp:2899](../../src/models/qwen3.cpp#L2899) | C++ 加载。CUDA C++ 查表与归一化 | Embedding 词表分片另列 [TP-01](#tp-01) |
| QKV、Attention 与 KV | 按头切分 QKV，本地计算 Attention 并保存对应 KV；见 [README.md:72](README.md#L72) | C++ 分片规划；CUDA C++、cuBLAS | KV 头复制与不均分边界按实际布局验证 |
| O 投影 | 沿输入维切分，局部贡献 AllReduce SUM 后加残差。见 [qwen3_layer.cu:848](../../src/distributed/qwen3_layer.cu#L848) | CUDA C++、cuBLAS、NCCL | 不与 Embedding 合并通信混淆 |
| Gate / Up、SwiGLU、Down | 中间维切分。Down 局部贡献 AllReduce SUM。见 [qwen3_layer.cu:866](../../src/distributed/qwen3_layer.cu#L866) | CUDA C++、cuBLAS、NCCL | 本项描述稠密 MLP，不代表 MoE 专家路径 |
| LM Head 与 logits 合并 | 已按词表切分 LM Head，由协调器拼接 logits。见 [qwen3_shard_loader.cpp:194](../../src/distributed/qwen3_shard_loader.cpp#L194)、[process_group.cpp:1797](../../src/distributed/process_group.cpp#L1797) | C++ 分片与控制协议。CUDA GEMM | 已有输出投影分片，不等于输入 Embedding 已分片 |
| 跨卡规约 | NCCL。满足条件的双卡可用自定义 AllReduce。见 [process_allreduce.cu:209](../../src/distributed/process_allreduce.cu#L209) | CUDA C++、NCCL、CUDA IPC | 支持条件、消息大小及 Graph 兼容分别确认 |
| Embedding 词表分片 | [Qwen3.5 稠密进程路径](#migration-audit)按卡查局部词表，非本卡行填零，再跨卡求和。Qwen3 仍复制输入表 | C++ 加载与调用组织，CUDA C++ 查表，NCCL 规约 | 功能、正式生成与性能分别见 TP-01～TP-03 |

## 2. 功能改进与验收清单

下表列范围；当前状态统一查看 [TODO 汇总表](../../project/TODO.md#tp-checklist)。

| 编号 | 功能 / 验收对象 | 实施范围 |
| --- | --- | --- |
| [TP-01](#tp-01) | Embedding 词表分片、查表与合并 | 分片加载、全局 ID 转本地行号、非本卡填零、跨卡 SUM；验证张量输出与分片边界 |
| [TP-02](#tp-02) | 分片 Embedding 的正式模型生成与 Graph 兼容 | 接入正式推理入口，对照现有完整词表路径；按后端验证 Eager、Decode Graph 及资源生命周期 |
| [TP-03](#tp-03) | 分片 Embedding 显存与性能 | 比较完整词表基线，分别测显存、查表加通信耗时和端到端表现 |

## 3. 词表分片的功能范围

<a id="tp-01"></a>

### TP-01｜Embedding 词表分片、查表与合并

**需求记录（2026-12-03）**：用户要求将此前讨论的词表分片列为待开发功能。
当时仅记录需求，当前状态见 [TODO](../../project/TODO.md#tp-01)。

**Qwen3 范围。** 线程与普通进程 TP 路径复制完整 Embedding 表。
普通进程路径的 LM Head 已按词表分片，本项针对输入 Embedding，不重复立项输出投影。

**2026-12-26 用户确认 Qwen3.5 普通进程 TP 采用方案 B，按词表行切分输入 Embedding。**
见[第 15.1 节与 TP4 查表示例](QWEN35_PROCESS_MIGRATION.md#embedding-layout)。
权重加载布局由 [TP-04AG](../../project/TODO.md#tp-04ag) 跟踪，DP/EP 见[第 15.9 节](QWEN35_PROCESS_MIGRATION.md#parallel-weight-layout)。

**2026-12-26 用户确认[第 15.6 节](QWEN35_PROCESS_MIGRATION.md#lm-head-layout)。**
Qwen3.5 普通进程 TP 的输入 Embedding 与 LM Head 在每张卡使用相同的有效词表范围。
模型明确绑定且布局兼容时，两者共用本卡的权重分片。未绑定时分别加载和管理。
允许各卡有效行数不同，计算或通信需要对齐时可填充。查表只访问有效行，采样排除填充位置。
本卡存储见 [TP-04C6](../../project/TODO.md#tp-04c6)，分片边界见 [TP-04C6a](../../project/TODO.md#tp-04c6a)。

**目标语义**：按词表行划分各 rank 的权重，向量维度保持完整。各 rank 处理相同 Token ID：

- 属于本 rank 的 Token，转换为本地行号并复制完整词向量。
- 不属于本 rank 的 Token，输出全零行；不读取无关权重行。
- 每卡输出形状均为 `[num_tokens, hidden_size]`，通过 AllReduce SUM 合并，
  使每卡得到完整 Embedding。查表 kernel 内不执行跨卡规约。

**职责**：C++ 管理词表区间、加载、布局与通信调用；CUDA C++ 或 Triton 执行查表和填零；
Python 仅负责必要配置与测试编排。是否采用融合 kernel、其他模型与后端的覆盖范围及支持的数据类型待设计确认。
扩展词表如纳入支持，需明确其区间与偏移；不因参考 vLLM 就默认已有 LoRA 支持。

**独立验收对象**：分片加载和查表加合并的张量正确性。与完整词表查表对照，覆盖 TP=1、
多卡、区间边界、不均分、某 rank 无命中 Token、非法 ID 与声明支持的数据类型。
记录实际分片和通信路径；仅启动成功不能算通过。完整生成与性能分别归 TP-02、TP-03。

<a id="tp-02"></a>

### TP-02｜正式模型生成与 Graph 兼容

**范围**：接入正式推理入口，对照完整词表路径，验证 Prefill、Decode、Eager、
已有 Decode CUDA Graph、跨请求复用与释放。线程和进程后端分别记录覆盖，
CPU Embedding 路径及权重共享模型需明确兼容或拒绝边界。
模型生成按项目 `exact → top5 → top5_near_tie` 规则记录接受等级。
局部张量通过不替代完整生成；本项不新增 Prefill Graph 支持。
当前状态见 [TODO](../../project/TODO.md#tp-02)。

<a id="tp-03"></a>

### TP-03｜显存与性能对比

**范围**：以相同版本的完整词表复制路径为基线，统一模型、输入、TP 数、数据类型和执行模式。
分别记录各卡权重及峰值显存、局部查表耗时、含 AllReduce 的完整 Embedding 耗时，
以及正式生成的 TTFT、Decode 延迟或吞吐。通信与额外缓冲必须计入相应完整范围。
预期收益是减少每卡 Embedding 权重占用，不预先承诺延迟降低；保留通信导致退化的场景。
遵循项目重复测量与报告规范，功能通过与性能收益分别判断。
当前状态见 [TODO](../../project/TODO.md#tp-03)。

<a id="migration-audit"></a>

## 4. 设计与正式入口对照

2026-12-29 以 `sk` 的 `bec2fa3b4` 为基准，覆盖[设计第 1～20 章](QWEN35_PROCESS_MIGRATION.md#contents)及[十阶段计划](IMPLEMENTATION_PLAN.md#rollout-inventory)。第 4、5 节的源码链接固定到该提交，便于复核当时的调用关系和边界。当前实现与验收状态查 [TP 主表](../../project/TODO.md#tp-checklist)。未提交修改、测试替身和独立检查器均不计入正式能力。

**按[两阶段交付范围](QWEN35_PROCESS_MIGRATION.md#delivery-scope)选取任务。** 第 1、2 组属于当前阶段，第 3、4 组暂不开发。下方源码对照保留原清点范围。

1. **公共框架与 Qwen3.5。** 打通指定停止条件与重复惩罚。对已支持的正常生成、分块、抢占重入和提前提交使用同一请求历史。逐项检验取消、超时与停止条件重合时只交付一次。补齐当前服务的故障恢复，包括[单副本协调进程重建](../../project/TODO.md#tp-04at3b)。
2. **现有兼容模型。** 补齐 Qwen3、Qwen2 MoE 的[逐卡能力核对](../../project/TODO.md#tp-04q11)。保持原有生成和取消语义，逐模型接入公共指令、常驻组批、设备采样和回收。分别保留稠密与 MoE 的专有实现。已接公共路径的 Qwen3.5 先验收现有组合。
3. **其余模型、平台与入口（暂不开发）。** 恢复后按[第 5 节](#process-entry-inventory)逐项补齐模型、格式、设备和服务能力。先确认所需模型能够执行，再打通调用它的入口。设备、输出、故障和性能分别取证。
4. **默认切换和旧后端退出（暂不开发）。** 恢复时仅切换已通过验证的组合。保留回滚版本和构建配置，核对旧依赖已移除后再做干净构建、安装和回归。见 [TP-04J](../../project/TODO.md#tp-04j) 与 [TP-04AU1](../../project/TODO.md#tp-04au1)。

2026-12-29 更新。下表的源码链接保留原清点版本。后续接入的 Qwen3.5 MoE 单卡能力见[贪心 MTP](IMPLEMENTATION_PLAN.md#moe-mtp)、[前缀缓存](IMPLEMENTATION_PLAN.md#moe-prefix)与[普通 Decode 图](IMPLEMENTATION_PLAN.md#moe-graph)，各自的编译和设备验收仍以[主表](../../project/TODO.md#tp-checklist)为准。

### 4.1 正式请求链路

| 设计范围 | 已追踪的实现与职责 | 还需处理的边界 |
| --- | --- | --- |
| 1～3 目标、隔离和进程拓扑 | Python [util.py:691](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/util.py#L691) 选择副本或模型适配器。C++ [executor_worker.cpp:26](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_worker.cpp#L26) 和 [executor_worker.cpp:47](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_worker.cpp#L47) 分别准备和注册稠密与 MoE 执行器 | 公开工厂仅覆盖第 5 节列出的文本类型。兼容入口仍有专用协议 |
| 4～5 协调、执行与一轮推理 | C++ [tp_generate.cpp:451](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/tp_generate.cpp#L451)、[tp_generation_queue.h:253](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/tp_generation_queue.h#L253)、[generation_round.cpp:484](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L484) 串起接收、准入、续算、组批。[generation_round.cpp:943](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L943) 处理结果 | [tp_generate.cpp:590](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/tp_generate.cpp#L590) 保留旧会话的逐条读取。[qwen3_generation.cpp:17](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen3_generation.cpp#L17) 合并初始化和首次 Prefill，不能据此认定支持多请求混排 |
| 6.1～6.4 Worker 生命周期与同步 | C++ [process_group.cpp:2204](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/process_group.cpp#L2204) 启动，[qwen35_checkpoint.cpp:490](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_checkpoint.cpp#L490) 提前读取本地权重计划，[process_group.cpp:2317](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/process_group.cpp#L2317) 初始化通信，[qwen35_executor.cpp:3374](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L3374) 在本卡执行批次 | 验证故障退出、重建及通信次序。不能从接收乱序推断各卡不再需要集合通信 |
| 7.1～7.5、7.7、7.9～7.10、7.12～7.13 请求、取消和回收 | Python [qwen3_process_server.py:160](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_server.py#L160)、[qwen3_process_server.py:385](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_server.py#L385) 定位提交。C++ [request_lifecycle.h:14](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/request_lifecycle.h#L14)、[request_lifecycle.h:344](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/request_lifecycle.h#L344) 保存主状态、阶段和各卡归还，[generation_round.cpp:761](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L761) 在归还期间推进独立请求 | 旧入口的本地代次与重入受限，见 [qwen3_compat.h:64](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen3_compat.h#L64)。新路径仍需实测迟到确认、断连及重入 |
| 7.6、7.8、7.11 结束条件 | C++ [request_lifecycle.h:294](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/request_lifecycle.h#L294) 和 [request_lifecycle.h:515](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/request_lifecycle.h#L515) 实现一次性裁决。[generation_round.cpp:20](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L20) 处理取消、时限、EOS 和长度 | **缺指定停止条件事件。** [tp_generation_queue.h:106](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/tp_generation_queue.h#L106) 接收 EOS 列表，[generation_round.cpp:1049](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L1049) 按 EOS 判断，[qwen3_process_server.py:525](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_server.py#L525) 把 EOS 显示为 stop。三处都需区分用户指定的停止条件 |
| 8.1～8.2 入口与排队 | Python [qwen3_process_server.py:280](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_server.py#L280) 校验授权和在途上限，[qwen3_process_server.py:255](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_server.py#L255) 按握手决定直接转交。C++ [admission_queue.h:17](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/admission_queue.h#L17)、[admission_queue.h:178](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/admission_queue.h#L178) 对应 FCFS、优先级、默认向后检查 8 项和 5 秒保护 | 未声明并发能力的旧会话仍经入口消费者。按副本验证等待顺序、优先级权限和限流名额归还 |
| 8.3～8.8 计算、准入与抢占 | C++ [generation_budget.h:90](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/generation_budget.h#L90)、[generation_budget.h:365](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/generation_budget.h#L365) 校验逐池输入和动态分块。[generation_round.cpp:344](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L344)、[generation_round.cpp:449](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L449)、[generation_round.cpp:538](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L538) 试算并执行抢占。[prefill_limits.h:26](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/prefill_limits.h#L26) 合并限制 | [kv_page_demand.h:87](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/kv_page_demand.h#L87) 要求可整除的页长映射。独立异构池的逐池分配、抢占和同组在线扩缩容尚未接入。现有等价页表可先验收 |
| 8.9 启动预算 | C++ [startup_schedule.h:82](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/startup_schedule.h#L82)、[startup_schedule.h:181](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/startup_schedule.h#L181) 确定候选和降档。[executor_worker.cpp:553](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_worker.cpp#L553)、[executor_worker.cpp:635](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_worker.cpp#L635) 核对本卡预热与可用显存 | 旧入口在 [qwen3_generation.cpp:54](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen3_generation.cpp#L54) 拒绝自定义显存比例。设备峰值、显式上限冲突和多卡最小容量待实测 |
| 9.1～9.3 三线程、等待与重叠 | C++ [tp_service_io.h:298](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/tp_service_io.h#L298)、[generation_round.cpp:1059](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L1059)、[process_group.cpp:2253](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/process_group.cpp#L2253) 分管服务、控制、通信。[process_group.cpp:647](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/process_group.cpp#L647) 按就绪连接收件，[generation_round.cpp:854](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L854) 有条件提前提交一轮 Decode | 兼容模式仍检查活动请求。公共路径是否真正重叠需设备时间线和同参数基准，不能由线程数量推出 |
| 10.1～10.4 协议及通信 | C++ [tp_generation_queue.h:104](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/tp_generation_queue.h#L104) 解析 JSON，[process_protocol.h:23](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/process_protocol.h#L23)、[executor_protocol.h:153](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_protocol.h#L153) 定义二进制指令与能力段。[process_group.cpp:965](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/process_group.cpp#L965) 和 [control_replay.h:38](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/control_replay.h#L38) 实现受限控制重试。[executor_protocol.h:1442](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_protocol.h#L1442) 与 [generation_round.cpp:119](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L119) 传递并核对各卡进度 | [qwen3_generation.cpp:56](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen3_generation.cpp#L56) 仍走专用权重回执。先补该路径的逐卡能力确认，区分早到进度与可交付 Token。独立事务交错另见 [TP-04Q8](../../project/TODO.md#tp-04q8) |
| 11.1～11.4 七个接口及错误范围 | C++ [model_executor.h:407](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/model_executor.h#L407)、[model_executor.h:420](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/model_executor.h#L420) 定义契约和工厂。[executor_failure.h:43](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_failure.h#L43) 编码异常，[executor_pending.h:18](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_pending.h#L18) 跟踪未完成执行 | 局部错误隔离限有明确归属和可验证清理的场景。单卡输入拒绝不覆盖多卡部分成功，见 [TP-04B10](../../project/TODO.md#tp-04b10) |
| 12.1～12.2 采样 | C++ [executor_worker.cpp:329](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_worker.cpp#L329) 汇集分数，CUDA C++ [executor_sampling.cu:219](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_sampling.cu#L219) 选取 Token，NCCL [sampling_group.h:41](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/sampling_group.h#L41) 广播。兼容模型 [qwen3_generation.cpp:34](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen3_generation.cpp#L34) 仍用 CPU | **缺非默认重复惩罚。** [process_tp.py:401](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_tp.py#L401) 主动拒绝，[sampling_parameters.h:18](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/sampling_parameters.h#L18) 缺参数，需贯通请求历史和逐卡采样。[executor_worker.cpp:343](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_worker.cpp#L343) 的逐卡核对仅作诊断，通过一致性验证前保留广播 |
| 12.3～12.4 续算、撤销和失效 | C++ [generation_round.cpp:854](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L854)、[generation_round.cpp:902](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L902) 检查设备输入依赖、代次与进度，[generation_round.cpp:943](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L943) 按原计划处理结果 | 只覆盖满足提前提交条件的轮次。单卡和普通 TP 分别验证终止后的迟到结果不会输出或复用 |
| 13.1～13.4 所有权、分配与回收 | C++ [worker_budget.h:148](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/worker_budget.h#L148)、[executor_worker.cpp:641](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/executor_worker.cpp#L641) 管理本卡预算和采样缓冲，模型 [qwen35_executor.cpp:3263](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L3263) 释放专有资源，[release_history.h:21](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/release_history.h#L21) 防止重复归还 | 专用池和直接分配允许保留。实际分配失败、清理失败和迟到回执须分别验证 |
| 13.5、16.4～16.5 前缀与分层 | C++ [worker_prefix.h:53](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/worker_prefix.h#L53)、[worker_host_prefix.h:16](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/worker_host_prefix.h#L16)、[worker_disk_prefix.h:23](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/worker_disk_prefix.h#L23) 分层持有缓存，[qwen35_executor.cpp:1145](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L1145) 协商位置并恢复，[qwen35_executor.cpp:1091](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L1091) 处理回滚 | 稠密版的分层路径要求写穿策略，见 [process_tp.py:332](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_tp.py#L332) 和 [qwen35_executor.cpp:1326](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L1326)。MoE 在 [qwen35_moe_executor.cpp:561](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_moe_executor.cpp#L561) 拒绝前缀操作，不能沿用稠密版验收结论 |
| 13.6～13.7 工作区和固定地址 | C++ [batch_workspace.h:17](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/batch_workspace.h#L17) 管理批次临时空间，[worker_graph.h:92](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/worker_graph.h#L92) 保持回放引用，[qwen35_executor.cpp:2292](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L2292) 释放验证图 | 分别验证重叠执行、取消、卸载时的访问结束与缓冲复用 |
| 14.1～14.2 模型和逐层执行 | C++ [qwen35_config.cpp:104](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_config.cpp#L104)、[qwen35_config.cpp:142](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_config.cpp#L142) 校验层类型和维度，[qwen3_5.cpp:6692](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/models/qwen3_5.cpp#L6692) 绑定进程层计划 | [qwen35_executor.cpp:1335](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L1335) 限 FP16、128 Token 页、2048 位置。更长上下文按 EP-14 单列，不能用分块绕过累计容量限制 |
| 15.1～15.8 稠密权重与词表 | C++ [qwen35_checkpoint.cpp:118](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_checkpoint.cpp#L118)、[qwen35_checkpoint.cpp:134](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_checkpoint.cpp#L134)、[qwen35_checkpoint.cpp:325](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_checkpoint.cpp#L325) 规划、映射和校验。[qwen35_executor.cpp:1456](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L1456) 绑定 [qwen35_executor.cpp:413](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L413) 的局部查表与求和。CUDA C++ [vocabulary_embedding.cu:53](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/vocabulary_embedding.cu#L53) 执行查表。[qwen3_5.cpp:10114](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/models/qwen3_5.cpp#L10114) 和 [qwen3_5.cpp:9000](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/models/qwen3_5.cpp#L9000) 分别使用普通和图路径 | **多卡代码已经接入。** 需比对各卡有效词表行、生成结果、图回放和显存。大于线性 K 头数的切分由 [qwen35_checkpoint.cpp:121](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_checkpoint.cpp#L121) 显式拒绝 |
| 15.9 DP 与专家并行 | Python [process_dp.py:460](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_dp.py#L460) 选择普通副本。C++ [qwen35_moe_shard_loader.cpp:167](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_moe_shard_loader.cpp#L167) 按专家号分配，[qwen35_moe_executor.cpp:170](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_moe_executor.cpp#L170) 按组声明能力 | 仅按实际设备与并行组合验证。EP2、EP4 使用本卡 Attention，不能当作普通 TP2、TP4 |
| 16.1～16.3 混合缓存与进度 | C++ [qwen35_state_slots.h:129](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_state_slots.h#L129) 核实槽归属，[qwen35_cache_state.h:150](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_cache_state.h#L150)、[qwen35_cache_state.h:168](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_cache_state.h#L168) 分离提交和确认。MoE 独立使用 [qwen35_moe_executor.cpp:461](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_moe_executor.cpp#L461) | 需验证不同长度、换序、部分失败和首个拒绝位置的三类状态，避免只检查生成长度 |
| 17.1～17.3 Decode Graph | C++ [qwen35_executor.cpp:334](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L334) 预热捕获，[decode_graph_plan.h:124](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/decode_graph_plan.h#L124) 选择兼容规格，[qwen35_executor.cpp:2105](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L2105) 调用回放 | 规格来自预热能力。稠密版支持的 1、2、4 行与补齐受槽位和预留页约束。MoE 在 [qwen35_moe_executor.cpp:408](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_moe_executor.cpp#L408) 拒绝 Graph |
| 18.1～18.5 MTP | C++ [mtp.h:59](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/mtp.h#L59) 合并上限，[generation_round.cpp:201](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L201) 分配预算。[qwen35_executor.cpp:3083](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_executor.cpp#L3083) 调用预测与验证，[qwen35_cache_state.h:189](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen35_cache_state.h#L189) 保留有效进度，[decode_graph_plan.h:110](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/decode_graph_plan.h#L110) 选择验证图 | [generation_round.cpp:209](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L209) 跳过非贪心预测。该版本仅支持贪心验证。后续确认的[随机验证算法](IMPLEMENTATION_PLAN.md#mtp-random-review)见 [TP-04AN8](../../project/TODO.md#tp-04an8)。MoE 在 [qwen3_process_chat.py:32](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_chat.py#L32) 拒绝 MTP |
| 19.1～19.3 故障恢复 | C++ [worker_recovery.h:44](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/include/distributed/worker_recovery.h#L44) 重建 Worker，[generation_round.cpp:1294](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/generation_round.cpp#L1294) 交接原队列与重算资格。Python [process_dp.py:243](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_dp.py#L243) 重建普通 DP 副本 | [process_dp.py:67](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_dp.py#L67) 未配置时不重启。单副本 HTTP 在 [qwen3_process_server.py:927](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_server.py#L927) 遇服务故障退出循环，需补协调器退出后的有限重建，禁止重发已提交请求 |
| 20.1～20.6 迁移与退出 | [util.py:534](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/util.py#L534) 默认线程，[cli.py:129](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/cli.py#L129) 选择显式进程命令。[CMakeLists.txt:1079](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/CMakeLists.txt#L1079) 和 [setup.py:68](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/scripts/setup.py#L68) 已有分发目标 | 先完成第 5 节入口验证。构建目标存在不能证明干净安装可用，尚不删除旧入口 |

<a id="process-entry-inventory"></a>

## 5. 全项目迁移依赖清单

### 5.1 模型类型

按 [model.cpp:724](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/model.cpp#L724) 的显式等值分支去重，得到 50 个模型类型名。[process_tp.py:255](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_tp.py#L255) 和 [qwen3_process_chat.py:24](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_chat.py#L24) 合计接受其中 5 个。类型名包含别名和非生成任务，不用于估算完成率。逐项保留其现有能力，未确定承接方式的项目留在 [TP-04A](../../project/TODO.md#tp-04a)。

| 原生工厂的类型名 | 目标入口、覆盖范围及所需验证 |
| --- | --- |
| `qwen3_5` | 稠密文本独立执行器。先验证 TP1 短、长、短三次输出和回收，再对照 TP2、TP4、混排、分层、Graph 与 MTP |
| `qwen3_5_moe`、`qwen3_5_moe_text` | MoE 文本独立执行器。[qwen3_process_chat.py:63](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_chat.py#L63) 分流单卡 Eager 与显式 EP2、EP4。核对专家权重、请求归属和生成，补齐缓存等原有能力后分别验收 |
| `qwen3` | [qwen3_compat.h:24](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen3_compat.h#L24) 已经调用统一执行接口，[qwen3_generation.cpp:14](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen3_generation.cpp#L14) 仍使用兼容适配器。迁移后复测生成、查询、取消和释放 |
| `qwen2_moe` | [qwen3_shard_loader.cpp:46](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/distributed/qwen3_shard_loader.cpp#L46) 识别普通 TP，[moe_generate.cpp:155](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/moe_generate.cpp#L155) 接收原专家步进指令。两种入口各自保留回归，禁止用稠密生成结果替代 |
| `qwen`、`qwen2`、`moe`、`qwen3_moe`、`qwen3_next` | 未列入进程允许名单。分别核实别名与实际架构，逐架构接入执行器，保持同版本稠密与专家实现独立 |
| `deepseek_v2`、`deepseek_v3`、`deepseek_v32`、`deepseek_v4`、`kimi_k2`、`kimi_k3`、`glm_moe_dsa`、`glm4_moe`、`gpt_oss`、`PanguProMoE` | 确认每种架构的专有状态、路由、权重格式和通信需求。旧入口的专项算子和其他项目验收不能代替公共进程生成验证 |
| `hy_v3`、`HYV3ForCausalLM`、`hunyuan`、`hunyuan_v1_dense`、`hunyuan_v1_moe`、`minimax_m1`、`minimax_text_01`、`minimax_m2`、`ernie4_5`、`ernie4_5_moe`、`step3p5`、`step3p7` | 先核实配置别名、稠密与专家分支，再分别验证文本、专家和相应扩展输入 |
| `baichuan`、`chatglm`、`glm`、`internlm`、`internlm2`、`internlm3`、`laguna`、`llama`、`minicpm`、`moss`、`phi3` | 仍由旧工厂创建。按原有分词、位置编码、缓存和停止规则逐模型比对 |
| `cogvlm`、`CogVLMForCausalLM`、`gemma4`、`gemma4_text` | 分开验证纯文本与多模态输入，保留图片等输入的预处理与位置语义 |
| `bert`、`xlm-roberta`、`fastllmJson` | 保留向量、编码或图模型的专有输出契约。[model.cpp:820](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/model.cpp#L820) 还有动态类型分支，需根据实际配置补登记，不能套用自回归生成验收 |

### 5.2 格式、设备、平台与服务入口

| 入口或资源 | 已有代码 | 后续交付与证据 |
| --- | --- | --- |
| CLI、Python 工厂、HTTP | [cli.py:129](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/cli.py#L129) 支持进程 chat、run、serve、server。[util.py:691](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/util.py#L691) 分派普通 TP、DP 和专家模式。[qwen3_process_server.py:53](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_server.py#L53) 限定聊天字段 | 验证流式与非流式、取消、错误码和限流。补齐需要保留的工具调用及其他 API，不能直接复用线程服务测试 |
| WebUI、基准与直接调用 | [webui.py:20](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/webui.py#L20) 启动 [web_demo.py:95](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/web_demo.py#L95) 的句柄调用。[benchmark.py:103](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/benchmark.py#L103)、[llm.py:1945](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/llm.py#L1945) 调用原生库。[pytools.cpp:864](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/pytools.cpp#L864)、[basellm.cpp:2879](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/src/models/basellm.cpp#L2879) 仍使用原生请求循环 | 为直接调用者接入等价的进程提交、流读取、取消和回收。逐入口核对模型所有者和调度进程 PID，保留通用算子线程 |
| PD 分离 | [pd/cli.py:94](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/pd/cli.py#L94) 仅接未量化 Qwen3 和 Qwen2 MoE。[tp_generate.cpp:596](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/tp_generate.cpp#L596) 拒绝新执行器的 PD 操作 | 保留现有 PD 回归。其他模型接入前明确每层 KV 和混合状态的传输、完成确认及失败清理，不能只放开入口 |
| 权重、精度、KV | [llm.py:1196](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/llm.py#L1196) 保留 GGUF、原生文件和 HF。[process_tp.py:251](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_tp.py#L251) 限本地 HF 且拒绝量化配置，[process_tp.py:149](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_tp.py#L149) 限制数据类型与分页 KV | 逐格式登记压缩布局、精度与配套算子。非 FP16 执行、其他 KV 布局、LoRA 与原文件加载需单独对照 |
| 多模态、卸载与混合计算 | [pytools.cpp:883](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/src/pytools.cpp#L883) 有多模态入口，[qwen3_process_chat.py:451](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/qwen3_process_chat.py#L451) 进程聊天只接文本。[weight_offload.py:125](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/weight_offload.py#L125) 保留分页专家路径，[process_tp.py:273](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_tp.py#L273) 拒绝 Qwen3.5 权重卸载 | 分别验证文本外输入、驻留/回载、CPU 算子参与的混合执行。权重卸载不能证明 CPU 推理可用 |
| 平台与打包 | [CMakeLists.txt:727](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/CMakeLists.txt#L727) 限 Linux，[CMakeLists.txt:899](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/CMakeLists.txt#L899) 选择 CUDA Worker。[process_tp.py:189](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/weaveinfer/process_tp.py#L189) 限 Linux 与 NVIDIA CUDA。[setup.py:68](https://github.com/moguizhizi/WeaveInfer/blob/bec2fa3b414ec8281de9ee480edf6df029208fff/tools/scripts/setup.py#L68) 将可执行文件列入包 | 先验证 Linux CUDA 干净构建、发行包安装和 Worker 查找。CPU 控制构建仅验协议。CPU、NUMA、CPU/GPU、ROCm、TFACC、IVCoreX 和其他系统分别确认支持方案，保留既有入口 |

### 5.3 与编码分开的验收

- **已经能从源码追踪的路径**先排主机编译、设备生成与回收。首轮按[实施计划第二节](IMPLEMENTATION_PLAN.md#first-round-tasks)的范围固定输入和旧版对照，逐请求核对输出。随后独立覆盖多卡、图、分层、MTP、重建和性能。缺设备证据的项目不提前标记通过。
- **依赖设计或实测的选择**见[附录 C](QWEN35_PROCESS_MIGRATION.md#open-decisions)，包括重试参数、随机 MTP 分布验证的统计判据、图捕获规格调优。整请求 Swap、统一混合缓存池、休眠唤醒等扩展不阻塞当前首轮。按 [TP-04Ob](../../project/TODO.md#tp-04ob) 的一致性结果决定是否启用独立采样。
