# Qwen3.5 进程后端迁移设计方案

Qwen3.5 是全项目取消线程推理后端的首个迁移模型。本文说明如何复用现有进程框架，接入 Qwen3.5 的模型计算和混合注意力状态管理。已确认的设计包括[保留 Python 服务进程](#python-service)、[保留现有 C++ 推理协调进程](#cpp-coordinator)、[一卡一进程](#one-worker-per-gpu)、[全项目共用一套请求调度框架，调度器与协调器同进程部署](#request-scheduler)和[统一模型执行接口](#model-executor)。首轮配置和实施顺序为建议。当前验收状态统一见 [TP 主表](../../project/TODO.md#tp-checklist)。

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

下表列出目标架构的模块分工。后文的生成示例沿用普通 TP 当前的做法。Qwen3.5 的采样位置和协调器是否参与每一步 Decode 仍待讨论。

| 模块 | 实现与职责 | 迁移边界 |
| --- | --- | --- |
| 命令行、Python 接口和 HTTP | Python 解析配置、套用模板、分词、提交请求、转发取消和流式结果 | 统一识别模型与能力，避免命令行和模型工厂各自选择后端。现有分支见 [cli.py:119](../../tools/weaveinfer/cli.py#L119)、[util.py:659](../../tools/weaveinfer/util.py#L659) |
| 请求调度器 | C++ 根据请求状态和资源预算选择本轮请求，生成执行计划 | 与协调器同进程，复用[公共请求调度框架](#request-scheduler) |
| 每个副本的协调器 | C++ 管理进程组、下发执行计划、汇总结果并处理异常 | 参考现有[生成循环 qwen3_generation.cpp:80](../../src/distributed/qwen3_generation.cpp#L80)和[异常清理 qwen3_generation.cpp:130](../../src/distributed/qwen3_generation.cpp#L130) |
| 每卡工作进程 | C++ 持有设备、流、通信资源和一个本地模型执行器 | 从[加载 tp_worker.cpp:183](../../tools/src/tp_worker.cpp#L183)和[执行 tp_worker.cpp:435](../../tools/src/tp_worker.cpp#L435)分离模型选择。传请求数据与分片结果，进程间不传 C++ 对象地址 |
| 模型执行器 | C++ 组织本卡权重、层计划、请求状态和工作区，CUDA C++ 执行各层计算 | Qwen3 与 Qwen3.5 分别实现本卡前向，共享可复用的算子、页管理与通信。当前普通 TP 返回末位置的本地 FP32 词表分片，由协调器采样一次 |
| 构建和发布 | CMake 划分共用核心、各模型计算、进程程序和兼容接口，Python 负责装包 | 现有进程层会链接核心对象，见 [CMakeLists.txt:885](../../CMakeLists.txt#L885)、[CMakeLists.txt:918](../../CMakeLists.txt#L918)。先拆清依赖，再删除专用调度与打包项，保留共用组件 |

取消的是旧的推理调度方式。CPU 算子线程池、异步 I/O、服务并发等可以继续使用线程。判断是否迁移成功，要查实际运行的请求循环和资源所有者。若工作进程调用旧的[请求入口 basellm.cpp:2878](../../src/models/basellm.cpp#L2878)，仍会启动旧调度循环。

<a id="request-scheduler"></a>

## 公共请求调度框架

**2026-12-23 用户确认全项目共用一套请求调度框架，调度器与协调器部署在同一个 C++ 推理协调进程中。** 每个副本沿用现有协调进程，无需新增调度进程。各模型复用公共调度流程，不同副本可以各自维护请求队列和运行状态。

两个模块保持独立职责。调度器根据请求状态和资源预算决定本轮执行哪些请求、每个请求处理多少 Token。协调器将计划下发给 GPU 工作进程，汇总执行结果并反馈给调度器。

当前普通 TP 的 HTTP 服务仍在 Python 中[接收请求入队 qwen3_process_server.py:204](../../tools/weaveinfer/qwen3_process_server.py#L204)并[取出请求 qwen3_process_server.py:364](../../tools/weaveinfer/qwen3_process_server.py#L364)。C++ 协调器负责[单个请求的生成循环 qwen3_generation.cpp:110](../../src/distributed/qwen3_generation.cpp#L110)。

<a id="batching-and-threads"></a>

### Continuous Batching（连续批处理）、线程设计与预期收益（待讨论）

本项由 [TP-04L](../../project/TODO.md#tp-04l) 跟踪。进程归属已确定，以下问题留待讨论。

1. **是否采用连续批处理？** 当请求 A 正在解码、请求 B 刚到达时，是否允许 B 在 A 结束前加入后续轮次？如何根据 KV 页、卷积和递归状态槽的余量决定准入，并平衡新请求的 Prefill 与已有请求的 Decode？
2. **如何安排进程内的线程？** 调度器与协调器共用一个事件循环，还是分别使用线程？如果并行准备下一轮计划，谁负责更新请求状态，如何处理取消、资源回收和过期计划？
3. **如何衡量预期收益与代价？** 同进程可直接交换执行计划和资源状态，省去两个模块之间的跨进程通信。连续批处理可能缩短排队时间、提高吞吐量，分线程可能让调度与 GPU 执行重叠，也会增加同步开销。后续应在相同负载下分别比较各项选择对排队时间、首 Token 延迟、逐 Token 延迟和吞吐量的影响。实际收益尚未测量。

<a id="model-executor"></a>

## 统一模型执行接口

**2026-12-23 用户确认采用统一模型执行接口。** Qwen3、Qwen3.5 及后续模型分别实现下表的七项操作。GPU 工作进程在加载时选择对应的执行器，此后通过公共接口调用。各模型的层计算、权重布局和缓存差异由各自的执行器处理。

执行器是 GPU 工作进程内的 C++ 对象。以生成两个 Token 为例，执行器先处理完整输入并返回词表分数。协调器合并各卡分数，选出第一个 Token，再把它发给各卡。执行器用已保存的请求状态计算下一轮分数，协调器据此选出第二个 Token。采样与解码循环可复用 [qwen3_generation.cpp:114](../../src/distributed/qwen3_generation.cpp#L114) 和 [qwen3_generation.cpp:128](../../src/distributed/qwen3_generation.cpp#L128)。

下表按普通 TP 文本推理说明各项职责。具体 C++ 参数类型和返回值在实现时细化。工作进程内部的接口与跨进程消息分别定义，首次接入可复用[现有协议 process_protocol.h:25](../../src/distributed/process_protocol.h#L25)中语义相同的操作。新增模型标识或能力字段时同步更新两端版本与校验。

| 操作 | 协调器提供 | 每卡执行器负责 |
| --- | --- | --- |
| 加载模型 `LoadModel` | 模型目录、资源上限及运行选项 | 核对模型与选项，建立本地权重和工作区。各卡模型类型、层计划和词表总长一致，分片范围互相匹配后才对外就绪 |
| 开始请求 `BeginRequest` | 完整输入 Token、位置起点及容量 | 检查没有活动请求，创建请求状态，执行预填充，返回最后位置的词表分片与范围 |
| 解码一步 `Decode` | 协调器已选定的一个 Token | 使用当前状态执行一次前向，成功后推进位置并返回新分片。任何卡失败时禁止用部分结果采样 |
| 结束请求 `EndRequest` | 正常结束或取消的原因 | 停止提交，等待已提交的设备访问完成，撤销未提交的缓存记录，归还请求资源。清理失败则整组退出 |
| 查询状态 `QueryState` | 查询范围 | 只读报告请求有效长度、缓存占用及资源使用情况 |
| 清理缓存 `ClearCache` | 要清理的前缀范围 | 使对应的 KV 与线性快照一起失效，保留活动请求仍在使用的资源 |
| 卸载模型 `UnloadModel` | 关闭当前模型的指令 | 确认请求和在途访问结束，释放模型持有的状态、工作区及权重 |

## 请求、模型和工作进程的生命周期

| 范围 | 正常结束时机 | 资源处理 |
| --- | --- | --- |
| 请求 | 生成完成或取消 | 解除本次请求的页引用，归还线性状态槽。常驻服务保留模型权重，空闲时也可继续接单。参考 [qwen3_layer.cu:1484](../../src/distributed/qwen3_layer.cu#L1484) |
| 模型 | 常驻会话关闭，或一次性推理任务完成 | 先清理执行器，再释放权重。现有流程见 [tp_generate.cpp:544](../../tools/src/tp_generate.cpp#L544)、[tp_generate.cpp:666](../../tools/src/tp_generate.cpp#L666) 和 [tp_worker.cpp:230](../../tools/src/tp_worker.cpp#L230) |
| 工作进程 | 协调器关闭进程组 | 确认模型已卸载，销毁通信资源并退出。参考 [tp_worker.cpp:140](../../tools/src/tp_worker.cpp#L140) |

正常停服依次结束请求、卸载模型、关闭进程组。强制终止时无法保证执行清理逻辑，验收需另查进程残留。首轮每个工作进程只服务一个模型，休眠唤醒、在线更新权重以及保留工作进程跨架构切换模型均留作可选扩展。

## 首轮开发建议

1. **先固定对照。** 用同一模型版本保存两条不同长度的输入、模板、EOS、采样参数、逐步候选和输出 Token。短请求后接长请求，再重复短请求，检查状态隔离。沿用[旧版整模测试 hicache_qwen35.cpp:109](../../test/distributed/hicache_qwen35.cpp#L109)的生成证据格式。冻结基线后可离线复查，切换期间保留独立旧版构建。
2. **让现有 Qwen3 接入统一接口。** 普通 TP 工作进程将[七项公共操作](#model-executor)委托给 Qwen3 执行器。保持现有通信格式、采样及取消语义。验证 Qwen3 生成、状态查询、缓存清理和资源回收，回归 Qwen2 MoE，暂保留后者的专用操作。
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
