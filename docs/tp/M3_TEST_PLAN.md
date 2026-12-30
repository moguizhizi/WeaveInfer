# WeaveInfer 进程后端 M3 测试计划

[查看本轮进度](../../project/TODO.md#m3-progress) · [实施范围](IMPLEMENTATION_PLAN.md#m1-m2-handoff) · [设计边界](QWEN35_PROCESS_MIGRATION.md#delivery-scope) · [项目测试规则](../../AGENTS.md#测试用例规范)

**首个里程碑是 Qwen3.5-4B 在单卡常驻进程中连续完成短 A、长 B、短 A 三次生成，输出有对照，状态能回收。** 先做 01，随后完成 02 和 03，再执行 04。基础生成成功后立即报告，再按依赖验证并发、多卡、缓存、高级功能、恢复和性能。独立分支可以继续，不因某一台卡、某个模型或某种模式失败而停下全部测试。

本轮只验 M1、M2 当前支持组合。保留旧后端作对照。其他平台及模型迁移、默认入口切换、旧后端移除均不在本轮执行。本文规定测法，实时结果只写入[待办主表](../../project/TODO.md#tp-checklist)。编写计划不启动服务器任务。

## 一、如何执行和报告

- **25 个场景组**用于安排进度。各组包含若干独立用例和检查点，不能将它们合并计为一个测试用例。每个脚本展开后最多 50 例，基线计入，预热和重复测量不重复计数。表中的前置编号仅约束相关路径，例如 EP2 成功不能代替 EP4，EP4 受阻也不阻止 TP1。
- **先验已有路径。** 每行列出关键入口和对应待办，验收时展开同一能力下的独立条目，按模型、设备数、模式分别记结论。一个运行可为多组提供证据，按具体用例归属登记一次。保留仍有效的历史验收，已通过的模拟检查不重复跑来增加进度。变更后复验原失败场景和受影响路径。
- **分清证据。** 模拟记录只能验证判读、协议或入口行为。主机程序只能证明实际执行的控制逻辑。GPU 结论必须有真实后端、参与卡、请求输出、资源回执和退出证据。小型构造权重可以验证设备分支，单独标明模型规模，不能替代正式权重的容量、准确性或性能结论。
- **先对齐输入。** 固定提交、模型版本及权重格式、模板和输入 Token ID、输出长度、EOS、种子、采样、KV 精度、缓存冷热与执行模式。需要比较的两侧只改变目标变量。生成按 `exact → top5 → top5_near_tie` 逐级判断，逐请求保留接受等级、WARNING、SKIP、首次分歧及候选。精确身份、协议、资源和路径检查不能用候选级匹配代替。
- **按风险收尾。** 真实故障、超时、证据缺失或异常退出按规则判失败。已启动但被安全中止的用例保留原因，未启动项记未执行。只有所有必验对象都有对应通过证据时，该组才通过。统计标准未定、缺设备或缺模型时只将相关项记为受阻，不临时改变验收门槛。

<a id="reporting"></a>

### 进度怎样显示在聊天里

| 触发点 | 主动报告内容 |
| --- | --- |
| 新组开始，长任务出现新进展 | 组号、验证目标、实际模型和卡数、进程或会话、当前步骤、已执行用例及新增证据 |
| 首个有效生成、首次异常、磁盘预警、达到排查上限 | 立即说明实测现象、受影响范围、已采取的保护措施和可继续的任务。区分首个输出与整组验收 |
| 每组首次判定及复测 | 已执行和未执行范围、通过等级或失败原因、报告位置、本轮变化、下一组和本组计数 |
| 每累计 5 组首次判定、阶段收尾、用户询问、全轮结束 | 展示八阶段总表和新增结论。分别列通过、失败、暂挂、受阻、执行中、待执行。末次附问题清单、复验条件和全部未覆盖范围 |

**计数方法。** 首次判定取通过、失败、暂挂的组号并集。首次判定的第 5、10、15、20、25 组触发汇总，按首次判定顺序计数。复测、跨卡、脚本拆分和同一故障的多次尝试不重复计数。阶段收尾和临时查询不重置五组计数。某组从失败转为通过时只更新当前结论及变更记录。汇总同时给出已判定组数和当前通过组数，未执行的受阻组不计作已判定。

**部分受阻时。** 例如 20 组的设备用例已通过、分布验收待定，在原条目分别记录，组状态记受阻并写清所缺条件。若已有明确失败，优先记录失败或暂挂并保留未测分支。不因缺环境把尚未执行的组记为失败。复测中的组保留首次判定记录。

**简报格式示例，非实测。** `M3.2 · 04 单卡生成｜已完成短 A，长 B 正在分块，第二次 A 和卸载待验｜证据 <运行目录>｜下一步核对状态隔离`。长任务等待期间按实际日志进展更新，无需用户反复询问。恢复会话时先读[进度及交接](../../project/TODO.md#m3-progress)，检查服务器任务和已有退出记录，不重启仍在运行的任务。

### 执行入口与环境

- 只在获授权的服务器编译和运行。记录本轮主机、真实 GPU UUID、可见编号、版本、构建目录、模型路径、独占端口和可用配额。Python 负责服务入口、请求、报告与对照，C++ 负责协调、调度、Worker 和模型执行，CUDA C++ 与 NCCL 分别负责设备计算和跨卡通信。
- 首选 [launch_qwen35_process.sh:7](../../test/distributed/launch_qwen35_process.sh#L7) 的现有后台入口。下表中带行号的 `--…-only` 均为该文件的首个参数，每次选择一个。它会[生成独立目录并后台运行，launch_qwen35_process.sh:854](../../test/distributed/launch_qwen35_process.sh#L854)，检查最终退出码和报告后再启动依赖项。
- **主机**通常传 `--build "$BUILD"`。**设备**通常再传 `--model "$MODEL" --architecture "$ARCH"`。**自建权重**的设备组使用 `--build "$BUILD" --architecture "$ARCH"`，不传外部模型。仅在入口支持时传 `--world` 或 `--devices`。通用选择规则见 [run_qwen35_batch.py:236](../../test/distributed/run_qwen35_batch.py#L236)。`--fixtures-only` 不能作为原生验收。
- **服务联调**使用显式进程后端和独占的回环端口，客户端、服务、故障注入和采集统一由后台会话托管。未提供专用脚本的场景按表中请求步骤执行，保留原始请求和响应，不能用监听前握手代替。缺少必要工具时记录缺口，优先使用现有正式入口。
- **对照基线**默认用 Qwen3.5-4B 稠密文本、FP16 权重和 KV、TP1、Eager、单活动请求、贪心、关闭前缀复用、分层、Graph 和 MTP。基线长输入是跨页用例，超过 2048 的上下文另见 17。下列各组只写变更条件。

## 二、场景与通过标准

<a id="m3-1"></a>

### M3.1 环境、构建与最小主机检查

| 组号与前置 | 配置和操作 | 必须看到的结果及待办 |
| --- | --- | --- |
| 01 环境检查 · 首项 | 只读核对主机、仓库版本、其他任务、GPU 数量和拓扑、逐对 P2P、驱动、工具链、NCCL、模型和磁盘。目标为四张 V100，实际设备及可执行范围以实测为准 | 各挂载点可用量、配额、文件数、写入峰值与安全余量有记录。若为 V100，须核实实际安装的工具链支持生成 SM70 代码。少卡时仅阻塞依赖的卡数组合。[TP-04A0](../../project/TODO.md#tp-04a0) |
| 02 主机构建与控制 · 01 | 服务器启用 [`BUILD_PROCESS_TP`，CMakeLists.txt:27](../../CMakeLists.txt#L27)，构建主机检查目标。先跑 [`--control-only` 第 8 行](../../test/distributed/launch_qwen35_process.sh#L8)，核对请求身份、取消、异常、退出及控制契约。其他主机专项随相关场景运行 | 两个检查程序均构建成功并单独记录，控制程序退出码及逐例报告符合预期。编译和协议分开验收。[TP-04A1](../../project/TODO.md#tp-04a1)、[TP-04Q](../../project/TODO.md#tp-04q)、[TP-04B](../../project/TODO.md#tp-04b) |
| 03 CUDA 构建 · 01 | 启用进程后端与 [`USE_CUDA`，CMakeLists.txt:7](../../CMakeLists.txt#L7)，按实测 GPU 指定架构。构建协调器、Worker 和独立参考程序，按后续用例补齐专用检查目标，复用同一版本产物 | 三个核心产物存在，版本、架构、CUDA 和 NCCL 动态依赖正确，无缺失链接。02 和 03 通过后立即安排 04。[TP-04A2](../../project/TODO.md#tp-04a2)、[EP-14](../../project/TODO.md#ep-14) |

02 指定 `weaveinfer_executor_check`、`weaveinfer_tp_check`，03 指定 `weaveinfer_tp_generate`、`weaveinfer_tp_worker`、`weaveinfer_qwen35_reference`。构建目标见 [CMakeLists.txt:769](../../CMakeLists.txt#L769)、[CMakeLists.txt:896](../../CMakeLists.txt#L896)、[CMakeLists.txt:925](../../CMakeLists.txt#L925)、[CMakeLists.txt:927](../../CMakeLists.txt#L927) 和 [CMakeLists.txt:1059](../../CMakeLists.txt#L1059)。检查器和参考程序中有未纳入默认构建的目标，需点名构建。02、03 可共用满足依赖的构建，主机检查与设备验收分别留证。

**服务器启动示例。** 每行只在对应前置通过后单独执行。使用服务器实际的构建目录、模型目录、构建架构和空闲逻辑卡号，先检查打印出的运行目录，再依据该次退出码、日志和报告决定后续动作。

| 组号 | 已有构建下的后台入口 |
| --- | --- |
| 02 | `bash test/distributed/launch_qwen35_process.sh --control-only --build "$BUILD"` |
| 04 | `bash test/distributed/launch_qwen35_process.sh --build "$BUILD" --model "$MODEL" --architecture "$ARCH"` |
| 07 | `bash test/distributed/launch_qwen35_process.sh --rounds-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"` |
| 11 | `bash test/distributed/launch_qwen35_process.sh --tp-generate-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH" --devices 0,1,2,3` |

<a id="m3-2"></a>

### M3.2 单卡基础推理

| 组号与前置 | 配置和操作 | 必须看到的结果及待办 |
| --- | --- | --- |
| 04 单卡基线 · 02、03 | 默认入口不带专项参数。常驻加载一次，128 Token 分块，短 A → 跨页长 B → 相同短 A，分别生成 16 个 Token，对照线程参考。继续核对取消后复用、EOS、非法输入和卸载 | 每次 UUID 独立，三次输出逐请求通过，A 未被 B 污染。取消和拒绝后可继续生成，结束后无遗留独占资源，卸载和退出成功。[TP-04C](../../project/TODO.md#tp-04c)、[TP-04D](../../project/TODO.md#tp-04d)、[TP-04E](../../project/TODO.md#tp-04e) |
| 05 正式入口 · 04 | [`--entry-only` 第 393 行](../../test/distributed/launch_qwen35_process.sh#L393) 核对后端选择，再用真实单卡服务发普通与流式聊天各一次，固定相同输入，核对末帧后再提交下一请求 | 模型和 Worker 身份正确，CLI、非流式、流式分别有输出和唯一终态。流式拼接与对应对照一致，关闭无残留。入口脚本的监听前检查只覆盖启动。[TP-04F](../../project/TODO.md#tp-04f)、[M3-HTTP](../../project/TODO.md#m3-http) |
| 06 单卡 MoE · 02、03 | [`--qwen35-moe-generate-only` 第 785 行](../../test/distributed/launch_qwen35_process.sh#L785)、[`--qwen35-moe-entry-only` 第 777 行](../../test/distributed/launch_qwen35_process.sh#L777) 使用自建权重，覆盖打包与分离布局、分块和常驻复用。长短输入按模型有效容量选择，另记正式权重可用范围 | 专家层加载与 CPU 独立重算对应，生成正确且能回收。原生生成和 Python 调用分别记录，本组取得的 MTP 证据可供 19 复用。[TP-04B15m](../../project/TODO.md#tp-04b15m)、[TP-04B15o](../../project/TODO.md#tp-04b15o) |

04 的固定输入和对照见 [run_qwen35_process.py:82](../../test/distributed/run_qwen35_process.py#L82)。06 的自建权重见 [run_qwen35_moe_generate.py:52](../../test/distributed/run_qwen35_moe_generate.py#L52)。05、10、22 和 24 共用[正式服务请求入口 qwen3_process_server.py:812](../../tools/weaveinfer/qwen3_process_server.py#L812)，故障注入使用单独实例。

<a id="m3-3"></a>

### M3.3 连续批处理与调度

| 组号与前置 | 配置和操作 | 必须看到的结果及待办 |
| --- | --- | --- |
| 07 组批与续算 · 04 | [`--rounds-only` 第 473 行](../../test/distributed/launch_qwen35_process.sh#L473) 比较独立与并发生成。在已有 Decode 时加入长输入，限制单轮预算，观察混排、分块、退出和补入。用 [`--ahead-only` 第 405 行](../../test/distributed/launch_qwen35_process.sh#L405)、[`--ahead-stop-only` 第 409 行](../../test/distributed/launch_qwen35_process.sh#L409) 核对提前一轮 | 同一轮实际出现两种阶段。预算不超限，未调度的行保持进度，每行使用自身的上一轮结果。提前终止一行后，其余行输出与对照相符。[TP-04L10f](../../project/TODO.md#tp-04l10f)、[TP-04L26](../../project/TODO.md#tp-04l26)、[TP-04O1](../../project/TODO.md#tp-04o1) |
| 08 准入、限流与公平 · 02，服务联调需 05 | [`--policy-only` 第 461 行](../../test/distributed/launch_qwen35_process.sh#L461)、[`--kv-admission-only` 第 477 行](../../test/distributed/launch_qwen35_process.sh#L477)、[`--round-budget-only` 第 457 行](../../test/distributed/launch_qwen35_process.sh#L457)、[`--deadline-only` 第 589 行](../../test/distributed/launch_qwen35_process.sh#L589) 分开取主机与模拟证据。实际服务下逐步占满并发槽，让长短请求排队，释放容量。对照无优先级、授权与越权输入 | 默认 FCFS，每轮有限跳过遵循配置，默认检查上限 8。累计等待 5 秒取得保护候选资格。暂时不足的请求恢复推进，永久无法容纳的输入在排队前拒绝。核对优先级、入口过载及到期反馈。[TP-04L6](../../project/TODO.md#tp-04l6)、[TP-04L7b](../../project/TODO.md#tp-04l7b)、[TP-04L9a](../../project/TODO.md#tp-04l9a)、[TP-04L25](../../project/TODO.md#tp-04l25) |
| 09 普通采样与停止 · 04 | [`--device-sampling-only` 第 373 行](../../test/distributed/launch_qwen35_process.sh#L373) 用贪心和固定种子的随机请求，交替批次位置，启用重复惩罚、指定停止 Token、EOS 和长度上限。补跑主机 [`--sampling-penalty-only` 第 381 行](../../test/distributed/launch_qwen35_process.sh#L381) | 核实同一分数行的选择、随机状态与请求归属。逐请求检查输出和停止位置，终态唯一，结束后复用采样槽无旧状态。[TP-04Ob7](../../project/TODO.md#tp-04ob7)、[TP-04AA3](../../project/TODO.md#tp-04aa3) |
| 10 取消与失效结果 · 05、07 | 在真实服务提交并发请求，分别取消排队及执行中的请求，模拟客户端断连和到期，保留一条正常请求。[`--ahead-late-only` 第 417 行](../../test/distributed/launch_qwen35_process.sh#L417) 查迟到结果，[`--http-cancellation-only` 第 489 行](../../test/distributed/launch_qwen35_process.sh#L489)、[`--http-admission-only` 第 485 行](../../test/distributed/launch_qwen35_process.sh#L485) 只补协议证据 | 用提交标识或请求 UUID 核实目标。重复取消、已结束及未知目标按约定反馈，不串请求、不重复归还。失效结果不写入新一代，同批其他请求正常完成。[M3-CANCEL](../../project/TODO.md#m3-cancel)、[TP-04S5](../../project/TODO.md#tp-04s5) |

08 的 [KV 准入检查 run_kv_admission.py:91](../../test/distributed/run_kv_admission.py#L91)除主机与模拟模式外，可用 `--kv-admission-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH"` 验证真实 TP1 服务。使用已有诊断入口将本次物理池限制为 17 页，正式分词后提交需要 18 页的输入，校验入队前 HTTP 400、实际页数与缩短建议，随后在同一会话提交短请求。该限制仅在本用例内生效。

<a id="m3-4"></a>

### M3.4 多卡并行推理

| 组号与前置 | 配置和操作 | 必须看到的结果及待办 |
| --- | --- | --- |
| 11 普通 TP · 04，混批需 07 | [`--tp-generate-only` 第 32 行](../../test/distributed/launch_qwen35_process.sh#L32) 按可见卡指定 `--devices 0,1,2,3`，比较 TP1、TP2、TP4 的短输入与分块输入，另用 `--resident` 验常驻。补 [`--tp-startup-capacity-only` 第 633 行](../../test/distributed/launch_qwen35_process.sh#L633)、[`--tp-window-only` 第 276 行](../../test/distributed/launch_qwen35_process.sh#L276)、[`--tp-cancel-only` 第 140 行](../../test/distributed/launch_qwen35_process.sh#L140) | 各卡分片覆盖有效词表，填充行无效，核对通信、每卡资源余额及 Rank 0 采样广播。输出与 TP1 对照，取消一行后其余可续算。分别记录一次性和常驻结果。[TP-01](../../project/TODO.md#tp-01)、[TP-04G](../../project/TODO.md#tp-04g)、[TP-04Gb](../../project/TODO.md#tp-04gb)、[TP-04Gd](../../project/TODO.md#tp-04gd)、[TP-04Ge](../../project/TODO.md#tp-04ge)、[TP-04Ob3](../../project/TODO.md#tp-04ob3) |
| 12 普通 DP · 相应单卡基线，TP2 需 11 | [`--qwen35-dp-native-only` 第 533 行](../../test/distributed/launch_qwen35_process.sh#L533) 跑稠密 DP2×TP1、DP2×TP2。[`--qwen35-moe-dp-only` 第 769 行](../../test/distributed/launch_qwen35_process.sh#L769) 跑自建 MoE DP2×TP1。并发提交可同批请求，观察副本选择及同副本混排 | 请求在正确副本完成，资源预算、缓存及取消相互隔离。组内词表和采样与对应 TP 基线一致。按支持范围验路由，不能据此确认专家组负载路由。[TP-04AHe](../../project/TODO.md#tp-04ahe)、[TP-04AHi](../../project/TODO.md#tp-04ahi) |
| 13 Attention DP/EP · 06 | TP=1，EP2、EP4，Eager，关闭 Graph 与 MTP。[`--expert-capacity-only` 第 749 行](../../test/distributed/launch_qwen35_process.sh#L749) 验主机容量协议，[`--expert-group-only` 第 753 行](../../test/distributed/launch_qwen35_process.sh#L753)、[`--expert-generation-only` 第 741 行](../../test/distributed/launch_qwen35_process.sh#L741) 和 [`--expert-native-only` 第 725 行](../../test/distributed/launch_qwen35_process.sh#L725) 验启动容量不足、失败重载、路由和并发 | 检查通信前的容量确认、实际专家参与、结果回到归属卡、逐卡页数和冷缓存输出。暖缓存与分层回载的设备证据留给 14、15，避免重复运行。[TP-04C4e10](../../project/TODO.md#tp-04c4e10)、[TP-04C4e19](../../project/TODO.md#tp-04c4e19)、[TP-04C4e22](../../project/TODO.md#tp-04c4e22)、[TP-04C4e30](../../project/TODO.md#tp-04c4e30) |

**追加 M3-X1，正式 MoE 文本推理。** 固定 Qwen/Qwen3.5-35B-A3B 的发布版本并核对 14 个权重分片。先用 C++ 加载器核对 EP4 的 256 个路由专家各归一张卡，再用 [Python 独立生成 qwen35_moe_hf_reference.py:58](../../test/distributed/qwen35_moe_hf_reference.py#L58) 在 CPU 上运行 Transformers 的 FP16 文本前向，传入同一模型目录和新建的输出目录作为 `--model`、`--output`。保留两条英文输入各 8 步的自由生成输出、配置和逐步分数。无需重复下载视觉或文本权重。

将 `WEAVEINFER_M3_REFERENCE` 指向上述输出目录，后台运行 [Python 设备验收 run_qwen35_moe_checkpoint.py:18](../../test/distributed/run_qwen35_moe_checkpoint.py#L18)，参数为 `--build`、`--model`、`--architecture` 和本次独立的 `--output`。正式 C++ 进程、CUDA FP16、TP1、Attention DP4/EP4、Eager，关闭前缀缓存和 MTP。两条输入交替轮询四卡，按 UUID 和实际归属卡复核每一步采样，四个请求各自通过三级生成比对，流式输出与回执一致，关停回收成功才通过。范围限文本生成。

<a id="m3-5"></a>

### M3.5 缓存与资源管理

| 组号与前置 | 配置和操作 | 必须看到的结果及待办 |
| --- | --- | --- |
| 14 设备前缀 · 04，按需 11、13 | 同一前缀加相同或不同尾段，比较关闭、冷、暖及淘汰后重访。[`--prefix-only` 第 12 行](../../test/distributed/launch_qwen35_process.sh#L12)、[`--tp-prefix-only` 第 24 行](../../test/distributed/launch_qwen35_process.sh#L24)、[`--tp-eviction-only` 第 20 行](../../test/distributed/launch_qwen35_process.sh#L20) 覆盖 TP1、TP2，复用 13 的 EP2、EP4 记录 | 命中完整 KV 页时不重复分配，卷积和递归快照对应同一前缀。普通 TP 取各卡实际可恢复位置的交集，专家组只恢复归属卡状态。验证实际跳算及输出。[TP-04H](../../project/TODO.md#tp-04h)、[TP-04Ic](../../project/TODO.md#tp-04ic)、[TP-04C4e25](../../project/TODO.md#tp-04c4e25) |
| 15 主机与磁盘回载 · 对应路径 14 | [`--host-prefix-only` 第 565 行](../../test/distributed/launch_qwen35_process.sh#L565)、[`--disk-prefix-only` 第 284 行](../../test/distributed/launch_qwen35_process.sh#L284) 跑稠密 TP2，[`--qwen35-moe-tier-only` 第 773 行](../../test/distributed/launch_qwen35_process.sh#L773) 跑单卡 MoE。复用 13 的 EP2 主机、EP4 临时磁盘记录。逐出设备副本后再访问，另查失效快照 | 必须有来源、位置和目标页预算证据。回载与冷算结果一致，缺失或不匹配时只用有效前缀或重算，临时页能归还。[TP-04L18b3](../../project/TODO.md#tp-04l18b3)、[TP-04L18b4](../../project/TODO.md#tp-04l18b4)、[TP-04B15x](../../project/TODO.md#tp-04b15x)、[TP-04C4e28](../../project/TODO.md#tp-04c4e28)、[TP-04C4e29](../../project/TODO.md#tp-04c4e29) |
| 16 压力、抢占与回收 · 07、11，回载需 15 | 先用 [`--release-stream-only` 第 48 行](../../test/distributed/launch_qwen35_process.sh#L48)、[`--tp-retry-batch-only` 第 581 行](../../test/distributed/launch_qwen35_process.sh#L581) 查主机交错回执。[`--tp-kv-pressure-only` 第 569 行](../../test/distributed/launch_qwen35_process.sh#L569) 压缩 TP2 可用页，观察 Prefill 缩块、尾页和跨页 Decode。[`--tier-reentry-only` 第 96 行](../../test/distributed/launch_qwen35_process.sh#L96) 逐次选择 TP2、TP4，触发真实抢占、重新入队和恢复 | 已引用页不被淘汰，旧代或重复回执不增加可用页。归还确认前不复用，独立请求继续，重入后前缀及尾段正确、无重复输出。[TP-04L19a4](../../project/TODO.md#tp-04l19a4)、[TP-04L21l4](../../project/TODO.md#tp-04l21l4)、[TP-04W2e](../../project/TODO.md#tp-04w2e)、[TP-04X1c](../../project/TODO.md#tp-04x1c)、[TP-04X1e](../../project/TODO.md#tp-04x1e) |
| 17 长上下文与边界 · 对应基础生成，重访需 14 | 核对加载协商值。稠密 TP1、TP2、TP4 和 MoE 单卡、EP2、EP4 分开验。支持时用 8192 Token 分四块再续算，按实际位置上限测界内、恰好到界和越界，长前缀重访复测无缓存、强制重算、最长前缀和动态回载四条路径 | 按实际占用和上下文策略处理，不能沿用固定 2048 截断。检查各轮起点、最终生成、越界反馈和缓存回收。旧模型按 23 的能力单记。[EP-14B](../../project/TODO.md#ep-14)、[EP-14C](../../project/TODO.md#ep-14)、[EP-14D](../../project/TODO.md#ep-14)、[KV-19G17](../../project/TODO.md#kv-19g17) |

<a id="m3-6"></a>

### M3.6 CUDA Graph 与 MTP

| 组号与前置 | 配置和操作 | 必须看到的结果及待办 |
| --- | --- | --- |
| 18 图回放与回退 · 04、07，分支需 06 或 11 | [`--qwen35-graph-only` 第 172 行](../../test/distributed/launch_qwen35_process.sh#L172)、[`--qwen35-tp-graph-padding-only` 第 200 行](../../test/distributed/launch_qwen35_process.sh#L200)、[`--qwen35-tp-graph-fallback-only` 第 180 行](../../test/distributed/launch_qwen35_process.sh#L180)、[`--qwen35-moe-graph-only` 第 781 行](../../test/distributed/launch_qwen35_process.sh#L781)。对照 Eager，改变批次行数和请求顺序，覆盖精确匹配、向上填充、关闭填充、无共同规格 | 有实际捕获和回放记录。填充不修改真实行的三类缓存与采样状态。同 TP 组选择一致，不兼容时执行前整组回退，原有效行输出与对照一致。[TP-04AJ3](../../project/TODO.md#tp-04aj3)、[TP-04AK2](../../project/TODO.md#tp-04ak2)、[TP-04AL4](../../project/TODO.md#tp-04al4) |
| 19 贪心 MTP · 普通生成与 09，图路径需 18 | [`--mtp-process-only` 第 248 行](../../test/distributed/launch_qwen35_process.sh#L248)、[`--mtp-tp-only` 第 236 行](../../test/distributed/launch_qwen35_process.sh#L236)、[`--mtp-rounds-only` 第 260 行](../../test/distributed/launch_qwen35_process.sh#L260)、[`--mtp-cache-only` 第 240 行](../../test/distributed/launch_qwen35_process.sh#L240) 比较 MTP 开关、单请求及混批。[`--mtp-graph-only` 第 232 行](../../test/distributed/launch_qwen35_process.sh#L232)、[`--mtp-batch-graph-only` 第 224 行](../../test/distributed/launch_qwen35_process.sh#L224) 核对等长与变长验证，复用 06、18 的 MoE 单卡记录 | 真实发起预测与验证。核对连续接受前缀、拒绝处补充、全接受时额外 Token、逐个停止和预算不足时普通 Decode。每卡只保留已提交位置，回退后缓存与相同历史的普通生成对应。[TP-04AN6](../../project/TODO.md#tp-04an6)、[TP-04AO7](../../project/TODO.md#tp-04ao7)、[TP-04AP2](../../project/TODO.md#tp-04ap2)、[TP-04AQ5](../../project/TODO.md#tp-04aq5) |
| 20 随机 MTP · 09、对应普通生成与预测路径 | [`--logits-only` 第 357 行](../../test/distributed/launch_qwen35_process.sh#L357) 查已知分数和固定抽样。用含预测权重的对应模型跑 [`--mtp-random-only` 第 244 行](../../test/distributed/launch_qwen35_process.sh#L244)，稠密分别取 `--world 1`、`2`、`4`，MoE 仅单卡。用下述三类输入核对设备路径，另做分布试验 | 稠密单卡 3 例、稠密多卡共 6 例、MoE 单卡 3 例独立记录。验证实际预测与接受、拒绝后的残差补采样、位置、回收及无预算回退。[TP-04AN8b](../../project/TODO.md#tp-04an8b)、[TP-04AN8c](../../project/TODO.md#tp-04an8c)、[TP-04AN8d](../../project/TODO.md#tp-04an8d)。统计结论另记 [TP-04AN8](../../project/TODO.md#tp-04an8) |

**19 的回退复核。** 复用单卡缓存对照。启用进度记录时，C++ 在回退流完成后逐层比对所选快照与恢复结果，Python 按实际保留长度核对槽号和记录数量。漏报、错代、拷贝不符均失败。与普通 Decode 的同前缀张量另按 Prefill、全接受、回退和后续解码分类。保留数值 WARNING 和首次差异，生成按三级规则独立判定。未实际回退的用例只作对照。见 [TP-04AO7](../../project/TODO.md#tp-04ao7)。

**20 的两种证据。** [run_mtp_random.py:12](../../test/distributed/run_mtp_random.py#L12) 和 [run_mtp_random.py:21](../../test/distributed/run_mtp_random.py#L21) 使用 127 Token 输入，申请 3 步预测。全词表温度 1 和截断采样（温度 0.75、Top-K 20、Top-P 0.875、重复惩罚 1.125）分别生成 12 个 Token，另用 2 个输出位置验证回退。没有实际发生的分支应列为未覆盖。

**19 回退后的发布保护。** 4B 单卡执行 `--mtp-guard-only --model "$MODEL" --build "$BUILD" --architecture 70`。Python 从正式进程入口对照 127 Token 提示，检查真实拒绝后截断至 128、发布单页和继续生成。C++ 在负例中仅对跟踪模式下的单卡 Eager 回退注入部分复制中断，CUDA C++ 沿用原缓存拷贝。必须拒绝续算和快照发布，整组收尾。结合逐层普通 Decode 对照判定 [TP-04AO7](../../project/TODO.md#tp-04ao7)，保留所有数值 WARNING。

**20 稠密拒绝后续算补测。** 原输入未触发拒绝时，保留原三例。用 [`--mtp-rejection-only` 第 845 行](../../test/distributed/launch_qwen35_process.sh#L845) 加 `--build "$BUILD" --model "$MODEL" --architecture 70`，分别取 `--world 1`、`2`、`4`。[Python 用例 run_mtp_rejection.py:14](../../test/distributed/run_mtp_rejection.py#L14)用非重复的 127 个 Token、种子 0 和 32 个输出位置，复用全词表与截断参数。每例至少应发生一次拒绝且进入后续验证。[逐卡检查 run_mtp_rejection.py:31](../../test/distributed/run_mtp_rejection.py#L31)要求首个被拒的候选未提交，后续验证以补采样结果续算，生成步和缓存位置连续。三种拓扑分别见 [TP1](../../project/TODO.md#tp-04an8e)、[TP2](../../project/TODO.md#tp-04an8f)、[TP4](../../project/TODO.md#tp-04an8g)。

**追加 M3-X2，Qwen3.5-4B 全词表条件分布。** 后台运行 [Python 配对验收 run_mtp_full_distribution.py:19](../../test/distributed/run_mtp_full_distribution.py#L19)，使用与 M3-X1 相同的四个参数名，模型换为 4B。走 C++ 进程后端与 CUDA 采样，单卡 Eager，沿用第 20 组非重复输入 `(7919 × i + 71) % 32000`，i 取 0 到 126。普通采样和随机 MTP 各生成 3 个 Token，温度 1，Top-K 关闭，Top-P 为 1，无重复惩罚和 EOS 截断。用随机种子 20270101 抽取 4 组各 1024 个不重复的新请求种子，排除旧探索和合成样本。逐对确认首 Token 相同，按实际出现的首 Token 分层。取普通路径第二步的 248320 个 FP32 分数作为目标，用 FP64 归一化。沿用下方两项合并检验及接受、拒绝门槛，固定蒙特卡洛种子 7033，两项共用按层样本数生成的 9999 份模拟。统计量按非零频数求和后减总数，包含未命中词项的贡献。结论仅限该输入和位置。不得据此宣称其他位置或任意采样参数等价。

**20 条件分布验收（2026-12-30 用户确认）。** 用 `--mtp-distribution-only --build "$BUILD" --architecture 70` 在单卡合成 Qwen3.5 MoE 的 16 词表上，固定 127 Token 前缀、温度 1、全词表。排除探索试验的 1024 个种子，新取 4 组各 1024 个种子，两条路径逐种子配对。按相同首 Token 分层，比较第二个 Token 与普通生成该位置的目标概率。保存每组计数，合并四组后分别检验普通采样与随机 MTP。使用各层 Pearson 统计量之和，固定各层样本数，以目标概率模拟 9999 次，p = (1 + 模拟统计量不小于实测值的次数) / 10000。两项 p 均 ≥ 0.005 且实测覆盖接受和拒绝才通过。结论只限该场景未检出显著偏差，不能外推到其他模型、采样变换或所有输出位置。

<a id="m3-7"></a>

### M3.7 异常恢复与兼容性

| 组号与前置 | 配置和操作 | 必须看到的结果及待办 |
| --- | --- | --- |
| 21 Worker 故障与慢卡 · 对应拓扑健康基线 | [`--worker-recovery-only` 第 529 行](../../test/distributed/launch_qwen35_process.sh#L529)、[`--inflight-recovery-only` 第 521 行](../../test/distributed/launch_qwen35_process.sh#L521) 覆盖空闲、Prefill、Decode 的组内故障。[`--tp-reply-pressure-only` 第 272 行](../../test/distributed/launch_qwen35_process.sh#L272) 让单条连接受压，区分根卡与其他卡。只注入本轮独占进程，先核对 PID、会话和所属设备 | 其余独立工作继续。旧组停止访问并隔离，等待中的请求按归属保留，未对外输出且满足重算条件的 Prefill 安全恢复，Decode 明确中断。新组重新报告容量并完成新请求。连接受压、进程退出、NCCL 或 CUDA 故障各按实际注入范围记录。[TP-04AR1](../../project/TODO.md#tp-04ar1)、[TP-04AS2](../../project/TODO.md#tp-04as2)、[TP-04AS3](../../project/TODO.md#tp-04as3)、[TP-04S8](../../project/TODO.md#tp-04s8)、[TP-04S9](../../project/TODO.md#tp-04s9) |
| 22 协调进程重建 · 05，DP 需 12 | [`--session-rebuild-only` 第 597 行](../../test/distributed/launch_qwen35_process.sh#L597) 查主机，[`--dp-recovery-only` 第 505 行](../../test/distributed/launch_qwen35_process.sh#L505)、[`--recovery-failure-only` 第 525 行](../../test/distributed/launch_qwen35_process.sh#L525) 查模拟反馈。用 [`--coordinator-recovery-only` 第 833 行](../../test/distributed/launch_qwen35_process.sh#L833) 开独占 HTTP 服务。默认覆盖 TP1 的单副本与 DP2。另加 `--world 2` 验排队与 Prefill 中断，`--world 4` 验 TP4 的单副本。覆盖协调进程退出、发送中断和重建限额耗尽 | 已提交或提交情况不明的请求报错且不重发。旧组退出后重新就绪才能接收新请求，未受影响副本可用。限额耗尽后安全停止相关服务，无孤儿进程。[TP-04AT2](../../project/TODO.md#tp-04at2)、[TP-04AT3b](../../project/TODO.md#tp-04at3b)、[TP-04AT7](../../project/TODO.md#tp-04at7) |
| 23 兼容路径 · 02、03 与对应权重 | [`--qwen3-batch-only` 第 469 行](../../test/distributed/launch_qwen35_process.sh#L469)、[`--qwen2-moe-batch-only` 第 465 行](../../test/distributed/launch_qwen35_process.sh#L465) 分别验 TP1、TP2 的原入口和显式常驻组批，检查跨页混排及后续复用。另按下文跑 Qwen2 MoE 历史版本对照 | 各模型独立加载，原入口兼容，生成和终态有对照。小型权重、真实模型和不同后端的覆盖分别列出。[TP-04B18c](../../project/TODO.md#tp-04b18c)、[TP-04B18d](../../project/TODO.md#tp-04b18d)、[TP-04B19](../../project/TODO.md#tp-04b19)、[TP-04B19f](../../project/TODO.md#tp-04b19f)、[TP-04B19g](../../project/TODO.md#tp-04b19g) |

**21 在途恢复补测。** 在独占会话中运行 `--inflight-recovery-only --build "$BUILD" --model "$MODEL" --architecture 70`。TP1、TP2 各保留 1025 Token 分块重算和流式 Decode 中断，另各加 8192 Token 长输入。分块大小与单轮预算均取 4096，关闭前缀缓存。按 [run_inflight_recovery.py:127](../../test/distributed/run_inflight_recovery.py#L127)核实故障前只确认第一块。新代应从零重算，核对完整输出、后续独立提交及进程组回收。详见 [TP-04AS2c](../../project/TODO.md#tp-04as2c)。模拟结果单独记录。

**21 同组请求中断。** 在独占设备上使用 [`--mixed-recovery-only` 第 849 行](../../test/distributed/launch_qwen35_process.sh#L849) 加 `--build "$BUILD" --model "$MODEL" --architecture 70`。TP1、TP2 各用一个常驻 HTTP 会话。等流式请求已有文本、两请求均在 Decode 且进度不同后，仅终止该组末卡 Worker。核对流式前缀和唯一错误、非流式 503 无部分结果、原提交均未重放。核实新组独立请求与故障前对照、旧组退出及服务关闭。见 [TP-04AS3d](../../project/TODO.md#tp-04as3d)。

**21 主机与模拟。** 将 `HOSTBUILD` 指向第 02 组生成 `weaveinfer_tp_check` 的主机构建目录。用 `--worker-recovery-only --build "$HOSTBUILD"` 检查正常重算及[禁止重算条件](../../project/TODO.md#tp-04as2d)，用 `--recovery-failure-only --build "$HOSTBUILD"` 检查[装载期间取消和到期](../../project/TODO.md#tp-04as6b)。另用 `--worker-recovery-only --fixtures-only` 和 `--inflight-recovery-only --fixtures-only` 核对服务回执及同一请求重算时的旧组迟到结果。模拟会话不加载权重，不能替代实机故障注入。

**22 已入队与 Prefill 中断。** 独占两卡，后台运行 `--coordinator-recovery-only --world 2 --build "$BUILD" --model "$MODEL" --architecture 70`。Python 将并发运行名额设为 1，启用 C++ 进度记录，在长请求已完成部分 Prefill 且第二请求成功入队时中断本用例的协调进程。按 UUID 核对两份 503、无采样和无重发。重建后只允许新请求成功，再验证半帧中断、重建限额与关组。缺少任一入队或进度证据均失败。

**02、07、11、21 的[接口与通信补验](../../project/TODO.md#m3-contract-retest)。** 先在服务器分别构建对应检查器和 `weaveinfer_tp_worker`。以下选项分别经同一后台入口运行，沿用原场景编号。

- C++ 主机控制路径用 `--build "$HOSTBUILD"`。按需选择 `--worker-io-only`、`--group-replies-only`、`--tp-window-only`、`--query-release-only`、`--release-progress-only`、`--control-retry-only`。核实半帧与跨轮倒序、已确认连接不重发、进行中与最终回执的区别，以及总时限从首次发送开始。另用 `--index-only` 和 `--peer-only` 检查抢占释放与批次位置边界。协议范围和实际服务容量分别校验。
- 稠密 4B 使用第 04 组设备参数。单卡运行 `--input-rejection-only`、`--decode-rejection-only`、`--history-rejection-only`，核对被拒绝行与其他行的实际续算。两卡运行 `--begin-rejection-only`、`--model-lifetime-only`、`--forward-completion-only`、`--cache-release-only`。四卡运行 `--model-group-only --devices 0,1,2,3`、`--tp-window-only`、`--communicator-startup-only` 和 `--startup-weights-only`，检查从启动到逐卡释放的进程身份。MoE 单层全注意力与线性注意力分别用 `--qwen35-moe-attention-only` 和 `--qwen35-moe-linear-only`，不传模型路径。
- `--model-group-only` 的设备检查在同一次加载中追加一步 Decode 与 512 个 Prefill 位置，逐卡查进度、执行剩余位置后清理和卸载。显存专项仍用原分块大小。真实终止错误用 `--executor-terminal-only` 追加设备参数及 `--world 1`、`--world 2` 分别执行。C++ 使用独立 GPU 组触发代次冲突，Python 从原始会话、指令号和逐卡回收证据核对错误归属。单独区分立即失败和返回进行中后的延迟失败。见 [TP-04B10a](../../project/TODO.md#tp-04b10a)。
- 第 21、22 组设备无法核实的补测。`--rebuild-gate-only --model "$MODEL" --build "$BUILD" --architecture 70` 分别指定 `--world 2` 或 `--world 4`。Python 先核对 4B 实际输出与进程归属，用 pidfd 仅终止本例的 Worker 或协调器。临时 Bash 入口只对 0 号重建探针隐藏设备，执行真实 C++ Worker。要求 CUDA 查询失败、旧组退出已证实、未启动替代组、服务拒绝接单。此用例不覆盖 NCCL 故障或不可恢复的 CUDA 上下文。
- 同一入口还会独立实测回收超时，设备保持原样。两卡时仅为本例 C++ 协调器设置 `WEAVEINFER_TEST_SHORT_WORKER_REAP=1`，四卡时仅对本例 Python 监督任务持有的进程传入 1 毫秒清理期限。沿用原有信号、退出检查和错误上报，必须有真实超时及未确认退出的证据。要求旧组隔离、重建尝试为零、未启动探针或替代组，服务最终自行收齐退出状态。测试脚本若需补收则判失败。两个卡数依次运行，不与其他 GPU 测试共用设备。
- 第 23 组随机采样准入补测。按下条跨模型构建，在两卡上分别对稠密 4B TP2 和小型 MoE EP2 运行 `--sampling-gate-only`。Python 驱动仅对此进程组启用 `WEAVEINFER_EXECUTOR_LIFETIME_TRACE=1` 和 `WEAVEINFER_TEST_GREEDY_FIRST_LOAD=1`，C++ Worker 首次加载在根卡省去随机采样工作区。检查真实能力交集、拒绝前后逐卡指令序号、定向查询与贪心生成。原组卸载重载后，核实正温度 Top-1 恢复并对照 Token。仅验证受控的能力缺失，不代表自然显存耗尽。
- 第 23 组跨模型错误反馈。C++ 检查器 `weaveinfer_begin_rejection_check` 与 `weaveinfer_executor_failure_check` 通过正式进程组发起指令。Python 的 `--begin-rejection-only` 保留合成和主机检查，传模型时转到独立设备矩阵。按注册类型和卡数运行，核对启动错误、占满、重复及非法参数的范围和原请求续算。`--executor-terminal-only` 对每条路径分别覆盖五种代次冲突，核实序号、归还首发、整组回收及停止接单。仅终止序号检查器将自动心跳间隔与单例 300 秒期限对齐，避免加载期间插入探测指令。
- 第 23 组初始化时间线。服务器在独立结果目录运行 [Python 检查](../../test/distributed/run_begin_timeline.py)，配置 `NSYS`、`--build`、`--model`、`--world`、`--architecture`、`--output`。C++ 观测 Worker 仅为初始化、回调完成和首批提交增加 NVTX 标记，复用正式执行器和原 CUDA 计算。按进程身份对照 Nsight Systems 的 CUDA Runtime 和 GPU 内核活动。初始化不应提前前向或采样，要求后续有真实计算作为对照，缺卡、缺时间线或进度不符均失败。单卡 Qwen3.5 稠密及 MoE 另查部分命中与清空重算。
- 第 23 组请求边界补测。双卡运行 [解码](../../test/distributed/run_qwen3_decode.py)和[前缀](../../test/distributed/run_qwen3_prefix_cache.py)的生成权重用例，分别核对首次分配后的页池边界和错误作用域。Qwen3-0.6B 双卡另加 `--check-order`。冷、热和重载首批均须拒绝提前解码、代次不符及重复首批，借用活动组不得干扰原请求。单列过期回复用例，仅允许交付先前已确认的首个 Token，失败组必须回收。该协议用例不替代真实设备故障验收。
- 第 23 组兼容入口补测。Qwen3-0.6B 的 [Python 常驻测试](../../test/distributed/run_qwen3_session.py)启用 `--prefix-cache --cuda-graph`。双卡先跑常规用例，另加 `--paged-sampling` 分别跑单、双卡，检查跨页采样、重复命中、图回放取消和流式续算。以 [Decode](../../test/distributed/run_qwen3_decode.py) 和[前缀测试](../../test/distributed/run_qwen3_prefix_cache.py)复核缓存续算与清理。[回载取消](../../test/distributed/run_hicache_cancel.py)需指定 `--build --model --output --nccl` 对应路径，双卡独占，先检查通信库摘要，再通过独立观测进程检查真实回载、取消和重入。保留各请求的接受等级及张量告警。
- 第 02、23 组卡间通信补测。以 `--worker-sum-only --world 4` 补测 Qwen3 和 Qwen3.5 稠密模型。对照各卡层内输入与输出，确认协调器没有转发层间张量，另与单卡相同输入的生成结果比较。详见[归约验收](../../project/TODO.md#tp-04q16)。
- 第 23 组跨模型补测。服务器构建 `weaveinfer_qwen35_group_check`、`weaveinfer_tp_worker`、`weaveinfer_tp_generate`，按第 04 组设备参数分别运行 `--model-contract-only --world 1`、`--world 2` 或稠密 4B 的 `--world 4`。跟踪实际工厂创建、批次、请求初始化与归还、卸载。Python 按卡和进程核对一轮加载只创建一个执行器，并发峰值 2，所有活跃请求结束后卸载。C++ 检查普通 TP 的加载、初始化、混排、定向查询、独立归还和卸载。显式打开混排帧记录，Python 独立解码各卡收到的帧头及两行请求，核对会话、序号、UUID、代次、范围和步号。Qwen3.5 稠密与小型 MoE 验证实际清理。兼容组批未启用前缀时，实际清理记 SKIP，另验在途请求下全组明确拒绝、资源不变及后续混排生成。仅传 `--build` 时另验七种主机清理应答，只有所有参与卡一致拒绝且资源未变时保留进程组。Python 在同一会话分别用流式与非流式接收幸存请求，实际取消同批另一条，逐卡检查加载、采样行、UUID、续算和收尾。执行器只记录已有采样行，不开启会拆开混排的逐请求分数诊断。
- 第 21 组延迟归还补测。C++ 检查器只在独立子进程内指定测试 UUID，将 Worker 首次取归还结果延至下一次轮询。必须在协调器收到对应卡的进行中通知后，从同一首发序号得到真实的资源代次冲突，旧组拒绝新提交且全部回收。该场景控制回执时序，不改变设备健康状态。
- 同一后台入口下，主机控制用 `--session-io-only` 检查空闲故障，`--qwen35-moe-generate-only`、`--qwen35-moe-ep-report-only` 用主机构建的 `weaveinfer_qwen35_moe_report_check` 验证加载与采样准入。逐池检查 `--kv-safe-only`、`--kv-reload-room-only` 使用 CUDA 构建目录下的检查程序，执行主机用例。
- V100 单卡 `--qwen35-moe-entry-only --build "$BUILD" --architecture 70` 使用自建小权重，分开对照普通前缀与 MTP 前缀。稠密 4B 用 `--lm-head-only --build "$BUILD" --model "$MODEL" --architecture 70`，核对 TP2、TP4 逐卡有效列、全局编号、逐请求采样步和广播结果。分片与根卡汇总逐列一致只证明数据传递正确。
- Python 保留原始标准输出，逐行核对结构化结果前仅跳过开头已知的设备初始化提示。重复、缺行、夹杂输出或身份错误仍须失败。CUDA C++ 实测区分实际延迟完成、立即完成及失败，不能用合成帧替代。

23 的 [launch_qwen2_moe_compat.sh:11](../../test/distributed/launch_qwen2_moe_compat.sh#L11) 另需基线与本轮两份已有 CUDA 产物，使用 `--baseline-build "$BASELINE_BUILD" --baseline-revision 246d9802 --build "$BUILD" --devices 0,1`。保留基线版本、相同输入和 [19 对结果，run_qwen2_moe_compat.py:237](../../test/distributed/run_qwen2_moe_compat.py#L237)。缺基线只阻塞这项对照，不改当前工作树。

<a id="m3-8"></a>

### M3.8 稳定性与性能

只在已通过相应正确性检查的组合上进行。以下时长和并发为首轮负载建议，先记录实测资源允许的范围。缩小负载时保留原目标与缺口，短时通过不能外推到更高并发或更长时间。

| 组号与前置 | 配置和操作 | 必须看到的结果及待办 |
| --- | --- | --- |
| 24 持续负载与资源回收 · 05、07、10，其他组合按需 | 从 TP1 开始，增加已通过的多卡配置。建议每个选定配置先跑 30 分钟，并发从 1 升至 4 或实际可用槽上限。交替长短请求、重复前缀和取消，周期性排空再补入 | 持续有有效输出，无挂起、异常退出、重复交付或串请求。排空后活动请求与独占引用归零，区分保留池、有效缓存和泄漏。按同负载下多次排空后的显存、主存、句柄及磁盘趋势判定。[M3-SOAK](../../project/TODO.md#m3-soak) |
| 25 端到端性能与专项对照 · 相应功能已通过 | 固定相同短、长输入及输出长度，选并发 1 和 4，比较正式服务的共同配置。分别做冷、暖缓存对照。另跑 [`--continuation-perf-only` 第 453 行](../../test/distributed/launch_qwen35_process.sh#L453)、[`--sampling-perf-only` 第 337 行](../../test/distributed/launch_qwen35_process.sh#L337) 与 [`--sampling-comparison-only` 第 332 行](../../test/distributed/launch_qwen35_process.sh#L332)。独立采集 [`--continuation-timeline-only` 第 449 行](../../test/distributed/launch_qwen35_process.sh#L449)，主机搜索上限用 [`--lookahead-perf-only` 第 745 行](../../test/distributed/launch_qwen35_process.sh#L745) | 每组预热后一致计时，至少 5 轮独立测量。分开记录服务、续算、采样和主机数据。队首搜索由 C++ 驱动常驻组，Python 校验两页空闲、仅剩一页、无空闲页三种负载。短请求确实越过受阻长请求后才能评估跳过收益。需有路径和原始样本证据。无预设性能目标时只验收测量是否完整，不宣称已达到加速目标。[M3-PERF](../../project/TODO.md#m3-perf)、[TP-04L28d4](../../project/TODO.md#tp-04l28d4)、[TP-04L28d5](../../project/TODO.md#tp-04l28d5)、[TP-04Oc9](../../project/TODO.md#tp-04oc9)、[TP-04L8c](../../project/TODO.md#tp-04l8c) |

- **服务指标。** 以客户端发出请求至首个非空生成 Token 为 TTFT。输出至少两个 Token 时，TPOT =（末 Token 时间 − 首 Token 时间）/（输出 Token 数 − 1）。一个流式片段含多个 Token 时按实际生成数计算，缺少必要时间信息时标为不可测。报告成功请求数、失败数、窗口时长、请求/秒和输出 Token/秒。冷暖、成功与中断分开统计。
- **专项边界。** 对照 TP1 常规续算、提前准备与提前提交。普通 TP 比较 CPU、各卡独立和 Rank 0 广播的固定负载，保留实际启用的后端。时间线只说明重叠情况，主机微基准只说明准入开销。诊断和初始化放在计时区外。
- **常驻会话内的 FCFS 对照。** 同一搜索上限入口追加设备参数 `--build "$BUILD" --model "$MODEL" --architecture 70`。C++ 通过正式进程组调度 4B 单卡 Eager，前缀缓存关闭，2 个并发名额、256 Token 预算、128 Token 分块、两页 KV、5 秒等待保护。依次提交 129 Token 长请求和 17 个 4 Token 短请求，各输出 2 个 Token。分别从空闲和两页被背景请求持有开始，每档预热 1 次再测 5 次。Python 核对原始生成、逐轮范围和准入顺序，独立统计前台入队至全部归还的吞吐、含请求初始化的提交前耗时、队首与全队等待。与同负载零档比较，不含 HTTP 开销，不将所有请求缺页视为短请求越过队首。见 [TP-04L8c3](../../project/TODO.md#tp-04l8c3)。
- **统计口径。** 保留原始样本、Median、P95、CV、实际执行路径和吞吐量。延迟加速比取对照耗时除以本项目耗时。共同配置与各自最佳配置分表，缺少可比基线时只报绝对值。

#### 复现实机服务测量

确认目标卡空闲，用 `nvidia-smi --query-gpu=index,uuid --format=csv,noheader` 取得完整 UUID。令 `GPU_UUIDS` 为本次独占的一张、两张或四张卡的 UUID 列表，逗号分隔，`WORLD` 为列表长度。按组分别执行下列后台入口，等上一个占用相同设备的任务退出并核对报告后再启动下一个。性能测量独占测试设备，避免与压力测试并发。

```bash
# 24 持续负载
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" bash test/distributed/launch_qwen35_process.sh \
  --service-soak-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH" --world "$WORLD"

# 25 冷暖测量
CUDA_VISIBLE_DEVICES="$GPU_UUIDS" bash test/distributed/launch_qwen35_process.sh \
  --service-perf-only --build "$BUILD" --model "$MODEL" --architecture "$ARCH" --world "$WORLD"
```

- [长稳入口 run_service_soak.py:112](../../test/distributed/run_service_soak.py#L112)由 Python 驱动正式 HTTP 服务，按 1、2、4 并发循环，每周期取消一个流。每批排空检查活动请求与 KV 使用，约每 30 秒记录服务进程、协调器和各 Worker 的主存、句柄、设备占用和磁盘余量。结束后按提交标识核对 HTTP、流式输出和原生回执。脚本通过后还须复核排空点趋势，区分负载驱动保存的请求索引、服务历史、常驻池和持续增长的分配。
- [性能入口 run_service_perf.py:121](../../test/distributed/run_service_perf.py#L121)按短、长输入和 1、4 并发配对冷暖请求，输出 16 Token，每对预热一次、正式测量五次。测量指定快照间隔 256 Token，按设备回执逐请求确认恢复量。Python 关闭原生会话与 HTTP 的逐请求落盘，保留取消、交付、终态检查，在计时窗口外整理原始流式片段和 Token。HTTP 入口默认仍写请求记录。
- 两组沿用 C++ 进程协调、GPU Worker、CUDA C++ 前向和采样。单卡 CUDA 设备负责销毁自身创建的算子，分派表与多卡包装器仅借用。复验时对比相同负载排空后的各个 Worker 主存，单独检查句柄和显存。

## 三、主流程通过后核对专项覆盖

下表用于补齐当前支持组合仍缺的独立验收证据。每项随所属组报告，不额外累计场景组。主流程尚未打通时，只有定位具体失败所需的专项才提前执行。

| 归属组 | 核对内容与现有入口 |
| --- | --- |
| 02、05、10 | 通信和请求生命周期。[`--session-json-only` 第 593 行](../../test/distributed/launch_qwen35_process.sh#L593) 查服务消息，[`--session-io-only` 第 601 行](../../test/distributed/launch_qwen35_process.sh#L601)、[`--worker-io-only` 第 605 行](../../test/distributed/launch_qwen35_process.sh#L605) 查分段收发、交错回执、断连和退出，[`--model-lifetime-only` 第 84 行](../../test/distributed/launch_qwen35_process.sh#L84) 查同一进程卸载与重载。 |
| 04、08、11 | 启动显存与调度容量。[`--warmup-only` 第 617 行](../../test/distributed/launch_qwen35_process.sh#L617)、[`--peak-only` 第 613 行](../../test/distributed/launch_qwen35_process.sh#L613)、[`--adjust-only` 第 609 行](../../test/distributed/launch_qwen35_process.sh#L609) 比较自动和手动配置、最大分块、峰值余量和重试。[`--memory-only` 第 649 行](../../test/distributed/launch_qwen35_process.sh#L649)、[`--tp-budget-only` 第 645 行](../../test/distributed/launch_qwen35_process.sh#L645) 核对物理池、活动状态和实际逐卡预算。 |
| 04、06、11、13 | 加载、权重与计算。[`--weights-only` 第 817 行](../../test/distributed/launch_qwen35_process.sh#L817)、[`--partition-only` 第 681 行](../../test/distributed/launch_qwen35_process.sh#L681)、[`--worker-sum-only` 第 705 行](../../test/distributed/launch_qwen35_process.sh#L705) 核对切片、层内归约与输出。MoE 用 [`--qwen35-moe-shards-only` 第 813 行](../../test/distributed/launch_qwen35_process.sh#L813)、[`--qwen35-moe-forward-only` 第 793 行](../../test/distributed/launch_qwen35_process.sh#L793) 和 [`--qwen35-moe-ep-executor-only` 第 757 行](../../test/distributed/launch_qwen35_process.sh#L757) 分开核对权重、状态和多轮交付。张量用专属数值标准，生成另判。 |
| 14、16 | 资源隔离。[`--tp-retry-only` 第 16 行](../../test/distributed/launch_qwen35_process.sh#L16) 验单卡恢复失败后的回滚和重新协商，[`--tp-preemption-only` 第 541 行](../../test/distributed/launch_qwen35_process.sh#L541) 验主机抢占名单，[`--page-ownership-only` 第 88 行](../../test/distributed/launch_qwen35_process.sh#L88)、[`--kv-release-only` 第 136 行](../../test/distributed/launch_qwen35_process.sh#L136) 跟踪引用、迟到回执和安全归还。 |
| 19、20 | 预测权重和验证行。[`--mtp-weights-only` 第 268 行](../../test/distributed/launch_qwen35_process.sh#L268)、[`--mtp-scores-only` 第 256 行](../../test/distributed/launch_qwen35_process.sh#L256)、[`--mtp-budget-only` 第 264 行](../../test/distributed/launch_qwen35_process.sh#L264) 核对权重、投影顺序、调度扣账、回退和恢复。 |
| 21、22 | 故障期间的通信边界。[`--batch-peer-only` 第 156 行](../../test/distributed/launch_qwen35_process.sh#L156)、[`--communicator-shutdown-only` 第 709 行](../../test/distributed/launch_qwen35_process.sh#L709) 核对部分响应后断连、未发任务撤销及在途规约结束前的资源保护。 |

## 四、现场保护与收尾

1. **按实际磁盘安排整轮。** 服务器标称 150 GB 只作选机参考。先按挂载点合并预估代码、构建及基线产物、权重、临时目录、缓存、日志和报告的同时在盘峰值。模型按需分批使用，避免重复副本。每组启动前复核可用空间、配额和剩余文件数，空间不足不启动。运行时默认每 30 秒采集，记录起始、最低和结束值。沿用[服务器磁盘空间保护](../../AGENTS.md#服务器磁盘空间保护)，15、10、5 GiB 为约 80 GB 环境候选线，按实测写入峰值和收尾空间登记本轮阈值。
2. **后台运行并留证。** 每次启动记录 UTC 时间、环境、版本、完整脱敏命令、PID 或会话、标准输出、标准错误、退出码与汇总。统一保存在 `test/distributed/results/YYYYMMDDTHHMMSSZ_<阶段>_<8位随机十六进制ID>/`。按[结果输出规则](../../AGENTS.md#结果输出)保留 Markdown、CSV、JSON 和表格 XLSX。后台启动只记执行中。核对原始结果、逐例判定、汇总和退出码，有 FAIL 时必须非零，报告不全不能判通过。
3. **限时定位。** 按[问题定位与暂挂](../../AGENTS.md#问题定位与暂挂)处理。每个问题累计 30 分钟、连续两轮无进展或同一方案失败两次，任一达到就保存最小现场并转入独立路径。越界、误释放、数据污染或磁盘危险立即停止受影响路径。全局阻塞先报告，保留已尝试方向和恢复条件。修复后 Review，复验原始失败用例和受影响范围。
4. **先交接再清理。** 在原验收项登记运行 ID、可复现配置、结论、未覆盖范围及问题编号，更新进度表和下一步。两端各只保留最近 5 条普通结果，按[保留规则](../../AGENTS.md#可复现性)额外保护每个暂挂问题的一份最小现场和所有未确认结束的任务。清理后保留文字摘要，注明原始记录已轮换。原始日志、张量、模型和报告不入 Git，默认不回传。
5. **最终交付。** 按八阶段列出已通过的模型、拓扑和执行模式，以及失败、暂挂、受阻、未测范围与复验条件。列出编译记录、准确性等级、稳定性窗口、性能基线和磁盘最低余量。即使全部 25 组都已有首次判定，仍须核对全部独立验收项，不能据此自动切换默认入口。
6. <a id="m3-instance-closeout"></a>**整轮交付后自动销毁 Vast.ai 实例。** 2026-12-30 用户已授权本轮持续任务在全部测试收尾后自动销毁实例 `68911998`，并解除原目标中仅涉及该实例的保留限制。销毁会永久删除实例本地数据。授权仅限本轮、该编号、一次操作。单组结束、目标暂停或恢复、测试异常退出、GPU 空闲或 SSH 断开均不触发销毁。

   由同一持续任务在原八项专项和[四项追加测试](../../project/TODO.md#m3-extended)逐项收尾后执行，不另设定时销毁。核对已执行项的退出码和报告，未验收项列明原因和复验条件，仍有本机可执行的复测时继续测试。完成最终报告、核对 `origin/sk` 的提交、在实例外保存并验证必要报告和暂挂现场后，最后检查没有在途或排队任务。任一条件不满足时保留实例并说明原因。

   确认授权仍有效、持续任务处于执行中且实例外无已提交或结果待核实的销毁记录。先在实例外登记本次操作与时间，再在目标实例中将 `M3_DESTROY_INSTANCE_ID` 显式设为用户授权编号，禁止从当前环境推导。用 [Vast.ai CLI](https://docs.vast.ai/guides/instances/docker-environment) 核对编号并仅发送一次销毁请求。

   ```bash
   test "${M3_DESTROY_INSTANCE_ID:-}" = '68911998' &&
     test "${CONTAINER_ID:-}" = "$M3_DESTROY_INSTANCE_ID" &&
     vastai destroy instance "$M3_DESTROY_INSTANCE_ID"
   ```

   在实例外记录目标编号、请求时间与返回结果，从 Vast.ai 控制台或 API 核对销毁状态。结果不明时报告“销毁待核实”，只查询状态，不重复发出销毁请求。仅凭 SSH 断开不能判定销毁成功。
