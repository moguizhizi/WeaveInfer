# 普通 DP 框架

普通进程 DP 通过多个完整模型副本并行处理请求。下图以 **DP=4、TP=1** 为例：
四个副本共享请求入口与 Python 路由，每个副本使用一张 GPU，独立持有原生协调器、
完整模型权重和 KV。副本创建见
[process_dp.py:156](../../tools/weaveinfer/process_dp.py#L156)。

## 框架图

![普通 DP 四个完整模型副本的分层框架](images/ordinary_dp_framework_20261129.png)

[查看原图](images/ordinary_dp_framework_20261129.png) ·
[图像生成记录](images/ordinary_dp_framework_20261129.prompts.json)

图中灰色实线表示请求与执行控制，绿色箭头表示输出 Token 和完成状态，
灰色虚线表示原生 KV 占用反馈。四个副本分别推进自己的请求。

## 分层职责

| 层级 | 职责 | 实现语言及调用边界 | 代码依据 |
| --- | --- | --- | --- |
| 入口与配置 | 选择进程后端、规划副本与 GPU 分配 | Python；模型工厂创建副本池 | [util.py:691](../../tools/weaveinfer/util.py#L691)、[parallel_config.py:264](../../tools/weaveinfer/parallel_config.py#L264) |
| 文本准备与解码 | 按分词器实例保护模板、增量和最终解码 | Python 在首次启动与副本重建时为相同实例复用锁。HTTP 共用模型分词器时沿用该锁，独立分词器可并行工作。等待生成和消费流时释放锁 | [process_dp.py:166](../../tools/weaveinfer/process_dp.py#L166)、[process_tp.py:474](../../tools/weaveinfer/process_tp.py#L474)、[qwen3_process_server.py:253](../../tools/weaveinfer/qwen3_process_server.py#L253) |
| 路由与队列 | 选择副本、固定请求归属、维护副本 FIFO 与执行位 | Python；在同一调度锁内登记预约 | [process_dp.py:562](../../tools/weaveinfer/process_dp.py#L562)、[process_dp.py:669](../../tools/weaveinfer/process_dp.py#L669) |
| 副本监督 | 监视协调器退出和连接挂断，隔离故障并核实进程组回收 | Python 服务线程只观察连接事件，正式应答仍由会话读取 | [process_dp.py:470](../../tools/weaveinfer/process_dp.py#L470) |
| 会话适配 | 启动独立原生协调器，传递请求及取消信号 | Python；通过 Unix socket 与 C++ 协调器通信 | [qwen3_process_session.py:236](../../tools/weaveinfer/qwen3_process_session.py#L236) |
| 原生控制 | 管理 worker 进程组，执行 Prefill、采样、Decode 和请求结束 | C++；将前向工作提交给 GPU worker | [process_group.cpp:829](../../src/distributed/process_group.cpp#L829)、[qwen3_generation.cpp:80](../../src/distributed/qwen3_generation.cpp#L80) |
| GPU 计算 | 执行模型层计算并使用本副本 KV | CUDA C++；由原生执行器管理计算与同步 | [qwen3_layer.h:85](../../include/distributed/qwen3_layer.h#L85)、[qwen3_layer.h:89](../../include/distributed/qwen3_layer.h#L89) |
| 负载反馈 | 校验原生 worker 的 KV 页统计，更新路由负载快照 | Python；使用原生统计，不以请求长度代替页占用 | [tp_load.py:8](../../tools/weaveinfer/tp_load.py#L8)、[process_dp.py:537](../../tools/weaveinfer/process_dp.py#L537) |

当前 Python 层承担服务侧副本管理、预约和会话适配，便于复用正式文本、HTTP 与流式入口；
模型前向、采样及生成循环由原生执行链完成。两层通过会话协议衔接。

## Qwen3.5 稠密副本

显式选择进程后端。以 --tp-backend process --dp 2 --tp 2 为例，在四张可见卡上分别选择逻辑设备 0、1 和 2、3。每个协调器都把自己的两张卡编号为组内 Rank 0、1，沿用同一套 TP 权重加载和批次执行路径。每个组分别上报上下文、调度预算和缓存容量。首轮适用未量化 FP16 Eager，暂不支持权重卸载。

[Python 入口与会话](../tp/IMPLEMENTATION_PLAN.md#dense-dp)支持默认负载路由和轮询。副本内可启用前缀缓存。跨副本按前缀选择需要原生前缀目录，稠密入口尚未提供，显式选择该策略会在启动前报错。首次启动快照保留原始进程身份，重建事件另存，实时状态使用新进程组。

稠密副本的[加载与生成检查](../tp/IMPLEMENTATION_PLAN.md#dense-dp-native)分开执行。C++ 协调器按需输出各卡词表区间和组批回执。Python 入口为各副本的每次启动分配独立诊断目录，检查器按请求匹配组内 Rank 0 保存的采样结果。

## 路由与请求生命周期

普通进程 DP 支持三种路由策略，默认使用 `load`，默认值见
[parallel_config.py:51](../../tools/weaveinfer/parallel_config.py#L51)。

| 策略 | 副本选择方式 |
| --- | --- |
| `round_robin` | 按轮转顺序选择副本 |
| `prefix` | 按 Token 前缀可复用长度选择副本；要求启用前缀缓存 |
| `load` | 按等待数、运行数和原生 KV 使用率计算分数，选择分数最低的副本 |

策略选择见 [process_dp.py:562](../../tools/weaveinfer/process_dp.py#L562)，
前缀缓存配置约束见 [parallel_config.py:145](../../tools/weaveinfer/parallel_config.py#L145)。

轮转和前缀策略优先在没有活动请求、也没有未执行预约的副本中选择。全部繁忙时按各自策略选定副本排队。负载策略始终比较全部可用副本的分数。

三种策略都跳过已隔离或工作进程组不可用的副本。Python 副本池每次从本轮首个可选副本的下一个编号开始下一轮扫描。负载或前缀分数决定胜出者，同分时取扫描顺序靠前的副本。例如普通 DP4 的副本 1 失联，其他三个副本空闲且同分，从 0 开始依次选中 0、2、3、0、2、3。

[Python 副本池](../../tools/weaveinfer/process_dp.py#L589)在选卡前固定[本次提交的 UUID](../tp/IMPLEMENTATION_PLAN.md#dp-identity)。入口已有标识时沿用，直接调用时由副本池生成。调度日志保留该标识供比对，并发会话据此向 C++ 协调器传递同一提交的生成及取消指令。

选定副本后在 Python 层登记预约。同一副本的预约按 FIFO 交接。兼容协议等待前一请求归还执行位。
[稠密常驻副本](../tp/IMPLEMENTATION_PLAN.md#dense-dp-batch)允许多个请求同时在途，每个副本的 C++ 调度器负责实际准入、组批和每轮预算。
负载中的运行数统计已交接且尚未收尾的请求，可能包含在原生侧等待调度的请求。副本清理或重建必须等该组所有执行记录归还。
相关逻辑见 [process_dp.py:589](../../tools/weaveinfer/process_dp.py#L589)、
[process_dp.py:669](../../tools/weaveinfer/process_dp.py#L669)。

[协调器失联](../tp/IMPLEMENTATION_PLAN.md#dp-isolation)时，三种策略都剔除失联副本。仅对[确认未提交的预约](../tp/IMPLEMENTATION_PLAN.md#dp-presubmit)改派，包括已取得执行位、会话在登记生成帧前确认隔离的请求。改派时保留原 UUID、取消关系与时限，调度记录保存原副本编号。已交付执行且结果不明的请求报告中断。健康检查通过 `replica_faults` 区分失联、完成回收与回收失败。无健康副本时拒绝新请求。

常驻 Qwen3.5 稠密模型可在协调进程存活时[重建 Worker 组](../tp/IMPLEMENTATION_PLAN.md#worker-recovery-service)并[按请求进度交接](../tp/IMPLEMENTATION_PLAN.md#worker-request-handoff)。同时指定 `--worker-restart-limit` 和 `--worker-restart-interval-ms` 才启用。Python 在故障期间停止向该组派发，其他副本继续服务。仅在新组身份和容量核验通过后恢复路由。若[重建最终失败](../tp/IMPLEMENTATION_PLAN.md#worker-final-failure)，已提交的请求按原 UUID 取得错误及副本信息，不转交其他副本。原生协调器退出或会话失败后，再按下面的副本策略处理。

普通进程 DP 与单副本 HTTP 服务支持[有限次重建](../tp/IMPLEMENTATION_PLAN.md#dp-recovery)。同时指定 `--dp-restart-limit` 和 `--dp-restart-interval-ms` 启用。前者是每个副本在本次服务期间可尝试重建的总次数，须为正整数。后者从旧组回收确认后计时，单位为毫秒，允许为零。未指定时维持故障隔离，单独配置一项会报错。重建不会重置已消耗的次数。单副本仅在进程后端的 `serve`、`server` 或独立 HTTP 命令中启用。单副本不需要指定路由策略，独立命令的 `--devices 1` 仍指逻辑卡 1。Qwen3.5 MoE 的 [Attention TP=1、DP=EP2/EP4](../tp/IMPLEMENTATION_PLAN.md#expert-coordinator-recovery) 在单副本 HTTP 服务中也支持整组重建。原组退出后复查全部设备，沿用原顺序和组内路由策略。该配置不适用于 Qwen2 MoE 联合轮次。

协调进程退出后，Python 先核实旧组及已登记的 Worker 都已退出，再用原设备映射启动临时 C++ Worker，通过 CUDA Runtime 核对设备身份和显存读写。检查阶段使用原启动超时，失败则该副本保持隔离，不消耗新协调进程启动次数。其他副本可以继续服务。

重建中的副本不参与路由。若全部副本都在恢复，已接收且未交付的请求可在原时限内等待，仍可取消。新请求收到 503。首次恢复的健康副本可以立即处理请求。各次尝试在本次输出目录的 `recovery-<副本编号>-<尝试序号>.json` 记录旧组回收、新进程身份、接单结果及失败清理情况。

`load` 使用以下评分：

```text
分数 = 等待数 + 运行数 + 6 × 等待数 × max(0, KV 使用率 − 0.5)
```

KV 使用率取副本内各 Worker 的最大占用比例。兼容协议读取原生页池统计。
图示 TP=1 时，每副本对应一个 GPU worker。计算与校验见
[process_dp.py:537](../../tools/weaveinfer/process_dp.py#L537)、
[tp_load.py:8](../../tools/weaveinfer/tp_load.py#L8)。

Qwen3.5 稠密常驻会话的[负载反馈](../tp/IMPLEMENTATION_PLAN.md#resident-load)使用版本 2。C++ 协调器按已确认的各请求进度逐个向上取整，去掉重复引用的共享页。Python 会话按接收时刻更新负载。一个请求结束时仍可能有其他请求占页。这里的剩余页包括未引用的可回收页，只参与路由评分，不能直接用于准入。

## 文件与版本

本目录包含说明、PNG 框架图及内置图像生成工具的提示记录：

```text
docs/dp/
├── README.md
└── images/
    ├── ordinary_dp_framework_20261129.png
    └── ordinary_dp_framework_20261129.prompts.json
```

图文依据 2026-11-29 当前工作区静态代码整理，行号对应该次快照。
图示表达架构和职责边界，不代表编译或 GPU 测试验收结果。
