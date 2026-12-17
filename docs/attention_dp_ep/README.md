# Attention DP/EP 架构图

Attention 按请求分工，MoE 按专家分工，两者使用同一组 GPU。
这组三张图按“整体分工 → 单层计算 → 调度与资源管理”的顺序阅读。

图中以 Qwen1.5-MoE-A2.7B-Chat、四张 V100、Attention DP=4、EP=4、TP=1 为例：
总共使用四张卡，每张卡独立处理自己的请求，同时为整组请求计算自己持有的专家。
本文说明常规完整推理路径；Prefill/Decode 分离部署及其跨进程 KV 交接不在这组三张图中。

## 1. 整体架构：请求留在本卡，专家分布在四卡

![Attention DP/EP 整体架构与四卡分工](images/01_overview.png)

- **请求入口与协调器**：Python 会话组织请求，原生协调器向 worker 下发联合轮次；
  worker 返回各自请求的 logits，协调器在 CPU 采样，再将 Token 返回调用方。
- **每张卡复制的部分**：Embedding、归一化、完整 Attention、路由网络、共享专家和词表投影。
  当前拓扑的 TP=1，Attention 权重没有按 Tensor Parallel 切分。
- **每张卡独有的部分**：本卡请求的活动页、分页前缀索引，以及分配给本卡的路由专家权重。
  专家按 `expert_id % ep_size` 分配；例如 rank 0 持有专家 0、4、8……。
- **两种路由职责不同**：请求路由决定哪个 rank 接收请求；模型内的 MoE 路由决定每个 Token 使用哪些专家。
  请求绑定的 rank 不会因为选中了别卡专家而迁移。

四张卡分别构成四个单卡 Attention 副本，同时组成一个四卡 EP 通信组。
“Attention DP=4、EP=4”描述的是这组卡的两种分工。
当前配置边界为 `attention_dp=ep∈{1,2,4}`、普通 `dp=1`、`tp=1`；
真实模型的四卡验收与单/双卡缩小模型验收应分别看待。

代码定位：拓扑见 [parallel_config.py:245](../../tools/weaveinfer/parallel_config.py#L245)，
权重分配见 [qwen3_shard_loader.cpp:319](../../src/distributed/qwen3_shard_loader.cpp#L319)、
[qwen3_shard_loader.cpp:429](../../src/distributed/qwen3_shard_loader.cpp#L429)，
采样与返回见 [moe_generate.cpp:188](../../tools/src/moe_generate.cpp#L188)。
模型与设备验收范围见 [ATTENTION_EP.md:3](../../test/distributed/ATTENTION_EP.md#L3)。

## 2. 单层数据流：本地 Attention，再联合计算专家

![Attention 到 MoE 的单层数据流](images/02_layer_flow.png)

1. **本地 Attention**：各 rank 用本卡请求及其 KV 计算 Attention 与残差。
2. **本地路由**：归一化后的隐藏状态进入路由网络，得到 Top-K 专家 ID 和路由权重。
3. **AllGather**：汇集各 rank 的隐藏状态、专家 ID、路由权重，使专家拥有者取得所需输入。
4. **专家计算**：按专家整理 Token，依次计算 Gate/Up、SwiGLU、Down，并乘路由权重。
5. **ReduceScatter**：把结果按请求所属 rank 返回，仍保留每个 Token 的 Top-K 槽位。
   每个槽位只有对应专家的拥有者提供贡献，其他 rank 写零。
6. **本地合并**：按专家 ID 升序，以 FP16 逐项累加路由专家贡献；
   再与经过 sigmoid 门控的共享专家结果、残差合并，进入下一层。

EP 通信传递隐藏状态、路由信息及专家贡献；该路径的 Attention KV 始终留在请求所在 rank。
图中的共享专家分支表示数据依赖，不表示已经与路由专家分支并行执行。
这里的通信实现采用 NCCL AllGather/ReduceScatter。

代码定位：逐层入口见 [qwen3_layer.cu:781](../../src/distributed/qwen3_layer.cu#L781)，
路由与汇集见 [qwen3_layer.cu:565](../../src/distributed/qwen3_layer.cu#L565)，
专家计算见 [qwen3_layer.cu:615](../../src/distributed/qwen3_layer.cu#L615)，
返回与共享专家见 [qwen3_layer.cu:667](../../src/distributed/qwen3_layer.cu#L667)，
有序求和及舍入语义见 [qwen_moe_kernels.cuh:234](../../src/distributed/qwen_moe_kernels.cuh#L234)。

## 3. 运行机制：联合轮次、缓存与 CUDA Graph

![Attention DP/EP 调度、缓存与 CUDA Graph](images/03_scheduler_cache_graph.png)

### 请求准入与联合轮次

每个 rank 最多有一个活动请求；超过活动槽位数的请求进入等待队列。
一次联合轮次为所有 rank 指定 Begin、Decode、End 或 Idle 动作。
即使某个 rank 没有本地活动请求，只要其他 rank 正在计算，它仍须参与专家计算与通信，
保证整组按相同顺序推进 collective 调用。

图中的时间表使用轮转分配和分批到达：A/B 先进入，C/D 下一轮进入，E 等待空闲槽位。
A 在第 4 轮 End，槽位在该轮完成后释放，E 在第 5 轮 Begin。
这是一个调度示例，不能用来推断所有请求的实际到达顺序。

请求路由有轮转、前缀匹配和负载评分分支。当前代码已接入 `load`，
依据排队数、活动请求和本地页池占用率评分；默认配置解析也选择 `load`。
图中仍标注“已接入、待验证”，表示接入状态与服务器验收结论需要分开记录。

代码定位：负载评分见 [qwen_moe_process_session.py:237](../../tools/weaveinfer/qwen_moe_process_session.py#L237)，
默认策略见 [parallel_config.py:50](../../tools/weaveinfer/parallel_config.py#L50)，
联合轮次见 [qwen_moe_process_session.py:321](../../tools/weaveinfer/qwen_moe_process_session.py#L321)，
释放槽位见 [qwen_moe_process_session.py:391](../../tools/weaveinfer/qwen_moe_process_session.py#L391)。

### KV 与前缀缓存

普通进程 TP 和 Attention DP/EP 共用 FT 的 FP16 K/V 页池与分页 Attention。
每层分别存放 K 和 V，页内按 Token、KV Head、Head Dim 排列。每个 Attention 副本独立建池。
默认每页 128 Token，按有效上下文上限建池，2048 Token 对应 16 页。普通 TP 默认仍为 300 页。
Python 入口用 `--page_size` 和 `--tokens` 配置，支持 `--kv-cache-layout auto` 或 `paged`。
显式指定 129 Token 时分配两页，单请求上限为 129。指定 4096 时分配 32 页，
单请求仍受 2048 和模型上限约束。配置与容量计算见
[process_tp.py:95](../../tools/weaveinfer/process_tp.py#L95)、
[process_tp.py:200](../../tools/weaveinfer/process_tp.py#L200) 和
[qwen3_device_weights.cpp:68](../../src/distributed/qwen3_device_weights.cpp#L68)。

每个副本按本地请求的 RoPE 起点及 Token ID 查询各层 K/V 共同拥有的完整页。
普通 TP 还需对同一请求跨 rank 取最短长度。至少重算末 Token 以取得 logits。
按默认页长，两个请求共享 150 个 Token 后分叉，复用 128 个，剩余 22 个与新后缀一起计算。
对完全相同的 128 Token 输入，可复用长度为零。前缀路由按相同规则计分。
见 [qwen3_layer.cu:336](../../src/distributed/qwen3_layer.cu#L336) 和
[qwen_moe_process_session.py:301](../../tools/weaveinfer/qwen_moe_process_session.py#L301)。

普通命中直接引用历史页。Prefill 完成后登记完整 Prompt 页，Decode 新生成内容暂不登记。
End 解除请求引用，仍在索引中的页可被淘汰。显式清理等待活动请求排空，模型卸载释放页池。
PD 逐页导出并持有额外引用，已导出接收地址时把本地命中的整页复制到目标位置。
见 [qwen3_layer.cu:1385](../../src/distributed/qwen3_layer.cu#L1385)、
[qwen_moe_process_session.py:460](../../tools/weaveinfer/qwen_moe_process_session.py#L460)、
[qwen3_paged_cache.cuh:180](../../src/distributed/qwen3_paged_cache.cuh#L180) 和
[qwen3_paged_cache.cuh:265](../../src/distributed/qwen3_paged_cache.cuh#L265)。

### CUDA Graph

启用 Graph 时，只要本轮含 Begin，整组走 Eager；本轮没有 Begin 且至少有一个 Decode，
整组走 Decode Graph。End/Idle 可以与其他 rank 的 Decode 同轮出现。

各 rank 首次准备固定地址的缓冲区、预热并捕获，后续更新 Token、历史长度、位置与活动标记后重放。
每轮在图外更新页表和插入位置。空闲和 PD Hold 副本使用空页表、禁写页号和零输出，
继续参与专家通信。见 [qwen3_paged_cache.cuh:92](../../src/distributed/qwen3_paged_cache.cuh#L92)、
[fastllm-attention.cu:2235](../../src/devices/cuda/attention/fastllm-attention.cu#L2235) 和
[qwen3_layer.cu:159](../../src/distributed/qwen3_layer.cu#L159)。缓冲区及捕获结果可以跨请求复用。

代码定位：路径选择见 [moe_generate.cpp:155](../../tools/src/moe_generate.cpp#L155)，
固定缓冲与元数据更新见 [qwen3_layer.cu:1315](../../src/distributed/qwen3_layer.cu#L1315)，
捕获与回放见 [qwen3_layer.cu:1338](../../src/distributed/qwen3_layer.cu#L1338)、
[qwen3_layer.cu:1350](../../src/distributed/qwen3_layer.cu#L1350)。

## 4. 模块职责与实现语言

| 模块 | 实现语言 / 技术 | 职责及调用边界 |
| --- | --- | --- |
| 配置与拓扑 | Python | 解析并校验并行参数，构造 rank 与通信组计划；[parallel_config.py:148](../../tools/weaveinfer/parallel_config.py#L148)。 |
| 会话与请求调度 | Python | 管理队列、请求路由、活动槽位、取消和流式结果，构造联合轮次后调用原生协调器；[qwen_moe_process_session.py:321](../../tools/weaveinfer/qwen_moe_process_session.py#L321)。 |
| 原生协调器与采样 | C++ | 校验联合动作、选择执行方式、调用进程组，并在 CPU 采样返回 Token；[moe_generate.cpp:154](../../tools/src/moe_generate.cpp#L154)。 |
| 进程通信与 worker | C++ | 编解码轮次协议、下发工作并收集结果，worker 转交执行器；[process_group.cpp:1215](../../src/distributed/process_group.cpp#L1215)、[tp_worker.cpp:718](../../tools/src/tp_worker.cpp#L718)。 |
| 权重加载与专家分配 | C++ | 加载复制权重及本 rank 拥有的专家；[qwen3_shard_loader.cpp:429](../../src/distributed/qwen3_shard_loader.cpp#L429)。 |
| Attention、路由与 MoE | CUDA C++、cuBLAS；可选 CUTLASS SM70 | CUDA kernel 负责算子及打包/合并，线性计算调用相应 GEMM；可选 CUTLASS 只替换路由专家 Gate/Up、Down；[qwen3_layer.cu:615](../../src/distributed/qwen3_layer.cu#L615)、[sm70_expert_gemm.cu:15](../../src/distributed/sm70_expert_gemm.cu#L15)。 |
| EP 通信 | CUDA C++ 主机代码调用 NCCL | 在执行流中提交 AllGather、ReduceScatter，参与层间数据依赖；[qwen3_layer.cu:576](../../src/distributed/qwen3_layer.cu#L576)、[qwen3_layer.cu:667](../../src/distributed/qwen3_layer.cu#L667)。 |
| 页池与状态协议 | C++ | 按上下文和显式容量计算页数，校验每个副本的目录、容量和引用证据。见 [qwen3_device_weights.cpp:68](../../src/distributed/qwen3_device_weights.cpp#L68)、[process_group.cpp:579](../../src/distributed/process_group.cpp#L579)。 |
| 分页 Attention | CUDA C++ | 追加和读取实际 K/V 页，调用正式分页算子。见 [qwen3_paged_cache.cuh:361](../../src/distributed/qwen3_paged_cache.cuh#L361)。 |
| KV 与 Graph 执行资源 | CUDA C++ 主机代码、CUDA Runtime | 管理设备缓存、前缀恢复、固定缓冲区及捕获/回放；[qwen3_layer.cu:336](../../src/distributed/qwen3_layer.cu#L336)、[qwen3_layer.cu:1315](../../src/distributed/qwen3_layer.cu#L1315)。 |

当前会话层的请求调度确实在 Python 中，复用现有服务的请求队列、取消和流式结果接口，
再通过联合轮次协议驱动 C++ 执行端。这里区分其现有职责，不将其描述为已经迁移到 C++；
新增核心逻辑仍遵守项目优先采用 C++ 的规则。

## 5. 实现与验收边界

[KV-02 验收表](../../project/TODO.md#kv-02) 分开记录构建、路径、生成、PD、压力和性能。
[run_qwen_moe_paged.py:130](../../test/distributed/run_qwen_moe_paged.py#L130) 使用已构建的进程入口检查 45 项分页场景。
[run_qwen_moe_full.py:256](../../test/distributed/run_qwen_moe_full.py#L256) 直接对照 Hugging Face Eager。
短输入的热缓存测试显式选小页并记录页长。前缀一致性与全链路批次不变性仍单独验收。

功能模块与具体实现范围见 [Attention DP/EP 功能实现清单](IMPLEMENTATION_CHECKLIST.md)。
按专家目标 rank 按需分发见 [EP-10](IMPLEMENTATION_CHECKLIST.md#ep-10)，
Graph、模型生成和性能分别见 EP-11～EP-13；[项目 TODO](../../project/TODO.md#attention-dp-ep-checklist) 仅作状态汇总。

- 可选批次不变配置目前只接入路由专家 Gate/Up、Down GEMM。
  固定分块不等于把所有请求补到同一最大长度，也不等于已经完成全模型批次不变性。
- 路由、共享专家、Attention、其他投影及 KV/前缀恢复等环节继续复用现有实现，
  需逐步验证；发现并定位差异后再决定修改范围。
- 已记录前缀命中与未命中输出不一致的问题，专家算子或部分无缓存用例通过不能覆盖该问题。
  状态见 [EP-01：前缀缓存一致性](../../project/TODO.md#ep-01)、[EP-02：全链路批次不变性](../../project/TODO.md#ep-02)。
- 架构图和本说明来自代码检查，不能替代当前版本的服务器编译、功能、准确性和性能验收。
  执行说明及报告约定见 [ATTENTION_EP.md:1](../../test/distributed/ATTENTION_EP.md#L1)。

## 6. 文件与来源记录

| 文件 | 用途 |
| --- | --- |
| [01_overview.png](images/01_overview.png) | 正式图 1：整体架构与四卡分工。 |
| [02_layer_flow.png](images/02_layer_flow.png) | 正式图 2：单层 Attention/MoE 数据流。 |
| [03_scheduler_cache_graph.png](images/03_scheduler_cache_graph.png) | 正式图 3：调度、缓存与 Graph。 |
| [prompts.json](images/prompts.json) | 初次绘图提示词记录，供追溯图意。 |
| [refinements.json](images/refinements.json) | 文字、箭头及布局修订记录，不是额外的正式图。 |
| [sources.json](images/sources.json) | 绘图时的 Git HEAD、源文件位置与哈希，以及三张成图的尺寸和 SHA-256。 |

三张图绘制于 **2026-11-26**，图内页脚行号与来源记录属于当时的代码快照；
绘图时工作区包含未提交改动，因此仅检出来源记录中的 Git HEAD 不足以完全还原当时工作区。
本 README 的实现位置于 **2026-11-27** 按当前代码重新核对。
来源 JSON 保留原始记录，图内历史行号发生偏移时，请使用本文的对应定位。
