# FT KV Cache 分层存储设计

设计目标是让 FT 在 GPU 显存（L1）中保存推理使用的 KV，在本机 CPU 内存（L2）中保留可复用的前缀。
GPU 淘汰某段前缀后，后续请求如果命中 CPU 副本，就可以把这段 KV 加载回 GPU，省去这部分 Prefill 计算。

下面的启动命令是设计示例。各参数的实现与验收进度见[项目待办主表](../project/TODO.md#通用-kv-与实例路由)中的 KV-03 至 KV-05、KV-07 至 KV-12。

<a id="cli"></a>

## 命令行

总开关、主机内存占比、主机内存模式、传输后端和 CPU 缓存布局沿用 SGLang 的参数名。FT 为传输后端增加 `auto`，并将其设为默认值。写入策略仍为建议项。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| [`--enable-hierarchical-cache`](../project/TODO.md#kv-03) | 关闭 | 启用分层缓存。别名 `--enable-hicache`，两者均无需附加参数值 |
| [`--hicache-host-memory-fraction`](#capacity) | `0.8` | 自动分配时，限制同一实例在本机所有 Rank 的 CPU KV 缓存合计预算，范围为 `(0, 1]` |
| [`--hicache-host-memory-mode`](#host-memory-mode) | `cache` | 第一阶段仅支持 `cache`，CPU 内存保留可复用的 KV 副本 |
| [`--hicache-write-scope`](#write-scope) | `prompt` | 选择哪些 KV 可写入 CPU。`prompt` 仅含本轮输入，`all` 还包含本轮生成的 KV |
| [`--hicache-write-policy`](#write-policy) | 建议 `write_through` | 选择何时将可复用的 GPU KV 写入 CPU 缓存 |
| [`--hicache-eviction-policy`](#eviction-policy) | `lru` | CPU KV 缓存空间不足时，选择按 `lru` 或 `arc` 淘汰 CPU 副本 |
| [`--hicache-io-backend`](#io-backend) | `auto` | 选择 GPU ↔ CPU 的 KV 搬运方式，可选 `auto`、`direct`、`kernel` |
| [`--hicache-mem-layout`](#mem-layout) | `layer_first` | 指定 CPU KV 缓存布局。仅支持 `layer_first`，按层组织，每层内部分页 |

省略总开关时保留现有 KV 缓存行为，单独指定子参数不会开启分层缓存。以下示例将主机内存预算上限设为 50%，只备份本轮输入中重复使用的前缀。

```bash
weaveinfer server /path/to/model \
    --enable-hierarchical-cache \
    --hicache-host-memory-fraction 0.5 \
    --hicache-host-memory-mode cache \
    --hicache-write-scope prompt \
    --hicache-write-policy write_through_selective \
    --hicache-eviction-policy lru \
    --hicache-io-backend auto \
    --hicache-mem-layout layer_first
```

<a id="host-memory-mode"></a>

## 主机内存模式

**第一阶段只支持 [`cache`](../project/TODO.md#kv-08)。** 开启分层缓存后，省略此参数与显式指定 `--hicache-host-memory-mode cache` 等效。CPU 内存作为二级缓存，GPU 淘汰前缀后仍可从 CPU 回载有效副本，无需硬盘或其他存储后端。此阶段指定 `buffer_only` 时，启动应报错并提示该模式需要 L3 支持。

**接入 L3 后再支持 [`buffer_only`](../project/TODO.md#kv-09)。** KV 在 GPU 与 L3 之间传输时，CPU 内存只做临时中转。传输完成后即可复用缓冲区，后续请求在 GPU 未命中时从 L3 查找。L3 可使用文件存储或分布式内存池，具体后端另行选型。

<a id="write-scope"></a>

## KV 写入范围

[`--hicache-write-scope`](../project/TODO.md#kv-10) 决定哪些 KV 页可以写入 CPU，[`--hicache-write-policy`](#write-policy) 决定何时写入。三种写入策略都遵守范围限制。

| FT 参数值 | 对应 vLLM 的 `offload_prompt_only` | 可写入 CPU 的完整 KV 页 |
| --- | --- | --- |
| `prompt`（默认） | `true` | 整页都在本轮 Prompt 范围内。历史回答若作为本轮输入，也属于 Prompt |
| `all` | `false` | 包括本轮 Decode 生成的 KV，也允许跨越 Prompt 和 Decode 边界的完整页 |

例如每页 16 个 Token，输入 24 个 Token，再计算 8 个 Decode Token 的 KV。第一页全是输入，第二页包含 8 个输入和 8 个生成 Token。`prompt` 只允许备份第一页，`all` 允许备份两页。实际是否写入仍取决于写入策略和已有副本。

<a id="write-policy"></a>

## 三种写入策略

**写入 CPU 和释放 GPU 显存是两个动作。** 直写完成后，GPU 上的 KV 仍可继续使用。写回则把备份推迟到 GPU 需要回收该页时。

| 参数值 | 什么时候写入 CPU | 对推理的影响 |
| --- | --- | --- |
| `write_through`（直写，建议默认） | 首次缓存可复用的 KV 时就提交备份 | 首次使用后即可留下 CPU 副本，一次性前缀也占用传输带宽 |
| `write_through_selective`（选择性直写） | 建议同一前缀首次缓存计 1，另一个请求复用时计 2，达到 2 再提交备份 | 减少一次性写入。若第二次使用前 GPU 已淘汰该前缀，CPU 也没有副本 |
| `write_back`（写回） | GPU 选中要淘汰的 KV 且 CPU 尚无有效副本时才提交备份 | 留在 GPU 的 KV 不必提前传输，回收显存时可能需要等拷贝完成 |

### 同一个前缀在三种策略下的表现

假设三个请求有相同的完整前缀，第二个请求抵达时该前缀还在 GPU。CPU 容量充足，每次传输都在下一事件前完成。

| 事件 | 直写 | 选择性直写 | 写回 |
| --- | --- | --- | --- |
| 请求 1 首次缓存前缀 | 写入 CPU | 只计数 | 留在 GPU |
| 请求 2 复用该前缀 | 已有副本 | 写入 CPU | 留在 GPU |
| GPU 淘汰该前缀 | 释放 GPU 页 | 释放 GPU 页 | 先写入 CPU，再释放 GPU 页 |
| 请求 3 再次命中，CPU 副本仍有效 | 从 CPU 加载 | 从 CPU 加载 | 从 CPU 加载 |

如果跳过请求 2，选择性直写会在 GPU 淘汰时直接丢弃该前缀，下一次使用需要重算。写回仍会尝试备份，即使前缀只用过一次。

<a id="eviction-policy"></a>

## CPU KV 缓存淘汰策略

[`--hicache-eviction-policy`](../project/TODO.md#kv-12) 沿用 FT 的 `--hicache-` 前缀，取值和默认值对齐 vLLM 的 `eviction_policy`。当 CPU 空间不足以写入新副本时，该策略只决定淘汰哪些 CPU 副本。正在传输的页受保护，GPU 的淘汰顺序保持不变。

| 参数值 | 如何选择淘汰对象 |
| --- | --- |
| `lru`（默认） | 优先淘汰最久未访问的 CPU 副本 |
| `arc` | 记录已淘汰页的标识，根据这些页再次被访问的情况，动态调整最近访问和反复访问两类页的目标容量 |

例如同时指定 `--hicache-write-policy write_back` 和 `--hicache-eviction-policy lru`。GPU 淘汰一页时若需要写回，且 CPU 缓存已满，就先从可淘汰的 CPU 副本中选出最久未访问的一页，为写回腾出空间。

<a id="io-backend"></a>

## GPU ↔ CPU 传输后端

`--hicache-write-policy` 决定何时写入 CPU。`--hicache-io-backend` 决定写入和回载时如何搬运 KV。例如选择 `write_back` 和 `direct` 时，GPU 淘汰需要备份的页才发起写回，写回和后续回载都走 DMA 拷贝路径。

| 参数值 | 卸载（GPU → CPU） | 回载（CPU → GPU） |
| --- | --- | --- |
| `auto`（默认） | 使用 DMA | 按主机内存条件、数据块大小、对齐和批量选择 DMA 或 GPU 搬运算子 |
| `direct` | 强制使用 DMA 拷贝路径 | 强制使用 DMA 拷贝路径 |
| `kernel` | 强制由 GPU 线程执行搬运算子 | 强制由 GPU 线程执行搬运算子 |

`auto` 回载时，只有 GPU 能直接访问锁页主机内存、搬运算子可用、数据块较小且对齐、同批拷贝任务足够多时，才选择 `kernel`。其余情况走 `direct`。显式指定的后端不可用时，应报告原因，避免静默切换。

vLLM 在 H100 上采用的参考条件是单块小于 28 KiB、大小按 8 字节对齐、每批至少 16 个拷贝任务。FT 的切换阈值留待目标 GPU 实测确定。参考 [cuda.py:29–38](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L29-L38)、[cuda.py:78–88](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L78-L88) 和 [cuda.py:174–196](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/platforms/cuda.py#L174-L196)。

<a id="mem-layout"></a>

## CPU KV 缓存布局

FT 的 [`--hicache-mem-layout`](../project/TODO.md#kv-11) 默认且仅支持 `layer_first`。省略参数与显式指定 `--hicache-mem-layout layer_first` 等效。传入 `page_first`、`page_first_direct` 或其他值时，启动应报错并提示唯一可用值。

CPU 按层组织 KV，每层内部分页。每页的 Token 数沿用现有分页配置。[`auto`、`direct` 和 `kernel`](#io-backend) 共用同一份 CPU 缓存。例如 `auto` 用 DMA 写入一页后，满足回载条件时，GPU 搬运算子可以直接读取该页，无需重排。

### 布局对照

下表仅用于比较布局，FT 只采用第一行。模型有 A、B 两层，输入共 4 个 Token，每页 2 个 Token。只画 K 的排列，省略 Head 等维度。A1 表示第 1 个 Token 在 A 层的 K，B1 表示同一 Token 在 B 层的 K。

| CPU 布局 | 内存中的先后顺序 |
| --- | --- |
| `layer_first` | A 层 `[A1 A2] [A3 A4]`，B 层 `[B1 B2] [B3 B4]` |
| `page_first` | 第 1 页 `[A1 B1 A2 B2]`，第 2 页 `[A3 B3 A4 B4]` |
| `page_first_direct` | 第 1 页 `[A1 A2 B1 B2]`，第 2 页 `[A3 A4 B3 B4]` |

三种布局中第 1 页都对应 Token 1 和 2。若只搬运这一页 A 层的数据，`layer_first` 和 `page_first_direct` 中 A1 和 A2 相邻，`page_first` 中两者之间隔着 B1。

<a id="capacity"></a>

## 主机内存预算

自动分配时，先按主机可用内存和容器限制确定可用量，扣除系统预留，再乘以 `--hicache-host-memory-fraction`。这个结果是本机预算上限，实际分配量可以更小。

例如扣除预留后有 100 GiB 可用内存。同一实例在这台机器上有 4 个 Rank，若均分预算，结果如下。

| 占比 | 本机合计上限 | 每个 Rank 的预算 |
| --- | ---: | ---: |
| `0.8`（默认） | 80 GiB | 20 GiB |
| `0.5` | 50 GiB | 12.5 GiB |

同一台机器上独立启动的多个实例需要分别规划预算。FT 的系统预留量和多实例间如何协调仍待讨论。

## 前缀查找与回载

1. 先查 GPU，直接复用已匹配的前缀。
2. 对 GPU 缺少的后续前缀查 CPU。命中时先分配 GPU 目标页，再将 KV 从 CPU 拷回 GPU。
3. 拷贝完成后才允许计算读取目标页。两级均未命中的部分执行 Prefill。
4. 达到写入条件时，跳过已有有效副本或正在备份的 KV。传输期间保护源页和目标页，拷贝成功后才将 CPU 副本标记为可用。

比较三种策略时，建议在相同请求序列下记录 GPU → CPU 的写入量、CPU → GPU 的回载量、从 CPU 复用的 Token 数和首 Token 延迟（TTFT）。只看 CPU 命中率无法判断节省的计算能否抵消传输开销。

## 已讨论的扩展选项

下表归纳 SGLang 的相关配置，供 FT 后续选型。它们尚未纳入上面的 FT 命令行方案。

| 设计问题 | 参考参数和取舍 |
| --- | --- |
| 手动指定容量 | `--hicache-size` 按 Rank 指定 GB，正值优先于 `--hicache-ratio`。后者按每个 Rank 的 GPU KV Token 容量设置倍数。SGLang 仅在 size 为 0 且未传 ratio 时自动分配，显式传 ratio 为 0 也会关闭自动分配 |
| 每页多少 Token | SGLang 用 `--page-size` 控制分页粒度。FT 已有 [`--page_size`（util.py:539）](../tools/weaveinfer/util.py#L539)，是否增加同名连字符别名待讨论 |

### 其他待讨论的策略

- 回载时是否为每个调度步设置同步加载预算，让较小的命中请求有机会当步参与计算。
- [PD 分离场景下的 KV 分层缓存（KV-06）](../project/TODO.md#kv-06)将单独讨论，涉及 P、D 两端的缓存配置和 KV 交接。

## 设计依据

- vLLM 的 `eviction_policy` 默认值见 [spec.py:242](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/spec.py#L242)，内置策略见 [factory.py:85–91](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/cpu/policies/factory.py#L85-L91)。
- vLLM 的 `offload_prompt_only` 默认值见 [base.py:880–886](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/v1/kv_offload/base.py#L880-L886)，完整块和 Prompt 边界判断见 [state.py:416–446](https://github.com/vllm-project/vllm/blob/bf95372cc25937dc9767d09f104cd04059b47579/vllm/distributed/kv_transfer/kv_connector/v1/offloading/state.py#L416-L446)。
- [SGLang HiCache 设计说明](https://docs.sglang.io/docs/advanced_features/hicache_design)及参数定义 [memory.py:109–165](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/fields/memory.py#L109-L165)。
- 自动分配条件见 [hicache_hook.py:167–176](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/arg_groups/hicache_hook.py#L167-L176)，CPU 布局见 [mha.py:405–418](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/pool_host/mha.py#L405-L418)。
- SGLang 按缓存树节点计数。阈值见 [unified_radix_cache.py:766–772](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_radix_cache.py#L766-L772)，计数与淘汰见 [unified_tree_core.py:1285–1303](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L1285-L1303) 和 [unified_tree_core.py:2118–2133](https://github.com/sgl-project/sglang/blob/e64bd2a5ffefaef081d5736e72bb7e14446261cd/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L2118-L2133)。
