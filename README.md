# WeaveInfer

**简体中文** · [English](README_EN.md)　|　[快速开始](#快速开始) · [并行架构](#并行架构) · [量化与算子](#量化与算子) · [性能记录](docs/performance/README.md)

WeaveInfer 是基于 [FastLLM](https://github.com/ztxz16/fastllm) 持续开发的 C++ 大模型推理引擎，重点面向单机多 GPU 部署。可以把一个模型拆到多张卡上，也可以把请求分配给多个模型副本。对于 MoE 模型，还可以让各卡独立处理注意力，共同计算专家层。

| 选择后端 | 适用场景 | 入口 |
| --- | --- | --- |
| 进程后端 `process`（实验性） | Linux + NVIDIA GPU 上的多副本、张量并行、Attention DP/EP 和预填充与解码分离 | [双卡运行 Qwen3](#快速开始) |
| 线程后端 `thread`（默认） | 更多模型和量化格式、CPU/GPU 混合推理、WebUI 和工具调用 | [构建线程后端](#线程后端) |

**从本仓库源码构建。** 本地发行包名为 `weaveinfer`，原生构建目标使用 `weaveinfer_` 前缀。Python 导入名和命令仍为 `ftllm`，请使用独立虚拟环境，避免覆盖上游包。见 [发行名 setup.py:13](tools/scripts/setup.py#L13) 和 [命令入口 setup.py:61](tools/scripts/setup.py#L61)。

## 快速开始

下面用两张 NVIDIA GPU 运行一份未量化的 Qwen3-1.7B，先查看分卡方案，再生成文本并启动本地服务。单卡运行时，将可见设备设为 `0`，把下方各处的 `--tp 2` 改为 `--tp 1`。

### 安装

- Linux 5.3 或以上，主机或容器允许使用 pidfd，构建时可见目标 GPU。详见[进程环境要求 README.md:18](test/distributed/README.md#运行条件)。
- C++17 编译器、CMake 3.24 或以上、Python 3.10 或以上及开发头文件。
- 与显卡匹配的 CUDA Toolkit（含 NVCC、cuBLAS 和 cuBLASLt）及 NCCL 开发库。离线构建请先查看 [CCCL 依赖说明 README.md:70](tools/third_party/README.md#flashinfer-的-cccl-构建依赖2026-11-27)。

```bash
git clone https://github.com/moguizhizi/WeaveInfer.git
cd WeaveInfer
python3 -m venv "$HOME/.venvs/weaveinfer"
source "$HOME/.venvs/weaveinfer/bin/activate"
python -m pip install pybind11 'transformers>=4.51' 'jinja2>=3.1'

cmake -S . -B build-process-tp -DUSE_CUDA=ON -DBUILD_PROCESS_TP=ON \
  -DCUDA_ARCH=native -DUSE_NUMAS=OFF -DPython3_EXECUTABLE="$(command -v python)"
cmake --build build-process-tp --target weaveinfer_process_tp_package -j 4
export PYTHONPATH="$PWD/build-process-tp/process-tp-python"
```

该目标将 Python 包、协调器和 GPU 工作进程放在同一目录树中，见 [CMakeLists.txt:838](CMakeLists.txt#L838)。以下命令在当前终端执行。重新打开终端后，进入仓库根目录，重新激活虚拟环境并设置 `PYTHONPATH`。

### 查看设备分配并生成文本

将 `MODEL` 指向本地 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) 目录，包含 `config.json`、Safetensors 权重、分词器和对话模板。进程后端读取本地文件，支持未量化的 `qwen3` 和 `qwen2_moe` 模型。见 [process_tp.py:180](tools/fastllm_pytools/process_tp.py#L180)。

```bash
export MODEL="$HOME/models/Qwen3-1.7B"
export CUDA_VISIBLE_DEVICES=0,1
python -m ftllm.cli run "$MODEL" --tp-backend process --tp 2 --parallel-plan
```

双卡示例中，检查输出的 JSON，确认 `total_gpus` 为 `2`，`replicas` 中有一个包含两张卡的副本。预览只查询设备和规划分配，不加载权重或启动工作进程。

```bash
python -m ftllm.cli run "$MODEL" --tp-backend process --tp 2 \
  --prompt '用一句话解释什么是张量并行。' --max-new-tokens 32
```

当前进程入口使用 FP16。规划请求长度时需满足 `套用对话模板后的输入 token 数 + 最大输出 token 数 − 1 ≤ 2048`，见 [qwen3_process_chat.py:28](tools/fastllm_pytools/qwen3_process_chat.py#L28)。

### 启动本地服务

```bash
python -m ftllm.cli serve "$MODEL" --tp-backend process --tp 2 \
  --host 127.0.0.1 --port 8000 --model_name qwen3
```

在另一个终端检查服务状态，待 `/health` 返回 `ready` 后发送请求。

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"你好，请介绍一下自己。"}],"max_tokens":32}'
```

从 `choices[0].message.content` 读取回复。进程服务支持文本对话和 SSE 流式输出，暂不接受工具调用或多模态消息。见 [请求校验 qwen3_process_server.py:38](tools/fastllm_pytools/qwen3_process_server.py#L38) 和 [HTTP 路由 qwen3_process_server.py:529](tools/fastllm_pytools/qwen3_process_server.py#L529)。

## 并行架构

普通数据并行（DP）决定有多少个完整副本，张量并行（TP）决定每个副本使用几张卡。先执行 `export CUDA_VISIBLE_DEVICES=0,1,2,3`，再用表中的参数替换双卡示例的 `--tp 2`。前三行沿用稠密 Qwen3，最后一行需将 `MODEL` 换成未量化的 Qwen2 MoE 模型目录。

| 部署目标 | 并行参数 | 请求如何执行 |
| --- | --- | --- |
| 每张卡能装下整个模型，增加并发 | `--dp 4 --tp 1` | 四个完整副本，每个请求选择一张卡 |
| 一个模型分布到四张卡 | `--dp 1 --tp 4` | 一个副本，四张卡共同计算每个生成步 |
| 每份模型需要两张卡，同时运行两份 | `--dp 2 --tp 2` | 请求交给 GPU 0–1 或 GPU 2–3 共同处理 |
| Qwen2 MoE 按专家分配权重 | `--dp 1 --tp 1 --attention-dp 4 --ep 4` | 注意力和 KV 留在接收请求的卡上，四张卡共同计算路由专家 |

### 一次请求如何通过两张卡

以稠密 Qwen3、DP=2、TP=2 为例。图中两个副本可以处理不同请求，同一请求只进入其中一个副本。

```mermaid
flowchart TD
    U["文本请求"] --> R["Python 服务 · 选择一个副本"]
    R -->|副本 A| A["C++ 协调器 A"]
    R -->|副本 B| B["C++ 协调器 B"]
    A --> A0["GPU 0 · 权重分片和本地 KV"]
    A --> A1["GPU 1 · 权重分片和本地 KV"]
    B --> B0["GPU 2 · 权重分片和本地 KV"]
    B --> B1["GPU 3 · 权重分片和本地 KV"]
    A0 <-->|AllReduce| A1
    B0 <-->|AllReduce| B1
```

1. **分配请求。** Python 服务负责分词、排队和副本选择。普通进程 DP 支持按负载、轮询或前缀匹配路由。见 [DP 设计](docs/dp/README.md) 和 [process_dp.py:168](tools/fastllm_pytools/process_dp.py#L168)。
2. **计算分片。** C++ 协调器向组内每张卡的工作进程下发相同的 token。CUDA C++ 内核执行各自的分片，注意力输出投影和 MLP 下投影分别通过 AllReduce 求和。见 [TP 框架图](docs/tp/README.md) 和 [qwen3_layer.cu:929](src/distributed/qwen3_layer.cu#L929)、[qwen3_layer.cu:947](src/distributed/qwen3_layer.cu#L947)。
3. **生成下一个 token。** 协调器拼接词表分片并采样，将新 token 发回同组工作进程，各卡复用自己的 KV 继续解码。见 [process_group.cpp:472](src/distributed/process_group.cpp#L472) 和 [qwen3_generation.cpp:80](src/distributed/qwen3_generation.cpp#L80)。

### MoE 专家并行与 PD 分离

- **[Attention DP + EP](docs/attention_dp_ep/README.md)** 复用同一组 GPU。Qwen2 MoE 的路由专家按 `专家编号 % EP 卡数` 分配。NCCL AllGather 汇集隐藏状态与路由信息，ReduceScatter 将专家贡献送回请求所在卡。当前要求 `dp=tp=1`，`attention_dp=ep` 可取 1、2 或 4。要改用普通 DP×TP，显式指定 `--moe-parallel-mode tp`。见 [parallel_config.py:16](tools/fastllm_pytools/parallel_config.py#L16) 和 [parallel_config.py:148](tools/fastllm_pytools/parallel_config.py#L148)。
- **[预填充与解码分离](docs/pd_disaggregation/RUNNING.md)** 允许单独分配两阶段的 GPU。预填充端建立 KV，C++ 通过 CUDA IPC 和异步 GPU 拷贝交接缓存。解码端重算输入末尾的 token，随后生成全部输出。部署前检查两组设备间的 P2P 访问能力。见 [PD 架构](docs/pd_disaggregation/README.md) 和 [pd_cuda.cpp:213](src/distributed/pd_cuda.cpp#L213)。

## 线程后端

如需量化模型或 CPU/GPU 混合推理，另开终端并使用独立虚拟环境。在仓库根目录构建包含原生共享库的本地包，避免进程包的 `PYTHONPATH` 覆盖它。见 [CMakeLists.txt:956](CMakeLists.txt#L956)。

```bash
python3 -m venv "$HOME/.venvs/weaveinfer-thread"
source "$HOME/.venvs/weaveinfer-thread/bin/activate"
unset PYTHONPATH
cmake -S . -B build-thread -DUSE_CUDA=ON -DCUDA_ARCH=native -DUSE_NUMAS=OFF
cmake --build build-thread --target weaveinfer_tools -j 4
python -m pip install ./build-thread/tools
ftllm run "$HOME/models/Qwen3-1.7B" --device cuda
```

<a id="3-如何设定运行设备"></a>

### 常用参数

| 目的 | 线程后端用法 |
| --- | --- |
| 指定设备 | `--device cuda` 使用 GPU，`--device cpu` 使用 CPU。支持混合部署的 MoE 模型可另加 `--moe_device cpu` |
| 配置精度 | `--dtype` 设置权重类型，`--moe_dtype` 单独指定专家权重类型。详见[分层精度配置](docs/dtype_config.md) |
| 切换入口 | `ftllm tui` 打开部署向导，`ftllm webui` 启动网页，`ftllm serve` 启动 API，`ftllm export` 导出模型 |

使用 [NUMA 混合推理](docs/mixforward.md)前需安装 NUMA 开发库，并在构建时改用 `-DUSE_NUMAS=ON`。如需导出量化权重，可用 `ftllm export "$HOME/models/Qwen3-1.7B" -o "$HOME/models/Qwen3-1.7B-INT4" --dtype int4 -t 16`，请指定新的输出目录。

[参数说明](docs/demo_arguments.md) · [模型列表](docs/models.md) · [自定义模型](docs/custom.md) · [CPU 权重卸载](docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md) · [常见问题](docs/faq.md)

以下专题沿用部分 FastLLM 名称和安装示例。使用本仓库时，请按上面的源码构建步骤安装。

[Qwen3](docs/qwen3.md) · [DeepSeek](docs/deepseek.md) · [ROCm](docs/rocm.md) · [TFACC](docs/tfacc.md) · [历史版本记录](docs/version.md)

### 工具调用

线程服务可通过 `--tool_call_parser` 选择解析器，通过 `--chat_template` 指定匹配模型的对话模板。见 [util.py:578](tools/fastllm_pytools/util.py#L578) 和[工具调用示例](test/toolcall/README.md)。

## 量化与算子

以下量化路径用于线程后端。示例中的 `CUDA_ARCH=native` 不会开启所有专用内核。请根据权重格式、显卡和 CUDA 版本指定编译架构，例如 SM90 的 CUTLASS FP8 路径需要 `-DCUDA_ARCH=90a`。见 [CMakeLists.txt:316](CMakeLists.txt#L316)。

| 计算路径 | 关注点 |
| --- | --- |
| [FP8 / INT8 W8A8](test/w8a8/README.md) | 激活量化、权重与缩放因子布局、矩阵乘后端选择 |
| [NVFP4 W4A4](test/nvfp4/README.md) | 稠密矩阵乘、MoE 分组矩阵乘、SwiGLU 与激活量化融合。当前分组路径不支持 EP |
| [Machete](test/machete/README.md) | SM90a 上的 W4A16、W8A16 权重预处理与矩阵乘 |

[性能记录](docs/performance/README.md)按模型、硬件、并发和缓存条件列出可比较的结果。Attention DP/EP 的前缀缓存一致性和全链路批次不变性尚未通过验收，详见[项目验收表](project/TODO.md#attention-dp-ep-checklist)。

## 参考代码和文章

WeaveInfer 基于 [FastLLM](https://github.com/ztxz16/fastllm) 开发，沿用 [Apache License 2.0](LICENSE)。感谢原作者和社区贡献者。第三方组件保留各自的许可和署名，另见 [Machete 来源说明](src/devices/cuda/linear/machete/NOTICE.md)。

| 参考方向 | 项目与资料 |
| --- | --- |
| 神经网络算子与模型实现 | [PyTorch](https://github.com/pytorch/pytorch) · [Transformers](https://github.com/huggingface/transformers) |
| 量化与注意力 | [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) |
| SM70 AWQ 内核 | [TurboMind / LMDeploy](https://github.com/InternLM/lmdeploy/tree/main/src/turbomind) · [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM/blob/main/csrc/quantization/awq/awq_sm70_gemm.cu) |
| MoE 线程调度与 NUMA | [KTransformers 0.3](https://zhuanlan.zhihu.com/p/1900318746402329329) · [KTransformers](https://github.com/kvcache-ai/ktransformers/blob/main/csrc/ktransformers_ext/cpu_backend/backend.cpp) · [Lvllm](https://github.com/guqiong96/Lvllm/blob/main/csrc/lk/moe.cpp) |
| 工具解析与 JSON | [vLLM](https://github.com/vllm-project/vllm/tree/main/vllm/entrypoints/openai/tool_parsers) · [json11](https://github.com/dropbox/json11) |
