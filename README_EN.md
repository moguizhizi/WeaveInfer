# WeaveInfer

[简体中文](README.md) · **English**　|　[Quick start](#quick-start) · [Parallel architecture](#parallel-architecture) · [Quantization and kernels](#quantization-and-kernels) · [Performance reports](docs/performance/README.md)

WeaveInfer is a C++ inference engine built on [FastLLM](https://github.com/ztxz16/fastllm) for serving large language models across multiple GPUs on one host. Split one model across GPUs or run several replicas to serve independent requests. For mixture-of-experts (MoE) models, each GPU can run attention locally while the group shares the work of the expert layers.

| Backend | When to use it | Start here |
| --- | --- | --- |
| `process` (experimental) | Multiple replicas, tensor parallelism, Attention DP/EP, or separate prefill and decode services on Linux with NVIDIA GPUs | [Run Qwen3 on two GPUs](#quick-start) |
| `thread` (default) | A wider range of models and quantization formats, CPU/GPU placement, WebUI, or tool calling | [Build the thread backend](#thread-backend) |

**Build from this repository.** The local distribution is `weaveinfer`. Native build targets use the `weaveinfer_` prefix. The Python import and CLI still use `ftllm`, so use a separate virtual environment to avoid overwriting the upstream package. See [distribution name in setup.py:13](tools/scripts/setup.py#L13) and [CLI in setup.py:61](tools/scripts/setup.py#L61).

## Quick start

Run one unquantized Qwen3-1.7B replica on two NVIDIA GPUs. First inspect the GPU assignment, then generate text and serve the model locally. For one GPU, set `CUDA_VISIBLE_DEVICES=0` and replace each `--tp 2` below with `--tp 1`.

### Installation

- Linux 5.3 or later with pidfd access on the host or in the container. Make the target GPUs visible during the build. See the [process environment requirements in README.md:18](test/distributed/README.md#运行条件).
- A C++17 compiler, CMake 3.24 or later, and Python 3.10 or later with development headers.
- A compatible CUDA Toolkit including NVCC, cuBLAS and cuBLASLt, plus NCCL development libraries. For an offline build, review the [CCCL dependency notes in README.md:70](tools/third_party/README.md#flashinfer-的-cccl-构建依赖2026-11-27).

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

This target stages the Python package, coordinator and GPU workers together. See [CMakeLists.txt:838](CMakeLists.txt#L838). Continue in the same shell. In a new shell, return to the repository root, activate the virtual environment and set `PYTHONPATH` again.

### Inspect the GPU assignment and generate text

Set `MODEL` to a local [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) directory containing `config.json`, Safetensors weights, tokenizer files and a chat template. The process backend reads local files and accepts unquantized `qwen3` and `qwen2_moe` checkpoints. See [process_tp.py:180](tools/fastllm_pytools/process_tp.py#L180).

```bash
export MODEL="$HOME/models/Qwen3-1.7B"
export CUDA_VISIBLE_DEVICES=0,1
python -m ftllm.cli run "$MODEL" --tp-backend process --tp 2 --parallel-plan
```

For two GPUs, look for `total_gpus` equal to `2` and one entry in `replicas` containing both devices. The preview queries the driver and plans device placement without loading weights or starting workers.

```bash
python -m ftllm.cli run "$MODEL" --tp-backend process --tp 2 \
  --prompt 'Explain tensor parallelism in one sentence.' --max-new-tokens 32
```

The process backend runs in FP16. The request must satisfy `prompt tokens after chat formatting + maximum output tokens − 1 ≤ 2048`. See [qwen3_process_chat.py:28](tools/fastllm_pytools/qwen3_process_chat.py#L28).

### Serve the model locally

```bash
python -m ftllm.cli serve "$MODEL" --tp-backend process --tp 2 \
  --host 127.0.0.1 --port 8000 --model_name qwen3
```

In another terminal, check the health endpoint. Send the request once `/health` reports `ready`.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3","messages":[{"role":"user","content":"Please introduce yourself."}],"max_tokens":32}'
```

Read the reply from `choices[0].message.content`. The process server supports text chat and SSE streaming. It rejects tool calls and multimodal inputs. See [request validation in qwen3_process_server.py:38](tools/fastllm_pytools/qwen3_process_server.py#L38) and [HTTP routes in qwen3_process_server.py:529](tools/fastllm_pytools/qwen3_process_server.py#L529).

## Parallel architecture

Ordinary data parallelism (DP) sets the number of complete replicas. Tensor parallelism (TP) sets the number of GPUs in each replica. Run `export CUDA_VISIBLE_DEVICES=0,1,2,3` and replace `--tp 2` in the two-GPU example with the options below. Keep dense Qwen3 for the first three rows. For the last row, point `MODEL` to an unquantized Qwen2 MoE checkpoint.

| Goal | Options | How requests run |
| --- | --- | --- |
| Increase concurrency when the model fits on one GPU | `--dp 4 --tp 1` | Four complete replicas. Each request runs on one GPU |
| Split a model across four GPUs | `--dp 1 --tp 4` | One replica. All four GPUs compute each generation step |
| Run two replicas that each need two GPUs | `--dp 2 --tp 2` | A request uses either GPUs 0 and 1 or GPUs 2 and 3 |
| Distribute routed experts for Qwen2 MoE | `--dp 1 --tp 1 --attention-dp 4 --ep 4` | Attention and KV stay on the receiving GPU. All four GPUs share expert computation |

### How a request runs on two GPUs

For dense Qwen3 with DP=2 and TP=2, each request goes to one replica. The two replicas can serve separate requests at the same time.

```mermaid
flowchart TD
    U["Text request"] --> R["Python server · select one replica"]
    R -->|Replica A| A["C++ coordinator A"]
    R -->|Replica B| B["C++ coordinator B"]
    A --> A0["GPU 0 · weight shard and local KV"]
    A --> A1["GPU 1 · weight shard and local KV"]
    B --> B0["GPU 2 · weight shard and local KV"]
    B --> B1["GPU 3 · weight shard and local KV"]
    A0 <-->|AllReduce| A1
    B0 <-->|AllReduce| B1
```

1. **Route the request.** The Python server handles tokenization, queuing and replica selection. Ordinary process DP supports load-based, round-robin and prefix-based routing. See [DP design](docs/dp/README.md) and [process_dp.py:168](tools/fastllm_pytools/process_dp.py#L168).
2. **Compute the shards.** The C++ coordinator sends the same tokens to each worker in the replica. CUDA C++ kernels compute local shards. AllReduce sums the partial results after the attention output projection and again after the MLP down projection. See the [TP diagram](docs/tp/README.md), [qwen3_layer.cu:929](src/distributed/qwen3_layer.cu#L929) and [qwen3_layer.cu:947](src/distributed/qwen3_layer.cu#L947).
3. **Generate the next token.** The coordinator assembles the vocabulary logits, samples a token and sends it back to the same group. Each GPU reuses its local KV cache for the next step. See [process_group.cpp:472](src/distributed/process_group.cpp#L472) and [qwen3_generation.cpp:80](src/distributed/qwen3_generation.cpp#L80).

### Expert parallelism and separate prefill and decode services

- **[Attention DP + EP](docs/attention_dp_ep/README.md)** uses the same GPUs for both roles. Qwen2 MoE assigns each routed expert to `expert_id % ep_size`. NCCL AllGather collects hidden states and routing information. ReduceScatter returns expert contributions to the GPU that owns the request. Set `dp=tp=1` and choose the same value for `attention_dp` and `ep` from 1, 2 or 4. To use ordinary DP×TP instead, specify `--moe-parallel-mode tp`. See [parallel_config.py:16](tools/fastllm_pytools/parallel_config.py#L16) and [parallel_config.py:148](tools/fastllm_pytools/parallel_config.py#L148).
- **[Prefill and decode disaggregation](docs/pd_disaggregation/RUNNING.md)** lets you allocate GPUs separately to the two stages. The prefill service builds the KV cache. C++ transfers it using CUDA IPC and asynchronous GPU copies. The decode service recomputes the last prompt token and generates all output tokens. Check that the participating devices support peer access. See the [PD design](docs/pd_disaggregation/README.md) and [pd_cuda.cpp:213](src/distributed/pd_cuda.cpp#L213).

## Thread backend

For quantized checkpoints or mixed CPU/GPU inference, open a new terminal and use a separate virtual environment. Build the local package with its native shared library from the repository root. Clear the process package path so that it cannot shadow the installed package. See [CMakeLists.txt:956](CMakeLists.txt#L956).

```bash
python3 -m venv "$HOME/.venvs/weaveinfer-thread"
source "$HOME/.venvs/weaveinfer-thread/bin/activate"
unset PYTHONPATH
cmake -S . -B build-thread -DUSE_CUDA=ON -DCUDA_ARCH=native -DUSE_NUMAS=OFF
cmake --build build-thread --target weaveinfer_tools -j 4
python -m pip install ./build-thread/tools
ftllm run "$HOME/models/Qwen3-1.7B" --device cuda
```

### Common options

| Task | Thread backend options |
| --- | --- |
| Choose devices | Use `--device cuda` or `--device cpu`. For compatible MoE models, add `--moe_device cpu` to place experts on the CPU |
| Select precision | Set the weight type with `--dtype` and override it for experts with `--moe_dtype`. See [per-layer precision](docs/dtype_config.md) |
| Choose an entry point | `ftllm tui` opens the deployment wizard, `ftllm webui` starts the web UI, `ftllm serve` starts the API and `ftllm export` exports a model |

For [NUMA placement](docs/mixforward.md), install the NUMA development library and build with `-DUSE_NUMAS=ON`. To export quantized weights, use a new output directory, for example `ftllm export "$HOME/models/Qwen3-1.7B" -o "$HOME/models/Qwen3-1.7B-INT4" --dtype int4 -t 16`.

[CLI reference](docs/english_demo_arguments.md) · [Models](docs/models.md) · [Custom models](docs/english_custom.md) · [CPU weight offload](docs/cpu_offload/IMPLEMENTATION_CHECKLIST.md) · [FAQ](docs/faq.md)

Some guides below retain FastLLM names and installation instructions. Use the source build above for this repository.

[Qwen3](docs/qwen3.md) · [DeepSeek](docs/deepseek.md) · [ROCm](docs/rocm.md) · [TFACC](docs/tfacc.md) · [Release history](docs/version.md)

### Tool calling

For the thread server, select a parser with `--tool_call_parser` and provide a matching model template with `--chat_template`. See [util.py:578](tools/fastllm_pytools/util.py#L578) and [tool calling examples](test/toolcall/README.md).

## Quantization and kernels

These quantization paths apply to the thread backend. The example's `CUDA_ARCH=native` setting leaves some specialized kernels disabled. Choose the target for your weights, GPU and CUDA version. For example, the SM90 CUTLASS FP8 path requires `-DCUDA_ARCH=90a`. See [CMakeLists.txt:316](CMakeLists.txt#L316).

| Compute path | What the guide covers |
| --- | --- |
| [FP8 / INT8 W8A8](test/w8a8/README.md) | Activation quantization, weight and scale layouts, and GEMM backend selection |
| [NVFP4 W4A4](test/nvfp4/README.md) | Dense and grouped MoE GEMM, and fused SwiGLU with activation quantization. The grouped path currently excludes EP |
| [Machete](test/machete/README.md) | W4A16 and W8A16 weight preparation and GEMM on SM90a |

[Performance reports](docs/performance/README.md) identify comparable runs by model, hardware, concurrency and cache settings. Prefix cache consistency and end-to-end batch invariance for Attention DP/EP remain open. See the [validation tracker](project/TODO.md#attention-dp-ep-checklist).

## Credits and license

WeaveInfer builds on [FastLLM](https://github.com/ztxz16/fastllm) and retains the [Apache License 2.0](LICENSE). Thanks to the original authors and contributors. Third-party components retain their respective licenses and attribution. See also the [Machete notice](src/devices/cuda/linear/machete/NOTICE.md).

| Area | Projects and references |
| --- | --- |
| Neural network operators and models | [PyTorch](https://github.com/pytorch/pytorch) · [Transformers](https://github.com/huggingface/transformers) |
| Quantization and attention | [llama.cpp](https://github.com/ggml-org/llama.cpp) · [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) |
| SM70 AWQ kernels | [TurboMind / LMDeploy](https://github.com/InternLM/lmdeploy/tree/main/src/turbomind) · [1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM/blob/main/csrc/quantization/awq/awq_sm70_gemm.cu) |
| MoE thread scheduling and NUMA | [KTransformers 0.3](https://zhuanlan.zhihu.com/p/1900318746402329329) · [KTransformers](https://github.com/kvcache-ai/ktransformers/blob/main/csrc/ktransformers_ext/cpu_backend/backend.cpp) · [Lvllm](https://github.com/guqiong96/Lvllm/blob/main/csrc/lk/moe.cpp) |
| Tool parsing and JSON | [vLLM](https://github.com/vllm-project/vllm/tree/main/vllm/entrypoints/openai/tool_parsers) · [json11](https://github.com/dropbox/json11) |
