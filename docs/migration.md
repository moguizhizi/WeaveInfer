# WeaveInfer 核心接口迁移

适用于使用上游旧命令或第 7 步构建产物的开发环境。请在新构建目录重新构建并安装，避免复用旧的 C++ 对象、PD 扩展和 Python 包。构建命令见[线程后端](../README.md#线程后端)和[进程后端](../README.md#快速开始)。

| 入口 | 旧名称 | 当前名称 |
| --- | --- | --- |
| C++ / CUDA C++ 命名空间 | `fastllm::` | `weaveinfer::`，公共头文件为 `weaveinfer.h` |
| Python 包 | `ftllm`、源码目录 `tools/fastllm_pytools` | `weaveinfer`、源码目录 `tools/weaveinfer` |
| 命令行 | `ftllm run`、`ftllm serve` | `weaveinfer run`、`weaveinfer serve` |
| 进程包入口 | `python -m ftllm.cli` | `python -m weaveinfer.cli` |
| 可选 Pybind11 扩展和封装包 | `pyfastllm`、`fastllm` | `pyweaveinfer`、`weaveinfer_pybind` |
| 可选转换命令 | `fastllm-convert` | `weaveinfer-convert` |

主包使用 `from weaveinfer import llm`。Python 负责命令解析、服务接口和配置，C++ 负责进程调度、模型执行和 KV 管理，GPU 计算沿用 CUDA C++ 或 Triton。GGUF 的命名空间适配只作用于对应头文件和五个编译单元，第三方源码保持原样。模型文件中的 `fastllm` 数据类型、已有 C 接口及 JNI 符号保持兼容。使用旧命名空间的 C++ 调用方需要同步更新并重新链接。

## 更新部署配置

将本项目使用的 `FASTLLM_` 和 `FT_` 环境变量前缀改为 `WEAVEINFER_`。新进程不会自动读取这两种旧前缀。同步更新启动脚本、容器、服务配置及 JSON 中的 NUMA 参数。CUDA、NCCL 等第三方环境变量沿用原名。

| 原配置 | 新配置 | 用途 |
| --- | --- | --- |
| `FASTLLM_CUDA_GRAPH` | `WEAVEINFER_CUDA_GRAPH` | CUDA Graph 开关 |
| `FASTLLM_CACHEDIR` | `WEAVEINFER_CACHEDIR` | 指定已有模型缓存目录 |
| `FASTLLM_NUMAS` | `WEAVEINFER_NUMAS` | 引擎 NUMA 数量配置 |
| `FT_NUMAS` | `WEAVEINFER_NUMA_NODES` | NUMA 设备使用的节点数量 |
| `FT_THREADS` | `WEAVEINFER_THREADS` | 线程数 |
| `FT_PD_TOKEN` | `WEAVEINFER_PD_TOKEN` | PD 内部服务认证，所有角色需一致 |
| `FT_PD_CORE_LIBRARY` | `WEAVEINFER_PD_CORE_LIBRARY` | 指定本次编译的 PD 扩展 |
| `USE_OLD_ENGINE` | `WEAVEINFER_USE_OLD_ENGINE` | 旧执行引擎开关 |

构建参数 `FASTLLM_CCCL_ROOT` 和 `FASTLLM_FETCH_CCCL` 也改用 `WEAVEINFER_` 前缀。解析启动进度的工具需将事件前缀从 `FTLLM_PROGRESS` 改为 `WEAVEINFER_PROGRESS`。

Linux 默认模型缓存和 Triton 缓存分别位于 `$XDG_CACHE_HOME/weaveinfer` 和其 `triton` 子目录，未设置 `XDG_CACHE_HOME` 时使用 `~/.cache` 作为根目录。迁移不会删除已有缓存。若要复用原模型目录，可将 `WEAVEINFER_CACHEDIR` 设为该目录的绝对路径。已有 TUI 配置可按需复制到 `$XDG_CONFIG_HOME/weaveinfer/tui_commands.json`，未设置时使用 `~/.config` 作为根目录。
