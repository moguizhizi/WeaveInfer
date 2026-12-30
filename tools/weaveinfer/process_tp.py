"""WeaveInfer 正式入口的进程 TP 适配层；权重、采样和前向仍由 C++/CUDA 执行。"""

from datetime import datetime, timezone
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import sys
import threading
import uuid

from .qwen3_process_chat import (DEFAULT_GPU_MEMORY_UTILIZATION, MOE_TYPES, QWEN35_BACKEND,
                                 SESSION_EXECUTORS, QWEN35_MOE_BACKEND, gpu_memory_utilization,
                                 compat_batch_family, compat_batch_options, model_identity,
                                 model_backend, mtp_arguments, prepare_request, qwen35_backend, schedule_arguments, text_config,
                                 validate_request, visible_tokens)
from . import hicache, process_admission
from .qwen3_limits import MAX_CONTEXT_TOKENS
from .qwen3_process_session import BACKEND, GenerationCancelled, Qwen3ProcessSession


def process_devices(spec):
    """解析可见设备的逻辑编号；裸数字为卡数，不裁剪、不套用线程后端的比例分片。"""
    spec = str(spec or '').strip()
    if spec == 'auto':
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible is None:
            raise ValueError('--tp auto requires CUDA_VISIBLE_DEVICES; alternatively use --tp 2 or --tp 0,1')
        entries = visible.split(',')
        if not entries or any(not item.strip() or item.strip() == '-1' for item in entries):
            raise ValueError('CUDA_VISIBLE_DEVICES has no usable devices')
        ids = list(range(len(entries)))
    elif re.fullmatch(r'[0-9]+', spec):
        count = int(spec)
        if count > 64:
            raise ValueError('process TP supports at most 64 ranks')
        ids = list(range(count)) if count else [0]
    elif re.fullmatch(r'[0-9]+(?:,[0-9]+)+', spec):
        ids = list(map(int, spec.split(',')))
    else:
        raise ValueError('process TP requires --tp N, --tp 0,1 or --tp auto; weighted/device specs are unsupported')
    if not 1 <= len(ids) <= 64 or len(set(ids)) != len(ids) or any(i > 2147483647 for i in ids):
        raise ValueError('TP devices must be distinct nonnegative logical indices, at most 64 ranks')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and (not visible.strip() or any(i >= len(visible.split(',')) for i in ids) or
                                any(x.strip() in ('', '-1') for x in visible.split(','))):
        raise ValueError('--tp exceeds CUDA_VISIBLE_DEVICES; use logical indices, not physical GPU IDs')
    return ','.join(map(str, ids))


def native_binary(value, name):
    """只使用显式指定、包内或 PATH 中的已有产物，不触发编译或下载。"""
    if value:
        path = Path(value).expanduser().resolve()
    else:
        bundled = Path(__file__).resolve().parent / name
        found = str(bundled) if bundled.is_file() else shutil.which(name)
        if not found:
            raise ValueError(f'{name} not found; build BUILD_PROCESS_TP=ON with USE_CUDA=ON on the server, '
                             'then set --tp-binary/--tp-worker')
        path = Path(found).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f'native executable is missing or not executable: {path}')
    return path


def validate_options(args, *, allow_dp=False, allow_pd=False):
    """进程后端仅接受已实现的参数；拒绝线程后端专用配置，绝不静默忽略。"""
    from .util import make_normal_parser, add_server_args
    from .parallel_config import prepare_parallel_entry, is_attention_ep

    from .weight_offload import OPTIONS, configuration, weight_reader_count
    offload = configuration(args)
    if offload and getattr(args, "cuda_graph", False):
        raise ValueError("CPU weight offload requires Eager execution")
    prepare_parallel_entry(args)
    if getattr(args, 'dp', 1) > 1 and not allow_dp:
        raise ValueError('DP>1 requires the model factory or ProcessDPModel, not ProcessTPModel')

    if getattr(args, 'dp_restart_limit', None) is not None and not allow_dp:
        raise ValueError('coordinator restart requires the supervised model factory')

    parser = make_normal_parser('process validation')
    add_server_args(parser)
    from .pd.cli import add_service_args
    add_service_args(parser)
    defaults = vars(parser.parse_args([]))
    allowed = {'model', 'path', 'dp', 'attention_dp', 'ep', 'moe_parallel_mode', 'dp_routing', 'tp', 'tp_backend', 'tp_binary', 'tp_worker', 'tp_output', 'tp_timeout',
               'dp_restart_limit', 'dp_restart_interval_ms',
               'tp_request_timeout', 'tp_queue_size', 'tp_max_inflight_requests', 'tp_request_log', 'host', 'port',
               'model_name', 'cuda_graph', 'custom_allreduce', 'tokens', 'page_size', 'batch_invariant'}
    compat = None
    if getattr(args, "tp_compat_batch", False):
        if allow_pd or offload or getattr(args, "threads", -1) != -1:
            raise ValueError("--tp-compat-batch requires resident weights and default readers without P/D")
        if (getattr(args, "prefix_cache", "") == "true" or getattr(args, "enable_hierarchical_cache", False)
                or getattr(args, "cuda_graph", False) or getattr(args, "custom_allreduce", False)):
            raise ValueError("--tp-compat-batch requires Eager without prefix cache, HiCache or custom allreduce")
        path = Path(getattr(args, "path", "") or getattr(args, "model", "") or "").expanduser()
        compat = compat_batch_family(model_identity(path)[1])
        allowed.add("tp_compat_batch")
    mtp = getattr(args, "mtp", 0)
    if type(mtp) is not int or mtp:
        if allow_pd or is_attention_ep(args):
            raise ValueError("--mtp requires the public GPU executor")
        path = Path(getattr(args, "path", "") or getattr(args, "model", "") or "").expanduser()
        mtp_arguments(model_backend(path), mtp)
        allowed.add("mtp")
    if getattr(args, "cuda_graph_padding", True) is not True:
        path = Path(getattr(args, "path", "") or getattr(args, "model", "") or "").expanduser()
        if (args.cuda_graph_padding is not False or getattr(args, "cuda_graph", False) is not True
                or allow_pd or is_attention_ep(args) or model_backend(path) not in (QWEN35_BACKEND, QWEN35_MOE_BACKEND)):
            raise ValueError("--no-cuda-graph-padding requires executor Decode Graph")
        allowed.add("cuda_graph_padding")
    utilization = getattr(args, 'gpu_mem_ratio', DEFAULT_GPU_MEMORY_UTILIZATION)
    batch, tokens = getattr(args, 'max_batch', -1), getattr(args, 'max_batched_tokens', -1)
    if type(batch) is not int or type(tokens) is not int:
        raise ValueError("--max_batch and --max_batched_tokens must be integers")
    from . import worker_recovery
    recovery = worker_recovery.options(args)
    if recovery:
        path = Path(getattr(args, 'path', '') or getattr(args, 'model', '') or '').expanduser()
        family = compat or model_backend(path)
        if allow_pd or family not in SESSION_EXECUTORS or (is_attention_ep(args) and family != QWEN35_MOE_BACKEND):
            if "release_retry_limit" in recovery:
                raise ValueError("release retry requires a resident process executor")
            raise ValueError("worker restart requires a resident process executor")
        allowed.update(recovery)
    admission = process_admission.options(args)
    if process_admission.settings(**admission) != process_admission.DEFAULT_POLICY:
        path = Path(getattr(args, 'path', '') or getattr(args, 'model', '') or '').expanduser()
        family = compat or model_backend(path)
        if allow_pd or family not in SESSION_EXECUTORS or (is_attention_ep(args) and family != QWEN35_MOE_BACKEND):
            raise ValueError("admission policy requires a resident process executor")
        allowed.update(admission)
    if (getattr(args, 'chunked_prefill_size', -1) != -1 or getattr(args, 'threads', -1) != -1 or
            utilization != DEFAULT_GPU_MEMORY_UTILIZATION or batch not in (-1, 1) or tokens != -1):
        path = Path(getattr(args, 'path', '') or getattr(args, 'model', '') or '').expanduser()
        family = compat or model_backend(path)
        if family in SESSION_EXECUTORS and not allow_pd and (not is_attention_ep(args) or family == QWEN35_MOE_BACKEND):
            weight_reader_count(args)
            gpu_memory_utilization(family, utilization)
            schedule_arguments(family, batch, tokens, session=True)
            allowed.update({'chunked_prefill_size', 'threads', 'gpu_mem_ratio', 'max_batch', 'max_batched_tokens'})
    allowed.update(OPTIONS)
    if any(getattr(args, key, None) is not None for key in hicache.DISK_OPTIONS):
        path = Path(getattr(args, "path", "") or getattr(args, "model", "") or "").expanduser()
        family = model_backend(path)
        if (allow_pd or family not in (QWEN35_BACKEND, QWEN35_MOE_BACKEND) or
                (is_attention_ep(args) and family != QWEN35_MOE_BACKEND)):
            raise ValueError("disk prefixes require Qwen3.5 dense TP or MoE with TP=1")
    if not allow_pd:
        allowed.add('max_context_length')
    allowed.update(hicache.OPTIONS)
    if getattr(args, "prefix_cache_snapshot_interval_pages", -1) != -1:
        path = Path(getattr(args, 'path', '') or getattr(args, 'model', '') or '').expanduser()
        if not allow_pd and model_backend(path) in (QWEN35_BACKEND, QWEN35_MOE_BACKEND):
            allowed.add("prefix_cache_snapshot_interval_pages")
    if offload:
        allowed.add('threads')
    if offload.get('mode') == 'paged':
        allowed.update({'max_context_length', 'cache_dir'})
    if allow_pd:
        allowed.update({'role', 'router_managed', 'instance', 'pd_token', 'pd_growth_budget', 'pd_long_threshold',
                        'pd_model_id', 'pd_return_kv', 'pd_retention'})
    compatible = {'dtype': ('auto', 'float16'), 'atype': ('auto', 'float16'),
                  'kv_cache_dtype': ('auto', 'float16'), 'kv_cache_layout': ('auto', 'paged'),
                  'device': (None, ''), 'WEAVEINFER_ACTIVATE_NUMA': ('OFF',), 'WEAVEINFER_NUMA_THREADS': (27,),
                  'max_batch': (-1, 1), 'enable_thinking': ('', 'false'),
                  'prefix_cache': ('', 'false', 'true'), 'cache_history': ('', 'false'), 'cache_fast': ('', 'false')}
    frontend = {'command', 'version', 'prompt', 'max_new_tokens', '_model_config_loaded', '_explicit_tp_backend'}
    for key, value in vars(args).items():
        if key in allowed or key in frontend:
            continue
        if key in compatible:
            valid = value in compatible[key]
        else:
            valid = key in defaults and value == defaults[key]
        if not valid:
            if key == 'kv_cache_layout':
                raise ValueError('process backend does not support continuous KV, use --kv-cache-layout paged or auto')
            raise ValueError(f'process TP does not support {key}={value!r}; no thread fallback')
    for key in ('WEAVEINFER_PREFIX_CACHE', 'WEAVEINFER_CUDA_GRAPH', 'WEAVEINFER_CUDA_CUSTOM_ALLREDUCE',
                'WEAVEINFER_CUDA_TP2_P2P_ALLREDUCE'):
        if os.environ.get(key, '').strip().lower() not in ('', '0', 'false', 'off'):
            if key == 'WEAVEINFER_PREFIX_CACHE':
                raise ValueError('process TP rejects WEAVEINFER_PREFIX_CACHE; use --prefix-cache true')
            if key == 'WEAVEINFER_CUDA_GRAPH':
                raise ValueError('process TP rejects WEAVEINFER_CUDA_GRAPH; use --cuda-graph for Decode Graph')
            if key == 'WEAVEINFER_CUDA_CUSTOM_ALLREDUCE':
                raise ValueError('process TP rejects WEAVEINFER_CUDA_CUSTOM_ALLREDUCE; use --custom-allreduce')
            raise ValueError(f'process TP does not support {key} yet')
    for name in ('page_size', 'tokens'):
        value = getattr(args, name, -1)
        if type(value) is not int or (value != -1 and not 1 <= value <= 2147483647):
            raise ValueError(f'{name} must be -1 or a positive int32')
    if type(getattr(args, 'custom_allreduce', False)) is not bool:
        raise ValueError('custom_allreduce must be boolean')
    if type(getattr(args, 'cuda_graph', False)) is not bool:
        raise ValueError('cuda_graph must be boolean')
    if type(getattr(args, 'batch_invariant', False)) is not bool:
        raise ValueError('batch_invariant must be boolean')
    if getattr(args, 'batch_invariant', False) and not is_attention_ep(args):
        raise ValueError('batch-invariant currently requires Attention DP/EP')
    if not sys.platform.startswith('linux'):
        raise ValueError('process TP currently requires Linux + NVIDIA CUDA')
    if hasattr(args, 'max_new_tokens') and (type(args.max_new_tokens) is not int or not 1 <= args.max_new_tokens <= MAX_CONTEXT_TOKENS):
        raise ValueError(f'max-new-tokens must be in 1..{MAX_CONTEXT_TOKENS}')
    if getattr(args, 'prompt', None) is not None and (not isinstance(args.prompt, str) or not args.prompt.strip()):
        raise ValueError('prompt must be nonempty text')
    timeout = getattr(args, 'tp_timeout', 180)
    request_timeout = getattr(args, 'tp_request_timeout', 120)
    size = getattr(args, 'tp_queue_size', 8)
    limit = getattr(args, 'tp_max_inflight_requests', None)
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('tp-max-inflight-requests must be a positive integer')
    if (type(timeout) not in (int, float) or type(request_timeout) not in (int, float) or
            not math.isfinite(timeout) or not math.isfinite(request_timeout) or
            not 0 < request_timeout <= timeout or type(size) is not int or size < 1):
        raise ValueError('require 0 < tp-request-timeout <= tp-timeout and positive tp-queue-size')
    if getattr(args, 'command', None) in ('serve', 'server'):
        port = getattr(args, 'port', 8080)
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError('port must be in 0..65535')
    return compat


class ProcessTPModel:
    """/**
     * 进程推理会话。独立启动时采样本机容量，受监督副本使用父进程首次规划的设备。
     * 各 Worker 持有自己的权重和缓存分片，模型对象负责启动、关闭及异常清理。
     * 延迟启动时由副本池统一发起加载，握手通过后才发布会话。
     */"""

    tp_backend = 'process'
    backend = BACKEND

    def __init__(self, args, *, _device_ids=None, _environment=None, _defer_startup=False, _cache_config=None,
                 _expert_plan=None):
        from .util import load_model_args
        from .parallel_config import build_parallel_plan, is_attention_ep

        load_model_args(args)
        self.enable_metrics = getattr(args, "enable_metrics", False)
        compat = validate_options(args)
        moe = self.backend == 'qwen_moe_attention_dp_ep'
        expert = is_attention_ep(args) and not moe
        if _expert_plan is not None and (not expert or not _defer_startup):
            raise ValueError("supervised expert plan requires deferred expert startup")
        if expert:
            path = Path(getattr(args, "path", "") or getattr(args, "model", "") or "").expanduser()
            if model_backend(path) != QWEN35_MOE_BACKEND:
                raise ValueError('Attention DP/EP requires ProcessMoeModel through the model factory')
            if (getattr(args, "batch_invariant", False) or getattr(args, "ep", 1) not in (2, 4)
                    or _defer_startup != (_expert_plan is not None)):
                raise ValueError("Qwen3.5 MoE requires EP2/EP4 without batch-invariant or replica assignment")
            # 首次启动和重建共用监督方给出的计划，禁止按变化后的环境重新选卡。
            self.plan = build_parallel_plan(args) if _expert_plan is None else _expert_plan
            self.attention_dp_size = self.ep_size = self.plan["ep_size"]  # TP=1，每张卡各自维护 Attention 状态。
            self.routing = self.plan["dp_routing"]  # 传给原生协调器并校验握手，服务端不另设按卡等待队列。
            planned = [rank["device"]["logical_id"] for rank in self.plan["ranks"]]
            if (_defer_startup and (_device_ids != planned or self.ep_size != args.ep or
                                    len(planned) != args.ep or self.routing != args.dp_routing)
                    or not _defer_startup and _device_ids is not None):
                raise ValueError("invalid expert replica assignment")
            _device_ids = planned
        elif moe and not is_attention_ep(args):
            raise ValueError('Attention DP/EP requires ProcessMoeModel through the model factory')
        if _defer_startup and moe:
            raise ValueError('deferred startup is only supported for ordinary DP replicas')
        self.devices = process_devices(getattr(args, 'tp', '') or ('1' if _device_ids is not None else ''))
        if _device_ids is not None:
            # DP 内部分配传递逻辑编号，不能重新按裸数字卡数解析单卡编号 1。
            if (not isinstance(_device_ids, (list, tuple)) or not 1 <= len(_device_ids) <= 64 or
                    any(type(i) is not int or not 0 <= i <= 2147483647 for i in _device_ids) or
                    len(set(_device_ids)) != len(_device_ids)):
                raise ValueError('invalid allocated replica devices')
            self.devices = ','.join(map(str, _device_ids))
        self.model_path = Path(getattr(args, 'path', '') or args.model or '').expanduser().resolve()
        if not self.model_path.is_dir() or not (self.model_path / 'config.json').is_file():
            raise ValueError('process TP requires a local HF model directory; no automatic download')
        self.config = json.loads((self.model_path / 'config.json').read_text())
        expected_types = ('qwen2_moe',) if moe else ('qwen3', 'qwen2_moe', 'qwen3_5', *MOE_TYPES)
        if self.config.get('model_type') not in expected_types or self.config.get('quantization_config'):
            raise ValueError('process backend requires unquantized Qwen2 MoE' if moe else
                             'process TP requires unquantized Qwen3, Qwen3.5 dense/MoE or Qwen2 MoE')
        self._dense_qwen35 = self.config['model_type'] == 'qwen3_5'  # 固定稠密执行器能力，保持 MoE 和旧协议独立。
        if compat and compat_batch_family(self.config['model_type']) != compat:
            raise ValueError('changed compatibility model configuration')
        self._uses_executor = bool(compat) or self._dense_qwen35 or self.config['model_type'] in MOE_TYPES
        if expert and self.config['model_type'] not in MOE_TYPES:
            raise ValueError("changed Qwen3.5 MoE configuration")
        if self._uses_executor:
            from .weight_offload import configuration
            family = compat or (QWEN35_BACKEND if self._dense_qwen35 else QWEN35_MOE_BACKEND)
            if compat and (getattr(args, 'prefix_cache', '') == 'true' or
                           getattr(args, 'enable_hierarchical_cache', False) or self.enable_metrics or _cache_config):
                raise ValueError('selected executor does not support prefix cache or HiCache')
            # 受监督组由副本池同时交付逻辑设备和延迟启动标志。独立启动沿用本组公开参数。
            if (_device_ids is not None) != (_defer_startup or expert) or getattr(args, 'dp', 1) != 1:
                raise ValueError('invalid Qwen3.5 replica assignment')
            if getattr(args, 'enable_cpu_weight_offload', False) or configuration(args):
                raise ValueError('Qwen3.5 process TP does not support weight offload')
            self.backend = qwen35_backend([int(d) for d in self.devices.split(",")],
                                          cuda_graph=getattr(args, "cuda_graph", False), family=family,
                                          expert_routing=self.routing if expert else None)
        self._text_config = text_config(self.config)  # 嵌套文本词表与视觉配置分开校验。
        binary = native_binary(getattr(args, 'tp_binary', ''), 'weaveinfer_moe_generate' if moe else 'weaveinfer_tp_generate')
        worker = native_binary(getattr(args, 'tp_worker', ''), 'weaveinfer_tp_worker')
        os.environ.setdefault('USE_TORCH', '0')
        from transformers import AutoTokenizer
        self.hf_tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True,
                                                        trust_remote_code=False)
        self.output = Path(getattr(args, 'tp_output', 'process-tp-results')).resolve() / (
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8])
        self.output.mkdir(parents=True)
        self._text_lock = threading.Lock()  # 仅保护共享分词器，生成、流消费和收尾都不能占用该锁。
        self._serial_text = threading.Lock()  # 旧协议整次文本调用互斥，避免流与同步请求交叉提交。
        self._lifecycle_lock = threading.Lock()
        self._pending_cancels = []
        self._closing = False
        session_class = Qwen3ProcessSession
        session_options = dict(page_size=getattr(args, 'page_size', -1), cache_tokens=getattr(args, 'tokens', -1))
        if getattr(args, 'max_context_length', -1) != -1:
            session_options['max_context_length'] = args.max_context_length
        if self._uses_executor:
            from . import worker_recovery
            session_options.update(compat_batch_options(compat))
            if expert:
                session_options['expert_routing'] = self.routing
            if getattr(args, 'mtp', 0):
                session_options['mtp'] = args.mtp
            session_options['cuda_graph_padding'] = getattr(args, 'cuda_graph_padding', True)
            session_options.update(worker_recovery.options(args))
            session_options.update(process_admission.options(args))
            session_options['utilization'] = getattr(args, 'gpu_mem_ratio', DEFAULT_GPU_MEMORY_UTILIZATION)
            session_options['online'] = getattr(args, 'command', None) in ('serve', 'server')
            session_options['chunked_prefill_size'] = getattr(args, 'chunked_prefill_size', -1)
            session_options['max_batch'] = getattr(args, 'max_batch', -1)
            session_options['max_batched_tokens'] = getattr(args, 'max_batched_tokens', -1)
            session_options['snapshot_tokens'] = getattr(args, 'prefix_cache_snapshot_interval_tokens', None)
            session_options['snapshot_pages'] = getattr(args, 'prefix_cache_snapshot_interval_pages', -1)
        if moe:
            from .qwen_moe_process_session import QwenMoeProcessSession
            session_class = QwenMoeProcessSession
            session_options.update(routing=getattr(args, 'dp_routing', None) or 'load',
                                   queue_size=getattr(args, 'tp_queue_size', 8),
                                   batch_invariant=getattr(args, 'batch_invariant', False))
            self._serial_text = nullcontext()  # 原有 Qwen2 MoE 会话自行管理并发。
        else:
            session_options['custom_allreduce'] = getattr(args, 'custom_allreduce', False)
        from .weight_offload import worker_environment, weight_reader_count
        disk_supported = self._dense_qwen35 or self.config['model_type'] in MOE_TYPES
        cache_config = _cache_config if _defer_startup else hicache.startup_config(
            args, len(self.devices.split(",")), allow_disk=disk_supported)
        if cache_config and "hicache_disk_dir" in cache_config and not disk_supported:
            raise ValueError("disk prefixes require Qwen3.5 dense TP or MoE with TP=1")
        if (self._dense_qwen35 or self.config['model_type'] in MOE_TYPES) and cache_config:
            if cache_config["enable_metrics"]:
                raise ValueError("Qwen3.5 process TP does not support HiCache metrics")
            if not cache_config["enable_hierarchical_cache"]:
                # 单独配置的快照间隔仍通过加载指令传递。
                cache_config = None
            elif cache_config["hicache_write_policy"] == "write_back":
                raise ValueError("Qwen3.5 process TP requires a write-through HiCache policy")
        environment = hicache.worker_environment(worker_environment(args, _environment), cache_config)
        if self._uses_executor:
            environment['WEAVEINFER_WORKER_WEIGHT_READERS'] = str(weight_reader_count(args))
            if _defer_startup:
                # 本卡上下文编号只在本次会话内唯一。各副本和重建后的新进程都要使用独占的诊断目录。
                for key in ('WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR', 'WEAVEINFER_QWEN35_INDEX_TRACE_DIR',
                            'WEAVEINFER_QWEN35_RELEASE_TRACE_DIR', 'WEAVEINFER_QWEN35_PROGRESS_TRACE_DIR',
                            'WEAVEINFER_QWEN35_KV_TRACE_DIR', 'WEAVEINFER_QWEN35_RECURRENT_TRACE_DIR',
                            'WEAVEINFER_QWEN35_CONV_TRACE_DIR', 'WEAVEINFER_QWEN35_GRAPH_TRACE_DIR'):
                    if environment.get(key):
                        folder = Path(environment[key]) / self.output.parent.name / self.output.name
                        folder.mkdir(parents=True, exist_ok=True)
                        environment[key] = str(folder)
        self.session = session_class(binary, worker, self.model_path, self.devices,
                                          self.output / 'session', timeout=getattr(args, 'tp_timeout', 180),
                                          cuda_graph=getattr(args, 'cuda_graph', False),
                                          prefix_cache=(getattr(args, 'prefix_cache', '') == 'true' or
                                                        getattr(args, 'enable_hierarchical_cache', False)),
                                          request_log=getattr(args, 'tp_request_log', 'on') == 'on',
                                          environment=environment, **session_options)
        # 普通 DP 先登记副本的资源所有权，再显式启动和等待；单副本仍同步加载。
        if not _defer_startup:
            self.session.__enter__()
        args.path = str(self.model_path)

    @property
    def state(self):
        if self.session.state == "ready" and "worker_epoch" in self.session.ready:
            if self.session.coordinator_fault():
                return "failed"
            if self.session.generation_suspended:
                return "recovering"
        return self.session.state

    @property
    def ready(self):
        return self.session.ready

    @property
    def timeout(self):
        return self.session.timeout

    def generate(self, request, *, cancel_event=None, on_token=None, _uuid=None, priority=0, _deadline_ns=None):
        """提交已编码请求；采样和循环留在 C++，on_token 不得重入生成或关闭模型。"""
        # 通过正式模型工厂时也将容量拒绝与时限判定交还给已声明相应能力的原生协调器。
        native_limits = self._uses_executor and "kv_capacity" in self.session.ready
        validate_request(request, self._text_config['vocab_size'], coordinator_length_check=native_limits)
        if _deadline_ns is not None and (not native_limits or self.session.ready.get("request_deadline") != "monotonic_ns"):
            raise ValueError("unsupported request deadline")
        if type(priority) is not int or (priority and not self._uses_executor):
            raise ValueError("unsupported request priority")
        cancel_event = cancel_event if cancel_event is not None else threading.Event()
        with self._lifecycle_lock:
            if self._closing:
                raise RuntimeError('process TP model is closed')
            self._pending_cancels.append(cancel_event)
        try:
            if getattr(self.session, "accepts_round_uuid", False) is True:
                return self.session.generate(request, cancel_event=cancel_event, on_token=on_token, _uuid=_uuid)
            if self._uses_executor or self.session.ready.get("session_multiplex") == 1:
                extra = {"priority": priority} if priority else {}
                if _deadline_ns is not None:
                    extra["_deadline_ns"] = _deadline_ns
                return self.session.generate(request, cancel_event=cancel_event, on_token=on_token, _uuid=_uuid, **extra)
            return self.session.generate(request, cancel_event=cancel_event, on_token=on_token)
        finally:
            with self._lifecycle_lock:
                self._pending_cancels.remove(cancel_event)

    def _request(self, query, history, max_length, top_k, top_p, temperature, repeat_penalty, seed,
                 stop_token_ids=None):
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query must be nonempty text')
        messages = []
        for pair in history or []:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(not isinstance(x, str) for x in pair):
                raise ValueError('history must contain (user text, assistant text) pairs')
            messages.extend([dict(role='user', content=pair[0]), dict(role='assistant', content=pair[1])])
        messages.append(dict(role='user', content=query))
        return prepare_request(self.model_path, self.hf_tokenizer, None, messages=messages,
                               max_new_tokens=max_length, top_k=top_k, top_p=top_p, temperature=temperature, seed=seed,
                               stop_token_ids=stop_token_ids, repeat_penalty=repeat_penalty,
                               coordinator_length_check=self._uses_executor and "kv_capacity" in self.ready)

    def _text_submission(self):
        """/** 会话握手确认支持多请求后，文本接口允许独立提交，普通 DP 延迟启动时也按当前会话判断。 */"""
        if self._uses_executor and self.session.ready.get("session_multiplex") == 1:
            return nullcontext()
        return self._serial_text

    def response(self, query, history=None, max_length=32, top_k=0, top_p=1.0,
                 temperature=0.0, repeat_penalty=1.0, seed=0, stop_token_ids=None):
        """/** 分词和解码分别访问共享分词器，等待原生结果时保留本次调用的私有输入。 */"""
        with self._text_submission():
            with self._text_lock:
                request = self._request(query, history, max_length, top_k, top_p, temperature, repeat_penalty, seed, stop_token_ids)
            report = self.generate(request)
            with self._text_lock:
                return self.hf_tokenizer.decode(visible_tokens(request, report), skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)

    def stream_response(self, query, history=None, max_length=32, top_k=0, top_p=1.0,
                        temperature=0.0, repeat_penalty=1.0, seed=0, stop_token_ids=None):
        """/** 将文本转换为请求，复用有界流的取消、排空和KV清理语义。 */"""
        with self._text_lock:
            request = self._request(query, history, max_length, top_k, top_p, temperature, repeat_penalty, seed, stop_token_ids)
        yield from self._stream_request(request)

    def _stream_request(self, request, *, _uuid=None):
        """/** 执行已分词的正式请求；DP在分发前准备相同Token，提前关闭流仍取消并等待回收。 */"""
        from .qwen3_process_server import IncrementalTextDecoder

        with self._text_submission():
            events, cancel, done, errors = queue.Queue(maxsize=64), threading.Event(), threading.Event(), []
            decoder = IncrementalTextDecoder(self.hf_tokenizer)

            def emit(text):
                if not text or cancel.is_set():
                    return
                try:
                    events.put_nowait(text)
                except queue.Full:
                    raise RuntimeError('text stream consumer too slow')

            def on_token(token):
                if token in request.get("stop_token_ids", ()):
                    return
                with self._text_lock:
                    delta = decoder.push(token)
                emit(delta)

            def run():
                try:
                    self.generate(request, cancel_event=cancel, on_token=on_token, _uuid=_uuid)
                    with self._text_lock:
                        tail = decoder.finish()
                    emit(tail)
                except BaseException as error:
                    errors.append(error)
                finally:
                    done.set()

            thread = threading.Thread(target=run, name='process-tp-text')
            thread.start()
            try:
                while not done.is_set() or not events.empty():
                    try:
                        text = events.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    yield text
                if errors:
                    raise errors[0]
            finally:
                cancel.set()
                thread.join(self.timeout + 40)
                if thread.is_alive():
                    raise RuntimeError('text stream did not stop within session timeout')
                # 不能将取消时的协议/回收失败吞掉；正常协作取消允许复用模型。
                if errors and not isinstance(errors[0], GenerationCancelled) and self.state != 'ready':
                    raise errors[0]

    def hierarchical_cache_stats(self):
        """汇总各分片的物理字节。逻辑 Token 在 TP 内只统计一次，各 Attention 副本独立统计。"""
        values = {}
        for path in (self.output / 'session').glob('hicache-*.txt'):
            for line in path.read_text().splitlines():
                key, number = line.split()
                if (hicache.is_logical_counter(key) and
                        not hasattr(self.session, '_transport') and path.stem != 'hicache-0'):
                    continue
                values[key] = values.get(key, 0) + int(number)
        return values

    def clear_prefix_cache(self):
        """清空跨请求前缀快照；等待当前生成完成，不卸载权重。"""
        with self._lifecycle_lock:
            if self._closing:
                raise RuntimeError('process TP model is closed')
        return self.session.clear_prefix_cache()

    def release_memory(self):
        with self._lifecycle_lock:
            self._closing = True
            for cancel in self._pending_cancels:
                cancel.set()
        self.session.close()

    close = release_memory

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@contextmanager
def process_termination_scope():
    """/** CLI 主线程在模型加载/执行期间将 SIGTERM 转为异常，保证上下文回收副本。 */"""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def terminate(signum, _):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_chat(args):
    """正式 chat/run 命令；沿用聊天历史语义，每次请求重算历史，不宣称前缀缓存。"""
    from .util import make_normal_llm_model

    with process_termination_scope(), make_normal_llm_model(args) as model:
        print(f'backend={model.backend}, devices={model.devices}, logs={model.output}', file=sys.stderr)
        if args.prompt is not None:
            print(model.response(args.prompt, max_length=args.max_new_tokens))
            return
        history = []
        print("输入内容开始对话；clear 清空历史，stop 或 Ctrl-D 退出。", file=sys.stderr)
        while True:
            try:
                query = input('\nUser：')
            except EOFError:
                return
            if query.strip() == 'stop':
                return
            if query.strip() == 'clear':
                history.clear()
                continue
            if not query.strip():
                continue
            print('AI: ', end='', flush=True)
            stream = model.stream_response(query, history=history, max_length=args.max_new_tokens)
            text = ''
            try:
                for delta in stream:
                    text += delta
                    print(delta, end='', flush=True)
            finally:
                stream.close()
            print()
            history.append((query, text))


def run_server(args):
    """正式 server/serve 的进程后端；复用已有服务协议，模型创建统一走工厂。"""
    from .util import make_normal_llm_model
    from .qwen3_process_server import serve_model

    with process_termination_scope(), make_normal_llm_model(args) as model:
        return serve_model(model, model.hf_tokenizer, model.model_path, args.model_name or str(model.model_path),
                           model.output, host=args.host, port=args.port, queue_size=args.tp_queue_size,
                           request_timeout=args.tp_request_timeout,
                           max_inflight_requests=getattr(args, 'tp_max_inflight_requests', None))
