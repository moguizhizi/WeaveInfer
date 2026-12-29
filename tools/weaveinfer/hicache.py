"""KV 分层缓存启动配置。每个服务实例只采样一次本机可用量，分配和复用由 C++ 负责。"""

import argparse
import json
import math
import os
from pathlib import Path


WORKER_CONFIG = "WEAVEINFER_WORKER_HICACHE"
_CHOICES = {
    "hicache_host_memory_mode": ("cache",),
    "hicache_mem_layout": ("layer_first",),
    "hicache_write_scope": ("prompt", "all"),
    "hicache_write_policy": ("write_through", "write_through_selective", "write_back"),
    "hicache_eviction_policy": ("lru", "arc"),
    "hicache_io_backend": ("auto", "direct", "kernel"),
}
_SWITCHES = ("enable_hierarchical_cache", "enable_metrics")
_FRACTION = "hicache_host_memory_fraction"
_INTERVAL = "prefix_cache_snapshot_interval_tokens"
_BUFFER_ONLY_ERROR = "invalid choice: 'buffer_only' requires L3 support (choose 'cache')"
DISK_OPTIONS = ("hicache_disk_dir", "hicache_disk_bytes")
OPTIONS = (*_SWITCHES, _FRACTION, _INTERVAL, *_CHOICES, *DISK_OPTIONS)


def _fraction(value):
    """解析占比，拒绝 NaN、无穷大及区间外的值。"""
    number = float(value)
    if not 0 < number <= 1:
        raise argparse.ArgumentTypeError("expected a finite fraction in (0, 1]")
    return number


def _interval(value):
    """快照位置与正式推理的 Token 长度均使用有符号 32 位整数。"""
    number = int(value)
    if not 0 < number <= 2147483647:
        raise argparse.ArgumentTypeError("expected a positive int32 token count")
    return number


def _host_mode(value):
    """/** 说明中转模式对 L3 的依赖，其余取值仍由正式选项列表校验。 */"""
    if value == "buffer_only":
        raise argparse.ArgumentTypeError(_BUFFER_ONLY_ERROR)
    return value


def add_arguments(parser):
    """注册正式模型及服务入口共用的分层缓存参数，保留原有按页间隔入口。"""
    group = parser.add_argument_group("KV 分层缓存", "按完整 KV 页或线性状态快照复用本机 CPU 缓存")
    group.add_argument("--enable-hierarchical-cache", "--enable-hicache", action="store_true",
                       help="启用 GPU 与本机 CPU 两级 KV 缓存配置，默认关闭")
    group.add_argument("--enable-metrics", action="store_true", help="独立的服务指标开关，默认关闭")
    group.add_argument("--hicache-host-memory-fraction", type=_fraction, default=0.8,
                       help="预留 10 GiB 后的本机合计预算占比，默认 0.8")
    group.add_argument("--hicache-disk-dir", help="Qwen3.5 稠密 TP 或 TP=1 的 MoE 进程后端临时前缀文件所在的已有绝对目录")
    group.add_argument("--hicache-disk-bytes", type=int, help="本实例磁盘前缀数据总字节上限，须与目录一起设置")
    for key, choices in _CHOICES.items():
        group.add_argument("--" + key.replace("_", "-"), choices=choices, default=choices[0],
                           type=_host_mode if key == "hicache_host_memory_mode" else None,
                           help="默认 %(default)s")
    intervals = group.add_mutually_exclusive_group()
    intervals.add_argument("--prefix_cache_snapshot_interval_pages", "--prefix-cache-snapshot-interval-pages",
                           type=int, default=-1, help="按页设置前缀快照间隔")
    intervals.add_argument("--prefix-cache-snapshot-interval-tokens", type=_interval,
                           help="按已计算 Token 数设置间隔，混合模型须为实际页长的整数倍")


def configuration(args):
    """复核 CLI、模型 JSON 和程序化入口。返回与具体进程和物理页号无关的配置。"""
    result = {}
    for key in _SWITCHES:
        value = getattr(args, key, False)
        if type(value) is not bool:
            raise ValueError(f"--{key.replace('_', '-')} must be boolean")
        result[key] = value

    if result["enable_hierarchical_cache"] and getattr(args, "prefix_cache", "") == "false":
        raise ValueError("--enable-hierarchical-cache requires prefix caching")
    fraction = getattr(args, _FRACTION, 0.8)
    if type(fraction) not in (int, float) or not 0 < fraction <= 1 or not math.isfinite(fraction):
        raise ValueError("--hicache-host-memory-fraction must be in (0, 1]")
    result[_FRACTION] = float(fraction)
    for key, choices in _CHOICES.items():
        value = getattr(args, key, choices[0])
        if value not in choices:
            if key == "hicache_host_memory_mode" and value == "buffer_only":
                raise ValueError(f"--hicache-host-memory-mode: {_BUFFER_ONLY_ERROR}")
            raise ValueError(f"--{key.replace('_', '-')} must be one of {choices}")
        result[key] = value

    directory, capacity = (getattr(args, key, None) for key in DISK_OPTIONS)
    if directory is not None or capacity is not None:
        if not result["enable_hierarchical_cache"] or result["hicache_write_policy"] == "write_back":
            raise ValueError("disk prefixes require write-through hierarchical caching")
        if not isinstance(directory, str) or "\0" in directory or not os.path.isabs(directory) or not os.path.isdir(directory):
            raise ValueError("--hicache-disk-dir must be an existing absolute directory")
        if type(capacity) is not int or not 0 < capacity < 1 << 63:
            raise ValueError("--hicache-disk-bytes must be a positive int64")
        result["hicache_disk_dir"] = directory
        result["hicache_disk_bytes"] = str(capacity)

    tokens = getattr(args, _INTERVAL, None)
    if tokens is not None:
        if type(tokens) is not int or not 0 < tokens <= 2147483647:
            raise ValueError("--prefix-cache-snapshot-interval-tokens must be a positive int32")
        if getattr(args, "prefix_cache_snapshot_interval_pages", -1) != -1:
            raise ValueError("snapshot token and page intervals are mutually exclusive")
        result[_INTERVAL] = tokens
    return result


def _read_bytes(path):
    """读取非负的 cgroup 字节计数，缺失或损坏时拒绝扩大可用额度。"""
    value = path.read_text().strip()
    if not value.isdecimal():
        raise ValueError(f"invalid memory counter in {path}")
    return int(value)


def available_host_bytes(root=Path("/")):
    """在创建本机副本之前读取 Linux 主机及可见的 cgroup v1/v2 祖先限额。

    root 仅供测试传入隔离的系统文件快照。容器命名空间可能将本组挂载为根。
    未知的有限额度不允许回退为整机可用量。
    """
    available = None
    for line in (root / "proc/meminfo").read_text().splitlines():
        fields = line.split()
        if fields[:1] == ["MemAvailable:"] and len(fields) == 3 and fields[2] == "kB" and fields[1].isdecimal():
            available = int(fields[1]) * 1024
            break
    if available is None:
        raise ValueError("missing MemAvailable in /proc/meminfo")

    for line in (root / "proc/self/cgroup").read_text().splitlines():
        _, controllers, group = line.split(":", 2)
        if controllers and "memory" not in controllers.split(","):
            continue
        v2 = not controllers
        mount = root / ("sys/fs/cgroup" if v2 else "sys/fs/cgroup/memory")
        if not mount.is_dir():
            raise ValueError(f"missing cgroup mount {mount}")
        current = mount / os.path.normpath("/" + group).lstrip("/")
        if not current.is_dir():
            current = mount
        while True:
            limit = current / ("memory.max" if v2 else "memory.limit_in_bytes")
            if limit.exists():
                raw = limit.read_text().strip()
                if not (v2 and raw == "max"):
                    if not raw.isdecimal():
                        raise ValueError(f"invalid memory limit in {limit}")
                    used = _read_bytes(current / ("memory.current" if v2 else "memory.usage_in_bytes"))
                    available = min(available, max(0, int(raw) - used))
            elif not v2:
                raise ValueError(f"missing cgroup limit {limit}")
            if current == mount:
                break
            current = current.parent
    return available


def startup_config(args, local_processes=1, *, allow_disk=False):
    """每个实例调用一次。线程后端在同一进程共用预算，进程后端按本机所有 worker 均分。"""
    config = configuration(args)
    if type(local_processes) is not int or not 1 <= local_processes <= 2147483647:
        raise ValueError("invalid local process count")
    if "hicache_disk_bytes" in config:
        if not allow_disk:
            raise ValueError("disk prefixes require Qwen3.5 dense TP or MoE with TP=1")
        if int(config["hicache_disk_bytes"]) < local_processes:
            raise ValueError("disk prefix budget must cover all local workers")
    enabled = config["enable_hierarchical_cache"]
    if not enabled and not config["enable_metrics"] and _INTERVAL not in config:
        return None
    if enabled:
        try:
            # 按十进制字符串跨进程传递，避免大整数字节数被 JSON 浮点数舍入。
            config["available_bytes"] = str(available_host_bytes())
        except (OSError, ValueError) as error:
            raise ValueError(f"cannot determine local HiCache memory budget: {error}") from error
        config["local_processes"] = local_processes
    return config


def worker_environment(environment, config):
    """只修改新 worker 的环境副本，屏蔽父进程或其他实例遗留的私有配置。"""
    env = dict(environment)
    env.pop(WORKER_CONFIG, None)
    if config is not None:
        env[WORKER_CONFIG] = json.dumps(config, allow_nan=False)
    return env


def metrics_text(stats):
    """按 Prometheus 文本格式返回原始计数和可计算的比率，避免把未知值当零。"""
    values = dict(stats)
    if values.get("uptime_seconds", 0) > 0:
        tokens = values.get("ttft_count", 0) + values.get("itl_count", 0)
        values["output_tokens_per_second"] = tokens / values["uptime_seconds"]
    for name, numerator, denominator in (
        ("capacity_utilization", "used_bytes", "capacity_bytes"),
        ("hit_ratio", "matched_tokens", "lookup_tokens"),
        ("unused_evicted_ratio", "unused_evicted_bytes", "evicted_bytes"),
    ):
        if values.get(denominator, 0):
            values[name] = values.get(numerator, 0) / values[denominator]
    return "".join(f"weaveinfer_hicache_{key} {values[key]}\n" for key in sorted(values))


def is_logical_counter(key):
    """/**
     * 判断一个指标是否和请求决策一样只取普通 TP 的 Rank 0。
     * 独立 Attention 副本分别计数，传输字节、等待时间和标定样本按物理分片统计。
     * @param key worker 输出的原始计数器名称。
     * @return 普通 TP 汇总时应只取 Rank 0 的指标返回 True。
     */"""
    return (key.endswith("_tokens") or key.startswith("decisions_") or
            key in ("calibrated_choices", "fallback_choices", "cancelled_reloads"))
