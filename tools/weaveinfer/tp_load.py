"""普通 DP 的 KV 负载协议，支持 Worker 页池统计和常驻会话确认的活动页。"""

import copy
import math
import time


def validate_load(value, world, *, idle=False, running=False, previous=None, resident_limit=None, expert_parallel=False):
    """/** 校验各worker页面计数及组内最大压力；空页池仅允许在尚未执行时出现。 */"""
    if not isinstance(value, dict):
        raise RuntimeError('missing native KV load statistics')
    workers = value.get('workers')
    if not isinstance(workers, list) or len(workers) != world:
        raise RuntimeError('invalid KV load worker count')
    usages = []
    for rank, worker in enumerate(workers):
        if not isinstance(worker, dict) or type(worker.get('rank')) is not int or worker['rank'] != rank:
            raise RuntimeError('invalid KV load worker rank')
        total, free = worker.get('total_pages'), worker.get('free_pages')
        if (type(total) is not int or type(free) is not int or not 0 <= free <= total <= 2147483647 or
                (running and total == 0) or (idle and free != total)):
            raise RuntimeError('invalid KV load page counts')
        if previous is not None and previous['workers'][rank]['total_pages'] > 0 and total == 0:
            raise RuntimeError('KV load pool disappeared before model unload')
        usages.append(1.0 - free / total if total else 0.0)
    if resident_limit is not None:
        # 每个 TP 分片覆盖同一段 Token。单池上限可不同，已确认的活动页数必须相同。
        totals = [worker['total_pages'] for worker in workers]
        # 专家组只在请求归属卡保留 KV，首版以最小池限制全组活动总量。
        occupied = [w['total_pages'] - w['free_pages'] for w in workers]
        invalid = sum(occupied) > resident_limit if expert_parallel else len(set(occupied)) != 1
        if (not totals or min(totals) != resident_limit or invalid or (running and not any(occupied)) or
                (previous and totals != [w['total_pages'] for w in previous['workers']])):
            raise RuntimeError('inconsistent resident KV load')
    usage = value.get('kv_cache_usage')
    if (type(usage) not in (int, float) or not 0 <= usage <= 1 or not math.isfinite(usage) or
            not math.isclose(usage, max(usages), rel_tol=1e-9, abs_tol=1e-9)):
        raise RuntimeError('invalid KV load usage')
    return dict(workers=copy.deepcopy(workers), kv_cache_usage=float(usage), sampled_at=time.monotonic())
