"""完整模型副本 DP：Python 只管理副本和请求，前向、采样及 TP 通信仍在 C++/CUDA。"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import select
import socket
import subprocess
import threading
import time
import uuid

from .worker_recovery import RequestRecoveryFailed, SubmissionUnavailable
from .parallel_config import build_parallel_plan
from .process_tp import ProcessTPModel, validate_options
from .qwen3_process_chat import validate_request, visible_tokens
from .qwen3_process_session import BACKEND, GenerationCancelled
from .tp_process_utils import GroupCleanupTimeout, native_environment, wait_group_exit


class ReplicaUnavailable(RuntimeError):
    """/** 一次执行所依赖的普通 DP 副本失联。调用方不得重试已交给该副本的生成。 */"""


class ProcessDPModel:
    """/**
     * 管理互斥 GPU 上的完整模型副本；每个副本有独立协调器、TP worker 和 KV。
     * 单副本 HTTP 显式配置重建时也复用本池。EP 组整体是一个路由目标，归属卡由 C++ 协调器选择。
     * 全部副本就绪后才接受请求；三种策略都固定请求归属并在健康副本上排队。
     * 启动失败回收已启动副本。运行中隔离失联副本，已交付执行的请求不自动重试。
     * 调用者须使用上下文管理器或 close；Token 回调不得重入生成或关闭模型。
     */"""

    tp_backend = 'process'
    backend = BACKEND
    accepts_submission_uuid = True  # 仅供入口向本地副本池交接服务端 UUID，原生透传能力由各副本握手决定。

    def __init__(self, args, *, _single_devices=None):
        from .util import load_model_args

        load_model_args(args)
        self.enable_metrics = getattr(args, "enable_metrics", False)
        validate_options(args, allow_dp=True)
        if getattr(args, 'dp', 1) <= 1 and getattr(args, 'dp_restart_limit', None) is None:
            raise ValueError('ProcessDPModel requires DP>1; use the model factory for DP=1')
        self.plan = build_parallel_plan(args, single_devices=_single_devices)
        self.dp_size = self.concurrency = self.plan['dp_size']
        self.tp_size = self.plan['tp_size']  # 专家组的 Attention TP 始终为 1，不能用它推算组内进程数。
        self.attention_dp_size = self.plan['attention_dp_size']  # 本次服务固定的 Attention 副本数。
        self.ep_size = self.plan['ep_size']  # 每个协调器负责的专家组规模，普通 TP 为 1。
        self.routing = self.plan['dp_routing']  # EP 时由本组原生协调器在准入阶段执行此策略。
        self.timeout = getattr(args, 'tp_timeout', 180)
        self.request_log = getattr(args, 'tp_request_log', 'on') == 'on'
        self.output = Path(getattr(args, 'tp_output', 'process-tp-results')).resolve() / (
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_dp_' + uuid.uuid4().hex[:8])
        self.output.mkdir(parents=True, exist_ok=False)
        self._condition = threading.Condition()
        self._close_lock = threading.Lock()
        self._status, self._failure = 'starting', None
        self._maintenance = False
        self._worker_down = set()  # 协调器仍存活、仅 Worker 组不可用的副本，禁止在此期间重启其协调器。
        self._isolated = {}  # rank -> 本次失联原因，停止新提交后保留至本副本实例销毁。
        self._cleanup_errors = {}  # rank -> 无法确认进程组退出的原因，隔离和回收成功分别记录。
        self._monitor = None  # 全部副本首次就绪后启动的 Python 服务监督线程，关停时先唤醒再回收。
        self._wake = None  # 服务独占的本地通知套接字对，复用同一唤醒处理隔离、执行位归还及停服。
        self._restart_limit = getattr(args, 'dp_restart_limit', None) or 0  # 显式指定的每副本总尝试上限，未配置不重建。
        self._restart_interval = (getattr(args, 'dp_restart_interval_ms', None) or 0) / 1000  # 回收确认后等待秒数。
        self._starting = {}  # 已启动但尚未完成握手的候选会话，仅供停服解除等待，禁止用于路由。
        self._attempts = [0] * self.dp_size  # 按固定副本编号累计已开始的重建次数，成功不重置。
        self._recovering = set()  # 仍能重建的隔离副本，只有已接收但未提交的请求可以等待。
        self._cleanup_started = set()  # 已为本代实例提交清理任务的副本，新会话发布时解除。
        self._recovery_log_errors = {}  # 按副本保留日志写入失败，诊断异常不能触发再次重建。
        self._recovery_errors = {}  # 最近一次重建失败原因，新实例通过就绪检查后清除。
        self._recovery_pool = None  # 仅在监测到故障时创建清理线程，停服时等待在途任务退出。
        self._executing = {}  # 副本编号 -> 已交付且未收尾的预约号集合。最后一个调用归还才允许维护或重建。
        self._next_rank = 0  # 下次按副本编号环形扫描的起点，在调度锁内更新。
        self._next_id = 1  # 本副本池内下一张预约的唯一序号。
        self.replicas = []
        self._prefixes = [[] for _ in range(self.dp_size)]
        self._queues = [deque() for _ in range(self.dp_size)]
        self._reservations = {}  # 副本池内的递增调度号 -> 预约，撤销或归还执行位时移除。
        self._reserved_uuids = set()  # 跨副本的排队及执行中 UUID，和预约表受同一条件锁保护。
        self._worker_views = {}  # 各副本上次用于刷新路由的握手，独立跟踪同时完成的组重建。
        self._loads = [None for _ in range(self.dp_size)]
        self._replica_args = copy.deepcopy(args)  # 首次启动时冻结单副本配置，重建时不读取调用者的后续改动。
        self._replica_args.dp, self._replica_args.tp = 1, str(self.tp_size)
        self._replica_args.dp_routing = self.routing if self.ep_size > 1 else 'round_robin'
        self._replica_args.dp_restart_limit = self._replica_args.dp_restart_interval_ms = None
        self._environment = native_environment()  # 冻结原 CUDA 设备顺序，不保留服务授权凭据。
        self._environment.setdefault('USE_TORCH', '0')
        from .hicache import startup_config
        self._cache_config = startup_config(args, self.plan["total_gpus"], allow_disk=True)  # 统一沿用首次启动的分层缓存配置。

        try:
            for rank in range(self.dp_size):
                replica = self._create_replica(rank)
                self.replicas.append(replica)
                if rank == 0:
                    # 服务层可在首个副本重建后继续持有首个分词器。锁和分词器始终成对保留。
                    self.hf_tokenizer, self._text_lock = replica.hf_tokenizer, replica._text_lock
                    self.backend = replica.backend  # 固定为本副本的模型及 TP 规模，所有后续握手均须匹配。
                    self._uses_executor = replica._uses_executor  # 首个副本固定公共执行协议，所有副本须通过独立握手。
                    self._text_config = replica._text_config  # 词表与特殊 Token 由文本配置给出。
                    if self._uses_executor and self.routing == 'prefix':
                        raise ValueError('Qwen3.5 DP prefix routing requires a native prefix directory')
                elif (replica.model_path != self.replicas[0].model_path or
                      replica.config != self.replicas[0].config or replica.backend != self.backend):
                    raise RuntimeError('inconsistent DP replica model configuration')
                else:
                    self._bind_text_lock(replica)
                replica.session.start()

            # 先让全部原生进程开始加载，再按固定 rank 收集 ready；完成顺序不改变设备映射。
            for replica in self.replicas:
                replica.session.wait_ready()
                self._check_replica(replica)
            if self.routing == 'prefix':
                for rank in range(self.dp_size):
                    self._refresh_prefixes(rank)
            if self.routing == 'load':
                for rank, replica in enumerate(self.replicas):
                    self._loads[rank] = copy.deepcopy(replica.session.load_state)
                    replica.session.load_observer = lambda state, rank=rank, session=replica.session: (
                        self._update_load(rank, session, state))

            first = self.replicas[0]
            self.model_path, self.config = first.model_path, first.config
            self.devices = [replica.devices for replica in self.replicas]
            self.ready = self._ready_snapshot(self.replicas)
            self._recovery_pool = ThreadPoolExecutor(max_workers=self.dp_size, thread_name_prefix='dp-recovery')
            (self.output / 'allocation.json').write_text(json.dumps(self.plan, ensure_ascii=False, indent=2))
            (self.output / 'replicas.ready.json').write_text(json.dumps(self.ready, ensure_ascii=False, indent=2))
            self._wake = socket.socketpair()
            self._wake[1].setblocking(False)
            for rank, replica in enumerate(self.replicas):
                if "worker_epoch" in replica.ready:
                    self._worker_views[rank] = self.ready["replicas"][rank]["ready"]
                    replica.session.worker_observer = self._wake_for_workers
            self._status = 'ready'
            self._monitor = threading.Thread(target=self._supervise, name="dp-coordinators", daemon=True)
            self._monitor.start()
            args.path = str(self.model_path)
        except BaseException as error:
            try:
                self.close()
            finally:
                self._status = 'failed'
                (self.output / 'startup.failure.json').write_text(json.dumps(
                    dict(status='FAIL', error=f'{type(error).__name__}: {error}'), ensure_ascii=False))
            raise

    def _create_replica(self, rank):
        """/** 按首次启动保留的逻辑设备和配置创建全新会话，不复用旧套接字、缓存或协议序号。 */"""
        assignment = self.plan['replicas'][rank]
        devices = [device['logical_id'] for device in assignment['devices']]
        options = copy.deepcopy(self._replica_args)
        options.tp_output = str(self.output / f"replica-{rank}")
        expert = dict(_expert_plan=copy.deepcopy(self.plan)) if self.ep_size > 1 else {}
        return ProcessTPModel(options, _device_ids=devices, _environment=self._environment,
                              _defer_startup=True, _cache_config=self._cache_config, **expert)

    def _bind_text_lock(self, replica):
        """/**
         * 在发布新副本前为同一个分词器实例复用已有锁。不同实例继续独立分词与解码。
         * @param replica 尚未接单的副本。重建时调用者持有池调度锁，只绑定引用，不等待分词。
         */"""
        for owner in (self, *self.replicas):
            if owner is not replica and replica.hf_tokenizer is owner.hf_tokenizer:
                replica._text_lock = owner._text_lock
                return

    def _ready_snapshot(self, replicas):
        """/** 在完整核验后整体替换健康接口展示的副本和 Worker 身份，保留旧记录供诊断。 */"""
        reports = [replica.ready for replica in replicas]
        workers = [dict(worker, dp_rank=rank) for rank, report in enumerate(reports)
                   for worker in report['workers']]
        if len(workers) != self.plan['total_gpus'] or len({worker['pid'] for worker in workers}) != len(workers):
            raise RuntimeError('DP replicas share worker PIDs')
        ready = dict(event='ready', status='PASS', backend=self.backend, dp_size=self.dp_size,
                     tp_size=self.tp_size, model_load_count=self.dp_size, dp_routing=self.routing,
                     cancellation='request_id_datagram', token_events=True, workers=workers,
                     replicas=[dict(dp_rank=rank, devices=replica.session.devices,
                                    output=str(replica.output), ready=reports[rank])
                               for rank, replica in enumerate(replicas)])
        if self.ep_size > 1:
            ready.update(attention_dp_size=self.attention_dp_size, ep_size=self.ep_size)
        if self._uses_executor:
            # 各副本单独进行容量判断。只对外公布所有副本都能处理的控制能力。
            ready['session_multiplex'] = 1
            if all(r.get('request_deadline') == 'monotonic_ns' for r in reports):
                ready['request_deadline'] = 'monotonic_ns'
            if all('admission_policy' in r for r in reports):
                ready['admission_policy'] = copy.deepcopy(reports[0]['admission_policy'])
        return ready

    def _check_replica(self, replica):
        """/** 首次启动和重建共用相同的入口能力检查，模型及通信就绪由原生握手校验。 */"""
        if (replica.ready.get('cancellation') != 'request_id_datagram' or
                replica.ready.get('token_events') is not True):
            raise RuntimeError('all DP replicas require cancellation and token events')
        if self._uses_executor:
            if (replica.ready.get('backend') != self.backend or replica.ready.get('session_multiplex') != 1 or
                    'kv_capacity' not in replica.ready or replica.ready.get('continuous_batching') != 1):
                raise RuntimeError('missing Qwen3.5 resident replica capabilities')
            if self.routing == 'load' and replica.ready.get('load_stats') != 2:
                raise RuntimeError('Qwen3.5 load routing requires native load_stats=2')
        if self.routing == 'load' and replica.session.load_state is None:
            raise RuntimeError('load routing requires native load_stats=1; rebuild coordinator and worker')

    def _install_replica(self, rank, old, candidate):
        """/** 检查新会话的就绪证据。持锁发布整组身份和路由状态，停服后禁止接单。 */"""
        self._check_replica(candidate)
        session = candidate.session
        if (session.devices != old.session.devices or
                candidate.ready.get('session_multiplex', 0) != old.ready.get('session_multiplex', 0) or
                candidate.ready.get('request_deadline') != old.ready.get('request_deadline') or
                any(os.getpgid(w['pid']) != session._process.pid for w in candidate.ready['workers'])):
            raise RuntimeError('replacement process group or capabilities mismatch')
        prefixes = self._validated_prefixes(candidate) if self.routing == 'prefix' else []
        with self._condition:
            if self._status != 'ready' or self.replicas[rank] is not old or session.coordinator_fault():
                raise ReplicaUnavailable('replacement superseded or unavailable')
            replicas = list(self.replicas)
            replicas[rank] = candidate
            ready = self._ready_snapshot(replicas)
            if self.routing == 'load':
                self._loads[rank] = copy.deepcopy(session.load_state)
                session.load_observer = lambda state: self._update_load(rank, session, state)
            if "worker_epoch" in candidate.ready:
                self._worker_views[rank] = ready["replicas"][rank]["ready"]
                session.worker_observer = self._wake_for_workers
            self._prefixes[rank] = prefixes
            self._bind_text_lock(candidate)
            self.replicas[rank] = candidate
            self.ready = ready
            del self._isolated[rank]
            self._cleanup_started.discard(rank)
            self._recovery_errors.pop(rank, None)
            self._recovering.discard(rank)
            self._condition.notify_all()
            self._notify_monitor()

    @staticmethod
    def _reap_replica(replica):
        """/** 只对所属进程组执行清理。旧组或登记的 Worker 仍存在时保留隔离，不复用设备。 */"""
        session = replica.session
        session.discard_failed_group()
        try:
            os.killpg(session._process.pid, 0)
        except ProcessLookupError:
            pass
        else:
            raise RuntimeError('old coordinator group is still present')
        for worker in getattr(session, '_workers', ()):
            try:
                os.kill(worker['pid'], 0)
            except ProcessLookupError:
                continue
            raise RuntimeError('previous worker is still present')

    def _check_rebuild_devices(self, rank, session):
        """/**
         * 在旧组回收后并行启动一次性 Worker，复用原 CUDA 可见设备及身份。
         * @param rank 首次启动计划中的副本编号。
         * @param session 已回收的旧会话，仅使用其 Worker 程序、环境和设备映射。
         * @return 全部按期回报成功返回 True，停服返回 False。检查或回收失败抛出异常并保持隔离。
         */"""
        devices = self.plan['replicas'][rank]['devices']
        if (not devices or [d['logical_id'] for d in devices] != session.devices or
                len(set(session.devices)) != len(devices)):
            raise RuntimeError('rebuild device mapping changed')

        deadline = time.monotonic() + self.timeout
        environment = native_environment(session.environment)
        probes = {}
        try:
            for device in devices:
                with self._condition:
                    if self._status != 'ready':
                        return False
                index = device['logical_id']
                identity = uuid.UUID(device['uuid']).bytes
                if not any(identity):
                    raise RuntimeError('missing original device UUID')
                command = [str(session.worker), '--parent-pid', str(os.getpid()), '--device', str(index),
                           '--check-device-low', str(int.from_bytes(identity[:8], 'little')),
                           '--check-device-high', str(int.from_bytes(identity[8:], 'little'))]
                probes[index] = subprocess.Popen(command, env=environment,
                                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)

            pending = set(probes)
            while pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('rebuild device check timed out')
                for index in tuple(pending):
                    probe = probes[index]
                    if probe.poll() is None:
                        continue
                    os.set_blocking(probe.stdout.fileno(), False)
                    if probe.returncode or probe.stdout.read(64) != b'WEAVEINFER_DEVICE_READY\n':
                        raise RuntimeError(f'rebuild device check failed on logical GPU {index}')
                    pending.remove(index)
                with self._condition:
                    if self._condition.wait_for(lambda: self._status != 'ready', min(remaining, 0.05) if pending else 0):
                        return False
            return True
        finally:
            # 只清理由本次检查创建的直接子进程。不得向旧组或其他副本广播信号。
            for probe in probes.values():
                probe.stdout.close()
                if probe.poll() is None:
                    try:
                        probe.kill()
                    except OSError:
                        pass  # 以下面的退出确认为准，继续处理其余进程。
            deadline = time.monotonic() + 1
            unreaped = []
            for probe in probes.values():
                try:
                    probe.wait(timeout=max(0, deadline - time.monotonic()))
                except (subprocess.TimeoutExpired, OSError):
                    unreaped.append(probe.pid)
            if unreaped:
                reason = f'device checks still present: {unreaped}'
                with self._condition:
                    self._cleanup_errors[rank] = reason
                raise RuntimeError(reason)

    def _recover(self, rank, old):
        """/**
         * 在普通 DP 副本独立的任务中清理原进程组并按显式策略尝试重建。
         * 进程组清理无法确认时立即停止。每次尝试均先计数，失败时先销毁候选组。
         * @param rank 普通副本池中的固定编号，重建不改变设备分配。
         * @param old 本次隔离的实例，终态回调不能覆盖后来安装的实例。
         */"""
        pending = None
        try:
            self._reap_replica(old)
            while True:
                with self._condition:
                    if (self._attempts[rank] >= self._restart_limit or self._status != 'ready' or
                            self._condition.wait_for(lambda: self._status != 'ready', self._restart_interval)):
                        return

                try:
                    if not self._check_rebuild_devices(rank, old.session):
                        return
                except Exception as error:
                    with self._condition:
                        self._recovery_errors[rank] = str(error)
                    return

                with self._condition:
                    if self._status != 'ready':
                        return
                    self._attempts[rank] += 1
                    attempt = self._attempts[rank]

                evidence = dict(dp_rank=rank, attempt=attempt, old_pid=old.session._process.pid,
                                old_group_reaped=True, devices_checked=True, installed=False)
                candidate = None
                try:
                    candidate = self._create_replica(rank)
                    if candidate.model_path != self.model_path or candidate.config != self.config:
                        raise RuntimeError('replacement model configuration changed')
                    with self._condition:
                        if self._status != 'ready':
                            evidence['cancelled'] = True
                            return
                    candidate.session.start()
                    evidence.update(pid=candidate.session._process.pid, output=str(candidate.output))
                    with self._condition:
                        if self._status != 'ready':
                            raise ReplicaUnavailable('service stopping during replacement')
                        self._starting[rank] = candidate.session
                    try:
                        candidate.session.wait_ready()
                    finally:
                        with self._condition:
                            self._starting.pop(rank, None)

                    self._install_replica(rank, old, candidate)
                    evidence['installed'] = True
                    return
                except Exception as error:
                    evidence['error'] = str(error)
                    with self._condition:
                        self._recovery_errors[rank] = str(error)
                    if candidate is not None and getattr(candidate.session, '_process', None) is not None:
                        evidence['candidate_group_reaped'] = False
                        self._reap_replica(candidate)
                        evidence['candidate_group_reaped'] = True
                finally:
                    path = self.output / f'recovery-{rank}-{attempt}.json'
                    try:
                        path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2))
                    except OSError as error:
                        with self._condition:
                            self._recovery_log_errors[rank] = str(error)
        except Exception as error:
            if isinstance(error, GroupCleanupTimeout) and error.process is old.session._process:
                pending = error.process
            with self._condition:
                self._cleanup_errors[rank] = str(error)
        finally:
            with self._condition:
                if self.replicas[rank] is old:
                    self._recovering.discard(rank)
                    if len(self._isolated) == self.dp_size and not self._recovering:
                        self._cancel_queued(ReplicaUnavailable('no available DP replica'))
                    self._condition.notify_all()
                    self._notify_monitor()

        # 先发布终态。原监督任务在锁外限时补收，防止迟到退出的 Worker 留成僵尸。
        # 补收成功也不能改写超时记录、恢复资源额度或触发重建。
        if pending is not None:
            try:
                wait_group_exit(pending, time.monotonic() + 5)
            except (OSError, GroupCleanupTimeout) as error:
                with self._condition:
                    self._cleanup_errors[rank] += f"; late reap failed: {error}"

    @property
    def state(self):
        with self._condition:
            if self._status == 'ready':
                self._detect_faults()
                if self._failure is not None:
                    return 'failed'
                if len(self._isolated) + len(self._worker_down) == self.dp_size:
                    return 'recovering' if self._recovering or self._worker_down else 'failed'
            return self._status

    def _notify_monitor(self):
        if self._wake is not None:
            try:
                self._wake[1].send(b"1")
            except BlockingIOError:
                pass  # 已有唤醒在途，监督线程会重新读取全部故障状态。

    def _wake_for_workers(self):
        """/** 接收线程只发唤醒信号。监督线程在调度锁内统一刷新路由和身份，避免读者等待请求退出。 */"""
        with self._condition:
            if self._status == "ready":
                self._notify_monitor()

    def _detect_faults(self):
        """/** 持有调度锁时剔除失联副本。挂断只说明不能继续提交，回收另行核实。 */"""
        for rank, replica in enumerate(self.replicas):
            if rank in self._isolated:
                continue
            reason = replica.session.coordinator_fault()
            if reason:
                self._worker_down.discard(rank)
                self._isolated[rank] = reason
                self._prefixes[rank] = []
                if self._attempts[rank] < self._restart_limit:
                    self._recovering.add(rank)
                if len(self._isolated) == self.dp_size and not self._recovering:
                    self._cancel_queued(ReplicaUnavailable('no available DP replica'))
                self._condition.notify_all()
                self._notify_monitor()
            elif "worker_epoch" in replica.ready:
                if replica.session.generation_suspended:
                    if rank not in self._worker_down:
                        self._worker_down.add(rank)
                        self._condition.notify_all()
                elif rank in self._worker_down or self._worker_views.get(rank) is not replica.ready:
                    # 隔离与恢复可能在同一次唤醒前发生，仍要更新组身份和重新初始化的空闲负载。
                    self.ready = self._ready_snapshot(self.replicas)
                    self._worker_views[rank] = self.ready["replicas"][rank]["ready"]
                    self._worker_down.discard(rank)
                    self._prefixes[rank] = []
                    if self.routing == "load":
                        self._loads[rank] = copy.deepcopy(replica.session.load_state)
                    self._condition.notify_all()

    def _supervise(self):
        """/** 按连接事件监督普通 DP 副本。整组回收不能持有调度锁或阻塞健康副本。 */"""
        reader = self._wake[0]
        while True:
            poller = select.poll()
            poller.register(reader, select.POLLIN)
            with self._condition:
                if self._status != 'ready':
                    return
                self._detect_faults()
                for rank, replica in enumerate(self.replicas):
                    if rank not in self._isolated:
                        try:
                            replica.session.watch_disconnect(poller)
                        except (OSError, ValueError):
                            self._notify_monitor()  # 执行线程恰好关闭连接，下一次检查按会话终态处理。
                    elif rank not in self._cleanup_started and rank not in self._busy:
                        self._cleanup_started.add(rank)
                        self._recovery_pool.submit(self._recover, rank, replica)
            if any(fd == reader.fileno() for fd, _ in poller.poll()):
                reader.recv(4096)

    def replica_faults(self):
        """/** 健康检查仅返回身份和本地故障信息，不因单个副本失效关闭健康副本。 */"""
        with self._condition:
            if self._status == "ready":
                self._detect_faults()
            faults = [dict(dp_rank=rank, reason=reason, reaped=self.replicas[rank].session.process_group_reaped,
                         cleanup_failed=rank in self._cleanup_errors, recovering=rank in self._recovering,
                         attempts=self._attempts[rank], restart_limit=self._restart_limit,
                         restart_failed=rank in self._recovery_errors) for rank, reason in sorted(self._isolated.items())]
            for rank in sorted(self._worker_down):
                live = self.replicas[rank].ready
                faults.append(dict(dp_rank=rank, reason="worker group unavailable", recovering=True, reaped=False,
                                   cleanup_failed=False, restart_failed=False, scope="workers",
                                   worker_epoch=live["worker_epoch"], restart_limit=live["worker_restart_limit"]))
            return faults

    def _refresh_prefixes(self, rank):
        """/** 只使用原生已确认的完整目录替换本地记录；取消仍可能保留有效Prompt快照。 */"""
        self._prefixes[rank] = self._validated_prefixes(self.replicas[rank])

    @staticmethod
    def _validated_prefixes(replica):
        """/** 新旧会话各自校验目录内容，失败时禁止发布该副本的缓存命中信息。 */"""
        directory = replica.session.prefix_directory()
        if any(token >= replica.config['vocab_size'] for entry in directory for token in entry['token_ids']):
            raise RuntimeError('prefix directory token outside model vocabulary')
        return directory

    def _prefix_score(self, rank, ids):
        """/** 匹配Token前缀及RoPE起点0，至少留一个Prompt Token重算，与原生恢复边界相同。 */"""
        best = 0
        for entry in self._prefixes[rank]:
            if entry['position_begin'] != 0:
                continue
            common = 0
            for a, b in zip(entry['token_ids'], ids[:-1]):
                if a != b:
                    break
                common += 1
            best = max(best, common)
        states = getattr(self.replicas[rank].session, '_graph_state', None)
        prefix = states[0].get('prefix_cache', {}) if states else {}
        page = prefix.get('page_len', 1) if prefix.get('directory_version') == 2 else 1
        return best // page * page

    def _update_load(self, rank, session, state):
        """/** 接收会话已校验的真实KV统计，不用异步事件覆盖本地请求计数。 */"""
        with self._condition:
            if self.replicas[rank].session is session and rank not in self._isolated:
                if self._loads[rank] is None or self._loads[rank]['sampled_at'] <= state['sampled_at']:
                    self._loads[rank] = copy.deepcopy(state)

    @property
    def _busy(self):
        """/** 只读的占用副本集合，在条件锁内随最后一项执行结束而缩小。 */"""
        return self._executing.keys()

    def load_snapshot(self):
        """/** 在同一锁内读取等待/运行数和最近KV压力，供路由、日志和健康接口使用。 */"""
        with self._condition:
            result = []
            for rank in range(self.dp_size):
                waiting, running = len(self._queues[rank]), len(self._executing.get(rank, ()))
                load = self._loads[rank]
                usage = load['kv_cache_usage'] if load else 0.0
                result.append(dict(dp_rank=rank, waiting=waiting, running=running,
                    kv_cache_usage=usage if load else None, sampled_at=load['sampled_at'] if load else None,
                    score=waiting + running + waiting * 6 * max(0.0, usage - 0.5)))
            return result

    def _select_replica(self, request):
        """/** 在调度锁内按原策略选择可用副本，初次分发和确定未发送时的重新选择共用。 */"""
        snapshot = self.load_snapshot()
        candidates = [(self._next_rank + offset) % self.dp_size for offset in range(self.dp_size)]
        candidates = [r for r in candidates if r not in self._isolated and r not in self._worker_down]
        if not candidates:
            raise ReplicaUnavailable('no available DP replica')
        # 已预约但尚未取得执行位的队首同样占用副本。全部忙时仍在选定副本 FIFO 等待。
        idle = [r for r in candidates if r not in self._busy and not self._queues[r]]
        choices = candidates if self.routing == 'load' else (idle or candidates)
        scores = {}
        if self.routing == 'load':
            rank = min(choices, key=lambda item: snapshot[item]['score'])
        elif self.routing == 'prefix':
            if request is None:
                raise ValueError('prefix routing requires tokenized request')
            scores = {rank: self._prefix_score(rank, request['token_ids']) for rank in choices}
            rank = max(choices, key=lambda item: scores[item])
        else:
            rank = choices[0]

        # 从首个可选副本前进一位，跳过本轮不可选的编号。评分胜出的位置不改变轮转顺序。
        self._next_rank = (choices[0] + 1) % self.dp_size
        return rank, dict(policy=self.routing, replicas=snapshot, selected_score=snapshot[rank]['score'],
                          idle_ranks=idle, estimated_reused_tokens=scores.get(rank), wait_ms=0.0,
                          isolated_ranks=sorted(self._isolated.keys() | self._worker_down))

    def _reserve(self, cancel_event=None, deadline=None, request=None, *, _uuid=None, _accepted=False):
        """/**
         * 先固定提交身份，再选择副本。入口与副本池之间只传递服务端生成的标识。
         * @param cancel_event 该提交的取消信号，未提供时只检查时限。
         * @param deadline 单调时钟截止秒数，省略时使用副本池超时。
         * @param request 已校验的输入，前缀路由必须提供。
         * @param _uuid HTTP 入口生成的小写 UUID v4，无 HTTP 入口时在此生成。
         * @param _accepted 仅 HTTP 已接收并完成分词的请求可以等待副本重建，沿用原截止时间。
         * @return 本次预约，撤销或执行结束后失效。非法或重复标识不推进选卡游标。
         */"""
        key = uuid.uuid4().hex if _uuid is None else _uuid
        parsed = uuid.UUID(hex=key) if isinstance(key, str) else None
        if parsed is None or parsed.version != 4 or parsed.hex != key:
            raise ValueError("expected lowercase UUID v4")
        with self._condition:
            started = time.monotonic()
            deadline = started + self.timeout if deadline is None else deadline
            # 会话读者可在调度锁外发现断连。每次只取一次状态，避免先判断可用再用新状态拒绝已接收的请求。
            while True:
                state = self.state
                if state != 'ready' and not (_accepted and state == 'recovering'):
                    raise ReplicaUnavailable(f'DP pool is {state}; routing unavailable')
                if cancel_event is not None and cancel_event.is_set():
                    raise GenerationCancelled(dict(id=0, status='FAIL', cancelled=True, error='cancelled before DP admission'))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError('DP admission deadline exceeded')
                if state == 'ready':
                    break
                self._condition.wait(min(0.05, remaining))
            if key in self._reserved_uuids:
                raise ValueError("duplicate active DP UUID")
            rank, decision = self._select_replica(request)
            request_id, self._next_id = self._next_id, self._next_id + 1
            ticket = dict(owner=self, rank=rank, id=request_id, uuid=key, state='queued', started=started,
                          deadline=deadline, cancel=cancel_event, error=None, logged=False,
                          decision=decision)
            self._queues[rank].append(ticket)
            self._reservations[request_id] = ticket
            self._reserved_uuids.add(key)
            self._condition.notify_all()
            return ticket

    def _write_dispatch(self, ticket, record):
        """/** 每个预约只保存一份终态记录，覆盖尚未进入执行线程的撤销。 */"""
        if not ticket['logged']:
            record['uuid'] = ticket['uuid']
            if self.request_log:
                (self.output / f'dispatch-{ticket["id"]:06d}.json').write_text(
                    json.dumps(record, ensure_ascii=False, indent=2))
            ticket['logged'] = True

    def _withdraw(self, ticket, error=None):
        """/** 幂等撤销尚未执行的预约；运行中只由执行位释放路径减账。 */"""
        with self._condition:
            if ticket.get('owner') is not self:
                raise ValueError('foreign DP reservation')
            if ticket['state'] != 'queued':
                return False
            if self._reservations.get(ticket['id']) is not ticket:
                raise ValueError('foreign DP reservation')
            self._queues[ticket['rank']].remove(ticket)
            self._reservations.pop(ticket['id'], None)
            self._reserved_uuids.discard(ticket['uuid'])
            ticket['state'], ticket['error'] = 'cancelled', error
            ticket['decision']['wait_ms'] = (time.monotonic() - ticket['started']) * 1000
            try:
                self._write_dispatch(ticket, dict(dp_rank=ticket['rank'], dp_request_id=ticket['id'], status='FAIL',
                    error=str(error or 'DP reservation cancelled before execution'), dp_routing=ticket['decision']))
            except Exception as failure:
                self._failure = f'cannot finalize DP dispatch: {failure}'
            self._condition.notify_all()
            return True

    def _cancel_queued(self, error):
        """/** 整池停止时撤销全部等待预约；调用者持有调度锁。 */"""
        for ticket in list(self._reservations.values()):
            self._withdraw(ticket, error)

    @contextmanager
    def _lease(self, ticket, request, claimant, cancel_event=None):
        """/**
         * 按副本队列分派一次。仅在会话确认尚未发送时保留原预约并让调用方重新选卡。
         * @param ticket 持有原 UUID、取消信号、时限和排队起点的唯一预约。
         * @param request 已完成校验的请求，重新选择副本时用于前缀匹配。
         * @param claimant 同一次调用的私有凭据，禁止另一调用者在改派间隙领取预约。
         * @param cancel_event 生成调用的取消信号，与入口预约的取消信号同时检查。
         * @return 借用副本至本次调用退出。正常完成或提交情况不明时只结算一次。
         */"""
        if not isinstance(ticket, dict) or ticket.get('owner') is not self:
            raise ValueError('foreign DP reservation')
        rank, request_id = ticket['rank'], ticket['id']
        with self._condition:
            if (ticket.get('claimed', claimant) is not claimant or
                    (ticket['state'] == 'queued' and self._reservations.get(request_id) is not ticket)):
                raise ValueError('duplicate or foreign DP reservation')
            ticket['claimed'] = claimant
        acquired = requeue = False
        record = dict(dp_rank=rank, dp_request_id=request_id, status='PASS', dp_routing=ticket['decision'])
        try:
            with self._condition:
                while True:
                    if ticket['state'] != 'queued':
                        if ticket['error'] is not None:
                            raise ticket['error']
                        raise GenerationCancelled(dict(id=0, status='FAIL', cancelled=True, error='DP reservation cancelled'))
                    state = self.state
                    if state not in ('ready', 'recovering'):
                        raise ReplicaUnavailable(f'DP pool is {state}: {self._failure or "unavailable"}')
                    if any(event is not None and event.is_set() for event in (cancel_event, ticket['cancel'])):
                        raise GenerationCancelled(dict(id=0, status='FAIL', cancelled=True, error='cancelled in DP queue'))
                    remaining = ticket['deadline'] - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError('waiting in DP replica queue timed out')
                    if state == 'recovering':
                        self._condition.wait(min(0.05, remaining))
                        continue
                    if rank in self._isolated or rank in self._worker_down:
                        # 仍由 Python 持有的未发送请求，包含已取得执行位但在登记前遇到隔离的预约。
                        # 只移动原凭据，保留请求标识、原始排队时间、取消信号和截止时间。
                        target, decision = self._select_replica(request)
                        decision['previous_ranks'] = [*ticket['decision'].get('previous_ranks', []), rank]
                        self._queues[rank].remove(ticket)
                        rank = target
                        self._queues[rank].append(ticket)
                        ticket.update(rank=rank, decision=decision)
                        record.update(dp_rank=rank, dp_routing=decision)
                        self._condition.notify_all()
                    # 兼容会话每次只能处理一个请求。公共执行器会话由本副本 C++ 调度器决定实际准入批次。
                    available = self._uses_executor or rank not in self._busy
                    if not self._maintenance and available and self._queues[rank][0] is ticket:
                        self._queues[rank].popleft()
                        self._executing.setdefault(rank, set()).add(request_id)
                        if self._uses_executor and self._queues[rank]:
                            self._condition.notify_all()
                        ticket['state'] = 'running'
                        acquired = True
                        ticket['decision']['wait_ms'] = (time.monotonic() - ticket['started']) * 1000
                        break
                    self._condition.wait(min(0.05, remaining))
            yield rank, request_id, self.replicas[rank], ticket['decision'], ticket['uuid']
        except SubmissionUnavailable:
            if not acquired:
                raise
            # 仅登记之前的拒绝可以回到原队列。发送中断和已提交请求的错误仍走下方终态路径。
            requeue = True
        except BaseException as error:
            record.update(status='FAIL', error=f'{type(error).__name__}: {error}')
            if hasattr(error, 'report'):
                error.report = dict(error.report, dp_rank=rank, dp_request_id=request_id, dp_routing=ticket['decision'])
            if isinstance(error, RequestRecoveryFailed):
                raise  # 保留组级终止时按原 UUID 生成的错误凭据，不重派已经提交的请求。
            if acquired and isinstance(error, Exception) and self.replicas[rank].state == 'failed':
                raise ReplicaUnavailable(f'DP replica {rank} failed: {error}') from error
            raise
        finally:
            with self._condition:
                try:
                    if acquired and self._status == 'ready':
                        self._detect_faults()
                        if requeue:
                            self._queues[rank].appendleft(ticket)
                            ticket['state'] = 'queued'
                        elif rank not in self._isolated and self.routing == 'prefix':
                            self._refresh_prefixes(rank)
                    if not requeue:
                        self._write_dispatch(ticket, record)
                except Exception as error:
                    self._failure = f'cannot finalize DP dispatch: {error}'
                    raise
                finally:
                    if acquired:
                        active = self._executing.get(rank)
                        if active is not None:
                            active.remove(request_id)
                            if not active:
                                del self._executing[rank]
                                if rank in self._isolated:
                                    self._notify_monitor()
                        if ticket['state'] != 'queued':
                            self._reservations.pop(request_id, None)
                            self._reserved_uuids.discard(ticket['uuid'])
                            ticket['state'] = 'finished'
                    else:
                        self._withdraw(ticket)
                    if self.state == 'failed':
                        self._cancel_queued(ReplicaUnavailable('DP pool failed'))
                    self._condition.notify_all()

    def generate(self, request, *, cancel_event=None, on_token=None, _uuid=None, priority=0):
        """/** 生成已编码请求；返回原生结果及全局 DP 请求编号、副本编号。 */"""
        return self._generate_reserved(None, request, cancel_event=cancel_event, on_token=on_token,
                                       _uuid=_uuid, priority=priority)

    def _generate_reserved(self, reservation, request, *, cancel_event=None, on_token=None, _uuid=None,
                           priority=0, _deadline_ns=None):
        """/** HTTP复用入队时的预约；直接调用在校验Token后预约。仅在未提交且原副本失联时改派。 */"""
        if reservation is not None and (not isinstance(reservation, dict) or reservation.get('owner') is not self):
            raise ValueError('foreign DP reservation')
        if reservation is not None and _uuid is not None and _uuid != reservation.get('uuid'):
            raise ValueError("DP reservation UUID mismatch")
        try:
            if type(priority) is not int or (priority and self.ready.get('admission_policy', {}).get('policy') != 'priority'):
                raise ValueError("invalid request priority for DP scheduling policy")
            if _deadline_ns is not None and self.ready.get('request_deadline') != 'monotonic_ns':
                raise ValueError("unsupported DP request deadline")
            request = copy.deepcopy(request)
            validate_request(request, self._text_config['vocab_size'], coordinator_length_check=self._uses_executor)
        except BaseException:
            if reservation is not None:
                with self._condition:
                    if 'claimed' not in reservation:
                        self._withdraw(reservation)
            raise
        if reservation is None:
            reservation = self._reserve(cancel_event, request=request, _uuid=_uuid)
        claimant = object()
        while True:
            with self._lease(reservation, request, claimant, cancel_event) as (rank, request_id, replica, decision, key):
                extra = dict(priority=priority, _deadline_ns=_deadline_ns) if self._uses_executor else {}
                result = replica.generate(request, cancel_event=cancel_event, on_token=on_token, _uuid=key, **extra)
                return dict(result, dp_rank=rank, dp_request_id=request_id, dp_routing=decision)

    def _prepare_request(self, query, history=None, max_length=32, top_k=0, top_p=1.0,
                         temperature=0.0, repeat_penalty=1.0, seed=0, stop_token_ids=None):
        """/** 分配前只分词一次；采用正式TP请求构造器，不在分发后改变Token或采样参数。 */"""
        # 重建可能更换首个副本，必须使用同一实例的分词器和锁。
        source = self.replicas[0]
        with source._text_lock:
            return source._request(query, history, max_length, top_k, top_p, temperature, repeat_penalty, seed, stop_token_ids)

    def response(self, query, *args, **kwargs):
        request = self._prepare_request(query, *args, **kwargs)
        report = self.generate(request)
        with self._text_lock:
            return self.hf_tokenizer.decode(visible_tokens(request, report), skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def stream_response(self, query, *args, **kwargs):
        """/** 流结束或迭代器关闭后才归还副本，复用 TP 取消与 KV 回收语义。 */"""
        request = self._prepare_request(query, *args, **kwargs)
        ticket = self._reserve(request=request)
        claimant = object()
        while True:
            with self._lease(ticket, request, claimant) as (_, _, replica, _, key):
                stream = replica._stream_request(request, _uuid=key)
                delivered = False
                try:
                    for text in stream:
                        delivered = True
                        yield text
                    return
                except SubmissionUnavailable as error:
                    if delivered:
                        raise ReplicaUnavailable("cannot reroute a started stream") from error
                    raise
                finally:
                    stream.close()

    def hierarchical_cache_stats(self):
        """独立 DP 副本的容量、计数与实际复用量均按本机合计。"""
        totals = {}
        for replica in self.replicas:
            for key, value in replica.hierarchical_cache_stats().items():
                totals[key] = totals.get(key, 0) + value
        return totals

    def clear_prefix_cache(self):
        """/** 暂停新分配并等待现有调用释放副本后清空全部快照；等待有超时。 */"""
        with self._condition:
            if not self._condition.wait_for(lambda: not self._maintenance or self.state != 'ready', self.timeout):
                raise TimeoutError('waiting for DP cache maintenance timed out')
            if self.state != 'ready':
                raise RuntimeError(f'DP pool is {self.state}')
            self._maintenance = True
        clearing = False
        try:
            with self._condition:
                if not self._condition.wait_for(lambda: not self._busy or self.state != 'ready', self.timeout):
                    raise TimeoutError('waiting for DP callers before cache clear timed out')
                if self.state != 'ready':
                    raise RuntimeError(f'DP pool is {self.state}')
                if self._isolated or self._worker_down:
                    raise ReplicaUnavailable('cannot confirm cache clearance on isolated DP replicas')
                clearing = True
            results = []
            for rank, replica in enumerate(self.replicas):
                results.append(replica.clear_prefix_cache())
                if self.routing == 'prefix':
                    self._refresh_prefixes(rank)
            return results
        except BaseException as error:
            if clearing:
                with self._condition:
                    self._detect_faults()
                    if rank in self._isolated and isinstance(error, Exception):
                        raise ReplicaUnavailable(f'DP replica {rank} lost during cache clear') from error
                    self._prefixes = [[] for _ in range(self.dp_size)]
                    self._failure = 'DP prefix cache clear failed'
            raise
        finally:
            with self._condition:
                self._maintenance = False
                self._condition.notify_all()

    def close(self):
        """/** 停止分配并并行取消、回收全部副本；重复调用安全，清理失败报错。 */"""
        with self._close_lock:
            with self._condition:
                if self._status == 'closed':
                    return
                if self._status == 'ready':
                    self._detect_faults()
                self._status = 'closing'
                for session in self._starting.values():
                    session.interrupt_startup()
                self._notify_monitor()
                self._cancel_queued(RuntimeError('DP pool closing'))
                self._prefixes = [[] for _ in range(self.dp_size)]
                self._condition.notify_all()
            if self._monitor is not None and self._monitor.ident is not None:
                self._monitor.join()
            if self._recovery_pool is not None:
                self._recovery_pool.shutdown(wait=True)
            with self._condition:
                if self._wake is not None:
                    for channel in self._wake:
                        channel.close()
                    self._wake = None

            def close_replica(rank, replica):
                if rank in self._isolated:
                    replica.session.discard_failed_group()
                replica.close()

            errors = [f'replica {rank}: {reason}' for rank, reason in self._cleanup_errors.items()]
            if self.replicas:
                with ThreadPoolExecutor(max_workers=len(self.replicas)) as pool:
                    futures = [pool.submit(close_replica, rank, replica) for rank, replica in enumerate(self.replicas)]
                    for future in futures:
                        try:
                            future.result()
                        except BaseException as error:
                            errors.append(f'{type(error).__name__}: {error}')
            with self._condition:
                # 原生工作已回收；暂停在 yield 的调用者可稍后关闭迭代器，不能阻塞停服。
                self._executing.clear()
                for ticket in self._reservations.values():
                    ticket['state'] = 'finished'
                self._reservations.clear()
                self._reserved_uuids.clear()
                self._status = 'failed' if errors else 'closed'
                self._condition.notify_all()
            (self.output / 'replicas.shutdown.json').write_text(json.dumps(
                dict(status='FAIL' if errors else 'PASS', errors=errors, restart_attempts=self._attempts,
                     recovery_errors=self._recovery_errors, recovery_log_errors=self._recovery_log_errors,
                     replicas=[dict(dp_rank=i, state=replica.state) for i, replica in enumerate(self.replicas)]),
                ensure_ascii=False, indent=2))
            if errors:
                raise RuntimeError('DP cleanup failed: ' + '; '.join(errors))

    release_memory = close

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
