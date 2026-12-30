"""Attention DP/EP 联合轮次会话；一个控制线程驱动全部 rank，用户回调独立消费。"""

from collections import deque
from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import queue
import shlex
import socket
import threading
import time
import uuid

from .tp_session_io import decode_session_object
from .qwen3_process_chat import token_finish, validate_request
from .qwen3_limits import MAX_CONTEXT_TOKENS
from .qwen3_process_session import (Qwen3ProcessSession, GenerationCancelled,
                                    GenerationObserverError)
from .tp_process_utils import isolated_process, wait_case
from .tp_graph import validate_prefix_directory
from .moe_batch_invariant import validate_ready as validate_batch_invariant_ready

BACKEND = 'qwen_moe_attention_dp_ep'


def validate_paged_state(state, *, active=False, check_directory=True):
    """/** 校验单个副本的页池及实际后端。只接受有完整分页证据的原生进程。 */"""
    cache = state.get('prefix_cache', {})
    if cache.get('directory_version') != 2 or cache.get('cache_layout') != 'paged':
        raise RuntimeError('Attention DP/EP requires paged KV; rebuild worker and MoE coordinator')
    if check_directory:
        validate_prefix_directory(cache, required=True)
    pages = cache.get('max_pages')
    if (type(cache.get('page_len')) is not int or cache['page_len'] <= 0 or
            type(pages) is not int or pages <= 0 or type(state.get('free_pages')) is not int or
            not 0 <= state['free_pages'] <= pages or type(state.get('context_limit')) is not int or
            not 0 < state['context_limit'] <= min(MAX_CONTEXT_TOKENS, pages * cache['page_len']) or
            type(cache.get('pool_bytes')) is not int or cache['pool_bytes'] <= 0 or
            state.get('reserved_kv_bytes') != cache['pool_bytes']):
        raise RuntimeError('invalid Attention DP/EP paged KV capacity')
    if active and cache.get('attention_backend') not in ('native_paged', 'flashinfer_paged'):
        raise RuntimeError('missing paged Attention execution evidence')


class RoundTransport(Qwen3ProcessSession):
    """/** 复用有界帧与进程组回收；取消在联合轮次边界执行，不发送 dense TP 数据报。 */"""

    def __init__(self, *args, batch_invariant=False, **kwargs):
        """/** 固定本进程组计算模式；后续请求不得切换，缓存跟随既有组生命周期。 */"""
        if type(batch_invariant) is not bool:
            raise ValueError('batch_invariant must be boolean')
        super().__init__(*args, **kwargs)
        self.batch_invariant = batch_invariant
        # 直接构造卸载会话时，显式页池容量也可能只存在于 worker 私有环境中。
        env = os.environ if self.environment is None else self.environment
        config = json.loads(env.get('WEAVEINFER_WORKER_WEIGHT_OFFLOAD', '{}'))
        if self.cache_tokens == -1 and config.get('mode') == 'paged' and config.get('tokens', -1) > 0:
            self.cache_tokens = config['tokens']

    def _send_cancel(self):
        pass

    def __enter__(self):
        self._stack = ExitStack()
        self.state = 'starting'
        try:
            self.output.mkdir(parents=True, exist_ok=False)
            self._socket, child = socket.socketpair()
            self._stack.callback(self._socket.close)
            self._stack.callback(child.close)
            command = [str(self.binary), '--worker', str(self.worker), '--model', str(self.model),
                       '--devices', ','.join(map(str, self.devices)), '--session-fd', str(child.fileno()),
                       '--cuda-graph', str(int(self.cuda_graph)), '--prefix-cache', str(int(self.prefix_cache)),
                       '--timeout-ms', str(max(1, int(self.timeout * 1000)))]
            if self.page_size > 0:
                command += ['--page-size', str(self.page_size)]
            if self.max_context_length > 0:
                command += ['--max-context-length', str(self.max_context_length)]
            if self.cache_tokens > 0:
                command += ['--tokens', str(self.cache_tokens)]
            if self.batch_invariant:
                command += ['--batch-invariant', '1']
            (self.output / 'command.txt').write_text(shlex.join(command) + '\n')
            stdout = self._stack.enter_context((self.output / 'native.stdout.log').open('wb'))
            stderr = self._stack.enter_context((self.output / 'native.stderr.log').open('wb'))
            self._process = self._stack.enter_context(isolated_process(
                command, pass_fds=(child.fileno(),), stdout=stdout, stderr=stderr, env=self.environment))
            child.close()
            self.ready = self._read(time.monotonic() + self.timeout)
            workers = self.ready.get('workers', [])
            if (self.ready.get('status') != 'PASS' or self.ready.get('event') != 'ready' or
                    self.ready.get('backend') != BACKEND or self.ready.get('protocol') != 1 or
                    self.ready.get('model_load_count') != 1 or len(workers) != len(self.devices) or
                    any(w.get('rank') != i or w.get('device') != d or type(w.get('pid')) is not int or w['pid'] <= 0
                        for i, (w, d) in enumerate(zip(workers, self.devices))) or
                    len({w['pid'] for w in workers}) != len(workers)):
                raise RuntimeError('invalid Attention DP/EP startup response')
            identity = self.ready.get('round_request_identity', 0)
            if type(identity) is not int or ('round_request_identity' in self.ready and identity != 1):
                raise RuntimeError('invalid MoE request identity capability')
            if 'round_device_sampling' in self.ready:
                mode = self.ready['round_device_sampling']
                if type(mode) is not int or mode != 1 or identity != 1:
                    raise RuntimeError('invalid MoE device sampling capability')
            if 'round_sampling_backend' in self.ready:
                expected = 'gpu' if self.ready.get('round_device_sampling') == 1 else 'cpu_reference'
                if self.ready['round_sampling_backend'] != expected:
                    raise RuntimeError('inconsistent MoE sampling backend')
            validate_batch_invariant_ready(self.ready, self.batch_invariant)
            states = self.ready.get('states')
            if not isinstance(states, list) or len(states) != len(workers):
                raise RuntimeError('missing Attention DP/EP paged KV state')
            for state in states:
                validate_paged_state(state)
                if self.max_context_length > 0 and state['context_limit'] != self.max_context_length:
                    raise RuntimeError('Attention DP/EP context mismatch')
                cache = state['prefix_cache']
                page = self.page_size if self.page_size > 0 else 128
                tokens = self.cache_tokens if self.cache_tokens > 0 else state['context_limit']
                if (cache['page_len'] != page or cache['max_pages'] != (tokens + page - 1) // page or
                        state['free_pages'] != cache['max_pages'] or state['request_active']):
                    raise RuntimeError('Attention DP/EP startup KV configuration mismatch')
            (self.output / 'ready.json').write_text(json.dumps(self.ready, indent=2))
            self.state = 'ready'
            return self
        except BaseException:
            self._dispose('failed')
            raise

    def exchange(self, op, **fields):
        """/** 仅调度线程调用；协议失败后由会话关闭全部 worker。 */"""
        result = self._exchange(dict(id=self._next_id, op=op, **fields))
        if result.get('status') != 'PASS':
            raise RuntimeError(f'MoE round failed: {result}')
        if op == 'step':
            states = result.get('states', [])
            if len(states) != len(self.devices):
                raise RuntimeError('missing Attention DP/EP replica evidence')
            for state, step in zip(states, fields['steps']):
                validate_paged_state(state, active=step['action'] in (1, 2), check_directory=step['action'] == 1)
                # 非 PD 会话没有独立的在途引用，各层 K/V 的占用必须与实际历史长度一致。
                cache = state['prefix_cache']
                occupied = (state['request_tokens'] + cache['page_len'] - 1) // cache['page_len']
                if (state['free_pages'] + occupied != cache['max_pages'] or
                        state['request_kv_bytes'] * cache['max_pages'] != cache['pool_bytes'] * occupied):
                    raise RuntimeError('paged KV length, allocation and reference counts disagree')
        return result

    def close(self):
        """/** 正常关闭要求原生卸载确认、所有预留归零和进程退出；失败执行整组回收。 */"""
        try:
            self.shutdown = self.exchange('shutdown')
            if self.shutdown.get('shutdown_complete') is not True or any(
                    s['request_active'] or s['reserved_kv_bytes'] or s['workspace_bytes'] or
                    s['prefix_cache']['device_bytes'] or s['prefix_cache']['pool_bytes'] or
                    s['prefix_cache']['active_pages'] for s in self.shutdown['states']):
                raise RuntimeError('MoE shutdown leaked device resources')
            if wait_case(self._process, self.timeout) != 0:
                raise RuntimeError('MoE coordinator exited with failure')
            (self.output / 'shutdown.json').write_text(json.dumps(self.shutdown, indent=2))
        except BaseException:
            self._dispose('failed')
            raise
        self._dispose('closed')


class QwenMoeProcessSession:
    """/** 每 rank 一个请求，所有专家协同执行；队列、回调及取消不阻塞其他 rank。 */"""

    accepts_round_uuid = True  # 服务端 UUID 在本地始终保留，向旧协调器发送时省略扩展字段。

    def __init__(self, binary, worker, model, devices, output, *, timeout=1800, trace=False,
                 cuda_graph=False, prefix_cache=False, routing='load', queue_size=8,
                 request_log=True, environment=None, trace_token_positions=None, batch_invariant=False,
                 page_size=-1, cache_tokens=-1, max_context_length=-1):
        if trace_token_positions is not None:
            if (not trace or not isinstance(trace_token_positions, (list, tuple)) or
                    not trace_token_positions or any(type(x) is not int or x < 1 for x in trace_token_positions) or
                    len(set(trace_token_positions)) != len(trace_token_positions)):
                raise ValueError('trace_token_positions requires trace and unique positive 1-based positions')
            trace_token_positions = frozenset(trace_token_positions)
        if routing not in ('round_robin', 'prefix', 'load') or (routing == 'prefix' and not prefix_cache):
            raise ValueError('prefix routing requires prefix cache')
        if type(queue_size) is not int or queue_size < 1:
            raise ValueError('queue_size must be positive')
        self._transport = RoundTransport(binary, worker, model, devices, output, timeout=timeout,
            cuda_graph=cuda_graph, prefix_cache=prefix_cache, request_log=request_log, environment=environment,
            batch_invariant=batch_invariant, page_size=page_size, cache_tokens=cache_tokens,
            max_context_length=max_context_length)
        self.batch_invariant = batch_invariant
        self.concurrency = len(self._transport.devices)
        if self.concurrency not in (1, 2, 4):
            raise ValueError('Attention DP/EP requires 1, 2 or 4 ranks')
        self.config = json.loads((Path(model) / 'config.json').read_text())
        self.output, self.timeout, self.trace = Path(output), timeout, trace
        self.trace_token_positions, self._trace_round = trace_token_positions, 0
        self.cuda_graph, self.prefix_cache = cuda_graph, prefix_cache
        self.routing, self.queue_size, self.request_log = routing, queue_size, request_log
        self._condition = threading.Condition()
        self._pending, self._slots = deque(), [None] * self.concurrency
        self._stopping = self._clear = False
        self._cursor, self._job_id = 0, 0
        self.state, self.failure, self.shutdown = 'new', None, None

    def __enter__(self):
        if self.state != 'new':
            raise RuntimeError('MoE session cannot restart')
        self._transport.__enter__()
        self.ready = copy.deepcopy(self._transport.ready)
        self._states = self.ready['states']
        self.state = 'ready'
        self._thread = threading.Thread(target=self._run, name='attention-ep-rounds')
        try:
            self._thread.start()
        except BaseException:
            self._transport._dispose('failed')
            self.state = 'failed'
            raise
        return self

    def generate(self, request, *, cancel_event=None, on_token=None, teacher_forced_tokens=None, _uuid=None):
        """/**
         * 入队并在调用线程消费token；完成通知仅在rank已释放后发出。
         * 正常结束保留共享取消标志；调用线程提前退出且请求未完成时才发出清理取消。
         * @param request 当前请求的 Token 和采样参数，入队前复制。
         * @param cancel_event 入口持有的取消信号，按请求在轮次边界检查。
         * @param on_token 可选的逐 Token 回调。
         * @param _uuid 服务分配的内部 UUID，直接调用时在本地生成，独立于轮次和卡号。
         * @param teacher_forced_tokens 仅trace诊断允许的后续输入ID，长度为max_new_tokens-1。
         *        它替换下一步输入而不替换采样结果，复用正式KV/算子/通信路径；HTTP不暴露此参数。
         * @return 实际采样结果和可选logits；教师强制报告同时保留真正使用的输入历史。
         */"""
        request = decode_session_object(json.dumps(request, allow_nan=False))
        validate_request(request, self.config['vocab_size'])
        if teacher_forced_tokens is not None:
            if (not self.trace or request['eos_token_ids'] or request.get('stop_token_ids') or
                    request.get('repeat_penalty', 1) != 1 or
                    not isinstance(teacher_forced_tokens, list) or
                    len(teacher_forced_tokens) != request['max_new_tokens'] - 1 or
                    any(type(x) is not int or not 0 <= x < self.config['vocab_size'] for x in teacher_forced_tokens)):
                raise ValueError('teacher forcing requires trace, no EOS, stop IDs or penalty and exactly max_new_tokens-1 valid IDs')
            teacher_forced_tokens = list(teacher_forced_tokens)
        if on_token is not None and not callable(on_token):
            raise ValueError('on_token must be callable')
        key = uuid.uuid4().hex if _uuid is None else _uuid
        parsed = uuid.UUID(key) if isinstance(key, str) else None
        if parsed is None or parsed.hex != key or parsed.version != 4:
            raise ValueError('expected lowercase UUID v4')
        now = time.monotonic()
        job = dict(request=request, uuid=key, cancel=cancel_event if cancel_event is not None else threading.Event(),
                   done=threading.Event(), events=queue.Queue(64), tokens=[], steps=[], finish=None,
                   start=now, deadline=now + self.timeout, rank=None, error=None, observer=None,
                   forced=teacher_forced_tokens)
        with self._condition:
            if self.state != 'ready' or self._stopping:
                raise RuntimeError(f'MoE session is {self.state}: {self.failure}')
            if (any(item['uuid'] == key for item in self._pending) or
                    any(item and item['uuid'] == key for item in self._slots)):
                raise ValueError('duplicate active MoE request UUID')
            capacity = len(request['token_ids']) + request['max_new_tokens'] - 1
            if capacity > self._states[0]['context_limit']:
                raise ValueError('request exceeds Attention DP/EP KV context limit')
            if len(self._pending) + sum(j is not None for j in self._slots) >= self.queue_size + self.concurrency:
                raise ValueError('Attention DP/EP request queue is full')
            self._job_id += 1
            job['id'] = self._job_id
            if self.routing == 'load':
                order = sorted(range(self.concurrency), key=lambda rank: (rank - self._cursor) % self.concurrency)
                def score(rank):
                    waiting = sum(item.get('assigned_rank') == rank for item in self._pending)
                    active = self._slots[rank]
                    state = self._states[rank]
                    usage = 1.0 - state['free_pages'] / state['prefix_cache']['max_pages']
                    return waiting + int(active is not None) + waiting * 6 * max(0.0, usage - 0.5)
                job['assigned_rank'] = min(order, key=score)
                self._cursor = (job['assigned_rank'] + 1) % self.concurrency
            self._pending.append(job)
            self._condition.notify_all()
        try:
            while not job['done'].is_set() or not job['events'].empty():
                try:
                    token = job['events'].get(timeout=0.05)
                except queue.Empty:
                    continue
                if on_token is not None and job['observer'] is None:
                    try:
                        on_token(token)
                    except Exception as error:
                        job['observer'] = error
                        job['cancel'].set()
            if job['observer'] is not None:
                raise GenerationObserverError(job['report'], job['observer'])
            if job['error'] is not None:
                raise job['error']
            return job['report']
        finally:
            if not job['done'].is_set():
                job['cancel'].set()

    def _finish(self, job):
        """/** 保存请求级证据再通知调用方；失败报告仍保留已完成 token。 */"""
        report = dict(id=job['id'], uuid=job['uuid'], dp_request_id=job['id'], dp_rank=job['rank'], backend=BACKEND,
                      request=job['request'], token_ids=job['tokens'], steps=job['steps'],
                      teacher_forced_tokens=job['forced'],
                      status='FAIL' if job['error'] else 'PASS', finish_reason=job['finish'],
                      states=copy.deepcopy(self._states), reusable=self.state == 'ready',
                      elapsed_ms=(time.monotonic() - job['start']) * 1000,
                      queue_ms=job.get('queue_ms', (time.monotonic() - job['start']) * 1000))
        if job['error'] is not None:
            report.update(error=str(job['error']), cancelled=job['cancel'].is_set())
            if isinstance(job['error'], GenerationCancelled):
                job['error'].report = report
        job['report'] = report
        try:
            if self.request_log:
                (self.output / f"request-{job['id']:06d}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        except BaseException as error:
            job['error'] = RuntimeError(f'cannot persist MoE request: {error}')
            report.update(status='FAIL', error=str(job['error']))
            raise
        finally:
            job['done'].set()

    def _cancelled(self, job):
        if job['cancel'].is_set() or self._stopping or time.monotonic() >= job['deadline']:
            job['cancel'].set()
            job['error'] = GenerationCancelled(dict(error='cancelled, shutting down or request deadline exceeded'))
            return True
        return False

    def _rank(self, free, request):
        """/** 仅依据原生目录选择空闲 rank；匹配长度相同时按轮转打散。 */"""
        order = sorted(free, key=lambda rank: (rank - self._cursor) % self.concurrency)
        def score(rank):
            best = 0
            cache = self._states[rank]['prefix_cache']
            for entry in cache['snapshots']:
                if entry['position_begin'] != 0:
                    continue
                same = 0
                for a, b in zip(entry['token_ids'], request['token_ids'][:-1]):
                    if a != b:
                        break
                    same += 1
                best = max(best, same)
            return best // cache['page_len'] * cache['page_len']
        rank = max(order, key=score) if self.routing == 'prefix' else order[0]
        self._cursor = (rank + 1) % self.concurrency
        return rank

    def _round(self):
        """/**
         * 锁内构造准入/结束动作，锁外驱动通信组，再核验并提交各rank输出。
         * 可选trace_token_positions按请求内1-based输出位置筛选logits，只控制诊断取回；
         * 不改变请求准入、输入、KV、算子、Graph选择或采样。选择性trace仍记录所有
         * 活动轮次的联合动作和请求位置；未选择的位置不伪造logits，默认行为保持不变。
         */"""
        with self._condition:
            device_sampling = self.ready.get('round_device_sampling') == 1
            steps = [dict(action=0, token_ids=[]) for _ in self._slots]
            for rank, job in enumerate(self._slots):
                if job is None:
                    continue
                end = self._cancelled(job) or job['finish'] is not None
                if end:
                    steps[rank] = dict(action=3, token_ids=[])
                elif job['forced'] is not None:
                    steps[rank] = dict(action=2, token_ids=[job['forced'][len(job['tokens']) - 1]])
                    if device_sampling:
                        steps[rank]['teacher_forced'] = True
                else:
                    # 已下发设备采样的请求，后续只传生成步，输入由本卡上一轮的槽提供。
                    steps[rank] = dict(action=2, token_ids=[] if device_sampling else [job['tokens'][-1]])
            for job in list(self._pending):
                if self._cancelled(job):
                    self._pending.remove(job)
                    self._finish(job)
            free = [i for i, job in enumerate(self._slots) if job is None]
            while free and self._pending and not self._clear and not self._stopping:
                if self.routing == 'load':
                    job = next((item for item in self._pending if item['assigned_rank'] in free), None)
                    if job is None:
                        break
                    self._pending.remove(job)
                    rank = job['assigned_rank']
                else:
                    job = self._pending.popleft()
                    rank = self._rank(free, job['request'])
                free.remove(rank)
                self._slots[rank] = job
                job['rank'], job['queue_ms'] = rank, (time.monotonic() - job['start']) * 1000
                r = job['request']
                steps[rank] = dict(action=1, token_ids=r['token_ids'], position_begin=0,
                                   capacity=len(r['token_ids']) + r['max_new_tokens'] - 1,
                                   sampling={k: r[k] for k in ('seed', 'top_k', 'top_p', 'temperature')})
                if 'repeat_penalty' in r:
                    steps[rank]['sampling']['repeat_penalty'] = r['repeat_penalty']
            # 仅对支持身份回执的新协调器扩展轮次，空闲卡无请求，End 仍引用原请求。
            identities = None
            if self.ready.get('round_request_identity') == 1:
                identities = [job['uuid'] if job else None for job in self._slots]
                for step, key in zip(steps, identities):
                    if key is not None:
                        step['uuid'] = key
            sample_steps = None
            if device_sampling:
                expected = [len(job['tokens']) + 1 if step['action'] in (1, 2) else 0
                            for job, step in zip(self._slots, steps)]
                if any(expected):
                    sample_steps = expected
                    for step, position in zip(steps, expected):
                        if position:
                            step['sample_step'] = position
            round_trace, schedule = self.trace, None
            if self.trace_token_positions is not None:
                positions = [len(job['tokens']) + 1 if job is not None and step['action'] in (1, 2) else None
                             for job, step in zip(self._slots, steps)]
                round_trace = any(position in self.trace_token_positions for position in positions)
                self._trace_round += 1
                schedule = dict(round_1based=self._trace_round, token_positions_1based=positions,
                    request_ids=[job['id'] if job is not None else None for job in self._slots],
                    input_lengths=[len(job['request']['token_ids']) + position - 1 if position is not None else None
                                   for job, position in zip(self._slots, positions)])
        if not any(s['action'] for s in steps):
            return
        result = self._transport.exchange('step', steps=steps, trace=round_trace)
        if result.get('request_uuids') != identities:
            raise RuntimeError('MoE round request UUID mismatch')
        received = result.get('sample_steps')
        if received != sample_steps or (received is not None and any(type(i) is not int for i in received)):
            raise RuntimeError('MoE device sampling step mismatch')
        state_source = result.get('state_source')
        if 'state_source' in result and state_source not in ('inline', 'query'):
            raise RuntimeError('invalid MoE round state source')
        states, tokens = result['states'], result['token_ids']
        if len(states) != self.concurrency or len(tokens) != self.concurrency:
            raise RuntimeError('MoE round rank count mismatch')
        graph = self.cuda_graph and not any(s['action'] == 1 for s in steps) and any(s['action'] == 2 for s in steps)
        if result['execution'] != ('decode_cuda_graph' if graph else 'eager'):
            raise RuntimeError('MoE round silently changed execution backend')
        with self._condition:
            # 整轮验证完成前不能交付前几张卡的结果，也不能提前确认某个请求已结束。
            previous = self._states
            if device_sampling and len(result.get('logits', ())) != self.concurrency:
                raise RuntimeError('missing MoE sampling evidence')
            for rank, step in enumerate(steps):
                active = step['action'] in (1, 2)
                state, token = states[rank], tokens[rank]
                if (state['request_active'] != active or (active and (type(token) is not int or
                        not 0 <= token < self.config['vocab_size'])) or (not active and token is not None) or
                        state['replays'] - previous[rank]['replays'] != int(graph)):
                    raise RuntimeError(f'invalid MoE rank {rank} output or Graph evidence')
                if step['action'] == 3 and (state['request_kv_bytes'] or state['request_tokens'] or state['request_capacity']):
                    raise RuntimeError('MoE finished rank still has active KV')
                if active and round_trace:
                    values = result['logits'][rank]
                    if (not isinstance(values, list) or len(values) != self.config['vocab_size'] or
                            not all(type(x) in (int, float) and math.isfinite(x) for x in values)):
                        raise RuntimeError('invalid MoE trace logits')
                elif device_sampling and result['logits'][rank] != []:
                    raise RuntimeError('unexpected MoE device scores')

            self._states = states
            for rank, step in enumerate(steps):
                job = self._slots[rank]
                state, token = states[rank], tokens[rank]
                if step['action'] == 3:
                    self._finish(job)
                    self._slots[rank] = None
                elif step['action'] in (1, 2):
                    job['tokens'].append(token)
                    item = dict(token_id=token, round_ms=result['round_ms'], execution=result['execution'],
                                attention_backend=state['prefix_cache']['attention_backend'],
                                elapsed_ms=(time.monotonic() - job['start']) * 1000)
                    if state_source is not None:
                        item['state_source'] = state_source
                    if round_trace and (self.trace_token_positions is None or len(job['tokens']) in self.trace_token_positions):
                        item['logits'] = result['logits'][rank]
                    if device_sampling:
                        item.update(sampling_backend='gpu', sample_step=step['sample_step'],
                                    input_source='prompt' if step['action'] == 1 else
                                    ('teacher_forced' if step.get('teacher_forced') else 'device_slot'))
                    if self.trace:
                        # 记录正式调度提交的联合轮次；Begin长度尚未扣除原生Prefix命中。
                        item['joint_round'] = dict(
                            actions=[s['action'] for s in steps],
                            submitted_token_counts=[1 if s['action'] == 2 else len(s['token_ids']) for s in steps])
                        if schedule is not None:
                            item['trace_schedule'] = schedule
                    job['steps'].append(item)
                    try:
                        job['events'].put_nowait(token)
                    except queue.Full:
                        job['cancel'].set()
                    job['finish'] = token_finish(job['request'], token)
                    if not job['finish'] and len(job['tokens']) == job['request']['max_new_tokens']:
                        job['finish'] = 'length'

    def _run(self):
        """/** 单个 native/worker 故障使整组不可复用；唤醒所有等待者，关闭进程树。 */"""
        try:
            while True:
                with self._condition:
                    while not self._pending and not any(self._slots) and not self._clear and not self._stopping:
                        self._condition.wait()
                    if not any(self._slots) and self._clear:
                        result = self._transport.exchange('clear_prefix_cache')
                        self._states = result['states']
                        if any(s['prefix_cache']['entries'] or s['prefix_cache']['device_bytes'] for s in self._states):
                            raise RuntimeError('MoE prefix cache clear failed')
                        self._clear = False
                        self._condition.notify_all()
                    if self._stopping and not self._pending and not any(self._slots):
                        break
                self._round()
            self._transport.close()
            self.shutdown = self._transport.shutdown
            self.state = 'closed'
        except BaseException as error:
            self.failure, self.state = str(error), 'failed'
            try:
                self._transport._dispose('failed')
            except BaseException as cleanup:
                self.failure += f'; cleanup: {cleanup}'
            with self._condition:
                for job in list(self._pending) + [j for j in self._slots if j is not None]:
                    job['error'] = RuntimeError(self.failure)
                    try:
                        self._finish(job)
                    except BaseException as report_error:
                        job.setdefault('report', dict(status='FAIL', error=str(report_error)))
                    finally:
                        job['done'].set()
                self._pending.clear()
                self._slots = [None] * self.concurrency
        finally:
            with self._condition:
                self._condition.notify_all()

    def clear_prefix_cache(self):
        """/** 暂停准入，等待活动请求排空后清理；排队请求继续保留截止时间。 */"""
        with self._condition:
            if self.state != 'ready' or self._stopping:
                raise RuntimeError('MoE session is unavailable')
            self._clear = True
            self._condition.notify_all()
            if not self._condition.wait_for(lambda: not self._clear or self.state != 'ready', self.timeout):
                raise TimeoutError('prefix cache clear deadline exceeded')
            if self.state != 'ready':
                raise RuntimeError(self.failure)
            return copy.deepcopy(self._states)

    def close(self):
        """/** 停止准入并取消排队及活动请求；等待边界释放及原生退出。 */"""
        with self._condition:
            if self.state == 'new':
                self.state = 'closed'
                return
            self._stopping = True
            self._condition.notify_all()
        self._thread.join(self.timeout + 40)
        if self._thread.is_alive():
            raise RuntimeError('MoE scheduler did not stop')
        if self.state == 'failed':
            raise RuntimeError(self.failure)

    def __exit__(self, *_):
        self.close()
