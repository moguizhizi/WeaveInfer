#!/usr/bin/env python3
"""通过生产进程入口验证分页前缀及生命周期。仅显式请求执行顺序检查时构建独立测试 Worker。"""

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import uuid

from run_process_tp import ROOT, capture, save_report
from run_qwen3_prefill import make_model, require, report_error, compare_logits
from run_qwen3_decode import (invoke, verify, verify_graph, verify_allreduce, compare_results,
                              expected_cache, expectations, verify_failure, verify_paged_pool)
from run_qwen3_shards import decode, encode, save_fixture
from weaveinfer.tp_graph import validate_allreduce, validate_prefix
from qwen3_layer_reference import prefill


def make_tasks(kind='normal', page_size=4):
    tasks = [dict(name='initial', op='query'), dict(name='initial-clear', op='clear_prefix')]

    def request(name, ids, position=0, decode_steps=0, clear_active=False):
        tasks.append(dict(name=name, op='begin', token_ids=ids, position_begin=position,
                          capacity=len(ids)+decode_steps))
        if name == 'full-hit':
            tasks.append(dict(name='stateless-interleave', op='prefill', token_ids=[3, 8], position_begin=5))
        for step in range(decode_steps):
            tasks.append(dict(name=f'{name}-decode-{step}', op='decode', token_id=2+step))
            if clear_active and step == 0:
                tasks.append(dict(name=name+'-clear-active', op='clear_prefix'))
        tasks.append(dict(name=name+'-end', op='end'))

    if kind == 'paged_boundaries':
        for n in (page_size-1, page_size, page_size+1, 2*page_size-1, 2*page_size, 2*page_size+1):
            tasks.append(dict(name=f'boundary-{n}-clear', op='clear_prefix'))
            request(f'boundary-{n}-cold', [1]*n, decode_steps=2)
            request(f'boundary-{n}-hit', [1]*n, decode_steps=2)
        return tasks
    if kind == 'uneven_hits':
        ids = [1] * (page_size+1)
        request('uneven-cold', ids, decode_steps=1)
        tasks.append(dict(name='clear-one-rank-layer', op='clear_prefix', rank=1, layer=0))
        request('uneven-common-miss', ids, decode_steps=1)
        request('uneven-common-hit', ids, decode_steps=1)
        return tasks
    if kind == 'pool_capacity':
        tasks.append(dict(name='pool-capacity-rejected', op='begin', token_ids=[1]*(page_size+1),
                          capacity=page_size+1, position_begin=0))
        return tasks
    if kind == 'pool_eviction':
        for name, token in (('pool-a', 1), ('pool-b', 2), ('pool-a-evicted', 1), ('pool-a-hit', 1)):
            request(name, [token]*(page_size+1), decode_steps=1)
        return tasks
    if kind == 'budget':
        # 256 layers * 2 KV heads * 256 dim * K/V * FP16 = 512 KiB/token（全局保守计费）。
        # 127 -> 128 -> 129 tokens，分别在 64 MiB 边界下、边界上、边界外。
        request('budget-below', [1]*127)
        request('budget-exact', [2])
        request('budget-over-evict', [3])
        request('budget-evicted-miss', [1]*127)
        request('budget-survivor-hit', [1]*127)
        return tasks
    if kind == 'oversize':
        request('snapshot-too-large', [1]*128)
        request('snapshot-not-retained', [1]*128)
        return tasks
    if kind == 'wide':
        request('large-nccl-prefill', [1]*65)
        request('hit-small-custom-prefill', [1]*65, decode_steps=1)
        return tasks
    if kind == 'bad_suffix':
        request('valid-prefix', [1,4,7,9,2], decode_steps=1)
        tasks.append(dict(name='invalid-suffix', op='begin', token_ids=[1,4,7,9,17], position_begin=0, capacity=5))
        return tasks
    if kind == 'long':
        request('long-cold', [1]*512, decode_steps=2)
        request('long-hit', [1]*512, decode_steps=2)
        request('long-max', [2]*2048)
        request('long-max-hit', [2]*2048)
        tasks.append(dict(name='long-clear', op='clear_prefix'))
        request('long-after-clear', [1]*129)
        return tasks

    a = ([1, 4, 7, 9] * ((page_size + 4) // 4))[:page_size+1]
    request('cold', a, decode_steps=2)
    request('full-hit', a, decode_steps=2)
    request('extend', a+[2, 3], decode_steps=1)
    request('shorter', a[:2], decode_steps=1)
    request('partial', [1, 4, 8, 9], decode_steps=1)
    request('miss', [2, 4, 7, 9])
    request('position-miss', a, 23)
    request('position-hit', a, 23, 2, True)
    request('after-clear', a)
    tasks.append(dict(name='before-lru', op='clear_prefix'))
    for i in range(8):
        request(f'lru-{i}', [i+1] + [15] * page_size)
    request('lru-touch-oldest', [1] + [15] * page_size)
    request('lru-overflow', [9] + [15] * page_size)
    request('lru-survivor', [1] + [15] * page_size)
    request('lru-evicted-miss', [2] + [15] * page_size)
    request('one-token', [1])
    request('one-token-repeat', [1])
    request('max-prompt', [1, 4]*64, decode_steps=1)
    request('max-prompt-hit', [1, 4]*64, decode_steps=1)
    tasks += [dict(name='unload', op='unload'), dict(name='reload', op='load', reload=True)]
    request('after-reload', a, decode_steps=1)
    return tasks


def verify_paged_prefix(report, tasks, config, world, *, unloaded=True):
    """按完整token页独立计算命中，检查真实FT后端、页面资源与清理结果。"""
    entries = set()
    previous = None
    require(len(report['results']) == len(tasks), 'missing paged lifecycle results')
    for task, result in zip(tasks, report['results']):
        states = result['graph']
        p = states[0]['prefix_cache']
        if p.get('directory_version') != 2:
            require(task['op'] in ('query', 'unload', 'load'), 'request bypassed FT paged cache')
            if task['op'] in ('unload', 'load'):
                entries.clear()
                previous = None
            continue
        validate_prefix(states, world, True)
        page = p['page_len']
        if task['op'] == 'begin':
            ids, position = tuple(task['token_ids']), task.get('position_begin', 0)
            best = 0
            for saved, pos in entries:
                if pos != position:
                    continue
                common = 0
                for left, right in zip(saved, ids[:-1]):
                    if left != right:
                        break
                    common += 1
                best = max(best, common // page * page)
            if task['name'].startswith('pool-'):
                best = page if task['name'] == 'pool-a-hit' else 0
            require(p['last_reused_tokens'] == best and p['last_computed_tokens'] == len(ids)-best,
                    f"{task['name']}: paged reuse expected {best}, got {p}")
            require(p['attention_backend'] in ('native_paged', 'flashinfer_paged'), 'FT backend missing')
            entries.add((ids[:len(ids)//page*page], position))
            if task['name'] == 'lru-overflow':
                require(p['entries'] >= 9, 'dense paged cache retained the obsolete eight-entry limit')
        elif task['op'] in ('clear_prefix', 'unload'):
            entries.clear()
            require(not p['entries'], task['name'] + ': common prefix survived clear')
            if 'rank' not in task and 'layer' not in task:
                require(not p['cached_pages'] and not p['device_bytes'], task['name'] + ': prefix pages survived clear')
            elif task['name'] == 'clear-one-rank-layer':
                # 此时每层只有一页 K 和一页 V。共同目录为空也可能是误清全组，须核对各卡本地页数。
                for rank, state in enumerate(states):
                    before = previous[rank]['prefix_cache']
                    after = state['prefix_cache']
                    selected = int(rank == task['rank'])
                    require(before['cached_pages'] == 2 * config['num_hidden_layers'] and
                            after['cached_pages'] == before['cached_pages'] - 2 * selected and
                            after['clears'] == before['clears'] + selected,
                            f"selective clear rank={rank}: pages {before['cached_pages']} -> {after['cached_pages']}, "
                            f"clears {before['clears']} -> {after['clears']}")
        if task['op'] == 'end':
            require(all(not s['prefix_cache']['active_pages'] for s in states), task['name'] + ': page reference leaked')
        for entry in p['snapshots']:
            ids = tuple(entry['token_ids'])
            require(any(pos == entry['position_begin'] and saved[:len(ids)] == ids for saved, pos in entries),
                    task['name'] + ': directory contains uncomputed or wrong-position tokens')
        if previous is not None and task['op'] not in ('unload', 'load'):
            validate_prefix(states, world, True, previous=previous,
                            cleared=task['op'] == 'clear_prefix' and 'rank' not in task and 'layer' not in task,
                            prompt_tokens=len(task['token_ids']) if task['op'] == 'begin' else None)
        previous = states
    if unloaded:
        validate_prefix(report['graph_after_unload'], world, True, reset=True)


def verify_prefix(report, tasks, config, world, *, unloaded=True):
    """独立按 ID/位置推导最长前缀及 LRU，核对真实 GPU 字节和执行长度。"""
    if any(r.get('graph', [{}])[0].get('prefix_cache', {}).get('directory_version') == 2 for r in report['results']):
        return verify_paged_prefix(report, tasks, config, world, unloaded=unloaded)
    entries = []
    require(len(report['results']) == len(tasks), 'missing prefix lifecycle results')
    counters = dict(lookups=0, hits=0, reused_tokens=0, last_reused_tokens=0,
                    last_computed_tokens=0, evictions=0, clears=0)
    dim = config.get('head_dim', config['hidden_size']//config['num_attention_heads'])
    charge = config['num_hidden_layers'] * 2 * config['num_key_value_heads'] * dim * 2
    for task, result in zip(tasks, report['results']):
        op = task['op']
        if op == 'begin':
            ids, position = tuple(task['token_ids']), task['position_begin']
            matches = []
            for saved, pos in entries:
                common = 0
                if pos == position:
                    for left, right in zip(saved, ids[:-1]):
                        if left != right:
                            break
                        common += 1
                matches.append(common)
            reused = max(matches, default=0)
            if reused:
                entries.append(entries.pop(matches.index(reused)))
            counters.update(lookups=counters['lookups']+1, hits=counters['hits']+int(reused > 0),
                            reused_tokens=counters['reused_tokens']+reused,
                            last_reused_tokens=reused, last_computed_tokens=len(ids)-reused)
            key = (ids, position)
            if key in entries:
                entries.remove(key)
                entries.append(key)
            elif len(ids)*charge <= 64*1024*1024:
                while entries and (len(entries) >= 8 or (sum(len(e[0]) for e in entries)+len(ids))*charge > 64*1024*1024):
                    entries.pop(0)
                    counters['evictions'] += 1
                entries.append(key)
        elif op in ('clear_prefix', 'unload'):
            entries.clear()
            if op == 'unload':
                counters = dict.fromkeys(counters, 0)
            else:
                counters['clears'] += 1
        observed = validate_prefix(result['graph'], world, True)
        for rank, p in enumerate(observed):
            tokens = sum(len(e[0]) for e in entries)
            size = expected_cache(config, dict(active=bool(tokens), tokens=tokens, capacity=tokens, position_begin=0), rank, world)['device_bytes']
            require(all(p[k] == v for k, v in counters.items()) and p['entries'] == len(entries) and p['device_bytes'] == size,
                    f'{task["name"]}: prefix lifecycle mismatch rank={rank}: {p}, expected={counters}, entries={len(entries)}, bytes={size}')
    if unloaded:
        validate_prefix(report['graph_after_unload'], world, True, reset=True)


def verify_tp_execution(report, tasks, config, world, graph, custom, page_size, pool_pages):
    """/**
     * 校验普通 TP 前缀测试的页池和实际规约路径。
     * @param report 包含各步、各 rank 状态的原生报告。
     * @param tasks 请求操作序列。
     * @param config 模型配置，用于核对每层的操作次数。
     * @param world 参与同一请求的 GPU 数。
     * @param graph 是否启用 Decode Graph。
     * @param custom 是否启用双卡自定义规约。
     * @param page_size 每页 Token 数。
     * @param pool_pages 每层每个 K/V 池的页数。
     * @return 最后一个计算步骤结束时的规约计数，证据缺失或路径不符时抛出异常。
     */"""
    active = [r for r in report['results'] if r['op'] in ('begin', 'decode')]
    verify_paged_pool(dict(results=active), dict(page_size=page_size, pool_pages=pool_pages), world)
    verify_prefix(report, tasks, config, world)
    if custom:
        verify_allreduce(report, tasks, config, graph)
    ar = validate_allreduce(active[-1]['graph'], world, custom)[0]
    require(custom or ar['nccl_calls'] > 0, 'missing NCCL AllReduce calls')
    return ar


def build_order_worker(build, directory):
    """/**
     * 在旧指令合并的初始化和首批计算之间插入拒绝检查，保留原始执行器和计算入口。
     * @param build 服务器上已构建正式目标的 Ninja 目录。
     * @param directory 本次独立运行目录，编译和链接只在其内生成新产物。
     * @return 测试 Worker 路径。无法确认插入位置或链接对象时停止测试。
     */"""
    from run_hicache_cancel import ninja_probe_options
    header = ROOT / 'src/distributed/qwen3_compat.h'
    source = header.read_text()
    call = '        auto scores = Submit(item, std::move(input), std::nullopt, device);'
    require(source.count(call) == 1, 'cannot locate Qwen3 submit')
    # 仅当前缀测试的有状态首次前向经过这里。两侧共用同一个执行器和请求上下文。
    before = r"""
        auto reject = [&](BatchItem row, ExecutorCode code, uint32_t expected) {
            BatchInput plan{{row}};
            if (row.phase == Phase::Decode)
                plan.localTokens = std::make_shared<const std::vector<uint32_t>>(1, 1);
            auto result = executor->ExecuteBatch(std::move(plan));
            const auto *error = std::get_if<ExecutorError>(&result);
            if (!error || error->code != code || error->scope != ErrorScope::Request ||
                !error->key || !(*error->key == row.key))
                throw std::runtime_error("Qwen3 invalid order escaped request-level rejection");
            auto state = sync_worker::Require(executor->QueryState(
                {QueryScope::Request, item.key.uuid, item.key.generation}));
            if (!state.request || !(state.request->key == item.key) || state.request->tokens != expected)
                throw std::runtime_error("Qwen3 rejected batch changed active progress");
        };
        if (phase == Phase::Prefill) {
            auto early = item;
            early.phase = Phase::Decode;
            early.count = 1;
            reject(early, ExecutorCode::INVALID_STATE, item.start);
            auto stale = item;
            ++stale.key.generation;
            reject(stale, ExecutorCode::GENERATION_MISMATCH, item.start);
        }
"""
    after = r"""
        if (phase == Phase::Prefill) {
            reject(item, ExecutorCode::INVALID_STATE, item.start + item.count);
            std::fprintf(stderr, "QWEN3_ORDER_OK %d %u %u\n", int(::getpid()), item.start, item.count);
        }
"""
    overlay = directory / 'distributed'
    overlay.mkdir()
    (overlay / header.name).write_text(source.replace(call, before + call + after))
    options, link = ninja_probe_options(build, '/tools/src/tp_worker.cpp')
    objects = [arg for arg in link if arg.endswith('/tools/src/tp_worker.cpp.o')]
    require(len(objects) == 1 and link.count('-o') == 1, 'ambiguous Worker link command')
    obj, worker = directory / 'order.o', directory / 'order-worker'
    # 仅在隔离用例里改动已算完的第一条 Decode 回复序号。设备集合通信和正式 Worker 不变。
    native = ROOT / 'tools/src/tp_worker.cpp'
    send = '            Send(kWorkerFd, {response, session, sequence, std::move(payload)}, deadline);'
    worker_source = native.read_text()
    require(worker_source.count(send) == 1, 'cannot locate Worker response')
    stale = r"""
            if (rank == 1 && message.kind == Kind::DecodeQwen3 &&
                std::getenv("WEAVEINFER_TEST_STALE_QWEN3")) {
                std::fprintf(stderr, "QWEN3_STALE_REPLY %d %llu\n", int(::getpid()), (unsigned long long)sequence);
                Send(kWorkerFd, {response, session, sequence - 1, std::move(payload)}, deadline);
                continue;
            }
"""
    probe = directory / native.name
    probe.write_text(worker_source.replace(send, stale + send))
    compile_args = [link[0], '-I' + str(directory), *options, '-I' + str(header.parent),
                    '-iquote', str(native.parent), '-c', str(probe), '-o', str(obj)]
    link[link.index(objects[0])] = str(obj)
    link[link.index('-o') + 1] = str(worker)
    (directory / 'order-build.txt').write_text(
        'cd ' + shlex.quote(str(build)) + '\n' + shlex.join(compile_args) + '\n' + shlex.join(link) + '\n')
    for command in (compile_args, link):
        subprocess.run(command, cwd=build, check=True)
    return worker


def verify_order(directory, report):
    """/**
     * 逐进程核对每次真实首批的拒绝证据，检查冷启动和恢复后均覆盖。
     * @param directory 具有独立测试 Worker 日志的运行目录。
     * @param report 正式协调器返回的进程身份和各卡实际计算区间。
     * @return 各卡校验次数。缺失、重复或区间不符均失败。
     */"""
    observed = {w['pid']: [] for w in report['workers']}
    for line in (directory / 'prefix.stderr.log').read_text().splitlines():
        if line.startswith('QWEN3_ORDER_OK '):
            pid, start, count = map(int, line.split()[1:])
            observed[pid].append((start, count))
    for worker in report['workers']:
        states = [result['graph'][worker['rank']]['prefix_cache']
                  for result in report['results'] if result['op'] == 'begin']
        expected = [(s['last_reused_tokens'], s['last_computed_tokens']) for s in states]
        require(any(not start for start, _ in expected) and any(start for start, _ in expected)
                and observed[worker['pid']] == expected, f"missing or wrong order checks on {worker}")
    return [len(rows) for rows in observed.values()]


def verify_stale_reply(args, worker, directory, model):
    """/**
     * 用独立 TP 组向正式协调器提交乱序应答，确保失效分片未交付且进程组已回收。
     * @param args 已校验的检查程序与本机设备参数。
     * @param worker 带有过期序号开关的独立测试进程，仅对当前子进程启用。
     * @param directory 保存完整输入、命令、子进程输出与协议证据的目录。
     * @param model 与正常用例相同的权重目录。
     * @return 已确认的回调、拒绝原因及各卡标识。异常位置、首个 Token 或资源回收不符即失败。
     */"""
    from unittest.mock import patch
    tasks = [dict(name='reference', op='prefill', token_ids=[1, 4, 7], position_begin=0),
             dict(name='stale-decode', op='observe', token_ids=[1, 4, 7])]
    (directory / 'tasks.json').write_text(json.dumps(tasks))
    with patch.dict(os.environ, WEAVEINFER_TEST_STALE_QWEN3='1'):
        code, report = invoke(args.check.resolve(), worker, model, directory, args.devices, 'stale')
    verify_failure(code, report, dict(reason='process TP session/sequence mismatch', group_failed=True), tasks)

    workers, results = report['workers'], report['results']
    require([(w['rank'], w['device']) for w in workers] == list(enumerate(args.devices))
            and len({w['pid'] for w in workers}) == len(args.devices), 'wrong stale-reply group')
    evidence = [line.split() for line in (directory / 'stale.stderr.log').read_text().splitlines()
                if line.startswith('QWEN3_STALE_REPLY ')]
    require(len(evidence) == 1 and int(evidence[0][1]) == workers[1]['pid'] and int(evidence[0][2]) > 1,
            'missing or unexpected stale reply')
    require(len(results) == 1 and results[0]['task'] == 'reference', 'unexpected completion')
    logits = results[0]['logits']
    require(logits and all(math.isfinite(v) for v in logits)
            and report['observed_tokens'] == [logits.index(max(logits))], 'lost or stale output')
    return dict(workers=workers, rejection=report['error'], observed_tokens=report['observed_tokens'],
                original_sequence=int(evidence[0][2]), workers_reaped=report['workers_reaped'])


def parse_args(argv=None):
    """/**
     * 校验普通 TP 前缀测试的设备拓扑，拒绝四卡使用双卡专用通信。
     * @param argv 命令行参数，默认取当前进程参数。
     * @return 含有序逻辑设备列表的配置，非法参数由 argparse 拒绝。
     */"""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('check', 'worker', 'build-cache'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--check-order', action='store_true', help='服务器上编译独立 Worker 并实测提前解码、代次不符、重复首批和失效应答')
    parser.add_argument('--long-context', action='store_true')
    parser.add_argument('--devices', default='0,1')
    parser.add_argument('--cuda-graph', action='store_true')
    parser.add_argument('--custom-allreduce', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'test/distributed/results')
    args = parser.parse_args(argv)
    if args.check_order and (not args.model or
            args.worker.resolve() != args.build_cache.resolve().parent / 'weaveinfer_tp_worker'):
        parser.error('--check-order requires a real model and the Worker from the supplied build')
    if args.long_context and args.model:
        parser.error('--long-context uses generated models for independent CPU verification')
    try:
        args.devices = [int(v) for v in args.devices.split(',')]
    except ValueError:
        parser.error('--devices requires comma-separated GPU indices')
    if len(args.devices) not in (2, 4) or len(set(args.devices)) != len(args.devices) or min(args.devices) < 0:
        parser.error('requires two or four distinct GPUs')
    if args.custom_allreduce and len(args.devices) != 2:
        parser.error('--custom-allreduce requires TP2')
    return args


def main():
    args = parse_args()
    devices = args.devices
    world = len(devices)
    output = args.output.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_prefix_'+uuid.uuid4().hex[:8])
    output.mkdir(parents=True)
    specs = [('real', {})] if args.model else [(d, dict(dtype=d)) for d in ('F16', 'BF16', 'F32')]+[
        ('mha', dict(kv=6)), ('bias', dict(bias=True)), ('tied', dict(tied=True)), ('kv_replication', dict(kv=1)),
        ('pool_eviction', dict(kind='pool_eviction', layers=1, pool_pages=2)),
        ('pool_capacity', dict(kind='pool_capacity', layers=1, pool_pages=1)),
        ('uneven_hits', dict(kind='uneven_hits', layers=2)),
        ('paged_boundaries', dict(kind='paged_boundaries', layers=1, page_size=128)),
        ('wide', dict(hidden=1024, layers=1, kind='wide', gpu_reference=True)),
        ('bad_suffix', dict(kind='bad_suffix'))]
    if args.long_context:
        specs = [('long_prefix', dict(kind='long', layers=1, hidden=2 * world, head_dim=2, heads=world, kv=1))]
    if args.check_order:
        specs.append(('stale_reply', dict(kind='stale_reply')))
    metadata = dict(command=shlex.join([sys.executable, *sys.argv]), git=capture(['git', 'rev-parse', 'HEAD']),
        git_status=capture(['git', 'status', '--short']), seed=0, warmup=0, iterations=1, repeats=1,
        gpu=capture(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader']),
        cuda=capture(['nvcc', '--version']), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), devices=devices,
        execution='decode_cuda_graph' if args.cuda_graph else 'eager', custom_allreduce=args.custom_allreduce,
        prefix_cache=True, kv_cache='FT FP16 paged KV with shared prefix pages',
        tp_size=world, expected_case_count=len(specs), execution_complete=False,
        report_title=f'Qwen3 TP{world} cross-request prefix cache correctness',
        report_description='固定输入逐步比较 logits，有限值超差记 WARNING，形状、非有限值、路径及资源错误记 FAIL。')
    rows = []
    try:
        metadata['build_cache'] = args.build_cache.read_text()
        metadata['compile_architecture'] = [s for s in metadata['build_cache'].splitlines() if s.startswith(('CUDA_ARCH:', 'CMAKE_CUDA_ARCHITECTURES:'))]
        for name, spec in specs:
            print('RUN: ' + name, flush=True)
            directory = output / name
            directory.mkdir()
            row = dict(case=name, status='FAIL', reason='', backend='qwen3_process/prefix/'+metadata['execution'],
                       max_abs_error=None, mean_abs_error=None, failed_elements=None)
            metrics = dict(max=0.0, sum=0.0, count=0, failed=0, numeric_warnings=[])
            try:
                model = args.model.resolve() if args.model else directory/'model'
                if spec.get('kind') == 'stale_reply':
                    row.update(verify_stale_reply(args, output / 'real/order-worker', directory, model))
                    row['status'] = 'PASS'
                    continue
                config, tensors = (json.loads((model/'config.json').read_text()), None) if args.model else make_model(model, spec)
                updated, reload_model = None, model
                if tensors is not None and not spec.get('gpu_reference') and spec.get('kind', 'normal') == 'normal':
                    updated = copy.deepcopy(tensors)
                    norm = updated['model.norm.weight']
                    norm['data'] = encode([-v for v in decode(norm['data'], norm['dtype'])], norm['dtype'])
                    reload_model = directory/'reloaded-model'
                    reload_model.mkdir()
                    save_fixture(reload_model, config, updated)
                page_size = spec.get('page_size', 128 if args.model or args.long_context else 4)
                tasks = make_tasks(spec.get('kind', 'normal'), page_size)
                if args.check_order:
                    next(t for t in tasks if t['name'] == 'cold')['check_borrowed'] = True
                (directory/'tasks.json').write_text(json.dumps(tasks))
                row.update(dtype=spec.get('dtype', 'model'), task_count=len(tasks), hidden=config['hidden_size'],
                           layers=config['num_hidden_layers'], input_tasks='tasks.json')
                flags = ['--prefix-cache', '1', '--cuda-graph', str(int(args.cuda_graph)), '--custom-allreduce', str(int(args.custom_allreduce))]
                # 页边界用例不传容量或页长，由 worker 自行建池，再核对生产默认值。
                pool_pages = spec.get('pool_pages', 300)
                if spec.get('kind') != 'paged_boundaries':
                    flags += ['--page-size', str(page_size), '--tokens', str(page_size * pool_pages)]
                worker = args.worker.resolve()
                if args.check_order:
                    worker = build_order_worker(args.build_cache.resolve().parent, directory)
                code, tp = invoke(args.check.resolve(), worker, model, directory, devices, 'prefix', reload_model=reload_model, extra_args=flags)
                if spec.get('kind') in ('bad_suffix', 'pool_capacity'):
                    reason = ('executor error 0 scope=Request Qwen3 prefill token ID outside vocabulary'
                              if spec['kind'] == 'bad_suffix' else
                              'executor error 9 scope=Request Qwen3 request exceeds FT paged pool capacity')
                    verify_failure(code, tp, dict(reason=reason, group_failed=True), tasks)
                    completed = tp.get('results', [])
                    require(len(completed) == len(tasks)-1, 'failed before invalid suffix')
                    # 失败组已经被回收，没有卸载后响应；仅核对失败前实际收到的状态。
                    require(len(tp['workers']) == world, 'wrong worker count before rejection')
                    verify_paged_pool(dict(results=completed[-1:]), dict(page_size=page_size, pool_pages=pool_pages), world)
                    verify_paged_prefix(tp, tasks[:-1], config, world, unloaded=False)
                    for result, state in zip(completed, expectations(tasks[:-1])):
                        if 'logits' in result:
                            compare_logits(result['logits'], prefill(config, tensors, state['ids'], state['rope_position']),
                                           metrics, result['task']+' before rejection vs CPU', 0.008, 0.008)
                    row.update(status='PASS', workers=tp['workers'], reason=reason + '; whole group reaped')
                    continue
                require(code == 0, report_error(tp))
                row['workers'] = tp['workers']
                verify(tp, devices, tasks, config)
                if args.check_order:
                    row['order_checks_per_rank'] = verify_order(directory, tp)
                    cold = next(r for r in tp['results'] if r['task'] == 'cold')
                    require(cold.get('borrow_rejection') == 'Qwen3 generation requires no active request',
                            'borrowed group did not protect original request')
                    row['borrow_rejection'] = cold['borrow_rejection']
                verify_graph(tp, tasks, world, args.cuda_graph)
                ar = verify_tp_execution(tp, tasks, config, world, args.cuda_graph, args.custom_allreduce,
                                         page_size, pool_pages)
                row.update(nccl_calls=ar['nccl_calls'], custom_calls=ar['custom_calls'])
                atol, rtol = (0.05, 0.01) if args.model else (0.008, 0.008)
                # 无前缀/单卡参照保留相同计算输入，只将选择性清理扩展为整组清理。
                reference_tasks = [{k: v for k, v in task.items() if k not in ('rank', 'layer')} for task in tasks]
                reference_dir = directory/'uncached-reference'
                reference_dir.mkdir()
                (reference_dir/'tasks.json').write_text(json.dumps(reference_tasks))
                code, eager = invoke(args.check.resolve(), args.worker.resolve(), model, reference_dir, devices, 'eager-no-prefix', reload_model=reload_model)
                require(code == 0, report_error(eager))
                verify(eager, devices, tasks, config)
                for actual, baseline in zip(tp['results'], eager['results']):
                    if 'logits' in actual:
                        compare_logits(actual['logits'], baseline['logits'], metrics, actual['task']+' prefix vs uncached TP', atol, rtol)
                code, single = invoke(args.check.resolve(), args.worker.resolve(), model, reference_dir, devices[:1], 'single', reload_model=reload_model)
                require(code == 0, report_error(single))
                verify(single, devices[:1], tasks, config)
                compare_results(tp, single, tasks, config, None if spec.get('gpu_reference') else tensors,
                                updated, metrics, atol, rtol, {}, directory/'reference.json')
                if updated is not None:
                    first = next(r['logits'] for r in tp['results'] if r['task'] == 'cold')
                    after = next(r['logits'] for r in tp['results'] if r['task'] == 'after-reload')
                    require(first != after, 'reload returned stale model logits')
                row.update(status='PASS', prefix_states=[dict(task=r['task'], ranks=r['graph']) for r in tp['results']],
                           allreduce=tp['graph_after_unload'][0]['allreduce'])
                prefix_states = [r['graph'][0]['prefix_cache'] for r in tp['results']]
                row.update(prefix_hits=max(p['hits'] for p in prefix_states),
                           reused_tokens=max(p['reused_tokens'] for p in prefix_states),
                           evictions=max(p['evictions'] for p in prefix_states),
                           prefix_bytes=max(p['device_bytes'] for p in prefix_states),
                           reference='NCCL Eager TP + single GPU' if spec.get('gpu_reference') or args.model else 'CPU + NCCL Eager TP + single GPU')
            except Exception as error:
                row.update(status='FAIL', reason=f'{type(error).__name__}: {error}')
            finally:
                if metrics['count']:
                    row.update(max_abs_error=metrics['max'] if math.isfinite(metrics['max']) else 'inf',
                               mean_abs_error=metrics['sum']/metrics['count'] if math.isfinite(metrics['sum']) else 'inf',
                               failed_elements=metrics['failed'], compared_elements=metrics['count'],
                               numeric_status='FAIL' if not math.isfinite(metrics['max']) else
                                              'WARNING' if metrics['failed'] else 'PASS')
                if metrics['numeric_warnings']:
                    row['numeric_warnings'] = metrics['numeric_warnings']
                    detail = metrics['numeric_warnings'][0]
                    row['reason'] = (row['reason'] + ' ' + detail).strip()
                    print(f'WARNING: {name} {detail}', flush=True)
                rows.append(row)
                save_report(output, rows, metadata)
        metadata['execution_complete'] = True
    except Exception as error:
        rows.append(dict(case='runner', backend='python', status='FAIL', reason=f'{type(error).__name__}: {error}'))
    finally:
        status = save_report(output, rows, metadata)
    print(f'{status}: {output}')
    return 0 if status == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
