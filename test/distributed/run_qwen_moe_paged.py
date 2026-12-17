#!/usr/bin/env python3
"""KV-02 服务器专项。使用已构建的正式进程入口，验证分页路径和页引用，不编译、不下载。"""

import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import uuid

from run_process_tp import ROOT, save_report
from run_qwen_moe_full import Suite, fixture, request, require
from weaveinfer.pd.moe import MoePDGroup
from weaveinfer.qwen_moe_process_session import QwenMoeProcessSession


def check_generation(report, graph, reused):
    """核对每步实际采样与分页路径，并检查已结束请求的引用和跨请求图。"""
    rank = report['dp_rank']
    state = report['states'][rank]
    cache = state['prefix_cache']
    require(report['status'] == 'PASS' and len(report['steps']) == len(report['token_ids']) ==
            report['request']['max_new_tokens'], f'incomplete output on rank {rank}')
    for index, (step, token) in enumerate(zip(report['steps'], report['token_ids'])):
        path = 'decode_cuda_graph' if graph and index else 'eager'
        require(step['execution'] == path and step['attention_backend'] in ('native_paged', 'flashinfer_paged'),
                f'rank {rank} step {index} missed paged {path}')
        require(step['token_id'] == token and step['logits'][token] == max(step['logits']),
                f'rank {rank} step {index} invalid greedy token')
    require(cache['last_reused_tokens'] == reused and
            cache['last_computed_tokens'] == len(report['request']['token_ids']) - reused,
            f'rank {rank} expected {reused} reused tokens, observed {cache}')
    for peer in report['states']:
        require(not peer['request_active'] and not peer['request_kv_bytes'] and
                not peer['prefix_cache']['active_pages'] and peer['free_pages'] == peer['prefix_cache']['max_pages'],
                f'unreleased request pages {peer}')
        if graph:
            require(peer['captures'] == 1 and peer['replays'] > 0, 'missing cross-request Graph replay')


def run_boundaries(suite, model, world, graph):
    """顺序轮转使首次空闲捕获的副本变为活跃，再验证独立的前缀目录和页边界。"""
    with suite.session(model, world, graph, True) as session:
        def run(length):
            """同一 Prompt 先冷后热，页尾留出最后一个 Token，并跨边界 Decode。"""
            for state in session.ready['states']:
                cache = state['prefix_cache']
                require(cache['page_len'] == 128 and cache['max_pages'] == 16 and
                        state['context_limit'] == 2048, 'invalid default replica capacity')
            session.clear_prefix_cache()
            jobs = [request([i + 1] * length, 4) for i in range(world)]
            cold = [session.generate(job) for job in jobs]
            require(len({r['dp_rank'] for r in cold}) == world, 'round robin missed a rank')
            for report in cold:
                check_generation(report, graph, 0)
            warm = [session.generate(job) for job in jobs]
            for first, report in zip(cold, warm):
                require(first['dp_rank'] == report['dp_rank'], 'unexpected replica change')
                check_generation(report, graph, (length - 1) // 128 * 128)
            return dict(cold=cold, warm=warm, ready=session.ready)

        for length in (127, 128, 129, 255, 256, 257):
            suite.case(f'ep{world}_graph{int(graph)}_prompt{length}', lambda _, n=length: run(n))

        def independent(_):
            """一个副本命中整页，其他副本空闲，不能参与跨请求最小值规约。"""
            session.clear_prefix_cache()
            session.routing = 'prefix'
            first = session.generate(request([1] * 150 + [2], 4))
            second = session.generate(request([1] * 150 + [3], 4))
            check_generation(first, graph, 0)
            check_generation(second, graph, 128)
            require(first['dp_rank'] == second['dp_rank'], 'prefix routing missed the owner')
            return dict(first=first, second=second)

        suite.case(f'ep{world}_graph{int(graph)}_shared150', independent)


def check_capacity(suite, model, tokens):
    """显式页池向上取整，校验逻辑上限及超长拒绝后同一会话可复用。"""
    with QwenMoeProcessSession(suite.args.binary, suite.args.worker, model, '0', suite.output / f'pool-{tokens}',
                               timeout=suite.args.timeout, page_size=128, cache_tokens=tokens,
                               prefix_cache=True, trace=True) as session:
        limit = min(tokens, 2048)
        state = session.ready['states'][0]
        require(state['context_limit'] == limit and state['free_pages'] == (tokens + 127) // 128,
                'invalid logical or physical capacity')
        try:
            session.generate(request([1] * limit, 2))
        except ValueError:
            pass
        else:
            raise AssertionError('over-limit request accepted')
        report = session.generate(request([1] * (limit - 1), 2))
        check_generation(report, False, 0)
    return dict(ready=session.ready, actual=report, shutdown=session.shutdown)


def check_pd_hold(suite, model):
    """验证 PD 接收、空闲回放、请求结束及重复解锁。跨设备内容另由 PD 生成测试检查。"""
    with MoePDGroup(suite.args.binary, suite.args.worker, model, '0,1', suite.output / 'pd-hold',
                    timeout=suite.args.timeout, cuda_graph=True, cache_tokens=256) as group:
        target, other = group.views
        require(target.storage == 'paged' and target.page_size == 128, 'invalid PD layout')
        key = '123456789abcdef0'
        regions = target.pd_command(dict(action='prepare', key=key, tokens=129, capacity=129, position=0))['regions']
        require(len(regions) == 8 and all(r['page_size'] == 128 for r in regions),
                'expected two K/V pages per layer')
        def snapshot():
            """通过统一协调器读取当前副本证据。"""
            return target.pd_command(dict(action='cache'))[0]

        before = snapshot()
        output = other.generate(request([1, 2, 3], 4))
        after = snapshot()
        require(len(output['token_ids']) == 4 and after['replays'] > before['replays'], 'missing peer Decode')
        require(before['request_active'] and after['request_active'] and
                before['request_tokens'] == after['request_tokens'] == 0 and
                before['request_kv_bytes'] == after['request_kv_bytes'] > 0, 'Hold changed receiver')
        target.pd_command(dict(action='end'))
        pinned = snapshot()
        require(not pinned['request_active'] and not pinned['request_kv_bytes'] and
                pinned['free_pages'] == 0 and pinned['prefix_cache']['active_pages'] == 8, 'PD pin lost at End')
        for _ in range(2):
            target.pd_command(dict(action='release', key=key, tokens=0, capacity=0, position=0))
        released = snapshot()
        require(released['free_pages'] == 2 and not released['prefix_cache']['active_pages'], 'leaked PD pages')
    return dict(before=before, after=after, pinned=pinned, released=released, peer_output=output)


def main():
    """在服务器运行单个 45 项矩阵，保留原生证据和四种报告，任一功能错误返回非零。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=180)
    parser.add_argument('--output', type=Path, default=ROOT / 'test/distributed/results')
    args = parser.parse_args()
    args.binary = args.build / 'weaveinfer_moe_generate'
    args.worker = args.build / 'weaveinfer_tp_worker'
    args.build_cache = args.build / 'CMakeCache.txt'
    os.environ.setdefault('WEAVEINFER_PD_CORE_LIBRARY', str((args.build / '_pd_core.so').resolve()))
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_kv02_' + uuid.uuid4().hex[:8]
    suite = Suite(args, output=args.output.resolve() / name)
    suite.metadata.update(expected_case_count=45, report_title='KV-02 paged Attention DP/EP',
                          correctness='paged backend, greedy outputs, prefix length, Graph and page references',
                          seed=20261113, execution_complete=False)
    save_report(suite.output, suite.rows, suite.metadata)
    model = suite.output / 'model'
    fixture(model)
    for world in (1, 2, 4):
        for graph in (False, True):
            run_boundaries(suite, model, world, graph)
    for tokens in (129, 4096):
        suite.case(f'capacity_{tokens}', lambda _, n=tokens: check_capacity(suite, model, n))
    suite.case('pd_hold_export_release', lambda _: check_pd_hold(suite, model))
    suite.metadata['execution_complete'] = True
    return int(save_report(suite.output, suite.rows, suite.metadata) != 'PASS')


if __name__ == '__main__':
    raise SystemExit(main())
