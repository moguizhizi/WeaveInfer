"""分页协议和边界测试；仅运行Python，不编译或加载CUDA。"""
import copy
from contextlib import redirect_stderr
import io
import unittest
from types import SimpleNamespace

from run_qwen3_prefix_cache import make_tasks, parse_args, verify_tp_execution
from run_qwen3_prefill import compare_logits
from run_qwen3_decode import expected_cache
from weaveinfer.process_dp import ProcessDPModel
from weaveinfer.qwen3_process_session import Qwen3ProcessSession
from weaveinfer.tp_graph import validate_prefix, validate_prefix_directory


def paged_states():
    prefix = dict(enabled=True, entries=1, device_bytes=512,
                  lookups=2, hits=1, reused_tokens=128,
                  last_reused_tokens=128, last_computed_tokens=1,
                  evictions=0, clears=0, directory_version=2,
                  cache_layout='paged', page_len=128, max_pages=300,
                  pool_bytes=153600, active_pages=2, cached_pages=1,
                  attention_backend='native_paged',
                  snapshots=[dict(position_begin=0, token_ids=[1]*128)])
    return [dict(prefix_cache=copy.deepcopy(prefix)) for _ in range(2)]


def empty_pool(enabled):
    """/** 构造已分配容量但未占用任何页面的单 rank 启动状态。 */"""
    prefix = paged_states()[0]['prefix_cache']
    prefix.update(enabled=enabled, entries=0, device_bytes=0, lookups=0, hits=0, reused_tokens=0,
                  last_reused_tokens=0, last_computed_tokens=0, active_pages=0, cached_pages=0,
                  attention_backend='', snapshots=[])
    return prefix


class PagedCacheTests(unittest.TestCase):
    """检查进程会话的分页证据和页边界。每项单独构造状态，不启动原生 worker。"""

    def test_preallocated_empty_pool_at_startup_only(self):
        session = Qwen3ProcessSession('unused', 'unused', '.', '0', '.')
        prefix = empty_pool(False)
        state = dict(enabled=False, active=False, captures=0, warmups=0, replays=0,
                     eager_decodes=0, workspace_bytes=0, prefix_cache=prefix)
        session._check_graph(dict(execution='eager', graph=[state]))

        shutdown = dict(execution='eager', graph_after_unload=[state])
        with self.assertRaisesRegex(RuntimeError, 'paged prefix'):
            session._check_graph(shutdown, reset=True)
        prefix['pool_bytes'] = 0
        session._check_graph(shutdown, reset=True)

    def test_startup_rejects_occupied_pages_and_history(self):
        prefix = empty_pool(True)
        for change in (dict(active_pages=1), dict(cached_pages=1), dict(device_bytes=512),
                       dict(lookups=1, last_computed_tokens=1, attention_backend='native_paged'),
                       dict(entries=1, snapshots=[dict(position_begin=0, token_ids=[1]*128)])):
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                validate_prefix([dict(prefix_cache=dict(prefix, **change))], 1, True, startup=True)

    def test_paged_capacity_and_local_resources(self):
        states = paged_states()
        states[1]['prefix_cache'].update(device_bytes=80*1024*1024, pool_bytes=160*1024*1024, evictions=3)
        validate_prefix(states, 2, True)

    def test_reject_partial_pages_and_wrong_backend(self):
        for update in (dict(last_reused_tokens=127), dict(page_len=0), dict(max_pages=0),
                       dict(page_len=64), dict(max_pages=299), dict(attention_backend='legacy_contiguous'), dict(device_bytes=153601),
                       dict(snapshots=[dict(position_begin=0, token_ids=[1]*127)])):
            states = paged_states()
            states[0]['prefix_cache'].update(update)
            with self.subTest(update=update), self.assertRaises(RuntimeError):
                validate_prefix(states, 2, True)

    def test_clear_preserves_active_page_references(self):
        before = paged_states()
        after = copy.deepcopy(before)
        for state in after:
            state['prefix_cache'].update(entries=0, device_bytes=0, cached_pages=0, snapshots=[], clears=1)
        validate_prefix(after, 2, True, previous=before, cleared=True)
        self.assertEqual(after[0]['prefix_cache']['active_pages'], 2)

    def test_page_boundary_tasks(self):
        tasks = make_tasks('paged_boundaries', 128)
        lengths = [len(t['token_ids']) for t in tasks if t['op'] == 'begin']
        self.assertEqual(lengths, [127,127,128,128,129,129,255,255,256,256,257,257])
        self.assertEqual(len({t['name'] for t in tasks}), len(tasks))

    def test_prefix_runner_topology(self):
        base = ['--check', 'check', '--worker', 'worker', '--build-cache', 'cache']
        self.assertEqual(parse_args(base + ['--custom-allreduce']).devices, [0, 1])
        self.assertEqual(parse_args(base + ['--devices', '3,2,1,0']).devices, [3, 2, 1, 0])
        for flags in (['--devices', '0,1,2,3', '--custom-allreduce'], ['--devices', '0,1,1,3'],
                      ['--devices', '0,1,2'], ['--devices', '0,1,2,-1'], ['--devices', '0,x']):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(base + flags)

    def test_tp4_selective_clear_and_nccl_evidence(self):
        tasks = [t for t in make_tasks('uneven_hits', 128)
                 if t['name'] in ('uneven-cold', 'uneven-cold-end', 'clear-one-rank-layer')]
        before = []
        for _ in range(4):
            prefix = paged_states()[0]['prefix_cache']
            prefix.update(lookups=1, hits=0, last_computed_tokens=129, last_reused_tokens=0,
                          reused_tokens=0, cached_pages=4, active_pages=8)
            ar = dict(enabled=False, active=False, nccl_calls=4, custom_calls=0, workspace_bytes=388)
            before.append(dict(prefix_cache=prefix, allreduce=ar))
        ended = copy.deepcopy(before)
        for state in ended:
            state['prefix_cache']['active_pages'] = 0
        cleared = copy.deepcopy(ended)
        for state in cleared:
            state['prefix_cache'].update(entries=0, snapshots=[])
        cleared[1]['prefix_cache'].update(cached_pages=2, clears=1, device_bytes=256)
        shutdown = [dict(prefix_cache=dict(empty_pool(True), pool_bytes=0)) for _ in range(4)]
        report = dict(results=[dict(task=t['name'], op=t['op'], graph=g)
                               for t, g in zip(tasks, (before, ended, cleared))],
                      graph_after_unload=shutdown)

        def check(value):
            return verify_tp_execution(value, tasks, dict(num_hidden_layers=2), 4, False, False, 128, 300)

        self.assertEqual(check(report)['nccl_calls'], 4)
        for rank, count in ((1, 0), (1, 4), (3, 2)):
            invalid = copy.deepcopy(report)
            invalid['results'][-1]['graph'][rank]['prefix_cache']['cached_pages'] = count
            with self.subTest(rank=rank, count=count), self.assertRaisesRegex(AssertionError, 'selective clear'):
                check(invalid)
        invalid = copy.deepcopy(report)
        invalid['results'][0]['graph'][3]['prefix_cache']['max_pages'] = 16
        with self.assertRaisesRegex(AssertionError, 'rank=3'):
            check(invalid)
        for state in before:
            state['allreduce']['nccl_calls'] = 0
        with self.assertRaisesRegex(AssertionError, 'missing NCCL'):
            check(report)

    def test_prefix_logits_warning_preserves_execution_failures(self):
        metrics = dict(max=0., sum=0., count=0, failed=0, numeric_warnings=[])
        compare_logits([0., 1.], [0., 2.], metrics, 'tp4', 0.008, 0.008)
        self.assertEqual((metrics['failed'], metrics['count'], metrics['max']), (1, 2, 1.))
        self.assertIn('tp4: 1 mismatches', metrics['numeric_warnings'][0])
        with self.assertRaisesRegex(AssertionError, 'shape mismatch'):
            compare_logits([], [1.], metrics, 'tp4', 0.008, 0.008)
        with self.assertRaisesRegex(AssertionError, 'mismatches'):
            compare_logits([float('nan')], [1.], metrics, 'tp4', 0.008, 0.008)

    def test_active_bytes_follow_pages_not_reserved_capacity(self):
        config = dict(num_key_value_heads=2, num_attention_heads=2, hidden_size=8,
                      num_hidden_layers=1, head_dim=4)
        state = dict(active=True, tokens=129, capacity=2048, position_begin=0)
        cache = expected_cache(config, state, 0, 2, page_size=128)
        self.assertEqual(cache['device_bytes'], 2*128*2*1*4*2)

    def test_dp_routing_uses_complete_pages(self):
        model = object.__new__(ProcessDPModel)
        model._prefixes = [[dict(position_begin=0, token_ids=[1]*256),
                            dict(position_begin=7, token_ids=[2]*256)]]
        model.replicas = [SimpleNamespace(session=SimpleNamespace(_graph_state=paged_states()))]
        for length, expected in ((127, 0), (128, 0), (129, 128), (256, 128), (257, 256)):
            with self.subTest(length=length):
                self.assertEqual(model._prefix_score(0, [1]*length), expected)
        self.assertEqual(model._prefix_score(0, [2]*257), 0)

    def test_rank_local_eviction_and_clear_counters(self):
        before = paged_states()
        after = copy.deepcopy(before)
        after[1]['prefix_cache'].update(evictions=1, clears=1)
        for state in after:
            state['prefix_cache'].update(entries=0, snapshots=[])
        validate_prefix(after, 2, True, previous=before)
        regressed = copy.deepcopy(after)
        regressed[1]['prefix_cache']['clears'] = 0
        with self.assertRaisesRegex(RuntimeError, 'regressed'):
            validate_prefix(regressed, 2, True, previous=after)

    def test_directory_keeps_position_identity(self):
        prefix = paged_states()[0]['prefix_cache']
        prefix['snapshots'].append(dict(position_begin=23, token_ids=[1]*128))
        prefix['entries'] = 2
        self.assertEqual(len(validate_prefix_directory(prefix)), 2)


if __name__ == '__main__':
    unittest.main()
