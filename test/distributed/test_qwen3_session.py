"""常驻客户端的纯 Python 协议/生命周期回归；模拟协调器，不编译、不调用 GPU。"""

import atexit
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import signal
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from qwen3_process_session import BACKEND, EMPTY, GenerationCancelled, GenerationObserverError, GenerationRejected, Qwen3ProcessSession
import qwen3_process_chat as chat
import run_qwen3_session as runner
from run_qwen3_prefill import make_model
from qwen3_layer_reference import prefill


def fixture():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    if "--check-device-low" in args:
        from qwen35_entry_fixture import check_device
        check_device(args)
    mode = Path(args["--model"]).name
    channel = socket.socket(fileno=int(args["--session-fd"]))
    cancellation = socket.socket(fileno=int(args["--cancel-fd"]))
    # 使用真正的第二个 PID，避免 getpid()+1 偶然撞上并行测试的活进程。
    devices = list(map(int, args['--devices'].split(',')))
    if mode == 'dp_startup_failure':
        (Path(args['--model']) / f'launch-{devices[0]}.json').write_text(json.dumps(dict(pid=os.getpid())))
        if devices[0] != 0:
            return
    peers = [subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.buffer.read()'], stdin=subprocess.PIPE)
             for _ in devices[1:]]
    def close_peer():
        for peer in peers:
            peer.stdin.close()
            peer.wait(timeout=5)
    atexit.register(close_peer)
    workers = [dict(rank=i, device=device, pid=pid)
               for i, (device, pid) in enumerate(zip(devices, [os.getpid()] + [p.pid for p in peers]))]
    if mode in ("nccl_mixed", "nccl_old", "nccl_current"):
        for w in workers:
            previous = mode == "nccl_old" or (mode == "nccl_mixed" and w["rank"] == 1)
            w.update(gpu="Tesla V100-SXM2-32GB", nccl_version=22803 if previous else 22907)
    cache = [dict(EMPTY, device_bytes=0.0) for _ in devices]
    graph_enabled = args.get("--cuda-graph") == "1"
    graph = dict(enabled=graph_enabled, active=False, captures=0, replays=0, warmups=0, eager_decodes=0, workspace_bytes=0)
    custom_enabled = args.get('--custom-allreduce') == '1'
    ar = dict(enabled=custom_enabled, active=custom_enabled, custom_calls=0, nccl_calls=0,
              workspace_bytes=2*1024*1024+4 if custom_enabled else 388)
    prefix_enabled = args.get('--prefix-cache') == '1'
    prefix = dict(enabled=prefix_enabled, entries=0, device_bytes=0, lookups=0, hits=0,
                  reused_tokens=0, last_reused_tokens=0, last_computed_tokens=0, evictions=0, clears=0)
    saved_prompt = []
    snapshots = []

    def load_state(free=100):
        total = int(args['--tokens']) // int(args['--page-size']) if '--tokens' in args and '--page-size' in args else 100
        available = round(total*free/100)
        return dict(workers=[dict(rank=rank, total_pages=total, free_pages=available) for rank in range(len(devices))],
                    kv_cache_usage=1.0-available/total)

    def cache_request(request):
        nonlocal snapshots
        ids = request['token_ids']
        matches = []
        for saved in snapshots:
            common = 0
            for left, right in zip(saved, ids[:-1]):
                if left != right:
                    break
                common += 1
            matches.append(common)
        reused = max(matches, default=0)
        if reused:
            snapshots.append(snapshots.pop(matches.index(reused)))
        if ids in snapshots:
            snapshots.remove(ids)
        elif len(snapshots) == 8:
            snapshots.pop(0)
            prefix['evictions'] += 1
        snapshots.append(ids[:])
        prefix.update(entries=len(snapshots), device_bytes=sum(len(ids)*16 for ids in snapshots),
                      lookups=prefix['lookups']+1, hits=prefix['hits']+int(reused > 0),
                      reused_tokens=prefix['reused_tokens']+reused, last_reused_tokens=reused,
                      last_computed_tokens=len(ids)-reused)

    def send(value):
        nonlocal saved_prompt
        if mode.startswith("compat_caps_") and value["event"] in ("ready", "shutdown"):
            if mode == "compat_caps_changed" and value["event"] == "shutdown":
                value["workers"] = workers[::-1]
            if mode == "compat_caps_bool_device" and value["event"] == "ready":
                value["workers"][1]["device"] = False
            names = ["text", "single_request", "host_logits"]
            if mode in ("compat_caps_moe", "compat_caps_gpu_moe"):
                names.append("moe")
            if mode not in ("compat_caps_previous", "compat_caps_moe"):
                names.append("request_identity")
            if mode.startswith("compat_caps_gpu"):
                names.extend(("gpu_sampling", "random_sampling"))
            if graph_enabled:
                names.append("legacy_decode_graph")
            if prefix_enabled:
                names.append("prefix_cache")
            ranks = [names[:], names[::-1]]
            if mode == "compat_caps_gpu_no_random":
                ranks[0].remove("random_sampling")
            if mode == "compat_caps_gpu_partial":
                ranks[1].remove("gpu_sampling")
            if mode == "compat_caps_wrong_rank":
                ranks[1][-1] = "gpu_sampling"
            if mode == "compat_caps_partial_identity":
                ranks[1].remove("request_identity")
            if mode != "compat_caps_lost" or value["event"] == "ready":
                value["model_features"] = dict(common=names, ranks=ranks)
        if mode == 'dp_routing_uuid':
            if value['event'] == 'ready':
                value['session_multiplex'] = 1
            elif value['event'] in ('token', 'load', 'result'):
                value['uuid'] = message['uuid']
        if value['event'] == 'ready' and mode != 'load_legacy':
            value.update(load_stats=1, load=load_state())
        if value['event'] not in ('token', 'load') and mode != 'graph_missing':
            event = value['event']
            if event == 'result' and value['status'] == 'PASS':
                if prefix_enabled and not mode.startswith('dp_routing'):
                    ids = value['request']['token_ids']
                    reused = 0
                    while reused < min(len(saved_prompt), len(ids)-1) and saved_prompt[reused] == ids[reused]:
                        reused += 1
                    prefix.update(entries=1, device_bytes=16*len(ids), lookups=prefix['lookups']+1,
                                  hits=prefix['hits']+int(reused > 0), reused_tokens=prefix['reused_tokens']+reused,
                                  last_reused_tokens=reused, last_computed_tokens=len(ids)-reused)
                    saved_prompt = ids[:]
                decodes = len(value['token_ids']) - 1
                ar['custom_calls' if custom_enabled else 'nccl_calls'] += 2 * (1 + decodes + int(graph_enabled and decodes > 0))
                if graph_enabled:
                    graph['replays'] += decodes
                    graph['captures'] += int(decodes > 0)
                    graph['warmups'] = graph['captures']
                else:
                    graph['eager_decodes'] += decodes
            state = dict(graph)
            if mode != 'prefix_missing':
                state['prefix_cache'] = dict(prefix)
                if event == 'shutdown' and mode != 'prefix_leak':
                    state['prefix_cache'] = {key: (prefix_enabled if key == 'enabled' else 0) for key in prefix}
                if mode == 'prefix_float_' + event:
                    state['prefix_cache']['hits'] = float(state['prefix_cache']['hits'])
                if mode == 'prefix_fallback':
                    state['prefix_cache']['enabled'] = False
                if mode == 'prefix_stale' and event == 'result':
                    state['prefix_cache'].update(lookups=0, hits=0, reused_tokens=0)
                if mode.startswith('dp_routing') and mode != 'dp_routing_missing':
                    entries = snapshots if event != 'shutdown' else []
                    state['prefix_cache'].update(directory_version=1,
                        snapshots=[dict(position_begin=0, token_ids=ids[:]) for ids in entries])
                    if mode == 'dp_routing_corrupt' and event == 'result':
                        state['prefix_cache']['snapshots'] = []
            if mode != 'ar_missing':
                state['allreduce'] = dict(ar)
                if mode == 'ar_float_' + event:
                    state['allreduce']['custom_calls'] = float(ar['custom_calls'])
                if mode == 'ar_fallback':
                    state['allreduce'].update(enabled=False, active=False)
                if mode == 'ar_stale' and event == 'result':
                    state['allreduce']['custom_calls'] = 0
                if mode == 'ar_reset' and event == 'shutdown':
                    state['allreduce']['custom_calls'] = 0
            if event == 'shutdown':
                state.update(captures=0, replays=0, warmups=0, eager_decodes=0)
            if event == 'result' and mode == 'graph_fallback':
                state['eager_decodes'] = 1
            if event == 'result' and mode == 'graph_leak':
                state.update(active=True, workspace_bytes=4096, captures=1, warmups=1, replays=1)
            if event == 'result' and mode == 'graph_stale':
                state.update(captures=0, replays=0, warmups=0)
            if mode == 'graph_float_' + event:
                for key in ('captures', 'replays', 'warmups', 'eager_decodes', 'workspace_bytes'):
                    state[key] = float(state[key])
            value['execution'] = 'decode_cuda_graph' if graph_enabled else 'eager'
            value['graph_after_unload' if event == 'shutdown' else 'graph'] = [dict(state) for _ in devices]
        data = json.dumps(value, indent=2).encode()
        framed = struct.pack("!I", len(data)) + data
        # 验证读取可以正确组装分段 header/body，多行 JSON 不依赖 stdout。
        # 启动测试刻意暂停rank0读取；扩大分段避免TP2 ready的逐7字节send耗尽socket元数据缓冲。
        chunk = 64 if mode.startswith('dp_startup_gate') else 7
        for offset in range(0, len(framed), chunk):
            channel.sendall(framed[offset:offset+chunk])

    def read(size):
        result = b""
        while len(result) < size:
            part = channel.recv(size-len(result))
            if not part:
                raise EOFError()
            result += part
        return result

    # 启动闸门由正式工厂的 DP 测试控制；发送 ready 前登记真实进程，验证加载重叠及回收。
    if mode.startswith('dp_startup_gate') or (
            mode == 'dp_routing_uuid' and (Path(args['--model']) / 'hold-restart').exists()):
        model = Path(args['--model'])
        launch = model / f'launch-{devices[0]}.json'
        pending = launch.with_suffix('.tmp')
        pending.write_text(json.dumps(workers))
        pending.replace(launch)
        deadline = time.monotonic() + 15
        while not (model / f'release-{devices[0]}').exists():
            if time.monotonic() >= deadline:
                raise RuntimeError('startup gate was not released')
            time.sleep(0.01)
        if (model / f'fail-{devices[0]}').exists():
            return

    print("NCCL INFO simulated noisy stdout", flush=True)
    send(dict(event="ready", status="PASS", protocol=1, backend=BACKEND,
              model_load_count=1, workers=workers, cache=cache, cancellation="request_id_datagram", token_events=True,
              visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    if mode.startswith('dp_startup_gate'):
        (model / f'ready-{devices[0]}').touch()
    while True:
        try:
            message = json.loads(read(struct.unpack("!I", read(4))[0]))
        except EOFError:
            return
        if message["op"] == "shutdown":
            send(dict(event="shutdown", id=message["id"], status="PASS", shutdown_complete=True,
                      cache_after_unload=cache))
            return
        if message['op'] == 'clear_prefix_cache':
            saved_prompt = []
            snapshots = []
            prefix.update(entries=0, device_bytes=0, clears=prefix['clears'] + int(prefix_enabled))
            send(dict(event='prefix_cache_cleared', id=message['id'], status='PASS', cache=cache))
            continue
        request = message["request"]
        if mode == 'dp_routing_uuid':
            root = Path(args['--model'])
            # 故障用例以 JSON 出现为终止进程的信号，必须先完成写入再发布。
            target = root / f'uuid-{devices[0]}-{message["id"]}.json'
            pending = target.with_suffix(".tmp")
            pending.write_text(json.dumps(message))
            pending.replace(target)
        load_sequence = 0

        def emit_load(complete=False):
            nonlocal load_sequence
            if not message.get('stream_load'):
                return
            pressure = Path(args['--model']) / f'pressure-{devices[0]}.json'
            state = load_state() if complete else (json.loads(pressure.read_text()) if pressure.exists() else load_state(25))
            if not complete and not pressure.exists() and '--tokens' in args and '--page-size' in args:
                page = int(args['--page-size'])
                total = int(args['--tokens']) // page
                state = load_state(100 * (total - (len(request['token_ids'])+page-1)//page) / total)
            event = dict(state, event='load', id=message['id'], sequence=load_sequence,
                         phase='complete' if complete else 'running')
            load_sequence += 1
            if mode == 'load_bad_id':
                event['id'] += 1
            if mode == 'load_bad_seq':
                event['sequence'] += 1
            if mode == 'load_bad_pages':
                event['workers'][0]['free_pages'] = -1
            if mode == 'load_bad_usage':
                event['kv_cache_usage'] = 2.0
            if mode == 'load_dirty_final' and complete:
                event.update(load_state(50))
            if not (complete and mode == 'load_missing_final'):
                send(event)
            if complete and mode == 'load_duplicate_final':
                send(event)

        if request.get('max_new_tokens', 1) > 0:
            emit_load()
        if mode.startswith('dp_load_gate'):
            model = Path(args['--model'])
            (model / f'begin-{devices[0]}-{message["id"]}').touch()
            gate_deadline = time.monotonic() + 10
            gate_cancelled = False
            while not (model / f'release-{devices[0]}-{message["id"]}').exists():
                if select.select([cancellation], [], [], 0.01)[0]:
                    if struct.unpack('!I', cancellation.recv(4))[0] == message['id']:
                        gate_cancelled = True
                        break
                if time.monotonic() >= gate_deadline:
                    raise RuntimeError('load gate not released')
            if gate_cancelled:
                emit_load(True)
                send(dict(event='result', id=message['id'], status='FAIL', backend=BACKEND, workers=workers,
                          reusable=True, cancelled=True, error='cancelled at gate', cache_after_error=cache, steps=[]))
                continue
        if mode.startswith('dp_routing') and prefix_enabled and request.get('max_new_tokens', 0) > 0:
            cache_request(request)
        if mode == 'dp_overlap':
            model = Path(args['--model'])
            (model / f'started-{devices[0]}').touch()
            deadline = time.monotonic() + 3
            while len(list(model.glob('started-*'))) < 2:
                if time.monotonic() >= deadline:
                    raise RuntimeError('DP requests did not overlap')
                time.sleep(0.01)
        if mode == "timeout":
            child = subprocess.Popen([sys.executable, "-c", "import signal; signal.raise_signal(signal.SIGSTOP)"])
            Path(args["--model"]).with_suffix(".pids.json").write_text(json.dumps([os.getpid(), child.pid]))
            time.sleep(60)
        if mode == "crash":
            return
        if mode == "oversize":
            channel.sendall(struct.pack("!I", 512*1024*1024+1))
            return
        if mode == "bad_json":
            channel.sendall(struct.pack("!I", 1) + b"{")
            return
        result = dict(event="result", id=message["id"], status="PASS", backend=BACKEND,
                      workers=workers, reusable=True, request=request, token_ids=[request["token_ids"][0]],
                      finish_reason="eos" if request["token_ids"][0] in request.get("eos_token_ids", []) else "length",
                      cache_after_generate=cache)
        if (result["finish_reason"] != "eos" and result["token_ids"][0] in request.get("stop_token_ids", [])
                and mode != "ignore_stop"):
            result["finish_reason"] = "stop"
        if (mode in ('graph_normal', 'graph_stale', 'dp_smoke') or mode.startswith(('ar_', 'prefix_', 'dp_routing', 'dp_load'))) and request.get('max_new_tokens', 0) > 0:
            result['token_ids'] *= request['max_new_tokens']
            result['steps'] = [dict(token_id=token) for token in result['token_ids']]
        if message.get("stream_tokens"):
            token = request["token_ids"][0]
            token_event = dict(event="token", id=message["id"], index=0, token_id=token)
            if mode == "stream_bad_index":
                token_event["index"] = 1
            if mode == "stream_bad_id":
                token_event["id"] += 1
            if mode == "stream_bad_token":
                token_event["token_id"] = 1.0
            if mode != "stream_missing":
                send(token_event)
            result["steps"] = [dict(token_id=token)]
            if mode == "stream_mismatch":
                result["token_ids"] = [token+1]
            if mode == "stream_error_float":
                result.update(status="FAIL", steps=[dict(token_id=float(token))], cache_after_error=cache)
            if mode in ("stream_burst", "stream_eos", "dp_smoke") or mode.startswith('dp_load') or (mode.startswith('dp_routing') and request.get('max_new_tokens', 1) < 128):
                count = request.get("max_new_tokens", 1)
                if mode == "stream_eos":
                    count = 1
                    result["finish_reason"] = "eos"
                for index in range(1, count):
                    send(dict(event="token", id=message["id"], index=index, token_id=token))
                result["token_ids"] = [token]*count
                result["steps"] = [dict(token_id=token)]*count
        if (mode == "cancel" and request.get("max_new_tokens", 1) > 1) or (mode == 'dp_smoke' and request.get('max_new_tokens') == 128) or (mode.startswith('dp_routing') and request.get('max_new_tokens', 1) >= 128):
            while True:
                if mode == 'dp_routing_uuid':
                    cancel = json.loads(read(struct.unpack("!I", read(4))[0]))
                    (root / f'cancel-{devices[0]}-{message["id"]}.json').write_text(json.dumps(cancel))
                    if cancel != dict(op="cancel", id=message["id"], uuid=message["uuid"]):
                        raise RuntimeError("wrong DP cancellation identity")
                    break
                if select.select([cancellation], [], [], 5)[0]:
                    cancelled_id = struct.unpack("!I", cancellation.recv(4))[0]
                    if cancelled_id == message["id"]:
                        break
                else:
                    raise RuntimeError("fixture cancellation timed out")
            result.update(status="FAIL", cancelled=True, error="generation cancelled", cache_after_error=cache)
        if request.get("max_new_tokens") == 0:
            result.update(status="FAIL", error="invalid generation length", cache_after_error=cache)
        if mode == "bad_id":
            result["id"] += 1
        if mode == "dirty_kv":
            result["cache_after_generate"] = [dict(EMPTY, active=True), EMPTY]
        if mode == "compat_caps_bool_tokens":
            result["cache_after_generate"][1]["tokens"] = False
        if mode == "float_id":
            result["token_ids"] = [1.0]
        if mode == "fatal":
            result.update(status="FAIL", error="worker failed", reusable=False)
        emit_load(True)
        send(result)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.binary = self.root / "fake-native"
        self.binary.write_text(f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\n"
                               "from test_qwen3_session import fixture\nfixture()\n")
        self.binary.chmod(0o700)
        self.request = dict(token_ids=[1, 2], max_new_tokens=1, eos_token_ids=[])

    def session(self, mode="normal", timeout=5):
        return Qwen3ProcessSession(self.binary, self.binary, self.root / mode, "0,1",
                                   self.root / (mode + "-logs"), timeout=timeout)

    def compat_session(self, mode, model_type="qwen3", **options):
        """/** 从本地配置指定模型族，通过常驻入口交叉核对两卡加载与卸载时的能力。 */"""
        model = self.root / ("compat_caps_" + mode)
        model.mkdir()
        (model / "config.json").write_text(json.dumps(dict(model_type=model_type)))
        return Qwen3ProcessSession(self.binary, self.binary, model, "1,0", self.root / "logs", timeout=5, **options)

    def test_compat_graph_prefix(self):
        with self.compat_session("dense", cuda_graph=True, prefix_cache=True) as session:
            info = session.ready["model_features"]
            self.assertIn("legacy_decode_graph", info["common"])
            self.assertIn("request_identity", info["common"])
            self.assertIn("prefix_cache", info["common"])
            self.assertEqual(session.generate(self.request)["token_ids"], [1])
        self.assertEqual(session.shutdown["model_features"], info)

    def test_compat_previous_identity(self):
        with self.compat_session("previous") as session:
            self.assertNotIn("request_identity", session.ready["model_features"]["common"])
            self.assertEqual(session.generate(self.request)["token_ids"], [1])

    def test_compat_partial_identity(self):
        with self.assertRaisesRegex(RuntimeError, "compatibility features at rank 1"):
            self.compat_session("partial_identity").start().wait_ready()

    def test_compat_moe(self):
        with self.compat_session("moe", "qwen2_moe") as session:
            self.assertIn("moe", session.ready["model_features"]["common"])

    def test_compat_gpu_dense(self):
        with self.compat_session("gpu", cuda_graph=True, prefix_cache=True) as session:
            info = session.ready["model_features"]
            self.assertTrue({"gpu_sampling", "request_identity", "random_sampling"} <= set(info["common"]))
            self.assertEqual(session.generate(self.request)["token_ids"], [1])
        self.assertEqual(session.shutdown["model_features"], info)

    def test_compat_gpu_moe(self):
        with self.compat_session("gpu_moe", "qwen2_moe") as session:
            self.assertTrue({"gpu_sampling", "moe", "request_identity"} <= set(session.ready["model_features"]["common"]))

    def test_compat_gpu_missing_random(self):
        with self.assertRaisesRegex(RuntimeError, "compatibility features at rank 0"):
            self.compat_session("gpu_no_random").start().wait_ready()

    def test_compat_gpu_partial(self):
        with self.assertRaisesRegex(RuntimeError, "compatibility features at rank 1"):
            self.compat_session("gpu_partial").start().wait_ready()

    def test_compat_wrong_family(self):
        with self.assertRaisesRegex(RuntimeError, "compatibility features at rank 0"):
            self.compat_session("moe").start().wait_ready()

    def test_compat_wrong_rank(self):
        with self.assertRaisesRegex(RuntimeError, "compatibility features at rank 1"):
            self.compat_session("wrong_rank").start().wait_ready()

    def test_compat_lost_on_unload(self):
        session = self.compat_session("lost").start().wait_ready()
        with self.assertRaisesRegex(RuntimeError, "compatibility features changed"):
            session.close()
        self.assertTrue(session.process_group_reaped)

    def test_compat_bool_device(self):
        session = self.compat_session("bool_device").start()
        with self.assertRaisesRegex(RuntimeError, "invalid session workers"):
            session.wait_ready()
        self.assertTrue(session.process_group_reaped)

    def test_compat_bool_tokens(self):
        with self.compat_session("bool_tokens") as session:
            with self.assertRaisesRegex(RuntimeError, "per-worker release evidence"):
                session.generate(self.request)
            self.assertEqual(session.state, "failed")
            self.assertTrue(session.process_group_reaped)

    def test_compat_changed_at_unload(self):
        session = self.compat_session("changed").start().wait_ready()
        with self.assertRaisesRegex(RuntimeError, "worker changed during shutdown"):
            session.close()
        self.assertTrue(session.process_group_reaped)

    def test_v100_wrong_runtime_reaps_all_workers(self):
        session = self.session("nccl_mixed")
        session.environment = dict(os.environ, WEAVEINFER_V100_NCCL_CHECK="1")
        with mock.patch("weaveinfer.v100_nccl.verify_process", side_effect=["libnccl.so.2", RuntimeError("wrong NCCL")]) as check:
            with self.assertRaisesRegex(RuntimeError, "wrong NCCL"):
                session.start().wait_ready()
        self.assertEqual([call.args[1] for call in check.call_args_list], [22907, 22803])
        self.assertTrue(session.process_group_reaped)
        self.assertEqual(session.state, "failed")

    def test_unmanaged_v100_warns_on_22803(self):
        with self.assertWarnsRegex(RuntimeWarning, "2.28.3"):
            with Qwen3ProcessSession(self.binary, self.binary, self.root / "nccl_old", "0", self.root / "old",
                                     environment=dict(os.environ, WEAVEINFER_V100_NCCL_CHECK="0")) as session:
                self.assertEqual(session.state, "ready")

    def test_v100_verified_library_saved_at_startup(self):
        session = self.session("nccl_current")
        paths = ["/opt/nccl/libnccl.so.2"] * 2
        with mock.patch.dict(os.environ, WEAVEINFER_V100_NCCL_CHECK="1"), \
                mock.patch("weaveinfer.v100_nccl.verify_process", side_effect=paths):
            with session:
                self.assertEqual(json.loads((session.output / "ready.json").read_text())["nccl_libraries"], paths)

    def test_reuse_and_rejection_preserve_same_workers(self):
        with self.session() as session:
            workers = session.ready["workers"]
            for token in (1, 3, 1):
                report = session.generate(dict(self.request, token_ids=[token]))
                self.assertEqual(report["token_ids"], [token])
                self.assertEqual(report["workers"], workers)
            with self.assertRaisesRegex(GenerationRejected, "generation length"):
                session.generate(dict(self.request, max_new_tokens=0))
            self.assertEqual(session.state, "ready")
            self.assertEqual(session.generate(self.request)["token_ids"], [1])
        self.assertEqual(session.state, "closed")
        self.assertTrue(session.shutdown["shutdown_complete"])
        self.assertEqual(len(list(session.output.glob("request-*.response.json"))), 5)
        self.assertIn("NCCL", (session.output / "native.stdout.log").read_text())
        session.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            session.generate(self.request)

    def test_concurrent_callers_are_serialized(self):
        with self.session() as session, ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(session.generate, dict(self.request, token_ids=[i])) for i in range(8)]
            results = [future.result() for future in futures]
            self.assertEqual([r["token_ids"] for r in results], [[i] for i in range(8)])
            self.assertEqual(sorted(r["id"] for r in results), list(range(1, 9)))

    def test_cancellation_releases_kv_and_preserves_workers(self):
        import threading
        with self.session("cancel") as session:
            workers = session.ready["workers"]
            event = threading.Event()
            timer = threading.Timer(0.1, event.set)
            timer.start()
            try:
                with self.assertRaises(GenerationCancelled) as caught:
                    session.generate(dict(self.request, max_new_tokens=16), cancel_event=event)
                self.assertEqual(caught.exception.report["cache_after_error"], [EMPTY, EMPTY])
            finally:
                timer.cancel()
                timer.join()
            self.assertEqual(session.state, "ready")
            self.assertEqual(session.generate(self.request)["workers"], workers)

    def test_late_cancel_id_does_not_affect_following_request(self):
        import threading
        with self.session("cancel") as session:
            session.generate(self.request)
            session._cancel_socket.send(struct.pack("!I", 1))
            event = threading.Event()
            timer = threading.Timer(0.2, event.set)
            timer.start()
            start = time.monotonic()
            try:
                with self.assertRaises(GenerationCancelled):
                    session.generate(dict(self.request, max_new_tokens=16), cancel_event=event)
                self.assertGreaterEqual(time.monotonic() - start, 0.15)
            finally:
                timer.cancel()
                timer.join()

    def test_stream_callback_arrives_before_result_and_can_cancel(self):
        import threading
        event, tokens = threading.Event(), []
        with self.session("cancel") as session:
            def callback(token):
                self.assertFalse((session.output / "request-000001.response.json").exists())
                tokens.append(token)
                event.set()
            with self.assertRaises(GenerationCancelled):
                session.generate(dict(self.request, max_new_tokens=16), cancel_event=event, on_token=callback)
            self.assertEqual(tokens, [1])
            self.assertEqual(session.generate(self.request)["token_ids"], [1])

    def test_callback_failure_cancels_and_drains_without_losing_session(self):
        with self.session("cancel") as session:
            def fail(token):
                raise ValueError("decoder failed")
            with self.assertRaisesRegex(GenerationObserverError, "decoder failed"):
                session.generate(dict(self.request, max_new_tokens=16), on_token=fail)
            self.assertEqual(session.state, "ready")
            self.assertEqual(session.generate(self.request)["id"], 2)

    def test_user_stop_and_eos_precedence(self):
        with self.session() as session:
            seen = []
            request = dict(self.request, max_new_tokens=5, stop_token_ids=[1])
            self.assertEqual(session.generate(request, on_token=seen.append)["finish_reason"], "stop")
            self.assertEqual(seen, [1])
            self.assertEqual(session.generate(dict(request, eos_token_ids=[1]))["finish_reason"], "eos")
            self.assertEqual(session.generate(self.request)["finish_reason"], "length")

    def test_user_stop_past_boundary(self):
        seen = []
        with self.assertRaisesRegex(RuntimeError, "out-of-order token event"):
            with self.session("stream_burst") as session:
                session.generate(dict(self.request, max_new_tokens=2, stop_token_ids=[1]), on_token=seen.append)
        self.assertEqual(seen, [1])

    def test_user_stop_wrong_reason(self):
        with self.assertRaisesRegex(RuntimeError, "invalid session stopping condition"):
            with self.session("ignore_stop") as session:
                session.generate(dict(self.request, stop_token_ids=[1]))

    def test_stream_protocol_corruption_fails_closed(self):
        for mode in ("stream_bad_index", "stream_bad_id", "stream_bad_token", "stream_missing", "stream_mismatch", "stream_error_float"):
            with self.subTest(mode=mode), self.session(mode) as session:
                with self.assertRaises(RuntimeError):
                    session.generate(self.request, on_token=lambda token: None)
                self.assertEqual(session.state, "failed")

    def test_invalid_local_request_does_not_poison_session(self):
        with self.session() as session:
            for request in (dict(self.request, temperature=float("nan")), dict(self.request, extra="a"*(1024*1024))):
                with self.assertRaises(ValueError):
                    session.generate(request)
            self.assertEqual(session.generate(self.request)["id"], 1)

    def test_protocol_failure_closes_session(self):
        for mode in ("bad_id", "dirty_kv", "float_id", "fatal", "crash", "oversize", "bad_json"):
            with self.subTest(mode=mode):
                with self.session(mode) as session:
                    pid = session._process.pid
                    with self.assertRaises((RuntimeError, ValueError)):
                        session.generate(self.request)
                    self.assertEqual(session.state, "failed")
                    self.assertFalse(Path(f"/proc/{pid}").exists())
                    with self.assertRaisesRegex(RuntimeError, "failed"):
                        session.generate(self.request)

    def test_timeout_reaps_coordinator_and_stopped_child(self):
        # 先按常规时限完成模拟进程握手，短超时只用于验证生成卡住后的整组回收。
        with self.session("timeout") as session:
            self.assertEqual(session.state, "ready")
            session.timeout = 0.5
            with self.assertRaises(TimeoutError):
                session.generate(self.request)
            pids = json.loads((self.root / "timeout.pids.json").read_text())
            self.assertEqual(session.state, "failed")
            for pid in pids:
                self.assertFalse(Path(f"/proc/{pid}").exists())

    def test_caller_error_aborts_session(self):
        with self.assertRaisesRegex(ValueError, "caller failed"):
            with self.session() as session:
                pid = session._process.pid
                raise ValueError("caller failed")
        self.assertEqual(session.state, "failed")
        self.assertFalse(Path(f"/proc/{pid}").exists())

    def test_start_failure_releases_resources(self):
        session = Qwen3ProcessSession("/bin/false", "/bin/false", self.root, "0,1", self.root / "failed")
        with self.assertRaisesRegex(RuntimeError, "disconnected"):
            session.__enter__()
        self.assertEqual(session.state, "failed")
        self.assertFalse(Path(f"/proc/{session._process.pid}").exists())
        session.close()

    def test_cleanup_error_cannot_report_closed(self):
        session = self.session().__enter__()
        self.addCleanup(session.close)
        pid = session._process.pid
        session._stack.callback(mock.Mock(side_effect=RuntimeError("cleanup failed")))
        with self.assertRaisesRegex(RuntimeError, "cleanup failed"):
            session.close()
        self.assertEqual(session.state, "failed")
        self.assertFalse(Path(f"/proc/{pid}").exists())
        self.assertFalse((session.output / "shutdown.json").exists())

    def test_runner_does_not_mark_failed_session_shutdown_as_pass(self):
        model = self.root / "fatal"
        make_model(model, dict(layers=1))
        cache = self.root / "cache.txt"
        cache.write_text("CUDA_ARCH:STRING=70\n")
        argv = ["runner", "--generate", str(self.binary), "--worker", str(self.binary), "--decode-check", "/bin/false",
                "--build-cache", str(cache), "--model", str(model), "--output", str(self.root / "reports")]
        with mock.patch("sys.argv", argv), mock.patch.object(runner, "capture", return_value="fixture"), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(), 1)
        directory = next((self.root / "reports").iterdir())
        report = json.loads((directory / "summary.json").read_text())
        shutdown = next(row for row in report["cases"] if row["case"] == "real/shutdown")
        self.assertEqual(shutdown["status"], "FAIL")
        self.assertIn("failed", shutdown["reason"])

    def test_runner_failure_saves_partial_reports(self):
        model = self.root / "model"
        make_model(model, dict(layers=1))
        cache = self.root / "cache.txt"
        cache.write_text("CUDA_ARCH:STRING=70\n")
        argv = ["runner", "--generate", "/bin/false", "--worker", "/bin/false", "--decode-check", "/bin/false",
                "--build-cache", str(cache), "--model", str(model), "--output", str(self.root / "reports")]
        with mock.patch("sys.argv", argv), mock.patch.object(runner, "capture", return_value="fixture"), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(), 1)
        directory = next((self.root / "reports").iterdir())
        report = json.loads((directory / "summary.json").read_text())
        self.assertEqual(report["status"], "FAIL")
        self.assertFalse(report["complete"])
        self.assertIn("disconnected", report["cases"][0]["reason"])
        for suffix in ("json", "md", "csv", "xlsx"):
            self.assertTrue((directory / f"summary.{suffix}").is_file())

    def test_session_output_checks_actual_sampling_and_eos(self):
        config, tensors = make_model(self.root / "numeric-model", dict(layers=1))
        request = dict(self.request, temperature=0, top_k=0, top_p=1, seed=123)
        logits = prefill(config, tensors, request["token_ids"])
        token = max(range(len(logits)), key=logits.__getitem__)
        report = dict(request=request, token_ids=[token], steps=[dict(token_id=token, logits=logits)], finish_reason="length")
        runner.verify_output(report, request, config["vocab_size"])
        wrong = (token+1) % config["vocab_size"]
        with self.assertRaisesRegex(AssertionError, "incorrect sampled token"):
            runner.verify_output(dict(report, token_ids=[wrong], steps=[dict(token_id=wrong, logits=logits)]),
                                 request, config["vocab_size"])
        with self.assertRaisesRegex(AssertionError, "finish reason"):
            runner.verify_output(dict(report, finish_reason="eos"), request, config["vocab_size"])

    def test_interactive_frontend_loads_once_and_records_each_prompt(self):
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text(json.dumps(dict(model_type="qwen3", vocab_size=17, eos_token_id=16)))
        tokenizer = mock.Mock(chat_template="template", eos_token_id=16)
        tokenizer.apply_chat_template.side_effect = [[1, 2], [1]*2049, [3, 4]]
        tokenizer.decode.side_effect = ["回答一", "回答二"]
        transformers = mock.Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        argv = ["chat", "--model", str(model), "--interactive", "--max-new-tokens", "1",
                "--binary", str(self.binary), "--worker", str(self.binary), "--output", str(self.root / "text")]
        with mock.patch("sys.argv", argv), mock.patch("sys.stdin", io.StringIO("你好\n太长\n再见\n")), \
             mock.patch.dict(sys.modules, {"transformers": transformers}), \
             redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()):
            self.assertEqual(chat.main(), 1)
        self.assertEqual(stdout.getvalue(), "回答一\n回答二\n")
        transformers.AutoTokenizer.from_pretrained.assert_called_once()
        directory = next((self.root / "text").iterdir())
        summary = json.loads((directory / "response.json").read_text())
        self.assertEqual(summary["requests"], 3)
        self.assertEqual(summary["failed_requests"], 1)
        self.assertTrue(summary["shutdown_complete"])
        self.assertEqual(json.loads((directory / "text-000002.json").read_text())["status"], "FAIL")


if __name__ == "__main__":
    unittest.main()
