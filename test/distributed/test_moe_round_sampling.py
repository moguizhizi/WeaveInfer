"""用正式会话验证 Attention DP/EP 采样输入选择及整轮应答隔离。模拟不代表 GPU 验收。"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from test_qwen_moe_session import FakeTransport, moe, request


class DeviceTransport(FakeTransport):
    """沿用联合轮次模拟。设备步号由每个本地请求独立累计，收尾后不再持有结果。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ready["round_device_sampling"] = 1  # 本次服务实例的固定能力。
        self.state_source = "inline"  # 仅本测试传输使用，模拟随结果返回状态或独立查询。
        self.positions = [0] * len(self.devices)  # 当前槽已执行的生成步，End 后归零。

    def exchange(self, op, **fields):
        result = super().exchange(op, **fields)
        if op != "step":
            return result
        for i, step in enumerate(fields["steps"]):
            action = step["action"]
            if action == 1:
                self.positions[i] = 1
            elif action == 2:
                self.positions[i] += 1
                if bool(step["token_ids"]) != bool(step.get("teacher_forced")):
                    raise RuntimeError("host token on device continuation")
            else:
                self.positions[i] = 0
            if not fields["trace"] or not self.positions[i]:
                result["logits"][i] = []
        result["state_source"] = self.state_source
        if any(self.positions):
            result["sample_steps"] = self.positions[:]
        return result


class DeviceRoundTests(unittest.TestCase):
    """每个用例独占一组两卡轮次，异常后同时检查交付边界和会话状态。"""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)  # 仅本用例读取的合成配置，无权重文件。
        (self.root / "config.json").write_text(json.dumps(dict(vocab_size=13)))

    def session(self, **options):
        with patch.object(moe, "RoundTransport", DeviceTransport):
            return moe.QwenMoeProcessSession("binary", "worker", self.root, "0,1", self.root,
                                             timeout=4, request_log=False, **options)

    def test_mixed_and_reuse(self):
        with self.session(cuda_graph=True) as session, ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(session.generate, request(i, i + 2)) for i in (1, 2, 3, 4)]
            for i, future in enumerate(futures, 1):
                report = future.result(5)
                self.assertEqual(report["token_ids"], [i] * (i + 2))
                steps = report["steps"]
                self.assertEqual([s["sample_step"] for s in steps], list(range(1, i + 3)))
                self.assertTrue(all(s["sampling_backend"] == "gpu" for s in steps))
                self.assertTrue(all(s["state_source"] == "inline" for s in steps))
                self.assertTrue(all(s["input_source"] == "device_slot" for s in steps[1:]))
            self.assertEqual(session._transport.positions, [0, 0])
            self.assertTrue(any(s["replays"] for s in session._states))

    def test_parameters_once(self):
        with self.session() as session:
            params = dict(top_k=7, top_p=0.89, temperature=0.8, repeat_penalty=1.15, seed=311)
            session.generate(dict(request(), **params))
            actions = [s for row in session._transport.history for s in row if s["action"]]
            self.assertEqual(actions[0]["sampling"], params)
            self.assertEqual([s.get("sample_step") for s in actions], [1, 2, 3, 4, None])
            self.assertTrue(all("sampling" not in s and not s["token_ids"] for s in actions[1:]))

    def test_trace_positions(self):
        with self.session(trace=True, trace_token_positions=[2, 4]) as session:
            steps = session.generate(request())["steps"]
            self.assertEqual(["logits" in s for s in steps], [False, True, False, True])
            self.assertEqual(steps[1]["joint_round"]["submitted_token_counts"], [1, 0])

    def test_teacher_forcing(self):
        with self.session(trace=True) as session:
            steps = session.generate(request(), teacher_forced_tokens=[2, 4, 0])["steps"]
            self.assertTrue(all(s["input_source"] == "teacher_forced" for s in steps[1:]))
            self.assertEqual([r[0]["token_ids"] for r in session._transport.history[1:-1]], [[2], [4], [0]])

    def test_cancel_reuse(self):
        cancel = threading.Event()
        with self.session() as session:
            with self.assertRaises(moe.GenerationCancelled):
                session.generate(request(length=40), cancel_event=cancel, on_token=lambda _: cancel.set())
            session.generate(request(3))
            report = session.generate(request(2))
            self.assertEqual(report["token_ids"], [2] * 4)
            self.assertEqual(report["steps"][0]["sample_step"], 1)

    def reject(self, corrupt, reason):
        """/** 在首轮应答注入故障，确认在任何 Token 交付前隔离整组。 */"""
        session = self.session()
        exchange = session._transport.exchange

        def broken(op, **fields):
            result = exchange(op, **fields)
            corrupt(result)
            return result

        output = []
        with patch.object(session._transport, "exchange", broken):
            session.__enter__()
            try:
                with self.assertRaisesRegex(RuntimeError, reason):
                    session.generate(request(), on_token=output.append)
            finally:
                with self.assertRaisesRegex(RuntimeError, reason):
                    session.close()
        self.assertEqual(session.state, "failed")
        self.assertFalse(output)

    def test_separate_state(self):
        with self.session() as session:
            session._transport.state_source = "query"
            steps = session.generate(request())["steps"]
            self.assertEqual([s["state_source"] for s in steps], ["query"] * 4)

    def test_bad_state_source(self):
        self.reject(lambda r: r.update(state_source="unconfirmed"), "invalid MoE round state source")

    def test_missing_step(self):
        self.reject(lambda r: r.pop("sample_steps"), "sampling step mismatch")

    def test_wrong_step(self):
        self.reject(lambda r: r["sample_steps"].reverse(), "sampling step mismatch")

    def test_boolean_step(self):
        self.reject(lambda r: r.update(sample_steps=[True, 0]), "sampling step mismatch")

    def test_unexpected_scores(self):
        self.reject(lambda r: r["logits"][0].append(1.0), "unexpected MoE device scores")

    def test_idle_token(self):
        self.reject(lambda r: r["token_ids"].__setitem__(1, 2), "invalid MoE rank 1")


if __name__ == "__main__":
    unittest.main()
