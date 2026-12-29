"""Qwen2 MoE 旧联合轮次与带请求标识的新轮次，模拟应答，使用正式会话和取消流程。"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import uuid

from test_qwen_moe_session import FakeTransport, moe, request


class RoundIdentityTests(unittest.TestCase):
    """每个用例独占一个两卡模拟会话。记录请求进入联合轮次到释放的完整动作。"""

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        path = Path(root.name)
        (path / "config.json").write_text(json.dumps(dict(vocab_size=13)))
        with patch.object(moe, "RoundTransport", FakeTransport):
            self.session = moe.QwenMoeProcessSession("binary", "worker", path, "0,1", path,
                                                    timeout=4, request_log=False)
        self.transport = self.session._transport  # 仅本用例持有的模拟连接。
        self.key = uuid.uuid4().hex  # 模拟服务在提交前生成，不能用用户提供的名称代替。

    def test_legacy(self):
        self.transport.ready.pop("round_request_identity")
        with self.session:
            result = self.session.generate(request())
        self.assertEqual(result["token_ids"], [1] * 4)
        self.assertFalse(any("uuid" in s for batch in self.transport.history for s in batch))

    def test_cancel_reuse(self):
        cancel = threading.Event()
        with self.session:
            with self.assertRaises(moe.GenerationCancelled) as stop:
                self.session.generate(request(length=64), on_token=lambda _: cancel.set(),
                                      cancel_event=cancel, _uuid=self.key)
            self.assertEqual(stop.exception.report["uuid"], self.key)
            self.session.generate(request(2))
            following = self.session.generate(request(3))
        self.assertEqual(following["dp_rank"], stop.exception.report["dp_rank"])
        self.assertNotEqual(following["uuid"], self.key)
        self.assertEqual(following["token_ids"], [3] * 4)
        actions = [s["action"] for batch in self.transport.history for s in batch if s.get("uuid") == self.key]
        self.assertEqual((actions[0], actions[-1], actions.count(3)), (1, 3, 1))

    def test_duplicate(self):
        with self.session, ThreadPoolExecutor(1) as pool:
            cancel = threading.Event()
            started = threading.Event()
            first = pool.submit(self.session.generate, request(length=200), _uuid=self.key,
                                cancel_event=cancel, on_token=lambda _: started.set())
            try:
                self.assertTrue(started.wait(2))
                with self.assertRaisesRegex(ValueError, "duplicate active"):
                    self.session.generate(request(), _uuid=self.key)
            finally:
                cancel.set()
            with self.assertRaises(moe.GenerationCancelled):
                first.result(timeout=4)

    def test_invalid(self):
        with self.session:
            with self.assertRaisesRegex(ValueError, "UUID"):
                self.session.generate(request(), _uuid="0" * 32)
        self.assertFalse(self.transport.history)

    def corrupt(self, action):
        """/** 仅更改指定动作的一个身份。校验应在对应 Token 交付或结束确认前失败。 */"""
        original = self.transport.exchange

        def exchange(op, **fields):
            result = original(op, **fields)
            if any(s["action"] == action for s in fields["steps"]):
                result["request_uuids"].reverse()
            return result

        output = []
        with patch.object(self.transport, "exchange", exchange):
            self.session.__enter__()
            try:
                with self.assertRaisesRegex(RuntimeError, "UUID mismatch"):
                    self.session.generate(request(), _uuid=self.key, on_token=output.append)
            finally:
                with self.assertRaisesRegex(RuntimeError, "UUID mismatch"):
                    self.session.close()
        self.assertEqual(self.session.state, "failed")
        self.assertEqual(output, [1] * {1: 0, 2: 1, 3: 4}[action])

    def test_changed_begin(self):
        self.corrupt(1)

    def test_changed_decode(self):
        self.corrupt(2)

    def test_changed_end(self):
        self.corrupt(3)


if __name__ == "__main__":
    unittest.main()
