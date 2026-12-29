#!/usr/bin/env python3
"""普通 DP2、每副本一张卡的 Qwen3.5 MoE 生成和同副本混批检查。"""
import json
import sys
from types import SimpleNamespace
from unittest.mock import patch

from run_qwen35_batch import run_suite
from run_qwen35_dp import fixture
from run_qwen35_dp_native import probe as run_pool, verify as verify_pool
from run_qwen35_moe_forward import weights

CASES = tuple("resident_load_dp_moe_" + kind for kind in (
    "tp1", "tp1_rr", "four", "isolated_rr", "isolated_load",
    "text", "stream", "vocab", "restart", "legacy", "missing", "device", "prefix", "cache", "tp2"))
DEVICE = ("batch_packed_tp1", "batch_split_tp1")


def probe(args, directory, row, *, peer=False):
    """/** 生成两种专家源布局。仅用数字 ID 替换文本分词器，设备发现和推理均走正式入口。 */"""
    weights(directory, row["case"].split("_")[1])
    model = directory / "model"
    path = model / "config.json"
    data = json.loads(path.read_text())
    data["eos_token_id"] = 15
    path.write_text(json.dumps(data))
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: " ".join(map(str, ids)), eos_token_id=15)
    transformers = SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer))
    with patch.dict(sys.modules, transformers=transformers):
        return run_pool(SimpleNamespace(build=args.build, model=model), directory, row, moe=True)


def verify(directory, tp, text, tokenizer, row):
    """/** 两个副本均须有双请求执行证据，按 UUID 核验每个请求与其单独运行结果。 */"""
    verify_pool(directory, tp, text, tokenizer, row, moe=True)


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 普通 DP", CASES, (), DEVICE, fixture, verify, probe=probe,
                               model_free=True, device_backend="Python 服务 / C++ DP2 / CUDA C++ MoE TP1"))
