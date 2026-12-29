#!/usr/bin/env python3
"""单卡 MoE 批内拒绝。核对原请求归属、已确认页和两步独立生成，模拟模式仅检查证据判读。"""
import json
import os
import struct

from generation_alignment import compare_generation_all
from qwen35_batch import SAMPLE
from run_process_tp import run_case
from run_qwen35_batch import run_suite
from run_qwen35_moe_forward import forward, weights

DEVICE = ("moe_middle", "moe_head", "moe_tail", "moe_all", "moe_prior", "moe_chunk",
          "moe_early", "moe_missing", "moe_prefix_middle", "moe_prefix_tail", "moe_prefix_all")
BAD = ("extra_sample", "lost_page", "advance", "missing", "swapped", "duplicate", "stale",
       "bad_step", "token", "corrupt", "shutdown", "bad_vocab", "nonfinite")
SCORES = struct.Struct("<16f")


def rejected(name):
    """/** 返回应保留原占用且不能采样的逻辑请求编号。 */"""
    return {"moe_head": {1}, "moe_tail": {3}, "moe_all": {1, 2, 3}}.get(name.replace("moe_prefix_", "moe_"), {2})


def prior_position(name):
    """/** 前缀命中和分块首步都持有一页，但已提交的 Token 数不同。 */"""
    return 128 if name.startswith("moe_prefix_") else int(name in ("moe_prior", "moe_missing"))


def generation(prompt, steps):
    """/** 按单个请求整理两步贪心输出，测试模型用十进制词表。 */"""
    tokens = [step["token_id"] for step in steps]
    request = dict(token_ids=prompt, max_new_tokens=2, temperature=0, top_k=0, top_p=1,
                   seed=0, eos_token_ids=[])
    return dict(status="PASS", request=request, finish_reason="length", steps=steps,
                token_ids=tokens, text=" ".join(map(str, tokens)))


def prepare(directory, name):
    """/** 从原始小模型独立计算未受影响的请求，每个请求从空状态开始。 */"""
    model = weights(directory, "packed")
    expected = {}
    for owner in sorted({1, 2, 3} - rejected(name)):
        state, steps = ([], []), []
        prompt = ([1] * 128 if name.startswith("moe_prefix_") else []) + [2, 2 + owner]
        for token in prompt[:-1]:
            forward(token, state, model)
        token = prompt[-1]
        for _ in range(2):
            logits = forward(token, state, model)
            token = max(range(16), key=logits.__getitem__)
            steps.append(dict(token_id=token, logits=logits))
        expected[owner] = generation(prompt, steps)
    (directory / "reference.json").write_text(json.dumps(expected))
    (directory / "samples").mkdir()
    return expected


def audit(directory, name, lines, expected, row):
    """/** 同时核对设备采样记录和独立控制应答，拒绝项不能出现任何新采样。 */"""
    if len(lines) != 4 or lines[-1] != f"CHECKED {name}":
        raise ValueError("incomplete shutdown or result count")
    records, owners = {}, {}
    for path in (directory / "samples").glob("sample_*.bin"):
        data = path.read_bytes()
        if len(data) != SAMPLE.size + SCORES.size:
            raise ValueError("malformed sample")
        key, token = SAMPLE.unpack_from(data)
        owner = key[0]
        _, context, epoch, step = path.stem.split("_")
        if (key[1:] != bytes(15) or owner not in expected or not context.isdecimal() or int(context) == 0 or
                epoch != "1" or step not in ("1", "2") or (owner, step) in records or
                owners.setdefault(owner, context) != context):
            raise ValueError("rejected, stale or duplicate sample")
        records[owner, step] = dict(token_id=token, logits=list(SCORES.unpack_from(data, SAMPLE.size)))
    if len(records) != 2 * len(expected) or len(set(owners.values())) != len(expected):
        raise ValueError("missing samples or shared contexts")

    row.update(rejected=sorted(rejected(name)), requests={})
    for owner, line in zip((2, 1, 3), lines):
        if owner in rejected(name):
            prior = prior_position(name)
            if line != f"REJECT {owner} {prior} {int(prior > 0)}":
                raise ValueError("changed state at rejection")
            continue
        actual = generation(expected[owner]["request"]["token_ids"], [records[owner, "1"], records[owner, "2"]])
        first, second = actual["token_ids"]
        if line != f"CONTINUE {owner} {first} {second} 16":
            raise ValueError("incorrect request or continuation")
        result = row["requests"][owner] = compare_generation_all(actual, expected[owner])
        if result["status"] != "PASS":
            raise ValueError(f"request {owner} diverged")


def fixture(directory, case, row):
    """/** 变异设备证据或进程回执，确保已有页、请求归属及生成步均被校验。 */"""
    name = case if case in DEVICE else "moe_prior"
    expected = prepare(directory, name)
    root = directory / "samples"
    lines = []
    for owner in (2, 1, 3):
        if owner not in expected:
            prior = prior_position(name)
            pages = int(prior > 0) - (case == "lost_page")
            lines.append(f"REJECT {owner} {prior + (case == 'advance')} {pages}")
            continue
        first, second = expected[owner]["token_ids"]
        lines.append(f"CONTINUE {owner} {first + (case == 'token')} {second} {15 if case == 'bad_vocab' else 16}")
        for step, item in enumerate(expected[owner]["steps"], 1):
            raw = SAMPLE.pack(bytes([owner]) + bytes(15), item["token_id"]) + SCORES.pack(*item["logits"])
            (root / f"sample_{owner}_1_{step}.bin").write_bytes(raw)
    path = root / "sample_1_1_1.bin"
    if case == "missing":
        path.unlink()
    elif case in ("stale", "bad_step"):
        path.rename(root / ("sample_1_2_1.bin" if case == "stale" else "sample_1_1_3.bin"))
    elif case == "corrupt":
        path.write_bytes(path.read_bytes()[:-1])
    elif case == "nonfinite":
        path.write_bytes(path.read_bytes()[:-4] + struct.pack("<f", float("nan")))
    elif case == "swapped":
        lines[1], lines[2] = lines[2], lines[1]
    elif case in ("duplicate", "extra_sample"):
        owner = 1 if case == "duplicate" else 2
        (root / "sample_4_1_1.bin").write_bytes(bytes([owner]) + path.read_bytes()[1:])
    if case != "shutdown":
        lines.append(f"CHECKED {name}")
    (directory / "replies.txt").write_text("\n".join(lines) + "\n")
    try:
        audit(directory, name, lines, expected, row)
    except ValueError as error:
        if case not in BAD:
            raise
        row["detected"] = str(error)
        return
    if case in BAD:
        raise ValueError(f"accepted {case}")


def probe(args, directory, row, *, peer=False):
    """/** 调用正式 GPU 进程和 C++ 组批入口，设备采样记录仅用于事后验证。 */"""
    name = row["case"]
    build = args.build.resolve()
    expected = prepare(directory, name)
    command = [str(build / "weaveinfer_input_rejection_check"), name,
               str(build / "weaveinfer_tp_worker"), str(directory / "model")]
    env = dict(os.environ, WEAVEINFER_EXECUTOR_SAMPLE_TRACE_DIR=str(directory / "samples"))
    native = row["native"] = run_case(name, command, directory, 900, parse_json=False, environment=env)
    if native["status"] != "PASS":
        raise ValueError(f"MoE isolation failed {name}")
    return name, (directory / f"{name}.stdout.log").read_text().splitlines(), expected


if __name__ == "__main__":
    raise SystemExit(run_suite("Qwen3.5 MoE 单卡输入拒绝与续算", (*DEVICE, *BAD), (), DEVICE, fixture,
                               audit, probe=probe, model_free=True, device_backend="C++ 单卡 MoE / CUDA C++"))
