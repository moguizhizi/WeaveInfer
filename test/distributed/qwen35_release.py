"""检查常驻 Qwen3.5 TP1 每个请求的实际回收顺序与首段可写缓存。"""

import struct
import uuid

import numpy as np

from qwen35_layer_trace import check_layer_trace
from run_qwen35_progress import CONV, KV, MATRIX, RANGE, tensor

# 提交前取消没有本卡上下文。其余请求的序号由执行器在准入时分配。
CONTEXTS = ("short_a", "long_b", "short_a_again", "stream_cancel", "reuse_after_cancel", "eos")


def check_releases(config, rows, log):
    """/**
     * 核对服务响应、Worker 的实际前向与回收记录。允许取消信号到达前多完成一次未交付的前向。
     * @param config 原始模型配置，按实际层序复核各上下文的计算区间。
     * @param rows 同一常驻会话中的逐请求报告，含启动、取消与卸载。
     * @param log 进程原始标准错误日志。
     * @return 完成归还的请求、页数及逐层执行统计。缺失或不一致时抛出异常。
     */"""
    ready = rows["startup"]["ready"]
    shutdown = rows["unload"]["shutdown"]
    empty = [dict(active=False, tokens=0, capacity=0, device_bytes=0)]
    if (len(ready["workers"]) != 1 or ready["model_load_count"] != 1 or ready["chunked_prefill_size"] != 128
            or shutdown["workers"] != ready["workers"] or shutdown["shutdown_complete"] is not True
            or shutdown.get("cache_after_unload") != empty):
        raise ValueError("worker continuity or shutdown")
    seen = set()
    for name in (*CONTEXTS, "cancel"):
        result = rows[name]["result"]
        key = result["uuid"]
        if key in seen or uuid.UUID(hex=key).version != 4 or uuid.UUID(hex=key).hex != key:
            raise ValueError(f"request identity {name}")
        seen.add(key)
        if result["workers"] != ready["workers"] or result["reusable"] is not True:
            raise ValueError(f"worker changed or not reusable {name}")
        field = "cache_after_error" if name in ("cancel", "stream_cancel") else "cache_after_generate"
        if result.get(field) != empty:
            raise ValueError(f"coordinator cache still active {name}")
        if name in ("cancel", "stream_cancel"):
            if result["status"] != "FAIL" or result.get("cancelled") is not True or "token_ids" in result:
                raise ValueError(f"unconfirmed cancellation {name}")
        elif result["status"] != "PASS" or result["finish_reason"] != ("eos" if name == "eos" else "length"):
            raise ValueError(f"unexpected finish {name}")
    if rows["cancel"]["result"]["steps"]:
        raise ValueError("sample before admission")

    short = rows["short_a"]["result"]["request"]["token_ids"]
    long = rows["long_b"]["result"]["request"]["token_ids"]
    if not 0 < len(short) <= 128 or len(long) <= 128:
        raise ValueError("expected short and cross-page prompts")
    receipts, lengths = [], []
    current = 1
    for line in log.splitlines():
        if line.startswith("QWEN35_LAYERS context="):
            if not line.startswith(f"QWEN35_LAYERS context={current} "):
                raise ValueError("forward outside request lifetime")
        if not line.startswith("QWEN35_RELEASE "):
            continue
        if current > len(CONTEXTS):
            raise ValueError("extra release")
        name = CONTEXTS[current - 1]
        result = rows[name]["result"]
        prompt = result["request"]["token_ids"]
        if prompt != (long if name in ("long_b", "stream_cancel") else short):
            raise ValueError(f"wrong prompt {name}")
        _, key, generation, handle, reason, end, pages, slots_left, pages_left = line.split()
        if key != result["uuid"] or generation != "1" or handle != str(current):
            raise ValueError(f"release identity {name}")
        if reason != {"stream_cancel": "4", "eos": "1"}.get(name, "3"):
            raise ValueError(f"release reason {name}")
        if name == "stream_cancel":
            partial = rows[name]["tokens_received"]
            if not 0 < len(partial) < result["request"]["max_new_tokens"] or partial != [
                    step["token_id"] for step in result["steps"]]:
                raise ValueError("cancelled output")
            outputs = len(partial)
        else:
            outputs = len(result["token_ids"])
        end, pages = int(end), int(pages)
        expected = len(prompt) + outputs - 1
        if end != expected and not (name == "stream_cancel" and end == expected + 1):
            raise ValueError(f"release progress {name}")
        if pages != (end + 127) // 128 or slots_left != "0" or pages_left != "0":
            raise ValueError(f"release accounting {name}")
        lengths.append((len(prompt), end - len(prompt) + 1))
        receipts.append(dict(request=name, uuid=key, context=current, confirmed=end, pages=pages))
        current += 1

    if len(receipts) != len(CONTEXTS):
        raise ValueError("missing release")
    return dict(receipts=receipts, **check_layer_trace(config, log, lengths, 128))


def check_initial(directory, config, rows, order):
    """/**
     * 按首段输入比较相同 Prompt 在不同请求中的逐层张量。仅用于设备检查与合成记录判定。
     * @param directory Worker 只写首段记录的独立目录。
     * @param config 原始模型配置，确定 FP16 的 KV、卷积窗口和递归矩阵形状。
     * @param rows 同一会话的请求回执，用于校验 UUID 和输入。
     * @param order 经过逐层执行核对的配置层序。
     * @return 逐层数值差异、阈值及首个分歧。格式和归属错误直接失败，数值差异单独告警。
     */"""
    text = config.get("text_config", config)
    kv = (text["num_key_value_heads"], text["head_dim"])
    matrix = (text["linear_num_value_heads"], text["linear_key_head_dim"], text["linear_value_head_dim"])
    channels = 2 * text["linear_num_key_heads"] * matrix[1] + matrix[0] * matrix[2]
    if text["linear_conv_kernel_dim"] != 4 or min(*kv, *matrix, channels) <= 0:
        raise ValueError("invalid cache dimensions")
    expected, reference, details = set(), {}, []
    total = different = 0
    peak = absolute = 0.0
    first = None
    for ctx, name in enumerate(CONTEXTS, 1):
        result = rows[name]["result"]
        ids = result["request"]["token_ids"][:128]
        end = len(ids)
        filename = f"initial_{ctx}_1_0_{end}_prefill.bin"
        expected.add(filename)
        if not (directory / filename).is_file():
            raise ValueError(f"missing initial state {name}")
        with (directory / filename).open("rb") as stream:
            if (stream.read(RANGE.size) != RANGE.pack(bytes.fromhex(result["uuid"]), ctx, 1, 0, end) or
                    stream.read(4 * end) != struct.pack(f"={end}I", *ids)):
                raise ValueError(f"initial owner or input {name}")
            for layer, kind in enumerate(order):
                if kind == "F":
                    parts = [(label, KV, (layer, end, i, *kv), (end, *kv)) for i, label in enumerate(("K", "V"))]
                else:
                    parts = [("conv", CONV, (layer, end, channels, 4), (channels, 4)),
                             ("state", MATRIX, (layer, end, *matrix, 0), matrix)]
                for part, fmt, fields, shape in parts:
                    actual = tensor(stream, fmt, fields, shape, f"{name} layer={layer} {part}", allow_vk=part == "state")
                    source = "long_b" if name in ("long_b", "stream_cancel") else "short_a"
                    key = source, layer, part
                    if source == name:
                        reference[key] = actual
                        continue
                    diff = np.abs(actual.astype(np.float32) - reference[key].astype(np.float32))
                    count = int(np.count_nonzero(diff))
                    maximum, subtotal = float(diff.max()), float(diff.sum(dtype=np.float64))
                    entry = dict(request=name, reference=source, layer=layer, part=part, shape=shape,
                                 failed_elements=count, max_abs_error=maximum, mean_abs_error=subtotal / diff.size,
                                 numeric_status="WARNING" if count else "PASS")
                    if count and first is None:
                        pos = tuple(map(int, np.unravel_index((diff != 0).argmax(), shape)))
                        first = dict(entry, position=pos, expected=float(reference[key][pos]), actual=float(actual[pos]))
                    details.append(entry)
                    total += diff.size
                    different += count
                    peak = max(peak, maximum)
                    absolute += subtotal
            if stream.read(1):
                raise ValueError(f"trailing tensor data {name}")
    if {path.name for path in directory.glob("initial_*")} != expected:
        raise ValueError("extra initial state")
    return dict(comparisons=details, first_diff=first, threshold=0.0, compared_elements=total,
                failed_elements=different, max_abs_error=peak, mean_abs_error=absolute / total,
                numeric_status="WARNING" if different else "PASS")
