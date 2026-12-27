"""对照原始文本配置和请求长度，核对 Qwen3.5 稠密 TP1 进程的实际逐轮分派记录。"""


def check_layer_trace(config, log, lengths, chunk_size):
    """/**
     * 独立推导每轮应有的层序与输入范围，检查同一常驻实例从首请求起的完整记录。
     * @param config 来自模型目录的原始配置，显式层序优先于间隔。
     * @param log 截至最后一个待检查请求完成时的原生进程标准错误文本。
     * @param lengths 按提交顺序排列的 (输入长度, 实际输出长度)，均为正整数。
     * @param chunk_size 正式入口配置的 Prefill 分块上限，单位为 Token。
     * @return 加载计划、分块数和解码步数。缺失、多余或不匹配的记录直接报错。
     */"""
    text = config.get("text_config", config)
    count = text["num_hidden_layers"]
    if "layer_types" in text:
        kinds = {"full_attention": "F", "linear_attention": "L"}
        order = "".join(kinds[kind] for kind in text["layer_types"])
    else:
        interval = text["full_attention_interval"]
        order = "".join("F" if i % interval == 0 else "L" for i in range(1, count + 1))
    if len(order) != count or set(order) != {"L", "F"} or not lengths or chunk_size <= 0:
        raise ValueError("invalid hybrid configuration or request lengths")

    # 只接收本次诊断的完整记录。额外的计划、上下文或计算轮都不能被静默忽略。
    marker = "QWEN35_LAYERS "
    records = iter(line.partition(marker)[2] for line in log.splitlines() if marker in line)

    def expect(record):
        actual = next(records, None)
        if actual != record:
            raise ValueError(f"expected {record!r}, got {actual!r}")

    expect("plan=" + order)
    layers = ",".join(f"{i}{kind}" for i, kind in enumerate(order))
    chunks = steps = 0
    for context, (prompt, generated) in enumerate(lengths, 1):
        if prompt < 1 or generated < 1:
            raise ValueError("empty request or generation")
        prefix = f"context={context} generation=1"
        for start in range(0, prompt, chunk_size):
            size = min(chunk_size, prompt - start)
            expect(f"{prefix} phase=prefill start={start} count={size} layers={layers}")
            chunks += 1
        # 首个输出由最后一个 Prefill 分块产生。尾块只有一个 Token 时仍是 Prefill。
        for start in range(prompt, prompt + generated - 1):
            expect(f"{prefix} phase=decode start={start} count=1 layers={layers}")
            steps += 1
    extra = next(records, None)
    if extra is not None:
        raise ValueError(f"unexpected layer trace: {extra!r}")
    return dict(layer_order=order, contexts=len(lengths), prefill_chunks=chunks, decode_steps=steps)


def main():
    """/**
     * 用手写的短日志检查层序判定器，覆盖单 Token 尾块、连续解码及上下文切换。
     * @return 判定符合预期时返回 0，任一误判或执行异常返回非零。全程不加载模型。
     */"""
    import argparse
    import json
    from pathlib import Path
    import shlex
    import sys
    import traceback

    from run_process_tp import capture, save_report

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output.resolve()
    if not out.is_dir() or (out / "summary.json").exists():
        parser.error("需要全新的结果目录")

    config = {"text_config": dict(num_hidden_layers=3, full_attention_interval=2,
                                  layer_types=["full_attention", "linear_attention", "linear_attention"])}
    interval = dict(num_hidden_layers=3, full_attention_interval=2)
    log = """startup
QWEN35_LAYERS plan=FLL
QWEN35_LAYERS context=1 generation=1 phase=prefill start=0 count=2 layers=0F,1L,2L
QWEN35_LAYERS context=1 generation=1 phase=prefill start=2 count=1 layers=0F,1L,2L
QWEN35_LAYERS context=1 generation=1 phase=decode start=3 count=1 layers=0F,1L,2L
QWEN35_LAYERS context=1 generation=1 phase=decode start=4 count=1 layers=0F,1L,2L
QWEN35_LAYERS context=2 generation=1 phase=prefill start=0 count=1 layers=0F,1L,2L
QWEN35_LAYERS context=2 generation=1 phase=decode start=1 count=1 layers=0F,1L,2L
"""
    cases = {
        "explicit": log,
        "interval": log.replace("FLL", "LFL").replace("0F,1L", "0L,1F"),
        "missing_plan": log.replace("QWEN35_LAYERS plan=FLL", ""),
        "wrong_plan": log.replace("plan=FLL", "plan=LFL"),
        "duplicate_plan": log.replace("plan=FLL", "plan=FLL\nQWEN35_LAYERS plan=FLL"),
        "missing_layer": log.replace("0F,1L,2L", "0F,2L", 1),
        "duplicate_layer": log.replace("0F,1L,2L", "0F,1L,1L", 1),
        "wrong_type": log.replace("0F,1L,2L", "0F,1F,2L", 1),
        "wrong_order": log.replace("0F,1L,2L", "0F,2L,1L", 1),
        "tail_phase": log.replace("prefill start=2", "decode start=2"),
        "wrong_context": log.replace("context=2", "context=1"),
        "wrong_generation": log.replace("generation=1", "generation=2", 1),
        "missing_decode": log[:log.rfind("QWEN35_LAYERS")],
        "extra_decode": log + log.splitlines()[-1],
        "wrong_count": log.replace("count=2", "count=1", 1),
        "wrong_position": log.replace("decode start=3", "decode start=4", 1),
    }
    rows = []
    for name, raw in cases.items():
        order = {"explicit": "FLL", "interval": "LFL"}.get(name)
        row = dict(case=name, backend="python/trace", status="FAIL", log=raw, expected_order=order)
        try:
            result = check_layer_trace(interval if name == "interval" else config, raw, [(3, 3), (1, 2)], 2)
            if result != dict(layer_order=order, contexts=2, prefill_chunks=3, decode_steps=3):
                raise AssertionError(f"unexpected trace result {result}")
            row.update(status="PASS", **result)
        except ValueError as error:
            row.update(status="FAIL" if order else "PASS", reason=str(error))
        except Exception:
            row.update(reason=traceback.format_exc())
        rows.append(row)
        (out / f"{name}.json").write_text(json.dumps(row, indent=2))

    meta = dict(report_title="Qwen3.5 层序日志判定", report_description="仅检查合成日志，不执行模型。",
                expected_case_count=len(cases), git=capture(["git", "rev-parse", "HEAD"]),
                command=shlex.join([sys.executable, *sys.argv]), gpu="未使用", cuda="未使用",
                architecture="未编译", warmup=0, iterations=1, repeats=1)
    return int(save_report(out, rows, meta) != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
