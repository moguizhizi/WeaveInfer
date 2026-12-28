"""按全局头号比较 Qwen3.5 普通 TP2 的 Q/K 旋转结果与线性 V 门控输出。"""
import json
import sys

import numpy as np

from run_forward_plan import audit as audit_forward, layer_order
from run_http_admission import require
from run_qwen35_batch import run_suite
from run_qwen35_mlp import checkpoint, compare
from run_worker_sum import probe as generate
from weaveinfer.qwen3_process_chat import text_config

FIXTURES = ("even", "uneven", "replicated", "decode", "deferred", "padded", "nonzero_start", "linear_scale",
            "rank_input", "missing_key", "qgatekv_width", "short_query", "late_query", "early_key", "extra_key",
            "wrong_dtype", "missing_head", "wrong_gate", "wrong_layer", "extra_bytes", "truncated", "nan", "inf",
            "bad_ratio", "bad_k_heads", "bad_rotary", "roundoff", "replica_warning")
DEVICE = ("prefill_7", "prefill_8", "prefill_9")


def partition(text, rank):
    """/** 独立按 TP2 头组计算全局 Q、KV、线性 K 和 V 区间。两卡复制单 KV 头时只分 Q。 */"""
    q, k, linear, v = (text[key] for key in ("num_attention_heads", "num_key_value_heads",
                                             "linear_num_key_heads", "linear_num_value_heads"))
    require(rank in (0, 1) and q >= 2 and k > 0 and linear >= 2 and v > 0 and q % k == v % linear == 0,
            "invalid head groups")

    def split(count):
        mid = (count+1)//2
        return range(mid) if rank == 0 else range(mid, count)

    def expand(heads, ratio):
        return range(heads.start*ratio, heads.stop*ratio)

    kv = split(k) if k > 1 else range(1)
    keys = split(linear)
    return (split(q) if k == 1 else expand(kv, q//k), kv, keys, expand(keys, v//linear))


def load(path, config, rows, rank):
    """/**
     * 依据当前卡实际拥有的头数和归约次序解析三维连续记录。
     * @param path 本卡本次执行证据。
     * @param config 原始全局配置。
     * @param rows 当前指令的有效位置数。
     * @param rank 本卡序号。
     * @return 每层的输入、投影、逐头激活和输出。拒绝缺失、混用布局和额外记录。
     */"""
    text = text_config(config)
    q, k, linear, v = map(len, partition(text, rank))
    h, d, kd, vd = (text[x] for x in ("hidden_size", "head_dim", "linear_key_head_dim", "linear_value_head_dim"))
    order = layer_order(config).split(",")
    lines = (path / "heads.txt").read_text().splitlines()[::-1]
    result = []
    with (path / "heads.bin").open("rb") as raw:
        def take(i, name, shape, sums=None):
            size = int(np.prod(shape))
            stage = str(2*i+1 if sums is None else sums)
            expected = " ".join([str(i), name, stage, *map(str, shape)])
            actual = lines.pop() if lines else ""
            require(actual == expected, f"rank={rank} expected {expected}, found {actual}")
            arr = np.fromfile(raw, "<f2", count=size)
            require(arr.size == size and np.isfinite(arr).all(), f"rank={rank} invalid data {expected}")
            return arr.reshape(shape)

        for i, kind in enumerate(order):
            if kind.endswith("F"):
                x = take(i, "full_input", (1, rows, h))[0]
                merged = take(i, "qgatekv", (1, rows, (q+k)*2*d))[0]
                query = merged[:, :2*q*d].reshape(rows, q, 2*d)[:, :, :d]
                key = merged[:, 2*q*d:(2*q+k)*d].reshape(rows, k, d)
                result.append(dict(x=x, q=query, k=key, query=take(i, "query", (q, rows, d)).swapaxes(0, 1)))
            else:
                x = take(i, "linear_input", (1, rows, h))[0]
                offset = 2*linear*kd + v*vd
                merged = take(i, "qkvzba", (1, rows, offset+v*(vd+2)))[0]
                z = merged[:, offset:offset+v*vd].reshape(rows, v, vd)
                if lines and lines[-1].startswith(f"{i} value_rows "):
                    value = take(i, "value_rows", (1, rows, v*vd)).reshape(rows, v, vd)
                    layout = "token"
                else:
                    parts = [take(i, "value_head", (1, rows, vd))[0] for _ in range(v)]
                    value = np.stack(parts, axis=1)
                    layout = "head"
                out = take(i, "value_gated", (1, rows, v*vd)).reshape(rows, v, vd)
                result.append(dict(x=x, v=value, z=z, gated=out, layout=layout))

        for i, entry in enumerate(result):
            if "q" in entry:
                entry["key"] = np.concatenate([take(i, "key_row", (1, k, d), 2*len(order)+1) for _ in range(rows)])
        require(not lines and not raw.read(1), "trailing head trace")
    return result


def rotary(config, start, rows):
    """/** 文本位置只使用一维递增序列，按配置生成实际旋转部分的正余弦。 */"""
    text = text_config(config)
    params, scaling = {}, {}
    for obj in (config, text):
        params.update({k: obj[k] for k in ("partial_rotary_factor", "rope_theta") if k in obj})
        params.update(obj.get("rope_parameters") or {})
        scaling.update(obj.get("rope_scaling") or {})
    dim = int(text["head_dim"] * params.get("partial_rotary_factor", 0.25) + 1e-5)
    kind = scaling.get("type", scaling.get("rope_type", params.get("rope_type", "default")))
    scale = scaling.get("factor", 1) if kind == "linear" else 1
    theta = params.get("rope_theta", 10000.0)
    require(0 < dim <= text["head_dim"] and dim % 2 == 0 and theta > 0 and scale > 0, "invalid rotary config")
    div = np.power(np.float32(theta), np.arange(0, dim, 2, dtype=np.float32)/dim)
    angle = np.arange(start, start+rows, dtype=np.float32)[:, None, None]/scale/div
    return np.cos(angle), np.sin(angle)


def per_head(checks, seq, layer, rank, kind, heads, actual, expected):
    """/** 每个局部头与对应全局头单独核对，重复 K 头保留两卡各自的结果。 */"""
    require(actual.ndim == 3 and actual.shape == expected.shape and actual.shape[1] == len(heads),
            "wrong head shape")
    for local, global_id in enumerate(heads):
        checks.append(dict(sequence=seq, layer=layer, rank=rank, stage=kind, head=global_id,
                           **compare(actual[:, local], expected[:, local])))


def verify_inputs(pair, seq, layer):
    """/** 上游完整隐藏向量应在两卡一致，真实输入分歧单独报错。 */"""
    require(len(pair) == 2 and np.array_equal(pair[0]["x"], pair[1]["x"]),
            f"inconsistent input seq={seq} layer={layer}")


def replicas(pair, metadata, checks, seq, layer):
    """/** 相同全局 K 头在两个 Rank 都存在时，独立保留投影和实际落页差异。 */"""
    common = set(metadata[0][1]).intersection(metadata[1][1])
    for head in sorted(common):
        for stage in ("k", "key"):
            a, b = (pair[rank][stage][:, metadata[rank][1].index(head)] for rank in (0, 1))
            checks.append(dict(sequence=seq, layer=layer, rank=1, reference_rank=0, stage="replica_"+stage,
                               head=head, **compare(b, a)))


def probe(args, directory, row, *, peer=False):
    """/** 正式生成时仅给双卡 Eager 指令绑定逐头观察器。 */"""
    config = json.loads((args.model / "config.json").read_text())
    require(config["model_type"] == "qwen3_5", "requires dense Qwen3.5")
    generate(args, directory, row, prompt_size=int(row["case"].split("_")[1]), trace_heads=True)
    return args.model.resolve(), config


def audit(directory, model, config, row):
    """/** 在进程完成后单卡独立算全宽 Q/K/Z 投影，并用本卡实际输入复算逐头归一化。 */"""
    import torch

    audit_forward(directory, config, row)
    text = text_config(config)
    eps = text.get("rms_norm_eps", config.get("rms_norm_eps", 1e-6))
    read = checkpoint(model)
    h, d, vd = (text[x] for x in ("hidden_size", "head_dim", "linear_value_head_dim"))
    workers = row["result"]["workers"]
    ranks = [partition(text, rank) for rank in range(2)]
    torch.set_float32_matmul_precision("highest")
    row.update(reference_device="cuda:0", reference_backend="PyTorch FP32, TF32 disabled", torch=torch.__version__)
    steps, start = [], 0
    for seq, rows in zip(row["sequences"], row["lengths"]):
        paths = [directory / "sums" / str(w["pid"]) / str(seq) for w in workers]
        results = [load(path, config, rows, rank) for rank, path in enumerate(paths)]
        steps.append((seq, rows, start, paths, results))
        start += rows

    def device(arr):
        return torch.from_numpy(arr).to("cuda:0", torch.float32)

    def norm(tensor, weight):
        x = device(tensor)
        return (x*torch.rsqrt(x.square().mean(-1, keepdim=True)+eps)*weight).half()

    checks = row["head_checks"] = []
    layouts = row["value_layouts"] = []
    for i, kind in enumerate(layer_order(config).split(",")):
        full = kind.endswith("F")
        prefix = f"layers.{i}." + ("self_attn." if full else "linear_attn.")
        if full:
            matrices = dict(q=device(read(prefix+"q_proj.weight", (2*text["num_attention_heads"]*d, h), half=True)),
                            k=device(read(prefix+"k_proj.weight", (text["num_key_value_heads"]*d, h), half=True)))
            weights = {name: device(read(prefix+name+"_norm.weight", (d,)))+1 for name in ("q", "k")}
        else:
            matrices = dict(z=device(read(prefix+"in_proj_z.weight", (text["linear_num_value_heads"]*vd, h), half=True)))
            weights = dict(v=device(read(prefix+"norm.weight", (vd,))))

        for seq, rows, position, paths, results in steps:
            pair = [result[i] for result in results]
            verify_inputs(pair, seq, i)
            x = device(pair[0]["x"])
            projection = {}
            for key, matrix in matrices.items():
                size = vd if key == "z" else d
                columns = size*2 if key == "q" else size
                raw = (x @ matrix.T).half().reshape(rows, -1, columns)
                projection[key] = raw[:, :, :size].cpu().numpy()
            if full:
                replicas(pair, ranks, checks, seq, i)
                cos, sin = map(device, rotary(config, position, rows))
                half = cos.shape[-1]

            for rank, (entry, path) in enumerate(zip(pair, paths)):
                q, k, _, v = ranks[rank]
                for name, heads in ((("q", q), ("k", k)) if full else (("z", v),)):
                    baseline = projection[name][:, heads.start:heads.stop]
                    baseline.tofile(path / f"reference_{i}_{name}.bin")
                    per_head(checks, seq, i, rank, name, heads, entry[name], baseline)
                if full:
                    for source, name, heads in (("q", "query", q), ("k", "key", k)):
                        value = norm(entry[source], weights[source]).float()
                        left, right = value[..., :half], value[..., half:2*half]
                        ref = torch.cat((left*cos-right*sin, left*sin+right*cos, value[..., 2*half:]), dim=-1)
                        baseline = ref.half().cpu().numpy()
                        baseline.tofile(path / f"reference_{i}_{name}.bin")
                        per_head(checks, seq, i, rank, name, heads, entry[name], baseline)
                else:
                    layouts.append(dict(rank=rank, sequence=seq, layer=i, layout=entry["layout"]))
                    baseline = (norm(entry["v"], weights["v"]) * torch.nn.functional.silu(device(entry["z"])).half())
                    result = baseline.cpu().numpy()
                    result.tofile(path / f"reference_{i}_gated.bin")
                    per_head(checks, seq, i, rank, "gated", v, entry["gated"], result)
        del matrices, weights
    row["replicated_k"] = text["num_key_value_heads"] == 1
    row["head_status"] = "WARNING" if any(c["numeric_status"] == "WARNING" for c in checks) else "PASS"


def fixture(directory, name, row):
    """/** 手工排列双卡头号和各层记录，区分按头、按位置和按物理页取数。 */"""
    repeated = name in ("replicated", "replica_warning")
    uneven = name == "uneven"
    rows = 1 if name == "decode" else 3
    heads = [([0, 1], [0], [0, 1]), ([2, 3], [1], [2, 3])]
    if repeated:
        heads = [([0, 1, 2], [0], [0, 1]), ([3, 4], [0], [2, 3])]
    elif uneven:
        heads = [([0, 1, 2, 3], [0, 1], [0, 1, 2, 3]), ([4, 5], [2], [4, 5])]
    config = dict(model_type="qwen3_5", vocab_size=64, num_hidden_layers=2, full_attention_interval=2,
                  num_attention_heads=5 if repeated else (6 if uneven else 4), num_key_value_heads=1 if repeated
                  else (3 if uneven else 2), linear_num_value_heads=6 if uneven else 4,
                  linear_num_key_heads=3 if uneven else 2, linear_key_head_dim=2, linear_value_head_dim=3,
                  head_dim=4, hidden_size=8, rope_parameters={"partial_rotary_factor": 0.5})
    if name == "bad_ratio":
        config["num_attention_heads"] = 3
    elif name == "bad_k_heads":
        config["linear_num_key_heads"] = 1
    elif name == "bad_rotary":
        config["rope_parameters"]["partial_rotary_factor"] = 0.75
    elif name == "linear_scale":
        config["rope_scaling"] = dict(type="linear", factor=2)
    row.update(length=rows, config=config)
    paths, expected = [], []
    for rank, (queries, keys, values) in enumerate(heads):
        q, k, v = len(queries), len(keys), len(values)
        records = []

        def add(i, stage, count, x):
            records.append([f"{i} {stage} {count} " + " ".join(map(str, x.shape)), x.astype("<f2")])

        def group(indices, size, offset):
            ids = np.arange(rows)[:, None, None]*100 + np.array(indices)[None, :, None]*10
            return (offset + ids + np.arange(size)[None, None, :]).astype("<f2")

        x = np.arange(rows*8).reshape(1, rows, 8)
        z, value = group(values, 3, 20), group(values, 3, 40)
        query, key = group(queries, 4, 60), group(keys, 4, 80)
        add(0, "linear_input", 1, x)
        offset = 2*(v//2)*2 + v*3
        merged = np.zeros((1, rows, offset + v*5))
        merged[0, :, offset:offset+3*v] = z.reshape(rows, -1)
        add(0, "qkvzba", 1, merged)
        if name in ("deferred", "padded", "missing_head"):
            for j in range(v):
                add(0, "value_head", 1, value[:, j:j+1].swapaxes(0, 1))
        else:
            add(0, "value_rows", 1, value.reshape(1, rows, -1))
        add(0, "value_gated", 1, (value+1).reshape(1, rows, -1))
        add(1, "full_input", 3, x)
        qgate = np.concatenate((query, -query), axis=2).reshape(rows, -1)
        add(1, "qgatekv", 3, np.concatenate((qgate, key.reshape(rows, -1), -key.reshape(rows, -1)), axis=1)[None])
        add(1, "query", 3, (query+2).swapaxes(0, 1))
        for j in range(rows):
            add(1, "key_row", 5, key[j:j+1]+3)
        expected.append(dict(q=query, k=key, z=z, v=value, gated=value+1, query=query+2, key=key+3))
        if rank:
            if name == "rank_input":
                records[0][1][0, 0, 0] += 1
            elif name == "missing_key":
                records.pop()
            elif name == "qgatekv_width":
                records[5][0] = "1 qgatekv 3 1 3 25"
            elif name == "short_query":
                records[6][0] = "1 query 3 1 3 4"
            elif name == "late_query":
                records[6][0] = "1 query 4 2 3 4"
            elif name == "early_key":
                records[-1][0] = "1 key_row 3 1 1 4"
            elif name == "extra_key":
                records.append(records[-1])
            elif name == "wrong_dtype":
                records[0][1] = x.astype("<f4")
            elif name == "missing_head":
                records.pop(2)
            elif name == "padded":
                records[2][0] = "0 value_head 1 1 4 3"
            elif name == "wrong_gate":
                records[3][0] = "0 value_gated 1 1 3 5"
            elif name == "wrong_layer":
                records[0][0] = "1 linear_input 1 1 3 8"
            elif name == "nan":
                records[-1][1][0, 0, 0] = np.nan
            elif name == "inf":
                records[2][1][0, 0, 0] = np.inf
            elif name == "roundoff":
                records[3][1][0, 0, 0] += 1
            elif name == "replica_warning":
                records[-1][1][0, 0, 0] += 1
        path = directory / str(rank)
        paths.append(path)
        path.mkdir()
        (path / "heads.txt").write_text("".join(line+"\n" for line, _ in records))
        raw = b"".join(tensor.tobytes() for _, tensor in records)
        if rank and name == "truncated":
            raw = raw[:-1]
        if rank and name == "extra_bytes":
            raw += b"x"
        (path / "heads.bin").write_bytes(raw)

    valid = name in ("even", "uneven", "replicated", "decode", "deferred", "nonzero_start", "linear_scale",
                     "roundoff", "replica_warning")
    checks = row["checks"] = []
    try:
        start = 23 if name == "nonzero_start" else 0
        cos, sin = rotary(config, start, rows)
        position = np.arange(start, start+rows) / (2 if name == "linear_scale" else 1)
        require(np.allclose(cos[:, 0, 0], np.cos(position)) and np.allclose(sin[:, 0, 0], np.sin(position)),
                "wrong positions")
        outputs = [load(path, config, rows, rank) for rank, path in enumerate(paths)]
        for i in (0, 1):
            verify_inputs([output[i] for output in outputs], 2, i)
        replicas([output[1] for output in outputs], [partition(config, rank) for rank in (0, 1)], checks, 2, 1)
        for rank, (linear, full) in enumerate(outputs):
            q, k, _, v = partition(config, rank)
            require((list(q), list(k), list(v)) == heads[rank], "wrong global head assignment")
            for stage, ids in (("v", v), ("z", v), ("gated", v), ("q", q), ("k", k), ("query", q), ("key", k)):
                layer = int(stage in full)
                per_head(checks, 2, layer, rank, stage, ids, outputs[rank][layer][stage], expected[rank][stage])
    except AssertionError as error:
        if valid:
            raise
        reason = dict(bad_ratio="invalid head groups", bad_k_heads="invalid head groups", bad_rotary="invalid rotary",
                      rank_input="inconsistent input", extra_key="trailing", extra_bytes="trailing", wrong_dtype="trailing")
        require(str(error).startswith(reason.get(name, "rank=1")), f"{name} unexpected rejection: {error}")
        row["rejected"] = str(error)
        return

    warnings = [c for c in checks if c["numeric_status"] == "WARNING"]
    require(sum(c["stage"].startswith("replica_") for c in checks) == (2 if repeated else 0),
            "wrong replicated K comparison count")
    expected_warnings = {"roundoff": ["gated"], "replica_warning": ["replica_key", "key"]}
    require(valid and [c["stage"] for c in warnings] == expected_warnings.get(name, []), "wrong head classification")
    require(all(c["rank"] == 1 and c["head"] == (0 if repeated else 2) for c in warnings), "wrong warning owner")


if __name__ == "__main__":
    sys.exit(run_suite("双卡 Q/K 旋转与 V 头归一化门控", FIXTURES, (), DEVICE, fixture, audit, probe=probe, world=2))
