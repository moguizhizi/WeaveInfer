#!/usr/bin/env python3
"""为进程端 Qwen3.5 MoE 文本验收准备独立的 Transformers CPU 自由生成对照。"""

import argparse
import hashlib
import json
from pathlib import Path


PROMPTS = ("The capital of France is", "The next integers after 1, 2, 3, 4 are")
OUTPUT = 8


def identity(model):
    """/** 绑定已校验权重的分片索引、文本配置和分词器，禁止跨版本复用对照。 */"""
    return {name: hashlib.sha256((model / name).read_bytes()).hexdigest()
            for name in ("config.json", "model.safetensors.index.json", "tokenizer.json")}


def load_text(model):
    """/**
     * 将正式多模态检查点中的文本张量逐项绑定到官方语言模型，避免将整个视觉分支载入内存。
     * @param model 已按发布清单逐分片校验的模型目录。
     * @return 严格核对所有参数后的 CPU FP16 模型，未加载参数或缓冲区会直接报错。
     */"""
    import torch
    from safetensors import safe_open
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
        Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig, Qwen3_5MoeTextRotaryEmbedding,
    )

    config = Qwen3_5MoeTextConfig(**json.loads((model / "config.json").read_text())["text_config"])
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    with torch.device("meta"):
        decoder = Qwen3_5MoeForCausalLM(config)
    # 位置编码为按配置计算的非持久缓冲区，检查点中没有这两个张量。
    decoder.model.rotary_emb = Qwen3_5MoeTextRotaryEmbedding(config)
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    files = {}
    for key in decoder.state_dict():
        source = key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key
        files.setdefault(index[source], []).append((key, source))
    state = {}
    for name, entries in sorted(files.items()):
        if Path(name).name != name:
            raise ValueError("expected a local shard")
        with safe_open(model / name, framework="pt", device="cpu") as source:
            for key, remote in entries:
                state[key] = source.get_tensor(remote).to(dtype=torch.float16)
        print(name, len(entries), flush=True)
    decoder.load_state_dict(state, strict=True, assign=True)
    if any(t.is_meta for t in (*decoder.parameters(), *decoder.buffers())):
        raise ValueError("incomplete reference model")
    return decoder.eval()


def generate(model, output):
    """/**
     * 从独立生成的历史逐步取最大值，不输入待测后端的输出。保存逐步 FP32 全词表用于三级比对。
     * @param model 与 GPU 进程会话相同的模型目录。
     * @param output 当前运行独占的对照证据目录。
     */"""
    import numpy as np
    import torch
    import transformers

    tokenizer = transformers.AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    decoder = load_text(model)
    meta = dict(identity=identity(model), torch=torch.__version__, transformers=transformers.__version__,
                device="cpu", dtype="float16", cases=[])
    with torch.inference_mode():
        for index, text in enumerate(PROMPTS):
            prompt = tokenizer.encode(text, add_special_tokens=False)
            request = dict(token_ids=prompt, max_new_tokens=OUTPUT, temperature=0, top_k=0, top_p=1,
                           seed=0, eos_token_ids=[])
            history, scores, cache = [], [], None
            inputs = torch.tensor([prompt], dtype=torch.long)
            for _ in range(OUTPUT):
                result = decoder(input_ids=inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = result.past_key_values
                logits = result.logits[0, -1].float()
                if not torch.isfinite(logits).all():
                    raise ValueError("nonfinite reference")
                inputs = logits.argmax().reshape(1, 1)
                history.append(inputs.item())
                scores.append(logits.numpy())
            np.save(output / f"scores_{index}.npy", np.stack(scores), allow_pickle=False)
            decoded = tokenizer.decode(history)
            meta["cases"].append(dict(request=request, token_ids=history, text=decoded))
            print(index, history, repr(decoded), flush=True)
    with (output / "reference.json").open("x") as stream:
        json.dump(meta, stream, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    generate(args.model, args.output)
