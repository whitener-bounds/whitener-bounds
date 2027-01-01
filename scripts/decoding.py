"""Decoding throughput of Llama-2-7B with factorized layers (Section 6.7 of the paper), in eager mode and
with each decoding step replayed as a CUDA graph.

    uv run python scripts/decoding.py

At batch size one, eager decoding is dominated by the time to start each matrix product on the GPU, and
a factorized layer starts two instead of one. With a static cache of keys and values, transformers
compiles the decoding step with torch.compile in "reduce-overhead" mode, which removes this overhead.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from transformers import CompileConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wr import modelutil as mu  # noqa: E402
from wr.factorized import factorize  # noqa: E402

torch.set_grad_enabled(False)
dev = "cuda"
NEW, REPEAT = 128, 5                                    # new tokens; timed repetitions
res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "model": []}


def tokens_per_second(model, prompt, **options):
    def generate():
        model.generate(prompt, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, **options)
    for _ in range(2):                                  # warm-up (and compilation)
        generate()
    times = []
    for _ in range(REPEAT):
        torch.cuda.synchronize()
        t = time.perf_counter()
        generate()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return NEW / sorted(times)[len(times) // 2]


for keep in (1.0, 0.8, 0.6, 0.4):
    _, model, _ = mu.load("llama2-7b", dev)
    if keep < 1:
        factorize(model, keep)
    model.config.use_cache = True
    prompt = torch.randint(0, 32000, (1, 128), device=dev)
    row = dict(keep=keep, params=sum(w.numel() for w in model.parameters()), eager_tok_s=tokens_per_second(model, prompt))
    compiled = CompileConfig(fullgraph=False, mode="reduce-overhead")
    row["graph_tok_s"] = tokens_per_second(model, prompt, cache_implementation="static", compile_config=compiled)
    res["model"].append(row)
    print(json.dumps(row), flush=True)
    del model
    torch.cuda.empty_cache()
    torch._dynamo.reset()

out = Path("results/latency/decoding.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
