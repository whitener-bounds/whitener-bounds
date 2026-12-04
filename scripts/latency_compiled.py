"""Decoding throughput with the kernel-launch overhead removed.

At batch size one, eager decoding of a 7B model is dominated by per-kernel launch
overhead, and a factorised layer launches two matrix products instead of one.
This repeats the decoding measurement of latency.py with a static KV cache, for
which transformers compiles the decoding step with torch.compile in
"reduce-overhead" mode (each step replayed as a CUDA graph), and with eager
decoding on the same node for comparison.

    uv run --no-sync python scripts/latency_compiled.py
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

torch.set_grad_enabled(False)
dev = "cuda"
dt = torch.float16
KEEPS = [1.0, 0.8, 0.6, 0.4]
NEW, REP = 128, 5
res = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "model": []}


class Fact(torch.nn.Module):
    def __init__(self, lin, keep):
        super().__init__()
        d, d2 = lin.in_features, lin.out_features
        r = 64 * int(keep * d * d2 / (d + d2) // 64)            # tensor-core aligned rank
        self.a = torch.nn.Linear(d, r, bias=False, device=dev, dtype=dt)
        self.b = torch.nn.Linear(r, d2, bias=lin.bias is not None, device=dev, dtype=dt)

    def forward(self, x):
        return self.b(self.a(x))


def factorise(model, keep):
    for blk in mu.blocks_of(model):
        for parent in (blk.self_attn, blk.mlp):
            for name, child in list(parent.named_children()):
                if isinstance(child, torch.nn.Linear):
                    setattr(parent, name, Fact(child, keep))


def tok_per_s(model, prompt, **kw):
    for _ in range(2):                                          # warm-up (and compilation)
        model.generate(prompt, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, **kw)
    ts = []
    for _ in range(REP):
        torch.cuda.synchronize()
        t = time.perf_counter()
        model.generate(prompt, max_new_tokens=NEW, min_new_tokens=NEW, do_sample=False, **kw)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort()
    return NEW / ts[len(ts) // 2]


for keep in KEEPS:
    tok, model, ctx = mu.load("llama2-7b", dev)
    if keep < 1:
        factorise(model, keep)
    model.config.use_cache = True
    nparam = sum(p.numel() for p in model.parameters())
    prompt = torch.randint(0, 32000, (1, 128), device=dev)
    row = dict(keep=keep, params=nparam, weight_gb=2 * nparam / 2 ** 30)
    row["eager_tok_s"] = tok_per_s(model, prompt)
    try:
        cc = CompileConfig(fullgraph=False, mode="reduce-overhead")
        row["graph_tok_s"] = tok_per_s(model, prompt, cache_implementation="static", compile_config=cc)
        row["compiled"] = getattr(model, "_compiled_call", None) is not None
    except Exception as e:                                      # record, do not hide, a failure
        row["graph_error"] = f"{type(e).__name__}: {e}"[:500]
    res["model"].append(row)
    print(json.dumps(row), flush=True)
    del model
    torch.cuda.empty_cache()
    torch._dynamo.reset()

out = Path("results/latency/llama2-7b-compiled.json")
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
