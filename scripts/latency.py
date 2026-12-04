"""Inference cost of rank-r factorisations (independent of the whitener).

Every surrogate whitener returns factors of identical shape (W V_r) and V_r^T,
so the whitener affects accuracy but not inference cost. This measures the cost
as a function of r: (i) a single linear layer, dense vs factorised, for the
Llama-2-7B shapes; (ii) end-to-end prefill and decoding of Llama-2-7B with every
linear layer of every block factorised at a given parameter-retention ratio.

    uv run --no-sync python scripts/latency.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wr import modelutil as mu  # noqa: E402

torch.set_grad_enabled(False)
dev = "cuda"
dt = torch.float16
KEEPS = [1.0, 0.8, 0.6, 0.4]
res = {"device": torch.cuda.get_device_name(0), "layer": [], "model": []}


def timeit(fn, n=100, warm=20):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    ts.sort()
    return ts[len(ts) // 2]


for (d, d2) in [(4096, 4096), (4096, 11008), (11008, 4096)]:
    W = torch.randn(d, d2, device=dev, dtype=dt) / d ** 0.5
    for n in [1, 16, 256, 2048, 8192]:
        x = torch.randn(n, d, device=dev, dtype=dt)
        t_dense = timeit(lambda: x @ W)
        for keep in KEEPS[1:]:
            r = 64 * int(keep * d * d2 / (d + d2) // 64)        # tensor-core aligned rank
            U = torch.randn(d, r, device=dev, dtype=dt) / d ** 0.5
            V = torch.randn(r, d2, device=dev, dtype=dt) / r ** 0.5
            t_fac = timeit(lambda: (x @ U) @ V)
            res["layer"].append(dict(d=d, d2=d2, tokens=n, keep=keep, r=r, ms_dense=t_dense, ms_fact=t_fac))
            print(f"layer {d}x{d2} n={n:5d} keep={keep} r={r:5d} dense={t_dense:.3f}ms fact={t_fac:.3f}ms "
                  f"speedup={t_dense / t_fac:.2f}", flush=True)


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


for keep in KEEPS:
    tok, model, ctx = mu.load("llama2-7b", dev)
    if keep < 1:
        factorise(model, keep)
    nparam = sum(p.numel() for p in model.parameters())
    x = torch.randint(0, 32000, (1, 2048), device=dev)
    t_prefill = timeit(lambda: model(x), n=30, warm=5)
    model.config.use_cache = True
    prompt = torch.randint(0, 32000, (1, 128), device=dev)
    torch.cuda.synchronize()
    t = time.time()
    model.generate(prompt, max_new_tokens=128, min_new_tokens=128, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    tps = 128 / (time.time() - t)
    res["model"].append(dict(keep=keep, params=nparam, prefill_ms=t_prefill, decode_tok_s=tps,
                             mem_gb=torch.cuda.max_memory_allocated() / 2 ** 30))
    print(f"llama2-7b keep={keep} params={nparam / 1e9:.2f}B prefill(2048)={t_prefill:.1f}ms "
          f"decode={tps:.1f} tok/s", flush=True)
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

out = Path("results/latency/llama2-7b.json")
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
