"""Time of one factorized matrix product, and prefill time of Llama-2-7B (Section 6.7 of the paper).

    uv run python scripts/latency.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wr import modelutil as mu  # noqa: E402
from wr.factorized import factorize, rank  # noqa: E402

torch.set_grad_enabled(False)
dev, dt = "cuda", torch.float16
res = {"device": torch.cuda.get_device_name(0), "layer": [], "model": []}


def median_time(fn, n=100, warm=20):
    """Median time of a call in ms, on the GPU."""
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(n):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


for d, p in [(4096, 4096), (4096, 11008), (11008, 4096)]:
    W = torch.randn(d, p, device=dev, dtype=dt) / d ** 0.5
    for tokens in (1, 8192):
        x = torch.randn(tokens, d, device=dev, dtype=dt)
        dense = median_time(lambda: x @ W)
        for keep in (0.8, 0.6, 0.4):
            r = rank(d, p, keep)
            U = torch.randn(d, r, device=dev, dtype=dt) / d ** 0.5
            V = torch.randn(r, p, device=dev, dtype=dt) / r ** 0.5
            factorized = median_time(lambda: (x @ U) @ V)
            res["layer"].append(dict(d=d, p=p, tokens=tokens, keep=keep, r=r, ms_dense=dense, ms_factorized=factorized))
            print(f"{d} x {p}, {tokens} tokens, keep {keep}: rank {r}, speed-up {dense / factorized:.2f}", flush=True)

for keep in (1.0, 0.8, 0.6, 0.4):
    _, model, _ = mu.load("llama2-7b", dev)
    if keep < 1:
        factorize(model, keep)
    x = torch.randint(0, 32000, (1, 2048), device=dev)
    row = dict(keep=keep, params=sum(w.numel() for w in model.parameters()), prefill_ms=median_time(lambda: model(x), n=30, warm=5))
    res["model"].append(row)
    print(f"Llama-2-7B, keep {keep}: {row['params'] / 1e9:.2f}B parameters, prefill {row['prefill_ms']:.1f} ms", flush=True)
    del model
    torch.cuda.empty_cache()

out = Path("results/latency/prefill.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
