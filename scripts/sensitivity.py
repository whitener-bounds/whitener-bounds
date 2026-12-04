"""Downstream sensitivity of each compressed matrix (the constants L_l of the
depth proposition): compress one matrix at a time with the reference whitener
and record (final hidden-state error) / (local error at that matrix), both on
the same evaluation windows.

    uv run --no-sync python scripts/sensitivity.py --model gpt2 --fracs 0.5,0.25
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wr import data, linalg as la, modelutil as mu  # noqa: E402

DT = torch.float64
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt2")
ap.add_argument("--fracs", default="0.5,0.25")
ap.add_argument("--groups", default="mlp_in,mlp_out")
ap.add_argument("--ref-tokens", type=int, default=2 ** 18)
ap.add_argument("--depth-windows", type=int, default=8)
args = ap.parse_args()
torch.set_grad_enabled(False)
dev = "cuda"
tok, model, ctx = mu.load(args.model, dev)
hf = mu.MODELS[args.model][0]
A, _ = data.pools(data.tokens(tok, hf, "wt2-train"))
ref_w = data.reference_windows(A, ctx, args.ref_tokens)
wt2 = data.eval_windows(data.tokens(tok, hf, "wt2-test"), ctx)[: args.depth_windows]
blocks = mu.blocks_of(model)
G = args.groups.split(",")
mods = [(f"b{b}.{n}", m) for b, blk in enumerate(blocks) for g, ms in mu.groups_of(blk) if g in G for n, m in ms]

acc = {}


def mk(key):
    def hook(m, i, o):
        x = i[0].detach().reshape(-1, i[0].shape[-1]).to(DT)
        acc[key] = acc.get(key, 0) + x.T @ x
    return hook


hs = [m.register_forward_hook(mk(k)) for k, m in mods]
for i in range(0, len(ref_w), 8):
    model(ref_w[i:i + 8].to(dev))
for h in hs:
    h.remove()
H0 = mu.hidden_states(model, wt2)
res = {"model": args.model, "rows": []}
for frac in [float(f) for f in args.fracs.split(",")]:
    for key, m in mods:
        W = mu.get_W(m)
        d, d2 = W.shape
        r = max(1, int(round(frac * min(d, d2))))
        Sig = acc[key] / float(torch.trace(acc[key]))
        M = la.compress(Sig, W, r, W @ W.T if d < d2 else None)
        w0 = m.weight.detach().clone()
        mu.set_W(m, M)
        loc = {"v": 0.0}

        def hk(mm, i, o):
            x = i[0].detach().reshape(-1, i[0].shape[-1]).float()
            D = w0.float() - mm.weight.detach().float()
            e = (x @ D) if mu.is_conv1d(mm) else (x @ D.T)
            loc["v"] += float((e * e).sum())
        h = m.register_forward_hook(hk)
        H1 = mu.hidden_states(model, wt2)
        h.remove()
        m.weight.copy_(w0)
        final = float((H0[-1] - H1[-1]).norm())
        local = loc["v"] ** 0.5
        res["rows"].append(dict(layer=key, frac=frac, local=local, final=final, alpha=final / local))
        print(f"frac={frac} {key:12s} local={local:10.3f} final={final:10.3f} alpha={final / local:.3f}", flush=True)
out = Path(f"results/sensitivity/{args.model}.json")
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
