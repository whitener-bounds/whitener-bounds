"""ViT-B/16 on ImageNet: top-1 accuracy when every MLP matrix (24) is compressed
with each surrogate whitener, with independent or sequential calibration.

    uv run --no-sync python scripts/vit_down.py --pipeline independent --frac 0.25 --seed 0
Calibration sizes are given in images (197 tokens each).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wr import linalg as la, modelutil as mu, vision  # noqa: E402

DT = torch.float64
ap = argparse.ArgumentParser()
ap.add_argument("--pipeline", choices=["independent", "sequential"], required=True)
ap.add_argument("--frac", type=float, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--surrogates", default="identity,diag@1024,asvd@1024,sub@4,sub@16,sub@64,sub@256,sub@1024,"
                                        "sub@4+r1e-4,sub@4+r1e-2,sub@16+r1e-4,sub@16+r1e-2,ref,ref+r1e-4")
ap.add_argument("--ref-images", type=int, default=4096)
ap.add_argument("--per-class", type=int, default=10)
ap.add_argument("--out", default=None)
args = ap.parse_args()
torch.set_grad_enabled(False)
dev = "cuda"
t0 = time.time()
model, name = vision.load("vit-b16", dev)
blocks = mu.blocks_of(model)
xr, xc, _ = vision.pools(args.ref_images, 1024, args.seed)
xv, yv = vision.val_set(args.per_class)
out_path = Path(args.out or f"results/vit/down-{args.pipeline}-frac{args.frac:g}-seed{args.seed}.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
res = json.load(open(out_path)) if out_path.exists() else {"args": vars(args), "runs": {}}
W0 = {(b, n): m.weight.detach().clone() for b, blk in enumerate(blocks) for g, mods in mu.groups_of(blk)
      for n, m in mods}


def restore():
    for b, blk in enumerate(blocks):
        for g, mods in mu.groups_of(blk):
            for n, m in mods:
                m.weight.copy_(W0[(b, n)])


if "baseline" not in res:
    res["baseline"] = vision.accuracy(model, xv, yv)
print(f"baseline top-1 {res['baseline']:.4f} [{time.time() - t0:.0f}s]", flush=True)


def block0_inputs(x, bs=64):
    store = []

    def pre(m, a):
        store.append(a[0].detach())
        raise mu.Stop
    h = blocks[0].register_forward_pre_hook(pre)
    try:
        for i in range(0, len(x), bs):
            try:
                model(x[i:i + bs].to(dev))
            except mu.Stop:
                pass
    finally:
        h.remove()
    return store


def gram(blk, cache, mod, n_img):
    acc = {"G": None, "n": 0, "abs": None}

    def hook(m, i, o):
        z = i[0].detach().reshape(-1, i[0].shape[-1]).to(DT)
        if acc["G"] is None:
            acc["G"] = torch.zeros(z.shape[1], z.shape[1], dtype=DT, device=dev)
            acc["abs"] = torch.zeros(z.shape[1], dtype=DT, device=dev)
        acc["G"] += z.T @ z
        acc["abs"] += z.abs().sum(0)
        acc["n"] += z.shape[0]
    h = mod.register_forward_hook(hook)
    seen = 0
    for c in cache:
        if seen >= n_img:
            break
        blk(c[: n_img - seen])
        seen += min(len(c), n_img - seen)
    h.remove()
    return acc["G"] / acc["n"], acc["abs"] / acc["n"]


def build(spec, blk, cache_cal, cache_ref, mod, d):
    lam = 0.0
    if "+r" in spec:
        spec, l = spec.split("+r")
        lam = float(l)
    I = torch.eye(d, dtype=DT, device=dev)
    if spec == "identity":
        return I
    if spec == "ref":
        S, _ = gram(blk, cache_ref, mod, args.ref_images)
    else:
        kind, n = spec.split("@")
        S, ab = gram(blk, cache_cal, mod, int(n))
        if kind == "diag":
            return torch.diag(torch.diagonal(S))
        if kind == "asvd":
            return torch.diag(ab.clamp(min=1e-30))
    if lam:
        S = S + lam * float(torch.trace(S)) / d * I
    return S


seq = args.pipeline == "sequential"
for spec in args.surrogates.split(","):
    if spec in res["runs"]:
        continue
    ts = time.time()
    restore()
    need_ref = spec.startswith("ref")
    cal = block0_inputs(xc) if not (spec == "identity" or need_ref) else []
    ref = block0_inputs(xr) if need_ref else []
    for b, blk in enumerate(blocks):
        orig = {}
        nxt_cal = [blk(c) for c in cal] if not seq else None
        nxt_ref = [blk(c) for c in ref] if not seq else None
        targets = [mod for g, mods in mu.groups_of(blk) if g in ("mlp_in", "mlp_out") for n, mod in mods]
        if not seq:   # independent: every second moment from the unmodified block
            Sts = [build(spec, blk, cal, ref, mod, mu.get_W(mod).shape[0]) for mod in targets]
        for j, mod in enumerate(targets):
            W = mu.get_W(mod)
            d, d2 = W.shape
            r = max(1, int(round(args.frac * min(d, d2))))
            St = build(spec, blk, cal, ref, mod, d) if seq else Sts[j]
            M = la.compress(St, W, r, W @ W.T if d < d2 else None)
            mu.set_W(mod, M)
        if seq:
            cal = [blk(c) for c in cal]
            ref = [blk(c) for c in ref]
        else:
            cal, ref = nxt_cal, nxt_ref
    acc = vision.accuracy(model, xv, yv)
    res["runs"][spec] = {"top1": acc, "sec": time.time() - ts}
    tmp = out_path.with_suffix(".tmp")
    json.dump(res, open(tmp, "w"), indent=1)
    os.replace(tmp, out_path)
    print(f"  {spec:16s} top1={acc:.4f} [{time.time() - ts:.0f}s]", flush=True)
print(f"done in {time.time() - t0:.0f}s")
