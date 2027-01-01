"""ViT-B/16 on ImageNet: top-1 accuracy when every MLP matrix is compressed with each whitener
(Section 6.5 of the paper).

    uv run python scripts/vision_transformer.py --calibration independent --frac 0.25

Whiteners: identity (plain SVD), diag@n, asvd@n, sub@n (sample second moment) and ref (the reference),
where n is the number of calibration images (197 tokens each).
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
ap.add_argument("--calibration", choices=["independent", "sequential"], required=True)
ap.add_argument("--frac", type=float, required=True, help="fraction of the full rank")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--whiteners", default="identity,diag@1024,asvd@1024,sub@4,sub@16,sub@64,sub@256,sub@1024,ref")
ap.add_argument("--ref-images", type=int, default=4096)
ap.add_argument("--per-class", type=int, default=10)
ap.add_argument("--out", default=None)
args = ap.parse_args()
torch.set_grad_enabled(False)
dev = "cuda"
t0 = time.time()
model, _ = vision.load("vit-b16", dev)
blocks = mu.blocks_of(model)
ref_images, cal_images = vision.pools(args.ref_images, 1024, args.seed)
images, labels = vision.val_set(args.per_class)
out_path = Path(args.out or f"results/vision_transformer/{args.calibration}-frac{args.frac:g}.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
res = json.loads(out_path.read_text()) if out_path.exists() else {"args": vars(args), "runs": {}}
W0 = {(b, n): m.weight.detach().clone() for b, blk in enumerate(blocks) for g, mods in mu.groups_of(blk) for n, m in mods}


def restore():
    for b, blk in enumerate(blocks):
        for g, mods in mu.groups_of(blk):
            for n, m in mods:
                m.weight.copy_(W0[(b, n)])


if "baseline" not in res:
    res["baseline"] = vision.accuracy(model, images, labels)
print(f"original network: top-1 accuracy {res['baseline']:.4f} [{time.time() - t0:.0f}s]", flush=True)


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


def whitener(kind, blk, inputs, mod):
    """The whitener of a layer, from the inputs of its block."""
    d = mu.get_W(mod).shape[0]
    if kind == "identity":
        return torch.eye(d, dtype=DT, device=dev)
    G, absolute, n = torch.zeros(d, d, dtype=DT, device=dev), torch.zeros(d, dtype=DT, device=dev), 0

    def hook(m, i, o):
        nonlocal G, absolute, n
        x = i[0].detach().reshape(-1, d).to(DT)
        G += x.T @ x
        absolute += x.abs().sum(0)
        n += len(x)
    h = mod.register_forward_hook(hook)
    for x in inputs:
        blk(x)
    h.remove()
    if kind == "diag":
        return torch.diag(torch.diagonal(G / n))
    if kind == "asvd":
        return torch.diag((absolute / n).clamp(min=1e-30))
    return G / n                                         # sub and ref


sequential = args.calibration == "sequential"
for spec in args.whiteners.split(","):
    if spec in res["runs"]:
        continue
    ts = time.time()
    restore()
    kind, n = (spec.split("@") + [None])[:2]
    inputs = [] if kind == "identity" else block0_inputs(ref_images if kind == "ref" else cal_images[: int(n)])
    for blk in blocks:
        layers = [mod for g, mods in mu.groups_of(blk) if g in ("mlp_in", "mlp_out") for _, mod in mods]
        if not sequential:                               # all second moments from the original block
            S = [whitener(kind, blk, inputs, mod) for mod in layers]
            following = [blk(x) for x in inputs]
        for j, mod in enumerate(layers):
            W = mu.get_W(mod)
            r = max(1, int(round(args.frac * min(W.shape))))
            mu.set_W(mod, la.compress(whitener(kind, blk, inputs, mod) if sequential else S[j], W, r))
        inputs = [blk(x) for x in inputs] if sequential else following
    res["runs"][spec] = {"top1": vision.accuracy(model, images, labels)}
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out_path)
    print(f"  {spec:12s} top-1 accuracy {res['runs'][spec]['top1']:.4f} [{time.time() - ts:.0f}s]", flush=True)
print(f"done in {time.time() - t0:.0f}s -> {out_path}")
