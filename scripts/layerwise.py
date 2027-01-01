"""Second moments of the inputs of 12 layers of a model, and every whitener against the reference
(Sections 6.2 to 6.4 of the paper).

    uv run python scripts/layerwise.py --model gpt2 [--independent]

The reference is the second moment of the first 2^20 tokens of the first half of the WikiText-2
training text. The calibration sets are random windows of its second half; each set contains the
smaller ones. --independent also forms calibration sets of single tokens drawn independently.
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
from wr import data, linalg as la, modelutil as mu  # noqa: E402

DT = torch.float64
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--T", type=int, default=512, help="tokens per window")
ap.add_argument("--ref-tokens", type=int, default=2 ** 20)
ap.add_argument("--cal-windows", default="2,8,32,128,512", help="calibration sizes, in windows (images for ViT-B/16)")
ap.add_argument("--blocks", default="auto", help="default: the first, the middle and the last block")
ap.add_argument("--groups", default="attn_in,attn_out,mlp_in,mlp_out")
ap.add_argument("--independent", action="store_true", help="also calibration sets of independent tokens")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--out", default=None)
args = ap.parse_args()

torch.set_grad_enabled(False)
dev = "cuda"
t0 = time.time()
sizes = [int(w) for w in args.cal_windows.split(",")]
if args.model.startswith("vit"):
    from wr import vision
    if args.independent:
        raise SystemExit("--independent is not supported for the vision transformer")
    model, hf = vision.load(args.model, dev)
    T = vision.TOKENS
    ref_w, cal_w = vision.pools(args.ref_tokens // T, max(sizes), args.seed)
    ids = None
else:
    tok, model, _ = mu.load(args.model, dev)
    hf, T = mu.MODELS[args.model][0], args.T
    ids = data.tokens(tok, hf, "wt2-train")
    first, second = data.halves(ids)
    ref_w = data.reference_windows(first, T, args.ref_tokens)
    cal_w = data.calibration_windows(second, T, max(sizes), args.seed)
REF = [len(ref_w) * T // 16, len(ref_w) * T]            # a reference of 16 times fewer tokens, and the full one
M = [w * T for w in sizes]
assert len(ref_w) % 16 == 0, "the reference must have a multiple of 16 windows"
blocks = mu.blocks_of(model)
L = len(blocks)
if args.blocks != "auto":
    targets = [int(b) for b in args.blocks.split(",")]
else:
    targets = [0, 5, 11] if args.model in ("gpt2", "vit-b16") else [0, L // 2, L - 1]
out_path = Path(args.out or f"results/layerwise/{args.model}.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
print(f"{args.model}: {L} blocks, targets {targets}, reference {REF}, calibration {M}", flush=True)

result = {"model": args.model, "hf": hf, "seed": args.seed, "T": T, "ref_levels": REF, "m_levels": M, "layers": {}}
if out_path.exists():
    result = json.loads(out_path.read_text())
    print(f"resuming: {len(result['layers'])} layers done", flush=True)


def save():
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, out_path)


class Collector:
    """Hook that adds up the second moment of the inputs of one layer, and keeps it at given sizes."""

    def __init__(self, d):
        self.d = d
        self.start([])

    def start(self, keep, bands=0):
        """keep: numbers of tokens at which the second moment is stored. bands: for independent tokens,
        the number of groups of tokens (see below); the hook then uses self.band."""
        self.G = torch.zeros(self.d, self.d, dtype=DT, device=dev)
        self.absolute = torch.zeros(self.d, dtype=DT, device=dev)
        self.n, self.keep, self.moment, self.mean_abs = 0, keep, {}, {}
        self.bands = [torch.zeros_like(self.G) for _ in range(bands)]
        self.batch, self.band = 1, None

    def __call__(self, mod, inp, out):
        x = inp[0].detach().reshape(self.batch, -1, self.d).to(DT)       # OPT flattens the batch in its MLP
        if self.bands:
            flat, band = x.reshape(-1, self.d), self.band.to(dev).reshape(-1)
            for k, G in enumerate(self.bands):
                rows = flat[band == k]
                if len(rows):
                    G += rows.T @ rows
            return
        for y in x:
            self.G += y.T @ y
            self.absolute += y.abs().sum(0)
            self.n += len(y)
            if self.n in self.keep:
                self.moment[self.n] = (self.G / self.n).cpu()
                self.mean_abs[self.n] = (self.absolute / self.n).cpu()


def run(windows, pairs, stop, bands=None):
    hooks = [mod.register_forward_hook(c) for mod, c in pairs]
    try:
        for i in range(0, len(windows), args.bs):
            x = windows[i:i + args.bs]
            for _, c in pairs:
                c.batch = len(x)
                c.band = None if bands is None else bands[i:i + args.bs]
            mu.forward_upto(model, x.to(dev), stop)
    finally:
        for h in hooks:
            h.remove()


def independent_moments(pairs, stop):
    """Every token of the second half enters a calibration set of expected size m with probability
    m / N, independently of the others. One uniform number per token decides for all sizes, so the
    sets are nested: band k holds the tokens that are in set k but not in the smaller ones."""
    windows = data.all_windows(second, T)
    u = torch.rand(windows.shape, generator=torch.Generator().manual_seed(5000 + args.seed), dtype=DT)
    edges = torch.tensor([m / windows.numel() for m in M], dtype=DT)
    band = torch.bucketize(u, edges, right=True)
    for _, c in pairs:
        c.start([], bands=len(M))
    run(windows, pairs, stop, band)
    counts = [int((band <= k).sum()) for k in range(len(M))]
    return {c: {m: (sum(c.bands[: k + 1]) / counts[k]).cpu() for k, m in enumerate(M)} for _, c in pairs}


def whiteners(d, calibration, mean_abs, independent, reference):
    """Pairs (name, matrix); the second moments are on the CPU and are moved to the GPU one at a time."""
    yield "identity", torch.eye(d, dtype=DT, device=dev)
    yield "diag", torch.diag(torch.diagonal(calibration[M[-1]]).to(dev))
    yield "asvd", torch.diag(mean_abs[M[-1]].clamp(min=1e-30).to(dev))
    for m in M:
        yield f"sub{m}", calibration[m].to(dev)
    for m in M if independent else []:
        yield f"iid{m}", independent[m].to(dev)
    yield f"ref{REF[0]}", reference[REF[0]].to(dev)


for b in targets:
    todo = {f"b{b}.{g}": mods[0] for g, mods in mu.groups_of(blocks[b])
            if g in args.groups.split(",") and f"b{b}.{g}" not in result["layers"]}
    if not todo:
        continue
    collectors = {key: Collector(mu.get_W(mod).shape[0]) for key, (_, mod) in todo.items()}
    pairs = [(mod, collectors[key]) for key, (_, mod) in todo.items()]
    for c in collectors.values():
        c.start(REF)
    run(ref_w, pairs, blocks[b])
    reference = {key: c.moment for key, c in collectors.items()}
    for c in collectors.values():
        c.start(M)
    run(cal_w, pairs, blocks[b])
    calibration = {key: (c.moment, c.mean_abs) for key, c in collectors.items()}
    independent = independent_moments(pairs, blocks[b]) if args.independent else {}
    print(f"[block {b}] second moments collected [{time.time() - t0:.0f}s]", flush=True)
    for key, (name, mod) in todo.items():
        W = mu.get_W(mod)
        d, p = W.shape
        ranks = sorted({max(1, min(d, p) // k) for k in (16, 8, 4, 2)})
        ref = la.Reference(reference[key][REF[1]].to(dev), W, ranks)
        rec = {"module": name, "summary": ref.summary(), "ranks": ranks, "whiteners": {}}
        moments, mean_abs = calibration[key]
        for w, S in whiteners(d, moments, mean_abs, independent.get(collectors[key]), reference[key]):
            rec["whiteners"][w] = la.evaluate(ref, S)
        result["layers"][key] = rec
        save()
        last = rec["whiteners"][f"sub{M[-1]}"]
        print(f"  {key:14s} {name:10s} d={d:6d} p={p:6d} effective rank {ref.erank:7.2f}; {M[-1]} tokens: "
              f"relative error {last['ratio'][str(ranks[1])]:.4f}, rho {last['rho']:.3g}", flush=True)
        del ref
        torch.cuda.empty_cache()
print(f"done in {time.time() - t0:.0f}s -> {out_path}", flush=True)
