"""GPT-2 and Llama-2-7B compressed as whole networks with each whitener (Section 6.5 of the paper).

    uv run python scripts/networks.py --model gpt2 --calibration sequential --frac 0.25 --seed 0 \
        --c4 --ref-tokens 1048576 --whiteners identity,diag@262144,asvd@262144,sub@16384,ref

independent : all second moments are computed in the original network;
sequential  : the layers are compressed in order, and each second moment is computed with the
              previous layers already compressed.

Whiteners: identity (plain SVD), diag@m, asvd@m, sub@m (sample second moment) and ref (the reference),
where m is the number of calibration tokens. sub@m!gels and sub@m!pinv compute the layer with a
least-squares solve and with a pseudo-inverse instead of Eq. (4), for the comparison of Section 6.6.
"""
from __future__ import annotations

import argparse
import json
import math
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
ap.add_argument("--calibration", choices=["independent", "sequential"], required=True)
ap.add_argument("--frac", type=float, default=None, help="rank = frac * min(d, p)")
ap.add_argument("--keep", type=float, default=None, help="the rank keeps this fraction of the parameters")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--whiteners", required=True)
ap.add_argument("--groups", default=None, help="default: mlp_in,mlp_out for GPT-2, all otherwise")
ap.add_argument("--ref-tokens", type=int, default=0, help="size of the reference; 0: no reference")
ap.add_argument("--hidden-windows", type=int, default=8, help="windows for the errors of the hidden states")
ap.add_argument("--c4", action="store_true", help="also evaluate on C4")
ap.add_argument("--eval-windows", type=int, default=None, help="use only the first windows of the test set")
ap.add_argument("--bs-eval", type=int, default=8)
ap.add_argument("--out", default=None)
args = ap.parse_args()
torch.set_grad_enabled(False)
dev = "cuda"
t0 = time.time()

tok, model, ctx = mu.load(args.model, dev)
hf = mu.MODELS[args.model][0]
first, second = data.halves(data.tokens(tok, hf, "wt2-train"))
blocks = mu.blocks_of(model)
GROUPS = (args.groups or ("mlp_in,mlp_out" if args.model == "gpt2" else "attn_in,attn_out,mlp_in,mlp_out")).split(",")
level = f"frac{args.frac:g}" if args.frac is not None else f"keep{args.keep:g}"
out_path = Path(args.out or f"results/networks/{args.model}-{args.calibration}-{level}-seed{args.seed}.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
res = json.loads(out_path.read_text()) if out_path.exists() else {"model": args.model, "args": vars(args), "runs": {}}


def save():
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, indent=1))
    os.replace(tmp, out_path)


def rank_of(d, p):
    if args.frac is not None:
        return max(1, int(round(args.frac * min(d, p))))
    return max(1, int(args.keep * d * p / (d + p)))


# ---------------------------------------------------------------- evaluation data and original weights
wt2 = data.eval_windows(data.tokens(tok, hf, "wt2-test"), ctx, args.eval_windows)
c4 = data.eval_windows(data.tokens(tok, hf, "c4-val"), ctx, 256) if args.c4 else None
W0 = {(b, n): m.weight.detach().to("cpu", copy=True)
      for b, blk in enumerate(blocks) for g, mods in mu.groups_of(blk) for n, m in mods}


def restore():
    for b, blk in enumerate(blocks):
        for g, mods in mu.groups_of(blk):
            for n, m in mods:
                m.weight.copy_(W0[(b, n)])


def evaluate():
    return {"ppl": mu.perplexity(model, wt2, args.bs_eval),
            "ppl_c4": mu.perplexity(model, c4, args.bs_eval) if c4 is not None else None}


if "baseline" not in res:
    base = evaluate()
    res["baseline"] = {"wt2": base["ppl"], "c4": base["ppl_c4"]}
    save()
H0 = mu.hidden_states(model, wt2[: args.hidden_windows])
print(f"original network: {res['baseline']} [{time.time() - t0:.0f}s]", flush=True)


# ---------------------------------------------------------------- second moments
class Moment:
    """Hook that adds up the second moment and the mean absolute values of the inputs of a layer."""

    def __init__(self):
        self.G, self.absolute, self.n = 0, 0, 0

    def __call__(self, mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(DT)
        self.G = self.G + x.T @ x
        self.absolute = self.absolute + x.abs().sum(0)
        self.n += len(x)

    def second(self):
        return self.G / self.n

    def mean_abs(self):
        return self.absolute / self.n


def collect(blk, cache, groups):
    """Second moments of the shared input of each group of layers, over the cached inputs of a block."""
    if not cache:
        return {}
    moments = {g: Moment() for g, _ in groups}
    hooks = [mods[0][1].register_forward_hook(moments[g]) for g, mods in groups]
    try:
        for h, kw in cache:
            mu.run_block(blk, h, kw)
    finally:
        for h in hooks:
            h.remove()
    return moments


def propagate(blk, cache):
    return [(mu.run_block(blk, h, kw), kw) for h, kw in cache]


def whitener(kind, moment, d):
    if kind == "identity":
        return torch.eye(d, dtype=DT, device=dev)
    if kind == "diag":
        return torch.diag(torch.diagonal(moment.second()))
    if kind == "asvd":
        return torch.diag(moment.mean_abs().clamp(min=1e-30))
    return moment.second()                               # sub and ref


# ---------------------------------------------------------------- compression
def with_inverse(S, W, r, how):
    """The layer S^{-1/2} [S^{1/2} W]_r, computed with a least-squares solve or a pseudo-inverse."""
    R = la.psd_sqrt(S)
    U, s, Vh = torch.linalg.svd(R @ W, full_matrices=False)
    truncated = (U[:, :r] * s[:r]) @ Vh[:r]
    if how == "gels":
        return torch.linalg.lstsq(R, truncated).solution  # CUDA: QR without pivoting
    return torch.linalg.pinv(R, rtol=1e-12) @ truncated


def compress_layer(mod, S, how, Sigma):
    """Replace the weights of a layer; return its rank and its relative error under Sigma."""
    W = mu.get_W(mod)
    r = rank_of(*W.shape)
    M = with_inverse(S, W, r, how) if how else la.compress(S, W, r)
    mu.set_W(mod, M)
    rec = {"r": r}
    if Sigma is not None:
        rec["ratio"] = la.Reference(Sigma, W, [r]).relative_error_of(M, r)
    return rec


sequential = args.calibration == "sequential"
ref_w = data.reference_windows(first, ctx, args.ref_tokens) if args.ref_tokens else None
for spec in args.whiteners.split(","):
    if spec in res["runs"]:
        continue
    name, how = (spec.split("!") + [None])[:2]
    kind, m = (name.split("@") + [None])[:2]
    if kind == "ref" and ref_w is None:
        raise SystemExit("the whitener 'ref' needs --ref-tokens")
    ts = time.time()
    restore()
    # inputs of the current block, for the calibration set (cal) and for the reference: in the original
    # network (ref) and, with sequential calibration, in the network compressed so far (ref_now)
    cal = mu.capture_block0_inputs(model, data.calibration_windows(second, ctx, max(1, int(m) // ctx), args.seed), 1) if m else []
    ref = mu.capture_block0_inputs(model, ref_w, 8) if ref_w is not None else []
    ref_now = [(h.clone(), kw) for h, kw in ref] if sequential else []
    layers = {}
    for b, blk in enumerate(blocks):
        groups = [(g, mods) for g, mods in mu.groups_of(blk) if g in GROUPS]
        in_original = collect(blk, ref, groups)          # this block still has its original weights
        cal_moments, ref_moments = ({}, {}) if sequential else (collect(blk, cal, groups), in_original)
        ref = propagate(blk, ref)
        if not sequential:
            cal = propagate(blk, cal)
        for g, mods in groups:
            if sequential:                               # with the earlier layers of this block compressed
                cal_moments, ref_moments = collect(blk, cal, [(g, mods)]), collect(blk, ref_now, [(g, mods)])
            Sigma = ref_moments[g].second() if ref_moments else None
            S = whitener(kind, (ref_moments if kind == "ref" else cal_moments).get(g), mu.get_W(mods[0][1]).shape[0])
            for n, mod in mods:
                layers[f"b{b}.{n}"] = compress_layer(mod, S, how, Sigma)
            if sequential and Sigma is not None:         # inputs before and after the compression of the previous layers
                layers[f"b{b}.{mods[0][0]}"]["drift"] = la.discrepancy(in_original[g].second(), Sigma)
        if sequential:
            cal, ref_now = propagate(blk, cal), propagate(blk, ref_now)
    run = evaluate()
    # error of each layer on the inputs that it receives in the compressed network, over the windows below
    error, hooks = {}, []
    for b, blk in enumerate(blocks):
        for g, mods in mu.groups_of(blk):
            for n, mod in mods if g in GROUPS else []:
                def hook(mod, inp, out, key=f"b{b}.{n}", W=W0[(b, n)]):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                    D = W.to(dev).float() - mod.weight.detach().float()
                    error[key] = error.get(key, 0.0) + float(((x @ (D if mu.is_conv1d(mod) else D.T)) ** 2).sum())
                hooks.append(mod.register_forward_hook(hook))
    H1 = mu.hidden_states(model, wt2[: args.hidden_windows])
    for h in hooks:
        h.remove()
    run["hidden"] = [float((a - c).norm() / a.norm()) for a, c in zip(H0, H1)]    # at the first block, and after each block
    run["error"] = {k: math.sqrt(v) for k, v in error.items()}
    run["layers"] = layers
    res["runs"][spec] = run
    save()
    print(f"  {spec:18s} perplexity {run['ppl']:10.3f}, C4 {run['ppl_c4']}, last hidden state {run['hidden'][-1]:.4f} "
          f"[{time.time() - ts:.0f}s]", flush=True)
    del cal, ref, ref_now, H1
    torch.cuda.empty_cache()
print(f"done in {time.time() - t0:.0f}s -> {out_path}", flush=True)
