"""End-to-end effect of the surrogate whitener, with independent or sequential
calibration.

    uv run --no-sync python scripts/downstream.py --model gpt2 --pipeline sequential \
        --frac 0.25 --seed 0 --surrogates identity,sub@16384,auto@4096,...

independent : every layer is compressed against second moments of the
              *uncompressed* model (the setting of the layer-wise theory);
sequential  : blocks are processed in order and each group of linear layers is
              calibrated on the activations produced by the already compressed
              prefix (including earlier groups of the same block).

Surrogate specs:  identity | diag@m | asvd@m | sub@m | sub@m+rL | auto@m | ref | ref+rL
                  and sub@m!gels / sub@m!pinv (inverse-based evaluation, for comparison)
m is a number of calibration tokens; L a relative ridge (lambda = L * tr(Sigma_m)/d).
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
AUTO_LAMS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--pipeline", choices=["independent", "sequential"], required=True)
ap.add_argument("--frac", type=float, default=None, help="rank = frac * min(d, d2)")
ap.add_argument("--keep", type=float, default=None, help="rank keeps this fraction of parameters")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--surrogates", required=True)
ap.add_argument("--groups", default=None, help="default: mlp_in,mlp_out for gpt2, all otherwise")
ap.add_argument("--ref-tokens", type=int, default=0, help="reference pool size (layer excess, 'ref')")
ap.add_argument("--depth-windows", type=int, default=8)
ap.add_argument("--c4", action="store_true")
ap.add_argument("--eval-max-windows", type=int, default=None)
ap.add_argument("--bs-eval", type=int, default=8)
ap.add_argument("--redo", default="", help="specs to recompute even if present in the output")
ap.add_argument("--out", default=None)
args = ap.parse_args()
torch.set_grad_enabled(False)
dev = "cuda"
t0 = time.time()

tok, model, ctx = mu.load(args.model, dev)
hf = mu.MODELS[args.model][0]
ids = data.tokens(tok, hf, "wt2-train")
A, B = data.pools(ids)
blocks = mu.blocks_of(model)
GROUPS = (args.groups or ("mlp_in,mlp_out" if args.model == "gpt2" else
                          "attn_in,attn_out,mlp_in,mlp_out")).split(",")
SURR = args.surrogates.split(",")
tag = f"frac{args.frac:g}" if args.frac is not None else f"keep{args.keep:g}"
out_path = Path(args.out or f"results/downstream/{args.model}-{args.pipeline}-{tag}-seed{args.seed}.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
res = json.load(open(out_path)) if out_path.exists() else {"model": args.model, "args": vars(args), "runs": {}}


def save():
    tmp = out_path.with_suffix(".tmp")
    json.dump(res, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, out_path)


def rank_of(d, d2):
    if args.frac is not None:
        return max(1, int(round(args.frac * min(d, d2))))
    return max(1, int(args.keep * d * d2 / (d + d2)))


# ---------------------------------------------------------------- evaluation data
wt2 = data.eval_windows(data.tokens(tok, hf, "wt2-test"), ctx, args.eval_max_windows)
c4 = data.eval_windows(data.tokens(tok, hf, "c4-val"), ctx, 256) if args.c4 else None
depth_w = wt2[: args.depth_windows]
W0 = {}
for b, blk in enumerate(blocks):
    for g, mods in mu.groups_of(blk):
        for n, m in mods:
            W0[(b, n)] = m.weight.detach().to("cpu", copy=True).pin_memory()


def restore():
    for b, blk in enumerate(blocks):
        for g, mods in mu.groups_of(blk):
            for n, m in mods:
                m.weight.copy_(W0[(b, n)], non_blocking=True)
    torch.cuda.synchronize()


if "baseline" not in res:
    restore()
    res["baseline"] = {"wt2": mu.perplexity(model, wt2, args.bs_eval),
                       "c4": mu.perplexity(model, c4, args.bs_eval) if c4 is not None else None}
    save()
H0 = mu.hidden_states(model, depth_w)
print(f"baseline ppl {res['baseline']}  [{time.time() - t0:.0f}s]", flush=True)


# ---------------------------------------------------------------- surrogate specs
def parse(spec):
    inv = None
    if "!" in spec:
        spec, inv = spec.split("!")
    lam = 0.0
    if "+r" in spec:
        spec, l = spec.split("+r")
        lam = float(l)
    kind, m = (spec.split("@") + [None])[:2]
    return dict(kind=kind, m=int(m) if m else None, lam=lam, inv=inv)


def windows_needed(p):
    if p["kind"] in ("identity",):
        return 0
    if p["kind"] == "ref":
        return 0
    return max(1, p["m"] // ctx)


class GramHook:
    def __init__(self, levels):
        self.levels = sorted(set(levels))
        self.G = None
        self.absum = None
        self.n = 0
        self.nw = 0
        self.snaps = {}
        self.abs = {}

    def __call__(self, mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(DT)
        if self.G is None:
            self.G = torch.zeros(x.shape[1], x.shape[1], dtype=DT, device=x.device)
            self.absum = torch.zeros(x.shape[1], dtype=DT, device=x.device)
        self.G += x.T @ x
        self.absum += x.abs().sum(0)
        self.n += x.shape[0]

    def tick(self, nwin):
        self.nw += nwin
        if self.nw in self.levels:
            self.snaps[self.nw] = self.G / self.n
            self.abs[self.nw] = self.absum / self.n


def collect(blk, cache, group_mods, levels):
    """Second moments of the shared input of each group, at nested window counts."""
    hooks, hs = {}, []
    for g, mods in group_mods:
        hk = GramHook(levels)
        hooks[g] = hk
        hs.append(mods[0][1].register_forward_hook(hk))
    try:
        seen = 0
        for h, kw in cache:
            if seen >= max(levels):
                break
            mu.run_block(blk, h, kw)
            seen += h.shape[0]
            for hk in hooks.values():
                hk.tick(h.shape[0])
    finally:
        for h in hs:
            h.remove()
    return hooks


def propagate(blk, cache):
    return [(mu.run_block(blk, h, kw), kw) for h, kw in cache]


def build(p, hook, d):
    """surrogate second moment for parsed spec p from a GramHook of the group."""
    I = torch.eye(d, dtype=DT, device=dev)
    k = p["kind"]
    if k == "identity":
        return I
    if k == "ref":
        S = hook.snaps[max(hook.snaps)]
    else:
        nw = max(1, p["m"] // ctx)
        S = hook.snaps[nw]
        if k == "diag":
            return torch.diag(torch.diagonal(S))
        if k == "asvd":
            return torch.diag(hook.abs[nw].clamp(min=1e-30))
    if p["lam"] > 0:
        S = S + p["lam"] * float(torch.trace(S)) / d * I
    return S


def compress_inverse(St2, W, r, how):
    St = la.psd_sqrt(St2)
    A_ = St @ W
    U, s, Vh = torch.linalg.svd(A_, full_matrices=False)
    Ar = (U[:, :r] * s[:r]) @ Vh[:r]
    if how == "gels":
        return torch.linalg.lstsq(St, Ar).solution          # CUDA: QR without pivoting
    return torch.linalg.pinv(St, rtol=1e-12) @ Ar


def auto_select(hook, nw, W, r, d, rule="bound"):
    """Choose the ridge from calibration data only.
    rule='bound' : minimise the plug-in certificate (1+e)/(1-e) * (1 + lam*beta_hat)
    rule='cert'  : smallest ridge whose plug-in mismatch e_hat is below 1/2
    rule='cv'    : split-half cross-validation of the layer objective
    e_hat is the split-half estimate ||(Sm+lam)^{-1/2}(Sh - Sm)(Sm+lam)^{-1/2}||."""
    Sm, Sh = hook.snaps[nw], hook.snaps[max(1, nw // 2)]
    Sb = 2 * Sm - Sh                                     # second half of the windows
    lam_m, Qm = la.eigh_desc(Sm)
    Dh = Qm.T @ (Sh - Sm) @ Qm
    tr = float(lam_m.clamp(min=0).sum()) / d
    I = torch.eye(d, dtype=DT, device=dev)
    G = W @ W.T if d < W.shape[1] else None
    cands = []
    for g in AUTO_LAMS:
        ls = g * tr
        if ls == 0 and float(lam_m[-1]) <= 1e-12 * float(lam_m[0]):
            e = math.inf
        else:
            dsc = (lam_m.clamp(min=0) + ls).rsqrt()
            lo, hi = la.extremes(Dh * dsc[:, None] * dsc[None, :])
            e = max(abs(lo), abs(hi))
        V, _ = la.output_basis(Sm + ls * I, W, r, G)
        WV = W @ V
        WmM2 = float((W * W).sum() - (WV * WV).sum())
        fm = float((W * (Sm @ W)).sum() - (WV * (Sm @ WV)).sum())
        Bh = (1 + e) / (1 - e) * (1 + ls * WmM2 / max(fm, 1e-300)) if e < 1 else math.inf
        cv = None
        if rule == "cv":
            Va, _ = la.output_basis(Sh + ls * I, W, r, G)
            Da = W - W @ Va @ Va.T
            cv = float((Da * (Sb @ Da)).sum())
        cands.append(dict(g=g, e=e, B=Bh, cv=cv, V=V))
    if rule == "bound":
        ok = [c for c in cands if math.isfinite(c["B"])]
        c = min(ok, key=lambda c: c["B"]) if ok else cands[-1]
    elif rule == "cert":
        ok = [c for c in cands if c["e"] < 0.5]
        c = ok[0] if ok else cands[-1]
    else:
        c = min(cands, key=lambda c: c["cv"])
    return c["B"], c["g"], c["V"]


def layer_excess(Sig_true, W, V, r):
    ref = la.Reference(Sig_true, W, [r])
    Z = ref.V.T @ V
    z2 = (Z ** 2).sum(1)
    lamC = ref.lamC
    exc = float((lamC[:r] * (1 - z2[:r])).sum() - (lamC[r:] * z2[r:]).sum())
    return exc / ref.stats[r]["R2"]


def drift(Su, Sc):
    """discrepancy between the uncompressed-prefix and compressed-prefix second
    moments (the whitener mismatch incurred by independent calibration)."""
    try:
        lam, Q = la.eigh_desc(Sc)
        dl, dh = la.extremes(Su - Sc)
        g = max(abs(dl), abs(dh)) / float(lam[0])
        if float(lam[-1]) <= 1e-12 * float(lam[0]):      # singular compressed-prefix moment
            return dict(rho=math.inf, gamma_rel=g)
        Bh = (Q.T @ Su @ Q) * lam.rsqrt()[:, None] * lam.rsqrt()[None, :]
        lo, hi = la.extremes(Bh)
        rho = math.sqrt(hi / lo) if lo > 1e-12 * hi else math.inf
        return dict(rho=rho, gamma_rel=g)
    except Exception as exc:                              # diagnostic only
        return dict(rho=None, gamma_rel=None, error=type(exc).__name__)


# ---------------------------------------------------------------- main loop
def direct_excess(Sig_true, W, M, r):
    ref = la.Reference(Sig_true, W, [r])
    D = W - M
    f = float((D * (Sig_true @ D)).sum())
    R2 = ref.stats[r]["R2"]
    return (f - R2) / R2


def compress_group(p, hk, rhk, mods, d, nwin, info, b):
    Sig_t = None if p["kind"] in ("auto", "cert", "cv") else build(p, hk if p["kind"] != "ref" else rhk, d)
    for n, mod in mods:
        W = mu.get_W(mod)
        d2 = W.shape[1]
        r = rank_of(d, d2)
        rec = {"r": r}
        V = None
        if p["kind"] in ("auto", "cert", "cv"):
            Bh, g_sel, V = auto_select(hk, nwin, W, r, d, {"auto": "bound", "cert": "cert", "cv": "cv"}[p["kind"]])
            rec.update(lam_rel=g_sel, B_hat=Bh)
            M = W @ V @ V.T
        elif p["inv"]:
            M = compress_inverse(Sig_t, W, r, p["inv"])
        else:
            V, _ = la.output_basis(Sig_t, W, r, W @ W.T if d < d2 else None)
            M = W @ V @ V.T
        if rhk is not None:
            Strue = rhk.snaps[max(rhk.snaps)]
            rec["excess"] = layer_excess(Strue, W, V, r) if V is not None else direct_excess(Strue, W, M, r)
        mu.set_W(mod, M)
        info["layers"][f"b{b}.{n}"] = rec


seq = args.pipeline == "sequential"
ref_w = data.reference_windows(A, ctx, args.ref_tokens) if args.ref_tokens else None
NREF = len(ref_w) if ref_w is not None else 0
REDO = set(x for x in args.redo.split(",") if x)
for spec in SURR:
    if spec in res["runs"] and spec not in REDO:
        continue
    p = parse(spec)
    if p["kind"] == "ref" and ref_w is None:
        raise SystemExit("surrogate 'ref' needs --ref-tokens")
    ts = time.time()
    restore()
    nwin = windows_needed(p)
    levels = ([nwin] + ([max(1, nwin // 2)] if p["kind"] in ("auto", "cert", "cv") else [])) if nwin else []
    cal_w = data.calibration_windows(B, ctx, max([1] + levels), args.seed)
    cache_u = mu.capture_block0_inputs(model, cal_w, 1) if nwin else []
    cache_c = [(h.clone(), kw) for h, kw in cache_u] if seq else None
    ref_u = mu.capture_block0_inputs(model, ref_w, 8) if ref_w is not None else None
    ref_c = [(h.clone(), kw) for h, kw in ref_u] if (ref_u is not None and seq) else None
    info = {"layers": {}}
    for b, blk in enumerate(blocks):
        gm = [(g, mods) for g, mods in mu.groups_of(blk) if g in GROUPS]
        # second moments of the uncompressed model at this block (original weights)
        hooks_u = collect(blk, cache_u, gm, levels) if (gm and nwin) else {}
        rhooks_u = collect(blk, ref_u, gm, [NREF]) if (gm and ref_u is not None) else {}
        next_u = propagate(blk, cache_u) if cache_u else []
        next_ref_u = propagate(blk, ref_u) if ref_u is not None else None
        for g, mods in gm:
            d = mods[0][1].weight.shape[0] if mu.is_conv1d(mods[0][1]) else mods[0][1].in_features
            if seq:   # calibrate on the compressed prefix, after earlier groups of this block
                hk = collect(blk, cache_c, [(g, mods)], levels)[g] if nwin else None
                rhk = collect(blk, ref_c, [(g, mods)], [NREF])[g] if ref_c is not None else None
            else:
                hk = hooks_u.get(g)
                rhk = rhooks_u.get(g)
            compress_group(p, hk, rhk, mods, d, nwin, info, b)
            if seq:   # mismatch that independent calibration would have incurred here
                key = f"b{b}.{mods[0][0]}"
                if rhk is not None:
                    info["layers"][key]["drift"] = drift(rhooks_u[g].snaps[NREF], rhk.snaps[NREF])
                elif hk is not None:
                    info["layers"][key]["drift"] = drift(hooks_u[g].snaps[nwin], hk.snaps[nwin])
        if seq:
            cache_c = propagate(blk, cache_c) if cache_c else cache_c
            ref_c = propagate(blk, ref_c) if ref_c is not None else None
        cache_u, ref_u = next_u, next_ref_u
        del hooks_u, rhooks_u
    tc = time.time() - ts
    ppl = mu.perplexity(model, wt2, args.bs_eval)
    fp32_w = mu.perplexity.fp32_windows
    ppl_c4 = mu.perplexity(model, c4, args.bs_eval) if c4 is not None else None
    fp32_c = mu.perplexity.fp32_windows if c4 is not None else 0
    loc = {}                       # local errors ||X_hat (W - M)||_F on the evaluation windows
    lh = []
    for b, blk in enumerate(blocks):
        for g, mods in mu.groups_of(blk):
            if g not in GROUPS:
                continue
            for n, mod in mods:
                def hk(m, i, o, key=f"b{b}.{n}", bb=b, nn=n):
                    x = i[0].detach().reshape(-1, i[0].shape[-1]).float()
                    D = W0[(bb, nn)].to(x.device).float() - m.weight.detach().float()
                    e = (x @ D) if mu.is_conv1d(m) else (x @ D.T)
                    loc[key] = loc.get(key, 0.0) + float((e * e).sum())
                lh.append(mod.register_forward_hook(hk))
    H1 = mu.hidden_states(model, depth_w)
    for h in lh:
        h.remove()
    prof = [float((a - b_).norm() / a.norm()) for a, b_ in zip(H0, H1)]
    final_abs = float((H0[-1] - H1[-1]).norm())
    exc = [v["excess"] for v in info["layers"].values() if "excess" in v]
    run = dict(spec=spec, ppl=ppl, ppl_c4=ppl_c4, fp32_windows=[fp32_w, fp32_c], depth=prof, final_abs=final_abs,
               local={k: v ** 0.5 for k, v in loc.items()},
               mean_excess=(sum(exc) / len(exc)) if exc else None, sec_compress=tc, **info)
    res["runs"][spec] = run
    save()
    print(f"  {spec:22s} ppl={ppl:10.3f} c4={ppl_c4 if ppl_c4 is None else round(ppl_c4, 3)} "
          f"mean_exc={run['mean_excess']} final_rel_err={prof[-1]:.4f} [{time.time() - ts:.0f}s]", flush=True)
    del cache_u, cache_c, ref_u, ref_c, H1
    torch.cuda.empty_cache()

print(f"done in {time.time() - t0:.0f}s -> {out_path}", flush=True)
