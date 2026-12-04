"""Layer-wise measurements for one model: collect activation second moments and
evaluate every surrogate whitener against the reference second moment.

    uv run --no-sync python scripts/layerwise.py --model gpt2 --seed 0 [--iid] [--save-grams]

Pools (see wr/data.py): reference = first 2^20 tokens of pool A (first half of
the WikiText-2 training stream, contiguous); calibration = random windows of
pool B (second half). Grams are float64 and normalised per token.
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
M_LEVELS = [1024, 4096, 16384, 65536, 262144]
RIDGE_LAMS = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
STAT_LAMS = [1e-4, 1e-2, 1.0]

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--T", type=int, default=512)
ap.add_argument("--ref-tokens", type=int, default=2 ** 20)
ap.add_argument("--cal-windows", type=int, default=512)
ap.add_argument("--m-windows", default="2,8,32,128,512", help="calibration sizes, in windows")
ap.add_argument("--blocks", default="auto")
ap.add_argument("--groups", default="attn_in,attn_out,mlp_in,mlp_out")
ap.add_argument("--iid", action="store_true", help="also collect Bernoulli-sampled (i.i.d.-like) grams")
ap.add_argument("--stats-windows", type=int, default=64)
ap.add_argument("--lite-dim", type=int, default=8192, help="reduced surrogate set above this width")
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--save-grams", action="store_true")
ap.add_argument("--out", default=None)
args = ap.parse_args()

torch.set_grad_enabled(False)
dev = "cuda"
t0 = time.time()
if args.model.startswith("vit"):
    from wr import vision
    model, hf = vision.load(args.model, dev)
    T = vision.TOKENS
    ref_w, cal_w, pool_info = vision.pools(args.ref_tokens // T, args.cal_windows, args.seed)
    ids = A = B = None
    n_ref = len(ref_w)
    assert n_ref % (16 * args.bs) == 0, "number of reference images must be a multiple of 16*bs"
    REF_LEVELS = [x * T for x in (n_ref // 16, n_ref // 4, n_ref)]
    if args.iid:
        raise SystemExit("--iid is not supported for vision models")
else:
    tok, model, ctx = mu.load(args.model, dev)
    hf = mu.MODELS[args.model][0]
    ids = data.tokens(tok, hf, "wt2-train")
    A, B = data.pools(ids)
    T = args.T
    ref_w = data.reference_windows(A, T, args.ref_tokens)
    cal_w = data.calibration_windows(B, T, args.cal_windows, args.seed)
    REF_LEVELS = [x for x in (2 ** 16, 2 ** 18, 2 ** 20) if x <= args.ref_tokens]
CAL_LEVELS_W = [2 ** k for k in range(0, 20) if 2 ** k <= args.cal_windows]   # windows
M_LEVELS = [int(w) * T for w in args.m_windows.split(",") if int(w) <= args.cal_windows]
blocks = mu.blocks_of(model)
L = len(blocks)
if args.blocks == "auto":
    tb = [0, 5, 11] if args.model in ("gpt2", "vit-b16") else [0, L // 2, L - 1]
else:
    tb = [int(b) for b in args.blocks.split(",")]
GROUPS = args.groups.split(",")
out_path = Path(args.out or f"results/layerwise/{args.model}-seed{args.seed}{'-iid' if args.iid else ''}.json")
out_path.parent.mkdir(parents=True, exist_ok=True)
gram_dir = Path(f"out/grams/{args.model}-seed{args.seed}")
print(f"{args.model}: {L} blocks, targets {tb}, ref {len(ref_w)}x{T}, cal {len(cal_w)}x{T}, "
      f"levels ref {REF_LEVELS} cal {M_LEVELS}", flush=True)

result = {"model": args.model, "hf": hf, "seed": args.seed, "T": T, "ref_levels": REF_LEVELS,
          "cal_levels_windows": CAL_LEVELS_W, "m_levels": M_LEVELS,
          "train_tokens": len(ids) if ids is not None else None, "layers": {}, "args": vars(args)}
if out_path.exists():
    result = json.load(open(out_path))
    print(f"resuming: {len(result['layers'])} layers done", flush=True)


def save():
    tmp = out_path.with_suffix(".tmp")
    json.dump(result, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, out_path)


class Acc:
    """Hook state for one target layer."""

    def __init__(self, d):
        self.d = d
        self.G = torch.zeros(d, d, dtype=DT, device=dev)
        self.absum = torch.zeros(d, dtype=DT, device=dev)
        self.n = 0
        self.mode = None
        self.bands = None
        self.band_ids = None
        self.stat_basis = None
        self.stats = {f"{g:g}": {"B": [], "lev": []} for g in STAT_LAMS}
        self.stat_left = 0
        self.cur_bs = 1

    def __call__(self, mod, inp, out):
        x = inp[0].detach()
        bs = self.cur_bs          # OPT feeds its MLP a flattened (bs*T, d) input
        x = x.reshape(bs, -1, x.shape[-1]).to(DT)
        if self.mode == "iid":
            flat = x.reshape(-1, self.d)
            bid = self.band_ids.to(flat.device).reshape(-1)
            for k in range(len(self.bands)):
                rows = flat[bid == k]
                if len(rows):
                    self.bands[k] += rows.T @ rows
            return
        for j in range(bs):
            xj = x[j]
            self.G += xj.T @ xj
            self.absum += xj.abs().sum(0)
            self.n += xj.shape[0]
            if self.mode == "cal" and self.stat_left > 0:
                Q, lam, tau = self.stat_basis
                Yq = xj @ Q
                for g in STAT_LAMS:
                    Y = Yq * (lam + g * tau).rsqrt()
                    lev = (Y * Y).sum(1)
                    Bj = float(torch.linalg.eigvalsh(Y @ Y.T / Y.shape[0])[-1])
                    self.stats[f"{g:g}"]["B"].append(Bj)
                    self.stats[f"{g:g}"]["lev"].append(lev.float().cpu())
                self.stat_left -= 1


def run_windows(windows, accs, stop_block, bs, after_batch=None):
    hooks = [mod.register_forward_hook(acc) for mod, acc in accs]
    try:
        i = 0
        while i < len(windows):
            b = bs(i) if callable(bs) else bs
            for _, acc in accs:
                acc.cur_bs = len(windows[i:i + b])
            mu.forward_upto(model, windows[i:i + b].to(dev), stop_block)
            i += b
            if after_batch is not None:
                after_batch(i)
    finally:
        for h in hooks:
            h.remove()


def surrogate_list(d, snaps, absmean, ref_snaps, lite, iid_snaps):
    """yields (name, Sig_t, kwargs-for-evaluate); snapshots live on the CPU and
    are moved to the GPU one surrogate at a time."""
    g_ = lambda x: x.to(dev)
    I = torch.eye(d, dtype=DT, device=dev)
    mmax = M_LEVELS[-1]
    yield "identity", I, {}
    yield "diag", torch.diag(torch.diagonal(snaps[mmax]).to(dev)), {}
    yield "asvd", torch.diag(absmean[mmax].clamp(min=1e-30).to(dev)), {}
    ridge_m = M_LEVELS if not lite else [m for m in (4096, 65536) if m in M_LEVELS]
    ridge_l = RIDGE_LAMS if not lite else [1e-4, 1e-2, 1.0]
    for m in M_LEVELS:
        Sm = g_(snaps[m])
        cal = None
        if not lite:                                   # plug-ins for Algorithm 1
            lam_m, Q_m = la.eigh_desc(Sm)
            cal = dict(Sig_m=Sm, Sig_half=g_(snaps[m // 2]), eig=(lam_m, Q_m))
        yield f"sub{m}", Sm, ({"calib": cal} if cal else {})
        if m in ridge_m:
            tr = float(torch.trace(Sm)) / d
            for gl in ridge_l:
                kw = {"ridge_of": Sm, "lam_s": gl * tr}
                if cal:
                    kw["calib"] = cal
                yield f"sub{m}+r{gl:g}", Sm + gl * tr * I, kw
        del Sm, cal
    if iid_snaps is not None:
        for m in M_LEVELS:
            yield f"iid{m}", g_(iid_snaps[m]), {}
    Sig = g_(ref_snaps[REF_LEVELS[-1]])
    tau = float(torch.trace(Sig)) / d
    for gl in ([1e-4, 1e-2, 1e-1] if not lite else [1e-4, 1e-2]):
        yield f"ref+r{gl:g}", Sig + gl * tau * I, {"ridge_of": Sig, "lam_s": gl * tau}
    for lv in REF_LEVELS[:-1]:
        yield f"ref{lv}", g_(ref_snaps[lv]), {}


for b in tb:
    blk = blocks[b]
    groups = [(g, mods) for g, mods in mu.groups_of(blk) if g in GROUPS]
    todo = [(f"b{b}.{g}", mods[0]) for g, mods in groups if f"b{b}.{g}" not in result["layers"]]
    if not todo:
        continue
    tg = time.time()
    accs = {key: Acc(mod.weight.shape[0] if mu.is_conv1d(mod) else mod.in_features) for key, (_, mod) in todo}
    pairs = [(mod, accs[key]) for key, (_, mod) in todo]
    # ---------------- pass 1: reference pool
    ref_snaps = {k: {} for k in accs}
    for a in accs.values():
        a.mode = "ref"

    def snap_ref(i):
        for k, a in accs.items():
            if a.n in REF_LEVELS and a.n not in ref_snaps[k]:
                ref_snaps[k][a.n] = (a.G / a.n).cpu()

    run_windows(ref_w, pairs, blk, args.bs, snap_ref)
    print(f"[b{b}] reference pass {time.time() - tg:.0f}s", flush=True)
    # eigenbasis of the reference for the window statistics
    for k, a in accs.items():
        Sig = ref_snaps[k][REF_LEVELS[-1]].to(dev)
        lam, Q = la.eigh_desc(Sig)
        lam = lam.clamp(min=1e-14 * float(lam[0]))
        a.stat_basis = (Q, lam, float(lam.sum()) / a.d)
        a.G.zero_(); a.absum.zero_(); a.n = 0
        a.mode = "cal"
        a.stat_left = args.stats_windows
        del Sig
    # ---------------- pass 2: calibration windows (nested prefixes)
    cal_snaps = {k: {} for k in accs}
    abs_snaps = {k: {} for k in accs}

    def snap_cal(i):
        for k, a in accs.items():
            nw = a.n // T
            if nw in CAL_LEVELS_W and (nw * T) not in cal_snaps[k]:
                cal_snaps[k][nw * T] = (a.G / a.n).cpu()
                abs_snaps[k][nw * T] = (a.absum / a.n).cpu()

    run_windows(cal_w, pairs, blk, lambda i: 1 if i < 16 else args.bs, snap_cal)
    print(f"[b{b}] calibration pass {time.time() - tg:.0f}s", flush=True)
    for a in accs.values():
        a.stat_basis = None
    # ---------------- pass 3 (optional): Bernoulli-sampled tokens over all of pool B
    iid_snaps = None
    if args.iid:
        allw = data.all_windows(B, T)
        NB = allw.numel()
        g = torch.Generator().manual_seed(5000 + args.seed)
        u = torch.rand(allw.shape, generator=g, dtype=torch.float64)
        edges = torch.tensor([m / NB for m in M_LEVELS], dtype=torch.float64)
        band = torch.bucketize(u, edges, right=True)   # 0..len(M_LEVELS)
        for a in accs.values():
            a.mode = "iid"
            a.bands = [torch.zeros(a.d, a.d, dtype=DT, device=dev) for _ in M_LEVELS]
        hooks = [mod.register_forward_hook(acc) for mod, acc in pairs]
        try:
            for i in range(0, len(allw), args.bs):
                for a in accs.values():
                    a.band_ids = band[i:i + args.bs]
                    a.cur_bs = len(a.band_ids)
                mu.forward_upto(model, allw[i:i + args.bs].to(dev), blk)
        finally:
            for h in hooks:
                h.remove()
        counts = [int((band <= k).sum()) for k in range(len(M_LEVELS))]
        iid_snaps = {}
        for k, a in accs.items():
            cum = torch.zeros_like(a.bands[0])
            iid_snaps[k] = {}
            for j, m in enumerate(M_LEVELS):
                cum += a.bands[j]
                iid_snaps[k][m] = (cum / counts[j]).cpu()
            a.bands = None
        print(f"[b{b}] iid pass {time.time() - tg:.0f}s (counts {counts})", flush=True)
    # ---------------- analysis
    for key, (rname, mod) in todo:
        tl = time.time()
        a = accs[key]
        d = a.d
        W = mu.get_W(mod)
        d2 = W.shape[1]
        lite = d > args.lite_dim
        ranks = sorted({max(1, min(d, d2) // k) for k in (16, 8, 4, 2)})
        Sig = ref_snaps[key][REF_LEVELS[-1]].to(dev)
        ref = la.Reference(Sig, W, ranks)
        rec = {"module": rname, "summary": ref.layer_summary(), "ranks": ranks, "surr": {},
               "stats": {}, "refsens": {}}
        for gk, st in a.stats.items():
            lev = torch.cat(st["lev"]) if st["lev"] else torch.zeros(1)
            qs = torch.quantile(lev, torch.tensor([0.5, 0.9, 0.99, 0.999])).tolist()
            rec["stats"][gk] = dict(B_mean=float(torch.tensor(st["B"]).mean()), B_max=max(st["B"]),
                                    lev_mean=float(lev.mean()), lev_q=qs, lev_max=float(lev.max()),
                                    dlam=ref.dlam.get(gk))
        snaps, absmean, rsn = cal_snaps[key], abs_snaps[key], ref_snaps[key]
        iids = None if iid_snaps is None else iid_snaps[key]
        for name, St, kw in surrogate_list(d, snaps, absmean, rsn, lite, iids):
            ts = time.time()
            ev = la.evaluate(ref, St, **kw)
            ev["sec"] = time.time() - ts
            rec["surr"][name] = ev
        # sensitivity to the size of the reference second moment
        for lv in REF_LEVELS[:-1]:
            ref_alt = la.Reference(rsn[lv].to(dev), W, ranks)
            sens = {}
            for name in ["identity", "diag"] + [f"sub{m}" for m in M_LEVELS]:
                St = (torch.eye(d, dtype=DT, device=dev) if name == "identity" else
                      torch.diag(torch.diagonal(snaps[M_LEVELS[-1]]).to(dev)) if name == "diag" else
                      snaps[int(name[3:])].to(dev))
                ev = la.evaluate(ref_alt, St, interp_grid=())
                sens[name] = {"rho": ev["rho"], "ratios": {r: v["ratio"] for r, v in ev["ranks"].items()}}
            rec["refsens"][str(lv)] = sens
            del ref_alt
        rec["sec"] = time.time() - tl
        result["layers"][key] = rec
        save()
        r8 = str(ranks[1])
        print(f"  {key:14s} {rname:10s} d={d:6d} d2={d2:6d} erank={ref.erank:7.2f} "
              f"chi*={ref.stats[ranks[1]]['chi_star']:9.1f} sub{M_LEVELS[-1]} ratio="
              f"{rec['surr'][f'sub{M_LEVELS[-1]}']['ranks'][r8]['ratio']:.4f} "
              f"rho={rec['surr'][f'sub{M_LEVELS[-1]}']['rho']:.3g} "
              f"[{rec['sec']:.0f}s]", flush=True)
        if args.save_grams:
            gram_dir.mkdir(parents=True, exist_ok=True)
            torch.save({"ref": ref_snaps[key], "cal": cal_snaps[key], "abs": abs_snaps[key],
                        "iid": None if iid_snaps is None else iid_snaps[key], "W": W.cpu()},
                       gram_dir / f"{key}.pt")
        del ref, Sig
        torch.cuda.empty_cache()
    del accs, ref_snaps, cal_snaps, abs_snaps, iid_snaps
    torch.cuda.empty_cache()

result["sec_total"] = time.time() - t0
save()
print(f"done in {time.time() - t0:.0f}s -> {out_path}", flush=True)
