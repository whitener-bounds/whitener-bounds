"""Does the compressed layer depend on how the estimator is evaluated?

For a few layers and surrogate second moments, the estimator S^{-1}[S W]_r is
evaluated by several algorithms and compared with the projection form
W V_r V_r^T (float64), which needs no inverse:

  proj64     projection form, float64 (reference)
  proj32     projection form, float32
  sqrt64     symmetric square root, LU solve, float64
  chol64     Cholesky factor (+ jitter if it fails), triangular solve, float64
  pinv64     symmetric square root, SVD pseudo-inverse (min-norm), float64
  gels64     symmetric square root, torch.linalg.lstsq on CUDA (QR, no pivoting)
  cholinv32  Cholesky factor (+ jitter), explicit inverse, float32 (SVD-LLM style)

    uv run --no-sync python scripts/numerics.py --model gpt2 --layers 5:mlp_in,5:mlp_out
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wr import data, linalg as la, modelutil as mu  # noqa: E402

DT = torch.float64
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt2")
ap.add_argument("--layers", default="5:mlp_in,5:mlp_out")
ap.add_argument("--ms", default="1024,4096,16384,65536")
ap.add_argument("--ref-tokens", type=int, default=2 ** 18)
ap.add_argument("--frac", type=float, default=0.25)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
args = ap.parse_args()
torch.set_grad_enabled(False)
dev = "cuda"
tok, model, ctx = mu.load(args.model, dev)
hf = mu.MODELS[args.model][0]
A, B = data.pools(data.tokens(tok, hf, "wt2-train"))
T = 512
MS = [int(m) for m in args.ms.split(",")]
ref_w = data.reference_windows(A, T, args.ref_tokens)
cal_w = data.calibration_windows(B, T, max(MS) // T, args.seed)
blocks = mu.blocks_of(model)
targets = []
for spec in args.layers.split(","):
    b, g = spec.split(":")
    mods = dict(mu.groups_of(blocks[int(b)]))[g]
    targets.append((f"b{b}.{g}", int(b), mods[0][1]))
stop = blocks[max(t[1] for t in targets)]


class H:
    def __init__(self):
        self.G, self.n, self.snaps = None, 0, {}

    def __call__(self, m, i, o):
        x = i[0].detach().reshape(-1, i[0].shape[-1]).to(DT)
        if self.G is None:
            self.G = torch.zeros(x.shape[1], x.shape[1], dtype=DT, device=dev)
        self.G += x.T @ x
        self.n += x.shape[0]
        if self.n in MS:
            self.snaps[self.n] = self.G / self.n


def grams(windows):
    hs = {k: H() for k, _, _ in targets}
    hooks = [mod.register_forward_hook(hs[k]) for k, _, mod in targets]
    for i in range(len(windows)):
        mu.forward_upto(model, windows[i:i + 1].to(dev), stop)
    for h in hooks:
        h.remove()
    return hs


ref_h = grams(ref_w)
cal_h = grams(cal_w)


def chol_factor(S, dtype):
    S = S.to(dtype)
    d = S.shape[0]
    try:
        L = torch.linalg.cholesky(S)
        if not torch.isfinite(L).all():
            raise RuntimeError
        return L, 0.0
    except Exception:
        # jitter escalation, as in practical implementations: shift by the most
        # negative eigenvalue plus a relative floor, x10 until the factor exists
        lmin = float(torch.linalg.eigvalsh(S.double())[0])
        tr = float(torch.trace(S.double())) / d
        for k in range(10):
            jit = max(-lmin, 0.0) + 1e-6 * tr * 10 ** k
            try:
                L = torch.linalg.cholesky(S + jit * torch.eye(d, dtype=dtype, device=S.device))
                if torch.isfinite(L).all():
                    return L, jit
            except Exception:
                continue
        raise RuntimeError("Cholesky failed even with jitter")


def trunc(A_, r):
    U, s, Vh = torch.linalg.svd(A_, full_matrices=False)
    return (U[:, :r] * s[:r]) @ Vh[:r]


def methods(St2, W, r):
    out = {}
    out["proj64"] = la.compress(St2, W, r)
    V32, _ = la.output_basis(St2.float().double(), W, r)       # same algorithm on float32-rounded inputs
    W32, S32 = W.float(), St2.float()
    C32 = W32.T @ (S32 @ W32) if W.shape[1] <= W.shape[0] else None
    if C32 is not None:
        w, V = torch.linalg.eigh((C32 + C32.T) / 2)
        V = V.flip(1)[:, :r]
        out["proj32"] = (W32 @ V @ V.T).double()
    else:
        w, Q = torch.linalg.eigh((S32 + S32.T) / 2)
        S_ = (Q * w.clamp(min=0).sqrt()) @ Q.T
        U, s, Vh = torch.linalg.svd(S_ @ W32, full_matrices=False)
        V = Vh[:r].T
        out["proj32"] = (W32 @ V @ V.T).double()
    S = la.psd_sqrt(St2)
    Ar = trunc(S @ W, r)
    try:
        out["sqrt64"] = torch.linalg.solve(S, Ar)
    except Exception:
        out["sqrt64"] = None
    L, jit = chol_factor(St2, DT)
    out["chol64"] = torch.linalg.solve_triangular(L.T, trunc(L.T @ W, r), upper=True)
    out["pinv64"] = torch.linalg.pinv(S, rtol=1e-15, hermitian=True) @ Ar
    out["gels64"] = torch.linalg.lstsq(S, Ar).solution
    L32, jit32 = chol_factor(St2, torch.float32)
    Li = torch.linalg.inv(L32.T)
    out["cholinv32"] = (Li @ trunc(L32.T @ W32, r)).double()
    return out, {"jitter64": jit, "jitter32": jit32}


res = {"model": args.model, "frac": args.frac, "layers": {}}
for key, b, mod in targets:
    W = mu.get_W(mod)
    d, d2 = W.shape
    r = max(1, int(round(args.frac * min(d, d2))))
    Sig = ref_h[key].G / ref_h[key].n
    ref = la.Reference(Sig, W, [r])
    S = la.psd_sqrt(Sig)
    SW = float(torch.linalg.norm(S @ W))
    R2 = ref.stats[r]["R2"]
    rec = {"d": d, "d2": d2, "r": r, "surr": {}}
    for m in MS:
        for lam in (0.0, 1e-6, 1e-4):
            St2 = cal_h[key].snaps[m]
            if lam:
                St2 = St2 + lam * float(torch.trace(St2)) / d * torch.eye(d, dtype=DT, device=dev)
            ev = torch.linalg.eigvalsh(St2)
            Ms, extra = methods(St2, W, r)
            base = Ms["proj64"]
            row = {"cond": float(ev[-1] / ev[0].abs().clamp(min=1e-300)),
                   "rank_deficient": bool(float(ev[0]) <= 1e-12 * float(ev[-1])), **extra, "methods": {}}
            for nm, M in Ms.items():
                if M is None or not torch.isfinite(M).all():
                    row["methods"][nm] = {"dev": math.inf, "ratio": math.inf}
                    continue
                D = W - M
                f = float((D * (Sig @ D)).sum())
                row["methods"][nm] = {"dev": float(torch.linalg.norm(S @ (M - base))) / SW,
                                      "ratio": math.sqrt(max(f, 0) / R2),
                                      "maxabs": float(M.abs().max())}
            rec["surr"][f"sub{m}" + (f"+r{lam:g}" if lam else "")] = row
            print(f"{key} m={m:6d} lam={lam:g} cond={row['cond']:.2e} " +
                  " ".join(f"{nm}:{v['ratio']:.4g}/{v['dev']:.1e}" for nm, v in row["methods"].items()),
                  flush=True)
    res["layers"][key] = rec
out = Path(args.out or f"results/numerics/{args.model}.json")
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out, "w"), indent=1, default=float)
print("wrote", out)
