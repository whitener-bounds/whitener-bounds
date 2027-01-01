"""The compressed layer computed with and without an inverse (Section 6.6 of the paper).

    uv run python scripts/numerics.py --model gpt2 --layers 5:mlp_in,5:mlp_out

For the sample second moment S of m tokens, the layer S^{-1/2} [S^{1/2} W]_r is computed in several ways
and compared with W V_r V_r^T (Eq. (4)), which needs no inverse:

  proj64   Eq. (4) in double precision
  proj32   Eq. (4) in single precision
  lu64     inverse of the symmetric square root, by an LU solve
  gels64   the same by a least-squares solve on the GPU (QR without pivoting)
  pinv64   the same by a pseudo-inverse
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
ap.add_argument("--ms", default="1024,4096,16384,65536", help="numbers of calibration tokens")
ap.add_argument("--ref-tokens", type=int, default=2 ** 18)
ap.add_argument("--frac", type=float, default=0.25, help="fraction of the full rank")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", default=None)
args = ap.parse_args()
torch.set_grad_enabled(False)
dev = "cuda"
T = 512
tok, model, _ = mu.load(args.model, dev)
first, second = data.halves(data.tokens(tok, mu.MODELS[args.model][0], "wt2-train"))
M = [int(m) for m in args.ms.split(",")]
blocks = mu.blocks_of(model)
targets = []
for spec in args.layers.split(","):
    b, g = spec.split(":")
    targets.append((f"b{b}.{g}", int(b), dict(mu.groups_of(blocks[int(b)]))[g][0][1]))


class Moment:
    def __init__(self):
        self.G, self.n, self.at = 0, 0, {}

    def __call__(self, m, i, o):
        x = i[0].detach().reshape(-1, i[0].shape[-1]).to(DT)
        self.G = self.G + x.T @ x
        self.n += len(x)
        if self.n in M:
            self.at[self.n] = self.G / self.n


def second_moments(windows):
    moments = {key: Moment() for key, _, _ in targets}
    hooks = [mod.register_forward_hook(moments[key]) for key, _, mod in targets]
    for i in range(len(windows)):
        mu.forward_upto(model, windows[i:i + 1].to(dev), blocks[max(b for _, b, _ in targets)])
    for h in hooks:
        h.remove()
    return moments


reference = second_moments(data.reference_windows(first, T, args.ref_tokens))
calibration = second_moments(data.calibration_windows(second, T, max(M) // T, args.seed))


def truncate(A, r):
    U, s, Vh = torch.linalg.svd(A, full_matrices=False)
    return (U[:, :r] * s[:r]) @ Vh[:r]


def single_precision(S, W, r):
    """Eq. (4) in single precision, on the smaller side as in la.output_basis."""
    S, W = S.float(), W.float()
    if W.shape[1] <= W.shape[0]:
        C = W.T @ (S @ W)
        V = torch.linalg.eigh((C + C.T) / 2)[1].flip(1)[:, :r]
    else:
        w, Q = torch.linalg.eigh((S + S.T) / 2)
        V = torch.linalg.svd((Q * w.clamp(min=0).sqrt()) @ Q.T @ W, full_matrices=False)[2][:r].T
    return (W @ V @ V.T).double()


def methods(S, W, r):
    R = la.psd_sqrt(S)
    truncated = truncate(R @ W, r)
    try:
        lu = torch.linalg.solve(R, truncated)
    except Exception:                                    # exactly singular
        lu = torch.full_like(W, math.inf)
    return {"proj64": la.compress(S, W, r), "proj32": single_precision(S, W, r), "lu64": lu,
            "gels64": torch.linalg.lstsq(R, truncated).solution,
            "pinv64": torch.linalg.pinv(R, rtol=1e-15, hermitian=True) @ truncated}


res = {"model": args.model, "frac": args.frac, "layers": {}}
for key, _, mod in targets:
    W = mu.get_W(mod)
    d, p = W.shape
    r = max(1, int(round(args.frac * min(d, p))))
    Sigma = reference[key].G / reference[key].n
    ref = la.Reference(Sigma, W, [r])
    root = la.psd_sqrt(Sigma)
    output = float(torch.linalg.norm(root @ W))
    rec = {"d": d, "p": p, "r": r, "whiteners": {}}
    for m in M:
        S = calibration[key].at[m]
        lam = torch.linalg.eigvalsh(S)
        layers = methods(S, W, r)
        row = {"cond": float(lam[-1] / lam[0].abs().clamp(min=1e-300)), "singular": bool(lam[0] <= 1e-12 * lam[-1]), "methods": {}}
        for name, X in layers.items():
            finite = bool(torch.isfinite(X).all())       # dev: distance to Eq. (4), relative to the output of the layer
            row["methods"][name] = {"dev": float(torch.linalg.norm(root @ (X - layers["proj64"]))) / output if finite else math.inf,
                                    "ratio": ref.relative_error_of(X, r) if finite else math.inf}
        rec["whiteners"][f"sub{m}"] = row
        print(f"{key} m={m:6d} cond={row['cond']:.2e} " + " ".join(f"{k}: {v['ratio']:.4g} ({v['dev']:.1e})" for k, v in row["methods"].items()), flush=True)
    res["layers"][key] = rec
out = Path(args.out or f"results/numerics/{args.model}.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
