"""Linear algebra for the whitener-transfer experiments.

Everything is float64. The compressed layer is always evaluated in the
projection form  M = W V_r V_r^T,  V_r = top-r eigenvectors of W^T Sig_t W,
which equals Sig_t^{-1/2}[Sig_t^{1/2} W]_r whenever Sig_t is invertible and is
well defined (as a minimiser of the surrogate objective) when it is not.
No inverse of a surrogate whitener is ever formed.
"""
from __future__ import annotations

import math

import numpy as np
import torch

DT = torch.float64


def sym(A):
    return (A + A.T) * 0.5


def eigh_desc(A):
    """Eigen-decomposition with eigenvalues in decreasing order. Falls back to
    LAPACK on CPU if cuSOLVER fails or returns non-finite output."""
    A = sym(A)
    try:
        w, V = torch.linalg.eigh(A)
        if not (torch.isfinite(w).all() and torch.isfinite(V).all()):
            raise RuntimeError("non-finite eigh output")
    except Exception:
        w, V = torch.linalg.eigh(A.cpu())
        w, V = w.to(A.device), V.to(A.device)
    return w.flip(0), V.flip(1)


def eigvalsh(A):
    A = sym(A)
    try:
        w = torch.linalg.eigvalsh(A)
        if not torch.isfinite(w).all():
            raise RuntimeError("non-finite eigvalsh output")
    except Exception:
        w = torch.linalg.eigvalsh(A.cpu()).to(A.device)
    return w


def lanczos_extremes(A, steps=160, seed=0):
    """Extreme eigenvalues of a symmetric matrix by Lanczos with full
    reorthogonalisation. Returns (lmin, lmax, converged)."""
    d = A.shape[0]
    steps = min(steps, d)
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(d, generator=g, dtype=DT).to(A.device)
    q /= q.norm()
    Qs = torch.zeros(steps, d, dtype=DT, device=A.device)
    alpha = torch.zeros(steps, dtype=DT)
    beta = torch.zeros(steps, dtype=DT)
    k_used = steps
    for k in range(steps):
        Qs[k] = q
        z = A @ q
        a = torch.dot(q, z)
        alpha[k] = a
        z = z - Qs[: k + 1].T @ (Qs[: k + 1] @ z)   # full reorthogonalisation
        z = z - Qs[: k + 1].T @ (Qs[: k + 1] @ z)
        b = z.norm()
        if k + 1 < steps:
            beta[k] = b
        if b < 1e-14 * max(1.0, abs(float(a))):
            k_used = k + 1
            break
        q = z / b
    T = torch.diag(alpha[:k_used]) + torch.diag(beta[: k_used - 1], 1) + torch.diag(beta[: k_used - 1], -1)
    ev, U = torch.linalg.eigh(T)
    # residual estimate of the Ritz pairs |beta_k * last component|
    res = (beta[k_used - 1] * U[-1, :]).abs() if k_used == steps else torch.zeros_like(ev)
    scale = ev.abs().max().clamp(min=1e-300)
    conv = bool(res[0] < 1e-7 * scale and res[-1] < 1e-7 * scale)
    return float(ev[0]), float(ev[-1]), conv


def extremes(A, dense_max=6144):
    """(lambda_min, lambda_max) of a symmetric matrix."""
    if A.shape[0] <= dense_max:
        w = eigvalsh(A)
        return float(w[0]), float(w[-1])
    lo, hi, conv = lanczos_extremes(A)
    if not conv:
        lo2, hi2, conv2 = lanczos_extremes(A, steps=400, seed=1)
        lo, hi = min(lo, lo2), max(hi, hi2)
    return lo, hi


def top_eig(A, steps=60):
    """largest eigenvalue of a PSD matrix (only used to fix the irrelevant scale)."""
    if A.shape[0] <= 1024:
        return float(eigvalsh(A)[-1])
    return lanczos_extremes(A, steps=steps)[1]


def psd_sqrt(A):
    w, V = eigh_desc(A)
    return (V * w.clamp(min=0).sqrt()) @ V.T


# ---------------------------------------------------------------------------
# the estimator in projection form
# ---------------------------------------------------------------------------
def output_basis(Sig_t, W, kmax, G=None):
    """Top-kmax orthonormal eigenvectors (d2 x kmax) of W^T Sig_t W, and the
    corresponding eigenvalues, computed on the smaller side.

    d2 <= d : eigh of the d2 x d2 output second moment W^T Sig_t W.
    d  <  d2: eigh of S W W^T S (d x d), S = Sig_t^{1/2};  V = W^T S U / s.
    """
    d, d2 = W.shape
    if d2 <= d:
        C = W.T @ (Sig_t @ W)
        lam, V = eigh_desc(C)
        return V[:, :kmax].contiguous(), lam.clamp(min=0)
    if G is None:
        G = W @ W.T
    S = psd_sqrt(Sig_t)
    K = S @ G @ S
    lam, U = eigh_desc(K)
    lam = lam.clamp(min=0)
    k = min(kmax, int((lam > 1e-13 * lam[0]).sum()))
    s = lam[:k].sqrt()
    V = (W.T @ (S @ U[:, :k])) / s
    if k < kmax:   # degenerate surrogate (rank < kmax): complete arbitrarily
        Qc, _ = torch.linalg.qr(torch.cat([V, torch.randn(d2, kmax - k, dtype=DT,
                                                          device=W.device)], 1))
        V = Qc[:, :kmax]
    # re-orthonormalise (guards against rounding in the division by s)
    Qv, Rv = torch.linalg.qr(V)
    V = Qv * torch.sign(torch.diagonal(Rv))
    return V.contiguous(), lam


def compress(Sig_t, W, r, G=None):
    V, _ = output_basis(Sig_t, W, r, G)
    return W @ V @ V.T


def cumdiag(Y, B):
    """cumulative sums of diag(Y^T B Y), computed column-wise."""
    return torch.cumsum(((B @ Y) * Y).sum(0), 0)


# ---------------------------------------------------------------------------
# reference ("true") quantities for one layer
# ---------------------------------------------------------------------------
class Reference:
    """Everything that depends only on (Sigma, W): eigendecomposition of Sigma,
    the optimal compressed layer at each rank, and layer statistics."""

    def __init__(self, Sig, W, ranks, lam_rel_grid=(1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2),
                 floor=1e-14):
        self.Sig, self.W = Sig, W
        d, d2 = W.shape
        self.d, self.d2 = d, d2
        self.ranks = [int(r) for r in ranks]
        self.rmax = max(self.ranks)
        self.G = W @ W.T if d < d2 else None
        lam, Q = eigh_desc(Sig)
        self.lam_raw = lam.clone()
        self.nfloor = int((lam <= floor * lam[0]).sum())
        self.lam = lam.clamp(min=floor * float(lam[0]))
        self.Q = Q
        self.norm = float(lam[0])
        self.trace = float(lam.clamp(min=0).sum())
        self.tau = self.trace / d                       # mean eigenvalue
        self.erank = self.trace / self.norm
        self.W2 = float((W * W).sum())
        # optimal solution: full output basis of C = W^T Sig W
        kfull = min(d, d2)
        self.V, lamC = output_basis(Sig, W, kfull, self.G)
        self.lamC = lamC[:kfull].clamp(min=0)
        self.trC = float((W * (Sig @ W)).sum())
        self.Y = W @ self.V                              # d x kfull
        self.cumWV = torch.cumsum((self.Y * self.Y).sum(0), 0)
        self.stats = {}
        for r in self.ranks:
            R2 = float(self.lamC[r:].sum())
            WmM2 = self.W2 - float(self.cumWV[r - 1])
            s = self.lamC.sqrt()
            amp = float(s[0] / (s[r - 1] - s[r]).clamp(min=1e-300))
            self.stats[r] = dict(R2=R2, R_rel=math.sqrt(R2 / self.trC), WmM2=WmM2, amp=amp,
                                 chi_star=self.norm * WmM2 / R2, chi_bar=self.norm * self.W2 / R2,
                                 nu_star=self.tau * WmM2 / R2)
        self.dlam = {f"{g:g}": float((self.lam / (self.lam + g * self.tau)).sum())
                     for g in lam_rel_grid}

    def layer_summary(self):
        lam = self.lam_raw.clamp(min=0)
        dg = torch.diagonal(self.Sig)
        off = float(torch.linalg.norm(self.Sig - torch.diag(dg)) / torch.linalg.norm(self.Sig))
        top = torch.sort(dg, descending=True).values
        return dict(d=self.d, d2=self.d2, norm=self.norm, trace=self.trace, erank=self.erank,
                    cond=float(lam[0] / lam[-1].clamp(min=1e-300)), nfloor=self.nfloor,
                    dlam=self.dlam, offdiag_frac=off,
                    diag_top1_frac=float(top[0] / dg.sum()), diag_top8_frac=float(top[:8].sum() / dg.sum()),
                    W_fro2=self.W2, ranks={str(r): v for r, v in self.stats.items()})

    # whitened congruence  D_lam Q^T B Q D_lam  (lam = absolute ridge)
    def whiten(self, Bh, lam_abs):
        dsc = (self.lam + lam_abs).rsqrt()
        return Bh * dsc[:, None] * dsc[None, :]

    def rotate(self, B):
        return self.Q.T @ B @ self.Q


# ---------------------------------------------------------------------------
# evaluation of one surrogate against the reference
# ---------------------------------------------------------------------------
def gen_rho(Ah_scaled):
    """sqrt(lambda_max/lambda_min) of a (already whitened) symmetric matrix;
    inf if the smallest generalised eigenvalue is numerically zero. Always a dense
    solve: Lanczos approaches the smallest eigenvalue from above, so on wide layers
    it would understate rho (and miss singular surrogates)."""
    w = eigvalsh(Ah_scaled)
    lo, hi = float(w[0]), float(w[-1])
    if lo <= 1e-12 * hi:
        return math.inf
    return math.sqrt(hi / lo)


def rho_range(ref, Bh, tol=1e-12):
    """rho(Sn || Sigma) as in Definition 2 / Lemma 3(ii), for Bh = Q^T Sn Q in the eigenbasis of Sigma
    (descending, so its last ref.nfloor coordinates span the numerical null space of Sigma): infinite
    unless the surrogate vanishes there, otherwise the spread of the generalised eigenvalues on
    range(Sigma)."""
    n, d = ref.nfloor, Bh.shape[0]
    if n:
        dg = torch.diagonal(Bh).clamp(min=0)            # Bh is PSD: its null block vanishes iff its trace does
        if float(dg[d - n:].sum()) > tol * float(dg.sum()):
            return math.inf
        Bh = Bh[: d - n, : d - n]
    dsc = ref.lam[: d - n].rsqrt()
    return gen_rho(Bh * dsc[:, None] * dsc[None, :])


def evaluate(ref: Reference, Sig_t, *, ridge_of=None, lam_s=0.0, interp_grid=(1e-6, 1e-4, 1e-2, 1.0, 1e2),
             calib=None, want_rho=True):
    """All per-rank quantities for surrogate Sig_t.

    ridge_of : if the surrogate is Sig_m + lam_s I, pass Sig_m to get the damped bound.
    calib    : dict(Sig_m=..., Sig_half=..., eig=(lam_m, Q_m)) for the plug-in
               (calibration-only) quantities of Algorithm 1.
    """
    W, Sig = ref.W, ref.Sig
    d, d2 = ref.d, ref.d2
    rmax = ref.rmax
    # scale-normalised surrogate (the estimator is invariant to the scale)
    c = ref.norm / top_eig(Sig_t)
    Sn = Sig_t * c
    Vt, _ = output_basis(Sn, W, rmax, ref.G)
    Y = W @ Vt                                         # d x rmax
    cumWVt = torch.cumsum((Y * Y).sum(0), 0)
    # alignment with the optimal basis (for excess and factor error)
    Z = ref.V.T @ Vt                                   # kfull x rmax
    lamC = ref.lamC
    Gam = Sn - Sig
    out = dict(scale=c)
    # discrepancies
    if want_rho:
        Bh = ref.rotate(Sn)
        out["rho"] = rho_range(ref, Bh)
        if d > d2:
            out["rho_out"] = rho_out(ref, Sn)
        else:
            out["rho_out"] = out["rho"]
    gl, gh = extremes(Gam)
    gnorm = max(abs(gl), abs(gh))
    out["gamma_rel"] = gnorm / ref.norm
    Gh = ref.rotate(Gam)
    eps_grid = {}
    for g in interp_grid:
        lo, hi = extremes(ref.whiten(Gh, g * ref.tau))
        eps_grid[g] = max(abs(lo), abs(hi))
    trH = float((W * (Gam @ W)).sum())
    cumH_t = cumdiag(Y, Gam)
    cumH_s = cumdiag(ref.Y[:, :rmax], Gam)
    cumSt_t = cumdiag(Y, Sn)
    cumSt_s = cumdiag(ref.Y[:, :rmax], Sn)
    # damped (ridge) bound
    damped = None
    if ridge_of is not None:
        Gm = ref.rotate(ridge_of - Sig)
        lo, hi = extremes(ref.whiten(Gm, lam_s))
        damped = dict(bmin=lo, bmax=hi, eps=max(hi, -lo),
                      rho_lam2=(1 + hi) / (1 + lo) if lo > -1 else math.inf)
        out["eps_lam"] = damped["eps"]
        out["rho_lam"] = math.sqrt(damped["rho_lam2"]) if math.isfinite(damped["rho_lam2"]) else math.inf
    # calibration-only plug-ins (Algorithm 1)
    if calib is not None:
        lam_m, Q_m = calib["eig"]
        Dh = Q_m.T @ (calib["Sig_half"] - calib["Sig_m"]) @ Q_m
        dsc = (lam_m.clamp(min=0) + lam_s).rsqrt() if lam_s > 0 else None
        if dsc is None:
            if float(lam_m[-1]) > 1e-12 * float(lam_m[0]):
                dsc = lam_m.rsqrt()
        if dsc is not None and torch.isfinite(dsc).all():
            lo, hi = extremes(Dh * dsc[:, None] * dsc[None, :])
            out["eps_hat"] = max(abs(lo), abs(hi))
        else:
            out["eps_hat"] = math.inf
        cum_m = cumdiag(Y, calib["Sig_m"])
        trCm = float((W * (calib["Sig_m"] @ W)).sum())
        # split-half cross-validation: fit on the first half, evaluate on the second
        Sh_t = calib["Sig_half"] + lam_s * torch.eye(d, dtype=DT, device=W.device)
        Sb = 2 * calib["Sig_m"] - calib["Sig_half"]
        Va, _ = output_basis(Sh_t, W, rmax, ref.G)
        Ya = W @ Va
        cum_b = cumdiag(Ya, Sb)
        trCb = float((W * (Sb @ W)).sum())
    rows = {}
    for r in ref.ranks:
        st = ref.stats[r]
        R2 = st["R2"]
        z2 = (Z[:, :r] ** 2).sum(1)                    # ||Vt_r^T v_i||^2
        top = lamC[:r]
        exc = float((top * (1 - z2[:r])).sum() - (lamC[r:] * z2[r:]).sum())
        fac2 = exc + 2 * float((lamC[r:] * z2[r:]).sum())
        WmMt2 = ref.W2 - float(cumWVt[r - 1])
        WmMs2 = st["WmM2"]
        ratio = math.sqrt(max(1 + exc / R2, 0.0))
        slack = float(cumSt_t[r - 1] - cumSt_s[r - 1])
        Ddiff = float(cumH_t[r - 1] - cumH_s[r - 1])
        nocanc = abs(trH - float(cumH_t[r - 1])) + abs(trH - float(cumH_s[r - 1]))
        addE = gnorm * (WmMs2 + WmMt2)
        row = dict(ratio=ratio, excess=exc / R2, factor=math.sqrt(max(fac2, 0) / ref.trC),
                   WmMt2=WmMt2, slack=slack / R2, D=Ddiff / R2, nocanc=nocanc / R2, addE=addE / R2,
                   add=math.sqrt(1 + addE / R2),
                   chi=ref.norm * max(WmMs2, WmMt2) / R2)
        best = addE / R2
        if want_rho and math.isfinite(out["rho"]):
            best = min(best, out["rho"] ** 2 - 1)
        for g, e in eps_grid.items():
            if e < 1:
                lamg = g * ref.tau
                b = ((1 + e) * R2 + e * lamg * (WmMs2 + WmMt2)) / ((1 - e) * R2) - 1
                best = min(best, b)
        row["interp"] = math.sqrt(1 + best)
        if damped is not None and math.isfinite(damped["rho_lam2"]):
            v = (damped["rho_lam2"] * (R2 + lam_s * WmMs2) - lam_s * WmMt2) / R2
            row["damped"] = math.sqrt(max(v, 1.0))
            e = damped["eps"]
            row["damped_eps"] = math.sqrt((1 + e) / (1 - e) * (1 + lam_s * WmMs2 / R2)) if e < 1 else math.inf
        if calib is not None:
            fm = trCm - float(cum_m[r - 1])
            beta_hat = WmMt2 / max(fm, 1e-300)
            e = out["eps_hat"]
            row["beta_hat"] = beta_hat
            row["B_hat"] = ((1 + e) / (1 - e) * (1 + lam_s * beta_hat)) if e < 1 else math.inf
            row["cv"] = trCb - float(cum_b[r - 1])
        rows[str(r)] = row
    out["ranks"] = rows
    return out


def rho_out(ref: Reference, Sn):
    """Output-side discrepancy: generalised eigenvalues of (U^T Sn U, U^T Sig U),
    U = orthonormal basis of the column space of W (only differs from rho when d > d2)."""
    if not hasattr(ref, "_UW"):
        U, s, _ = torch.linalg.svd(ref.W, full_matrices=False)
        k = int((s > 1e-12 * s[0]).sum())
        ref._UW = U[:, :k].contiguous()
        A = ref._UW.T @ ref.Sig @ ref._UW
        ref._LA = torch.linalg.cholesky(sym(A))
    U = ref._UW
    At = U.T @ Sn @ U
    Li = torch.linalg.solve_triangular(ref._LA, torch.eye(U.shape[1], dtype=DT, device=U.device), upper=False)
    return gen_rho(sym(Li @ At @ Li.T))
