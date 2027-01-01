"""Linear algebra of the paper, in double precision.

A compressed layer is always computed as M = W V_r V_r^T, where the columns of V_r are the r leading
eigenvectors of W^T S W for the whitener S (Eq. (4) of the paper). When S is invertible, this equals
S^{-1/2} [S^{1/2} W]_r. No inverse is formed, so S may be singular.

W has the shape d x p: d inputs and p outputs. Inputs are row vectors, and the output is x W.
"""
from __future__ import annotations

import math

import torch

DT = torch.float64


def sym(A):
    return (A + A.T) * 0.5


def eigh_desc(A):
    """Eigendecomposition with eigenvalues in decreasing order. Falls back to LAPACK on the CPU if
    cuSOLVER fails or returns non-finite numbers."""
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


def psd_sqrt(A):
    w, V = eigh_desc(A)
    return (V * w.clamp(min=0).sqrt()) @ V.T


# ---------------------------------------------------------------------------
# the compressed layer
# ---------------------------------------------------------------------------
def output_basis(S, W, kmax, G=None):
    """The kmax leading eigenvectors of W^T S W (p x kmax, orthonormal) and all its eigenvalues,
    computed on the smaller side.

    p <= d: eigendecomposition of the p x p matrix W^T S W.
    d <  p: eigendecomposition of R W W^T R (d x d) with R = S^{1/2}; then V = W^T R U / s.
            G = W W^T can be passed to save time.
    """
    d, p = W.shape
    if p <= d:
        lam, V = eigh_desc(W.T @ (S @ W))
        return V[:, :kmax].contiguous(), lam.clamp(min=0)
    if G is None:
        G = W @ W.T
    R = psd_sqrt(S)
    lam, U = eigh_desc(R @ G @ R)
    lam = lam.clamp(min=0)
    k = min(kmax, int((lam > 1e-13 * lam[0]).sum()))
    V = (W.T @ (R @ U[:, :k])) / lam[:k].sqrt()
    if k < kmax:                                       # fewer directions than kmax: complete arbitrarily
        Q, _ = torch.linalg.qr(torch.cat([V, torch.randn(p, kmax - k, dtype=DT, device=W.device)], 1))
        V = Q[:, :kmax]
    Q, T = torch.linalg.qr(V)                          # guards against rounding in the division by s
    return (Q * torch.sign(torch.diagonal(T))).contiguous(), lam


def compress(S, W, r, G=None):
    V, _ = output_basis(S, W, r, G)
    return W @ V @ V.T


# ---------------------------------------------------------------------------
# errors and discrepancies against the true second moment
# ---------------------------------------------------------------------------
def discrepancy(S, Sigma, eig=None, floor=1e-14, tol=1e-12):
    """The discrepancy rho between the whitener S and Sigma (Section 4.1 of the paper): the square root of
    the largest over the smallest generalized eigenvalue. It is infinite if S gives no energy to a
    direction that carries energy in Sigma, or the reverse. eig: eigenvalues (in decreasing order) and
    eigenvectors of Sigma, if they are known. Eigenvalues below floor times the largest one count as zero.

    Always a dense eigenvalue solve: iterative methods approach the smallest eigenvalue from above and
    would understate rho."""
    lam, Q = eigh_desc(Sigma) if eig is None else eig
    k = int((lam > floor * lam[0]).sum())
    B = Q.T @ S @ Q
    g = torch.diagonal(B).clamp(min=0)
    if k < len(lam) and float(g[k:].sum()) > tol * float(g.sum()):
        return math.inf                                # S has energy in the null space of Sigma
    s = lam[:k].rsqrt()
    w = eigvalsh(B[:k, :k] * s[:, None] * s[None, :])
    low, high = float(w[0]), float(w[-1])
    return math.inf if low <= tol * high else math.sqrt(high / low)


class Reference:
    """The true second moment Sigma of a layer, with the best compressed layer at each rank."""

    def __init__(self, Sigma, W, ranks, floor=1e-14):
        self.Sigma, self.W = Sigma, W
        self.d, self.p = W.shape
        self.ranks = [int(r) for r in ranks]
        self.G = W @ W.T if self.d < self.p else None
        self.lam, self.Q = lam, _ = eigh_desc(Sigma)
        self.n_zero = int((lam <= floor * lam[0]).sum())  # eigenvalues that count as zero
        self.erank = float(lam.clamp(min=0).sum()) / float(lam[0])
        self.cond = float(lam[0] / lam[-1].clamp(min=1e-300))
        k = min(self.d, self.p)
        self.V, mu = output_basis(Sigma, W, k, self.G)
        self.mu = mu[:k].clamp(min=0)                  # eigenvalues of W^T Sigma W
        self.best = {r: float(self.mu[r:].sum()) for r in self.ranks}  # squared error of the best layer

    def summary(self):
        return dict(d=self.d, p=self.p, erank=self.erank, cond=self.cond, n_zero=self.n_zero)

    def relative_error(self, V, r):
        """e(M) / e(M*) for M = W V V^T, where V has r orthonormal columns."""
        z = ((self.V.T @ V[:, :r]) ** 2).sum(1)        # share of each output direction that V keeps
        extra = float((self.mu[:r] * (1 - z[:r])).sum() - (self.mu[r:] * z[r:]).sum())
        return math.sqrt(max(1 + extra / self.best[r], 0.0))

    def relative_error_of(self, M, r):
        """The same for any matrix M."""
        D = self.W - M
        return math.sqrt(max(float((D * (self.Sigma @ D)).sum()) / self.best[r], 0.0))

    def discrepancy(self, S):
        return discrepancy(S, self.Sigma, (self.lam, self.Q))


def evaluate(ref, S):
    """Discrepancy of the whitener S and relative error of its compressed layer at each rank."""
    V, _ = output_basis(S, ref.W, max(ref.ranks), ref.G)
    return dict(rho=ref.discrepancy(S), ratio={str(r): ref.relative_error(V, r) for r in ref.ranks})
