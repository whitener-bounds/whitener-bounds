"""Checks of wr.linalg against direct computations with numpy."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wr import linalg as la  # noqa: E402


def layer(S, W, r):
    """W V_r V_r^T, with the leading eigenvectors of W^T S W."""
    _, V = np.linalg.eigh(W.T @ S @ W)
    V = V[:, ::-1][:, :r]
    return W @ V @ V.T


def error(Sigma, W, M):
    return math.sqrt(np.trace((W - M).T @ Sigma @ (W - M)))


def discrepancy(S, Sigma):
    L = np.linalg.inv(np.linalg.cholesky(Sigma))
    w = np.linalg.eigvalsh(L @ S @ L.T)
    return math.inf if w.min() <= 1e-12 * w.max() else math.sqrt(w.max() / w.min())


def make(d, p, m, seed):
    """A second moment with fast decaying energies, a sample second moment of m tokens, and a layer."""
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    X = (rng.standard_normal((4 * d, d)) * np.exp(-3 * np.arange(d) / d)) @ Q.T
    Sigma = X.T @ X / len(X)
    Y = rng.standard_normal((m, d)) @ np.linalg.cholesky(Sigma).T
    return Sigma, Y.T @ Y / m, rng.standard_normal((d, p))


def test_errors_and_bound():
    tensor = lambda a: torch.tensor(a, dtype=la.DT)
    for d, p, m in [(12, 30, 200), (30, 12, 200), (30, 12, 20), (20, 20, 15), (40, 25, 400)]:
        for seed in range(3):
            Sigma, sample, W = make(d, p, m, seed)
            ranks = sorted({min(d, p) // k for k in (8, 4, 2)})
            ref = la.Reference(tensor(Sigma), tensor(W), ranks)
            for S in (np.eye(d), np.diag(np.diag(sample)), sample):
                out, rho = la.evaluate(ref, tensor(S)), discrepancy(S, Sigma)
                assert out["rho"] == rho or abs(out["rho"] - rho) < 1e-6 * rho
                for r in ranks:
                    M = layer(S, W, r)
                    ratio = error(Sigma, W, M) / error(Sigma, W, layer(Sigma, W, r))
                    assert abs(out["ratio"][str(r)] - ratio) < 1e-8 * ratio
                    assert abs(ref.relative_error_of(tensor(M), r) - ratio) < 1e-8 * ratio
                    assert 1 - 1e-9 <= ratio <= rho * (1 + 1e-9)             # Theorem 1


def test_singular_second_moment():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 6)) @ rng.standard_normal((6, 10))          # energy in 6 of 10 directions
    Sigma, W = torch.tensor(X.T @ X / 50), torch.tensor(rng.standard_normal((10, 7)))
    ref = la.Reference(Sigma, W, [2])
    assert ref.n_zero == 4
    assert abs(ref.discrepancy(3 * Sigma) - 1) < 1e-6                         # a multiple of Sigma
    assert ref.discrepancy(torch.eye(10, dtype=la.DT)) == math.inf            # energy where Sigma has none


if __name__ == "__main__":
    test_errors_and_bound()
    test_singular_second_moment()
    print("linalg tests passed")
