"""Brute-force checks of wr.linalg against direct numpy computations."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wr import linalg as la  # noqa: E402

DT = torch.float64


def np_proj(Sig_t, W, r):
    C = W.T @ Sig_t @ W
    w, V = np.linalg.eigh((C + C.T) / 2)
    V = V[:, ::-1][:, :r]
    return W @ V @ V.T


def f(Sig, W, M):
    D = W - M
    return float(np.trace(D.T @ Sig @ D))


def gen_rho(A, B):
    L = np.linalg.cholesky(B)
    Li = np.linalg.inv(L)
    ev = np.linalg.eigvalsh(Li @ A @ Li.T)
    return math.inf if ev.min() <= 1e-12 * ev.max() else math.sqrt(ev.max() / ev.min())


def make(d, d2, m, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((4 * d, d)) * np.exp(-3 * np.arange(d) / d)
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    X = X @ Q.T
    Sig = X.T @ X / len(X)
    Xm = rng.standard_normal((m, d)) @ np.linalg.cholesky(Sig).T
    Sm = Xm.T @ Xm / m
    W = rng.standard_normal((d, d2))
    return Sig, Sm, W


def check(d, d2, m, seed):
    Sig, Sm, W = make(d, d2, m, seed)
    ranks = sorted({max(1, min(d, d2) // k) for k in (8, 4, 2)})
    T = lambda a: torch.tensor(a, dtype=DT)
    ref = la.Reference(T(Sig), T(W), ranks)
    lam = 1e-2 * np.trace(Sm) / d
    cases = {"sub": (Sm, {}), "ident": (np.eye(d), {}),
             "ridge": (Sm + lam * np.eye(d), {"ridge_of": T(Sm), "lam_s": lam})}
    for name, (St, kw) in cases.items():
        ev = la.evaluate(ref, T(St), **kw)
        rho_np = gen_rho(St, Sig)
        if math.isfinite(rho_np):
            assert abs(ev["rho"] - rho_np) < 1e-6 * rho_np, (name, ev["rho"], rho_np)
        else:
            assert not math.isfinite(ev["rho"])
        for r in ranks:
            Ms, Mt = np_proj(Sig, W, r), np_proj(St, W, r)
            R2 = f(Sig, W, Ms)
            ratio = math.sqrt(f(Sig, W, Mt) / R2)
            row = ev["ranks"][str(r)]
            assert abs(row["ratio"] - ratio) < 1e-8 * ratio, (name, r, row["ratio"], ratio)
            fac = np.sqrt(np.trace((Ms - Mt).T @ Sig @ (Ms - Mt)) / np.trace(W.T @ Sig @ W))
            assert abs(row["factor"] - fac) < 1e-6 * max(fac, 1e-3), (name, r, row["factor"], fac)
            assert abs(row["WmMt2"] - np.linalg.norm(W - Mt) ** 2) < 1e-8 * np.linalg.norm(W) ** 2
            # validity of every bound
            tol = 1 + 1e-9
            if math.isfinite(ev["rho"]):
                assert ratio <= ev["rho"] * tol
            if math.isfinite(ev.get("rho_out", math.inf)):
                assert ratio <= ev["rho_out"] * tol, (name, r, ratio, ev["rho_out"])
            assert ratio <= row["add"] * tol
            assert ratio <= row["interp"] * tol, (name, r, ratio, row["interp"])
            assert row["interp"] <= row["add"] * tol
            if "damped" in row:
                assert ratio <= row["damped"] * tol, (name, r, ratio, row["damped"])
            # decomposition excess <= D <= nocanc <= addE and D = excess + slack
            assert row["excess"] <= row["D"] + 1e-9 and row["D"] <= row["nocanc"] + 1e-9
            assert row["nocanc"] <= row["addE"] + 1e-9
            assert abs(row["D"] - row["excess"] - row["slack"]) < 1e-7 * max(1, row["D"])
    return True


def test_all():
    for (d, d2, m) in [(12, 30, 200), (30, 12, 200), (30, 12, 20), (20, 20, 15), (40, 25, 400)]:
        for seed in range(3):
            check(d, d2, m, seed)


if __name__ == "__main__":
    test_all()
    print("linalg tests passed")
