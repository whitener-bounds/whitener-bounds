"""Tables and headline numbers from the layer-wise measurements."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FAMILY, GRID, MODELS, PRETTY, TEX, fmt, layerwise, med, q, sci,  # noqa: E402
                    short_layer, surr_class, write)

H = {}          # headline numbers
data = {m: layerwise(m) for m in MODELS}
data = {m: v for m, v in data.items() if v and v["layers"]}
print("models:", list(data))


def r8(L):
    return str(L["ranks"][1])


# ------------------------------------------------------------------ 1. per-model summary
rows = []
for mname, R in data.items():
    Ls = R["layers"]
    er = [L["summary"]["erank"] for L in Ls.values()]
    der = [L["summary"]["d"] / L["summary"]["erank"] for L in Ls.values()]
    nu = [L["summary"]["ranks"][r8(L)]["nu_star"] for L in Ls.values()]
    chi = [L["summary"]["ranks"][r8(L)]["chi_star"] for L in Ls.values()]
    amp = [L["summary"]["ranks"][r8(L)]["amp"] for L in Ls.values()]
    dl2 = [L["summary"]["dlam"]["0.01"] / L["summary"]["d"] for L in Ls.values()]
    dl0 = [L["summary"]["dlam"]["1"] / L["summary"]["d"] for L in Ls.values()]
    widths = sorted({L["summary"]["d"] for L in Ls.values()})
    rows.append((mname, widths, len(Ls), er, der, nu, chi, amp, dl2, dl0))
    H[f"{mname}_erank_min"], H[f"{mname}_erank_max"] = min(er), max(er)
    H[f"{mname}_der_min"], H[f"{mname}_der_max"] = min(der), max(der)
    H[f"{mname}_nu_med"], H[f"{mname}_nu_min"], H[f"{mname}_nu_max"] = med(nu), min(nu), max(nu)
    H[f"{mname}_amp_min"], H[f"{mname}_amp_max"] = min(amp), max(amp)
allnu = [x for r in rows for x in r[5]]
H["nu_med_all"], H["nu_q10_all"], H["nu_q90_all"] = med(allnu), q(allnu, .1), q(allnu, .9)
H["nu_min_all"], H["nu_max_all"] = min(allnu), max(allnu)
H["erank_min_all"] = min(x for r in rows for x in r[3])
H["erank_max_all"] = max(x for r in rows for x in r[3])
H["der_min_all"] = min(x for r in rows for x in r[4])
H["der_max_all"] = max(x for r in rows for x in r[4])
H["n_layers_all"] = sum(r[2] for r in rows)

t = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.2pt}",
     r"\caption{Activation second moments across architectures, over the profiled layers of each "
     r"model (input of the attention projections, of the attention output projection, and of the two "
     r"MLP matrices, in the first, middle and last block). $\nu^\star$ (Eq.~\eqref{eq:nu}) and the "
     r"amplification $\sigma_1/g_r$ (order of magnitude) are at one eighth of full rank; $d_\lambda/d$ is "
     r"the median effective dimension relative to the width at $\lambda_{\rm rel}=10^{-2}$. Ranges are "
     r"min--max; $\nu^\star$ gives the median and the range.}",
     r"\label{tab:models}",
     r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     r"Model & widths & $\erank(\Sigma)$ & $d/\erank$ & $\nu^\star$ & $\sigma_1/g_r$ & "
     r"$d_{\lambda}/d$ \\", r"\midrule"]
for (mname, widths, n, er, der, nu, chi, amp, dl2, dl0) in rows:
    t.append(f"{PRETTY[mname]} & {', '.join(str(w) for w in widths)} & {min(er):.1f}--{max(er):.1f} & "
             f"{min(der):.0f}--{max(der):.0f} & {med(nu):.1f} [{min(nu):.1f}, {sci(max(nu), 1)}] & "
             f"$10^{{{int(math.floor(math.log10(min(amp))))}}}$--$10^{{{int(math.floor(math.log10(max(amp))))}}}$ & "
             f"{med(dl2):.2f} \\\\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_models.tex", t)

# ------------------------------------------------------------------ 2. GPT-2 per-layer table
R = data["gpt2"]
t = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
     r"\caption{GPT-2 layer statistics with the $2^{20}$-token reference second moment and "
     r"$r=\lfloor\min(d,d_2)/8\rfloor$: effective rank, amplification factor of "
     r"Theorem~\ref{thm:factor}, optimal relative error, and the constants $\chi^\star$, "
     r"$\bar\chi$ of Corollary~\ref{cor:additive-rel} and $\nu^\star$ of \eqref{eq:nu}.}",
     r"\label{tab:layers}",
     r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
     r"Layer & $d$ & $d_2$ & $r$ & $\erank(\Sigma)$ & $\sigma_1/g_r$ & $\mathcal R/\|XW\|_F$ & "
     r"$\chi^\star$ & $\bar\chi$ & $\nu^\star$ \\", r"\midrule"]
for k, L in R["layers"].items():
    s = L["summary"]
    rs = s["ranks"][r8(L)]
    t.append(f"{short_layer('gpt2', k)} & {s['d']} & {s['d2']} & {r8(L)} & {s['erank']:.1f} & "
             f"{sci(rs['amp'], 1)} & {rs['R_rel']:.3f} & {rs['chi_star']:.0f} & {rs['chi_bar']:.0f} & "
             f"{rs['nu_star']:.2f} \\\\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_layers.tex", t)

# ------------------------------------------------------------------ 3. surrogates on one layer
LAY = "b5.mlp_in"
L = R["layers"][LAY]
r = r8(L)
order = [("identity", "identity (plain SVD)"), ("diag", r"diagonal, $\diag\Sigma_m$"),
         ("asvd", r"ASVD, $\alpha=\frac12$"),
         ("sub1024", r"$\Sigma_m$, $m=1024$"), ("sub4096", r"$\Sigma_m$, $m=4096$"),
         ("sub16384", r"$\Sigma_m$, $m=16384$"), ("sub65536", r"$\Sigma_m$, $m=65536$"),
         ("sub262144", r"$\Sigma_m$, $m=262144$"),
         ("iid4096", r"i.i.d.-like, $m=4096$"), ("iid16384", r"i.i.d.-like, $m=16384$"),
         ("sub1024+r1", r"$\Sigma_{1024}+\lambda I$, $\lambda_{\rm rel}=1$"),
         ("sub4096+r0.1", r"$\Sigma_{4096}+\lambda I$, $\lambda_{\rm rel}=10^{-1}$"),
         ("sub16384+r0.0001", r"$\Sigma_{16384}+\lambda I$, $\lambda_{\rm rel}=10^{-4}$"),
         ("ref+r0.0001", r"$\Sigma+\lambda I$, $\lambda_{\rm rel}=10^{-4}$"),
         ("ref+r0.01", r"$\Sigma+\lambda I$, $\lambda_{\rm rel}=10^{-2}$"),
         ("ref+r0.1", r"$\Sigma+\lambda I$, $\lambda_{\rm rel}=10^{-1}$"),
         ("ref65536", r"reference, $2^{16}$ tokens")]
t = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
     r"\caption{Surrogate whiteners on GPT-2 layer B5/mlp-in ($d=768$, $d_2=3072$, $r=" + r + r"$). "
     r"``ratio'' is the measured $\|X(W-\tM)\|_F/\mathcal R$; $\rho$ the multiplicative bound "
     r"(Theorem~\ref{thm:objective}); ``add.'' the additive bound (Theorem~\ref{thm:additive}); "
     r"``interp.'' the infimum of the interpolated bound (Theorem~\ref{thm:interp}) over a grid of $\lambda$; "
     r"``damped'' the bound of Corollary~\ref{cor:damped}; $\gamma=\|\tSig-\Sigma\|_{\op}/\|\Sigma\|_{\op}$; "
     r"the last column is the relative factor error $\|X(\Ms-\tM)\|_F/\|XW\|_F$.}",
     r"\label{tab:surrogates}",
     r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
     r"Surrogate & ratio & $\rho$ & add. & interp. & damped & $\gamma$ & factor \\", r"\midrule"]
for key, lab in order:
    if key not in L["surr"]:
        continue
    e = L["surr"][key]
    row = e["ranks"][r]
    t.append(f"{lab} & {row['ratio']:.4f} & {sci(e['rho'], 2)} & {sci(row['add'], 2)} & "
             f"{sci(row['interp'], 2)} & {sci(row['damped'], 2) if 'damped' in row else '--'} & "
             f"{e['gamma_rel']:.3f} & {row['factor']:.3f} \\\\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_surrogates.tex", t)
for key in ["identity", "diag", "asvd", "sub1024", "sub4096", "sub16384", "sub262144", "ref+r0.0001",
            "ref+r0.1", "iid4096", "iid16384"]:
    if key in L["surr"]:
        e = L["surr"][key]
        H[f"b5fc_{key}_ratio"] = e["ranks"][r]["ratio"]
        H[f"b5fc_{key}_rho"] = e["rho"]
        H[f"b5fc_{key}_add"] = e["ranks"][r]["add"]
        H[f"b5fc_{key}_interp"] = e["ranks"][r]["interp"]
        H[f"b5fc_{key}_factor"] = e["ranks"][r]["factor"]
        if "damped" in e["ranks"][r]:
            H[f"b5fc_{key}_damped"] = e["ranks"][r]["damped"]

# ------------------------------------------------------------------ 4. validity and tightness
bounds = ["rho", "rho_out", "add", "interp", "damped"]
acc = {c: {b: [] for b in bounds} for c in ("fixed", "sample", "damped")}
valid = {b: [0, 0] for b in bounds}
ninf = {"rho": 0, "rho_out_finite_when_rho_inf": 0}
dec = {c: {k: [] for k in ("excess", "slack", "canc", "opnorm")} for c in ("fixed", "sample", "damped")}
ntrip = 0
for mname, R_ in data.items():
    for k, L_ in R_["layers"].items():
        for sname, e in L_["surr"].items():
            c = surr_class(sname)
            for rr, row in e["ranks"].items():
                ntrip += 1
                qv = row["ratio"]
                vals = {"rho": e.get("rho"), "rho_out": e.get("rho_out"), "add": row["add"],
                        "interp": row["interp"], "damped": row.get("damped")}
                if e.get("rho") is not None and not math.isfinite(e["rho"]):
                    ninf["rho"] += 1
                    if e.get("rho_out") is not None and math.isfinite(e["rho_out"]):
                        ninf["rho_out_finite_when_rho_inf"] += 1
                for b, v in vals.items():
                    if v is None or not math.isfinite(v):
                        continue
                    valid[b][1] += 1
                    valid[b][0] += int(v >= qv * (1 - 1e-7))
                    acc[c][b].append(v / qv)
                exc = row["excess"]
                dec[c]["excess"].append(exc)
                dec[c]["slack"].append(row["slack"])
                dec[c]["canc"].append(row["nocanc"] - row["D"])
                dec[c]["opnorm"].append(row["addE"] - row["nocanc"])
H["n_triples"] = ntrip
for b in bounds:
    H[f"valid_{b}"], H[f"total_{b}"] = valid[b]
H["n_rho_inf"] = ninf["rho"]
H["n_rhoout_finite_rho_inf"] = ninf["rho_out_finite_when_rho_inf"]
H["n_floor_layers"] = sum(1 for R_ in data.values() for L_ in R_["layers"].values()
                          if L_["summary"].get("nfloor", 0) > 0)
lab = {"fixed": "fixed", "sample": "sample", "damped": "damped"}
t = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
     r"\caption{Validity and tightness of the transfer bounds over all layer--surrogate--rank triples "
     r"of the seven models; ``fixed'' denotes the identity, diagonal and ASVD whiteners, ``sample'' the undamped "
     r"sample second moments (contiguous, i.i.d.-like and smaller references), ``damped'' the ridge-damped ones. "
     r"For each class of surrogates the first row gives the median and the second "
     r"the 90th percentile of the ratio bound$/$measured; a bound is valid when this is at least $1$. The last "
     r"two rows count the cases where the bound is finite and, among them, those where it holds; --: not "
     r"applicable, since the damped bound concerns damped surrogates only.}",
     r"\label{tab:tight}",
     r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule",
     r"Surrogates & & $\rho$ & $\rhoW$ & additive & interp. & damped \\", r"\midrule"]
for c in ("fixed", "sample", "damped"):
    for qq, qn in ((0.5, "median"), (0.9, "90\\%")):
        cells = []
        for b in bounds:
            v = acc[c][b]
            cells.append("--" if not v else sci(q(v, qq) if qq != 0.5 else med(v), 2))
        t.append(f"{lab[c] if qq == 0.5 else ''} & {qn} & " + " & ".join(cells) + r" \\")
t.append(r"\midrule")
t.append("cases where finite & & " + " & ".join(f"{valid[b][1]:,d}".replace(",", "{,}") for b in bounds) + r" \\")
t.append("\\quad of which valid & & " + " & ".join(f"{valid[b][0]:,d}".replace(",", "{,}") for b in bounds) + r" \\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_tight.tex", t)
for c in ("fixed", "sample", "damped"):
    for b in bounds:
        H[f"tight_{c}_{b}_med"] = med(acc[c][b])
        H[f"tight_{c}_{b}_q90"] = q(acc[c][b], .9)
    for kk, v in dec[c].items():
        H[f"dec_{c}_{kk}_med"] = med(v)

# additive-gap decomposition table
t = [r"\begin{table}[t]", r"\centering\small",
     r"\caption{Where the additive bound loses. Each entry is the median, over all "
     r"layer--surrogate--rank triples of a class, of a term of the chain "
     r"\eqref{eq:additive-diff}--\eqref{eq:additive-bound} divided by $\mathcal R^2$: the true squared excess "
     r"$f(\tM)/f(\Ms)-1$, the surrogate's regret $\big(\tf(\Ms)-\tf(\tM)\big)/\mathcal R^2$, the loss of "
     r"cancellation between the two traces, and the loss from replacing $\Gamma$ by "
     r"$\|\Gamma\|_{\op}$.}",
     r"\label{tab:decomp}",
     r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
     r"Surrogates & excess & regret & cancellation & operator norm \\", r"\midrule"]
for c in ("fixed", "sample", "damped"):
    t.append(f"{ {'fixed': 'fixed (identity, diagonal, ASVD)', 'sample': 'undamped sample', 'damped': 'damped'}[c] } & "
             + " & ".join(sci(med(dec[c][kk]), 2) for kk in ("excess", "slack", "canc", "opnorm"))
             + r" \\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_decomp.tex", t)

# ------------------------------------------------------------------ 5. dependence and reference size
t = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
     r"\caption{Dependence between calibration tokens and sensitivity to the reference. "
     r"``cont./i.i.d.'' is the median over layers and ranks of the measured squared excess of "
     r"contiguous windows divided by that of the same number of Bernoulli-sampled tokens, at $m=16384$; "
     r"$\bar B_\lambda$ and $\max B_\lambda$ are the mean and maximum over windows of $\|Y_j\|_{\op}$, the norm of "
     r"the whitened window second moment that enters Eq.~\eqref{eq:bernstein}, at $\lambda_{\rm rel}=10^{-2}$, to be "
     r"compared with $d_\lambda/T$ ($T=512$; $197$ for ViT-B/16), the value for independent tokens; ``lev.'' is the "
     r"largest token leverage divided by its mean $d_\lambda$. The last two columns treat a reference sixteen times smaller ($2^{16}$ tokens; "
     r"$256$ images for ViT-B/16) as a surrogate for the full one: median ratio and discrepancy. --: not "
     r"measured, since i.i.d.-like calibration sets were formed for the first three models only.}",
     r"\label{tab:calib}",
     r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
     r"Model & cont./i.i.d. & $\bar B_\lambda$ & $\max B_\lambda$ & $d_\lambda/T$ & lev. & "
     r"ratio, $2^{16}$ & $\rho$, $2^{16}$ \\", r"\midrule"]
for mname, R_ in data.items():
    Ls = R_["layers"]
    rat = []
    for L_ in Ls.values():
        if "iid16384" not in L_["surr"]:
            continue
        for rr in map(str, L_["ranks"]):
            a = L_["surr"]["sub16384"]["ranks"][rr]["excess"]
            b = L_["surr"]["iid16384"]["ranks"][rr]["excess"]
            if b > 0:
                rat.append(a / b)
    st_ = [L_["stats"].get("0.01") for L_ in Ls.values() if L_.get("stats")]
    st_ = [s for s in st_ if s]
    Bm = med([s["B_mean"] for s in st_])
    Bx = max([s["B_max"] for s in st_]) if st_ else float("nan")
    dT = med([s["dlam"] / R_["T"] for s in st_])
    lev = med([s["lev_max"] / s["dlam"] for s in st_])
    k16 = f"ref{R_['ref_levels'][0]}"
    rr16 = [L_["surr"][k16]["ranks"][r8(L_)]["ratio"] for L_ in Ls.values() if k16 in L_["surr"]]
    rho16 = [L_["surr"][k16]["rho"] for L_ in Ls.values() if k16 in L_["surr"]]
    H[f"{mname}_cont_over_iid"] = med(rat)
    H[f"{mname}_Bmean"], H[f"{mname}_Bmax"], H[f"{mname}_dT"] = Bm, Bx, dT
    H[f"{mname}_ref16_ratio_med"], H[f"{mname}_ref16_rho_med"] = med(rr16), med(rho16)
    t.append(f"{PRETTY[mname]} & {fmt(med(rat), 1) if rat else '--'} & {Bm:.1f} & {Bx:.1f} & {dT:.2f} & "
             f"{lev:.1f} & {med(rr16):.4f} & {med(rho16):.2f} \\\\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_calib.tex", t)

# token-equivalence: how many contiguous tokens reach the median excess of m independent ones
equiv = []
for mname, R_ in data.items():
    Ls = R_["layers"]
    MS = [1024, 4096, 16384, 65536, 262144]
    if not all(f"iid{m}" in L_["surr"] for L_ in Ls.values() for m in MS):
        continue
    ex = lambda nm: med([v["excess"] for L_ in Ls.values() for v in L_["surr"][nm]["ranks"].values()])
    sub, iid = {m: ex(f"sub{m}") for m in MS}, {m: ex(f"iid{m}") for m in MS}
    for m in MS:
        for a, b in zip(MS, MS[1:]):
            if sub[a] >= iid[m] >= sub[b]:
                f = (math.log(iid[m]) - math.log(sub[a])) / (math.log(sub[b]) - math.log(sub[a]))
                equiv.append(math.exp(math.log(a) + f * (math.log(b) - math.log(a))) / m)
                break
H["token_equiv_min"], H["token_equiv_max"] = (min(equiv), max(equiv)) if equiv else (None, None)

# ------------------------------------------------------------------ 6. choosing the ridge
rules = ["zero", "1e-4", "1e-2", "1", "cv", "cert", "bnd"]
FLOOR = 1e-3        # excesses below 0.1% of the optimal squared error are treated as equal
t = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2pt}",
     r"\caption{Choosing the ridge, on the $72$ layers with at most $8192$ inputs. For each layer, rank and "
     r"calibration size $m$ the oracle is the "
     r"$\lambda$ on the grid $\{0,10^{-6},10^{-4},10^{-3},10^{-2},10^{-1},1\}$ (relative) with the "
     r"smallest measured squared excess; entries are the median and, in brackets, the maximum over all cases "
     r"of the squared excess of each rule divided by that of the oracle ($1$ is optimal; squared excesses below "
     r"$10^{-3}$ are floored at $10^{-3}$, so that differences that do not matter are not amplified). Fixed rules "
     r"use the same $\lambda_{\rm rel}$ everywhere; the last three are the calibration-only rules of "
     r"Algorithm~\ref{alg:ridge}.}",
     r"\label{tab:ridge}",
     r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
     r"Model & $0$ & $10^{-4}$ & $10^{-2}$ & CV & cert. & bound \\", r"\midrule"]
allreg = {k: [] for k in rules}
lmreg = {k: [] for k in rules}
for mname, R_ in data.items():
    reg = {k: [] for k in rules}
    for L_ in R_["layers"].values():
        for rr in map(str, L_["ranks"]):
            for m in R_["m_levels"]:
                if f"sub{m}+r1" not in L_["surr"] or "cv" not in L_["surr"][f"sub{m}"]["ranks"][rr]:
                    continue
                cands = [(0.0, L_["surr"][f"sub{m}"])] + [(float(g), L_["surr"][f"sub{m}+r{g}"])
                                                          for g in GRID if f"sub{m}+r{g}" in L_["surr"]]
                rat = {g: c["ranks"][rr]["ratio"] for g, c in cands}
                orc = min(rat.values())
                pick = {"zero": 0.0, "1e-4": 1e-4, "1e-2": 1e-2, "1": 1.0,
                        "cv": min(cands, key=lambda c: c[1]["ranks"][rr]["cv"])[0],
                        "bnd": min(cands, key=lambda c: c[1]["ranks"][rr].get("B_hat", math.inf))[0]}
                cert = [g for g, c in cands if c.get("eps_hat", 9) <= 0.5]
                pick["cert"] = cert[0] if cert else 1.0
                for k_, g in pick.items():
                    v = (max(rat[g] ** 2 - 1, FLOOR)) / (max(orc ** 2 - 1, FLOOR))
                    reg[k_].append(v)
                    allreg[k_].append(v)
                    if mname != "vit-b16":
                        lmreg[k_].append(v)
    if reg["cv"]:
        t.append(f"{PRETTY[mname]} & " + " & ".join(f"{med(reg[k_]):.2f}\\,[{sci(max(reg[k_]), 2)}]" for k_ in rules if k_ != "1")
                 + r" \\")
t.append(r"\midrule")
t.append(r"all & " + " & ".join(f"{med(allreg[k_]):.2f}\\,[{sci(max(allreg[k_]), 2)}]" for k_ in rules if k_ != "1") + r" \\")
t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
write("tab_ridge.tex", t)
for k_ in rules:
    H[f"ridge_{k_}_med"], H[f"ridge_{k_}_max"], H[f"ridge_{k_}_q90"] = med(allreg[k_]), max(allreg[k_]), q(allreg[k_], .9)
    H[f"ridge_{k_}_max_lm"] = max(lmreg[k_]) if lmreg[k_] else float("nan")

# ------------------------------------------------------------------ 7. objective vs factor error
fr, frac_bigger = [], []
for mname, R_ in data.items():
    for L_ in R_["layers"].values():
        for sname, e in L_["surr"].items():
            if surr_class(sname) == "fixed":
                continue
            for rr, row in e["ranks"].items():
                ex = row["ratio"] - 1
                if ex > 1e-6:
                    fr.append(row["factor"] / ex)
                    frac_bigger.append(row["factor"] > ex)
H["factor_over_excess_med"] = med(fr)
bins = {"lt1e-3": [], "1e-3to1e-2": [], "1e-2to1e-1": [], "gt1e-1": []}
for mname, R_ in data.items():
    for L_ in R_["layers"].values():
        for sname, e in L_["surr"].items():
            if surr_class(sname) == "fixed":
                continue
            for rr, row in e["ranks"].items():
                ex = row["ratio"] - 1
                if ex <= 1e-6:
                    continue
                b = "lt1e-3" if ex < 1e-3 else "1e-3to1e-2" if ex < 1e-2 else "1e-2to1e-1" if ex < 1e-1 else "gt1e-1"
                bins[b].append(row["factor"] / ex)
for b, v in bins.items():
    H[f"factor_over_excess_{b}_med"] = med(v)
    H[f"factor_over_excess_{b}_n"] = len(v)
H["factor_over_excess_q10"] = q(fr, .1)
H["factor_bigger_frac"] = sum(frac_bigger) / max(1, len(frac_bigger))
# amplification range over all layers and ranks
amps = [L_["summary"]["ranks"][rr]["amp"] for R_ in data.values() for L_ in R_["layers"].values()
        for rr in L_["summary"]["ranks"]]
H["amp_min_all"], H["amp_max_all"] = min(amps), max(amps)
nus_all = [L_["summary"]["ranks"][rr]["nu_star"] for R_ in data.values() for L_ in R_["layers"].values()
           for rr in L_["summary"]["ranks"]]
H["nu_max_allranks"] = max(nus_all)
# the layer and rank where nu* is largest: its relative optimal error R / ||XW||_F
_arg = max(((L_["summary"]["ranks"][rr]["nu_star"], L_["summary"]["ranks"][rr]["R_rel"])
            for R_ in data.values() for L_ in R_["layers"].values() for rr in L_["summary"]["ranks"]))
H["nu_max_allranks_rrel"] = _arg[1]
json.dump(H, open(TEX / "headline_layerwise.json", "w"), indent=1, default=float)
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in H.items()}, indent=0)[:6000])
