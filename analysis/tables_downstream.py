"""Tables, correlations and figure data for the end-to-end experiments."""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, TEX, med, sci, write  # noqa: E402

H = {}


def load(model, pipe, tag, seed):
    fn = RES / "downstream" / f"{model}-{pipe}-{tag}-seed{seed}.json"
    return json.load(open(fn)) if fn.exists() else None


def spearman(x, y):
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2
            i = j + 1
        return r
    if len(x) < 3:
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else float("nan")


def ratio_excess(run):
    """mean over compressed matrices of ||X(W - M)||/R - 1 (unsquared, as in the layer tables)."""
    v = [math.sqrt(max(1 + x["excess"], 0)) - 1 for x in run["layers"].values() if "excess" in x]
    return st.mean(v) if v else None


def big(x):
    """compact large number: integers with thin-space thousands below 1e5, else a x 10^e."""
    if x >= 1e5:
        e = int(math.floor(math.log10(x)))
        return f"${x / 10 ** e:.1f}{{\\times}}10^{{{e}}}$"
    if x >= 1e3:
        return f"{x:,.0f}".replace(",", "\\,")
    return f"{x:.1f}" if x >= 100 else f"{x:.2f}"


def cell(vals, digits=None):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "--"
    if any(not math.isfinite(v) for v in vals):
        return "div."
    m = st.mean(vals)
    s_ = st.pstdev(vals) if len(vals) > 1 else None
    f = big(m)
    if s_ is not None and s_ > 0 and m < 1e5:
        sd = f"{s_:,.0f}".replace(",", "\\,") if s_ >= 100 else (f"{s_:.1f}" if s_ >= 1 else f"{s_:.2f}")
        f += r"{\scriptsize$\pm$" + sd + "}"
    return f


# ------------------------------------------------------------------ GPT-2
G2 = [("identity", "identity (plain SVD)"), ("diag@262144", r"diagonal, $\diag\Sigma_m$"),
      ("asvd@262144", r"ASVD, $\alpha=\frac12$"),
      ("sub@1024", r"$\Sigma_m$, $m=1024$"), ("sub@4096", r"$\Sigma_m$, $m=4096$"),
      ("sub@16384", r"$\Sigma_m$, $m=16384$"), ("sub@65536", r"$\Sigma_m$, $m=65536$"),
      ("sub@262144", r"$\Sigma_m$, $m=262144$"),
      ("sub@1024+r1e-2", r"$\Sigma_{1024}+\lambda I$, $10^{-2}$"),
      ("sub@4096+r1e-4", r"$\Sigma_{4096}+\lambda I$, $10^{-4}$"),
      ("sub@4096+r1e-2", r"$\Sigma_{4096}+\lambda I$, $10^{-2}$"),
      ("cv@4096", r"CV ridge, $m=4096$"), ("cert@4096", r"certificate ridge, $m=4096$"),
      ("auto@4096", r"bound ridge, $m=4096$"), ("cv@16384", r"CV ridge, $m=16384$"),
      ("ref", r"reference $\Sigma$ ($2^{20}$)"), ("ref+r1e-4", r"$\Sigma+\lambda I$, $10^{-4}$"),
      ("sub@1024!gels", r"$m=1024$, inverse (QR)"), ("sub@1024!pinv", r"$m=1024$, pseudo-inverse")]
runs = {}
for pipe in ("independent", "sequential"):
    for frac in ("0.5", "0.25"):
        for seed in (0, 1, 2):
            r = load("gpt2", pipe, f"frac{frac}", seed)
            if r:
                runs[(pipe, frac, seed)] = r
                H["gpt2_baseline_wt2"] = r["baseline"]["wt2"]
                H["gpt2_baseline_c4"] = r["baseline"]["c4"]


def vals(pipe, frac, spec, key):
    out = []
    for seed in (0, 1, 2):
        r = runs.get((pipe, frac, seed))
        if r and spec in r["runs"]:
            v = r["runs"][spec][key] if key != "excess" else ratio_excess(r["runs"][spec])
            out.append(float("inf") if v is None and key != "excess" else v)
    return out


if runs:
    for metric, lab in (("ppl", "WikiText-2"), ("ppl_c4", "C4")):
        t = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
             r"\caption{End-to-end effect of the surrogate whitener on GPT-2: every MLP matrix ($24$) "
             r"compressed to a fraction $\varphi$ of full rank; " + lab + r" perplexity (uncompressed: "
             + f"{H.get('gpt2_baseline_wt2' if metric == 'ppl' else 'gpt2_baseline_c4', float('nan')):.2f}"
             + r"). ``exc.'' is the mean over the $24$ matrices of the layer-wise excess "
             r"$\|X(W-\tM)\|_F/\mathcal R-1$ at the same $\varphi$, measured against the $2^{20}$-token "
             r"reference of the uncompressed model. Independent (ind.) and sequential (seq.) calibration; "
             r"mean $\pm$ standard deviation over three calibration draws where the surrogate depends on them.}",
             r"\label{tab:ppl" + ("" if metric == "ppl" else "-c4") + "}",
             r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r"& \multicolumn{3}{c}{$\varphi=0.5$} & \multicolumn{3}{c}{$\varphi=0.25$} \\",
             r"\cmidrule(lr){2-4}\cmidrule(l){5-7}",
             r"Surrogate & exc. & ind. & seq. & exc. & ind. & seq. \\", r"\midrule"]
        for spec, name in G2:
            row = [name]
            for frac in ("0.5", "0.25"):
                ex = vals("independent", frac, spec, "excess")
                row.append(f"{st.mean(ex):.3f}" if ex else "--")
                row.append(cell(vals("independent", frac, spec, metric)))
                row.append(cell(vals("sequential", frac, spec, metric)))
            t.append(" & ".join(row) + r" \\")
        t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        write(f"tab_ppl_gpt2{'' if metric == 'ppl' else '_c4'}.tex", t)

    # rank correlations between mean layer excess and perplexity, per pipeline and fraction
    exclude = {"sub@1024!gels", "sub@1024!pinv"}
    for pipe in ("independent", "sequential"):
        for frac in ("0.5", "0.25"):
            xs, ys, zs = [], [], []
            for spec, _ in G2:
                if spec in exclude:
                    continue
                ex = vals("independent", frac, spec, "excess")
                pp = vals(pipe, frac, spec, "ppl")
                if ex and pp and all(math.isfinite(p) for p in pp):
                    xs.append(st.mean(ex))
                    ys.append(st.mean(pp))
            H[f"gpt2_spearman_{pipe}_{frac}"] = spearman(xs, ys)
            H[f"gpt2_n_{pipe}_{frac}"] = len(xs)
    for spec in ("identity", "diag@262144", "asvd@262144", "sub@1024", "sub@4096", "sub@16384", "sub@262144",
                 "ref", "ref+r1e-4", "sub@1024!gels", "sub@1024!pinv", "cv@4096", "cert@4096", "auto@4096",
                 "sub@4096+r1e-4", "sub@4096+r1e-2"):
        for pipe in ("independent", "sequential"):
            for frac in ("0.5", "0.25"):
                v = vals(pipe, frac, spec, "ppl")
                if v:
                    H[f"gpt2_{pipe[:3]}_{frac}_{spec}"] = st.mean(v)
                v = vals(pipe, frac, spec, "ppl_c4")
                if v:
                    H[f"gpt2c4_{pipe[:3]}_{frac}_{spec}"] = st.mean(v)

# ------------------------------------------------------------------ is the ranking preserved by sequential calibration?
if runs:
    for frac in ("0.5", "0.25"):
        xs, ys = [], []
        for spec, _ in G2:
            if spec in ("sub@1024!gels", "sub@1024!pinv"):
                continue
            a, b = vals("independent", frac, spec, "ppl"), vals("sequential", frac, spec, "ppl")
            if a and b and all(map(math.isfinite, a + b)):
                xs.append(st.mean(a))
                ys.append(st.mean(b))
        H[f"gpt2_rankpres_{frac}"] = spearman(xs, ys)

# ------------------------------------------------------------------ sensitivity-weighted prediction
sens_fn = RES / "sensitivity" / "gpt2.json"
S = json.load(open(sens_fn)) if sens_fn.exists() else None
if sens_fn.exists() and runs:
    alpha = {(row["frac"], row["layer"]): row["alpha"] for row in S["rows"]}
    for pipe in ("independent", "sequential"):
        for frac in ("0.5", "0.25"):
            r = runs.get((pipe, frac, 0))
            if not r:
                continue
            xs_mean, xs_w, ys_final, ys_ppl = [], [], [], []
            for spec, _ in G2:
                if spec in ("sub@1024!gels", "sub@1024!pinv") or spec not in r["runs"]:
                    continue
                run = r["runs"][spec]
                ex = vals("independent", frac, spec, "excess")
                if not ex or "local" not in run:
                    continue
                pred = sum(alpha.get((float(frac), k), 0.0) * v for k, v in run["local"].items())
                xs_mean.append(st.mean(ex))
                xs_w.append(pred)
                ys_final.append(run["final_abs"])
                ys_ppl.append(run["ppl"])
            H[f"sens_{pipe}_{frac}_rho_mean_final"] = spearman(xs_mean, ys_final)
            H[f"sens_{pipe}_{frac}_rho_weighted_final"] = spearman(xs_w, ys_final)
            H[f"sens_{pipe}_{frac}_rho_mean_ppl"] = spearman(xs_mean, ys_ppl)
            H[f"sens_{pipe}_{frac}_rho_weighted_ppl"] = spearman(xs_w, ys_ppl)
            H[f"sens_{pipe}_{frac}_bound_ok"] = all(w >= f * (1 - 1e-6) for w, f in zip(xs_w, ys_final))
    a = [row["alpha"] for row in S["rows"]]
    H["sens_alpha_min"], H["sens_alpha_max"] = min(a), max(a)

# ------------------------------------------------------------------ Llama-2-7B
L2 = [("identity", "identity (plain SVD)"), ("diag@262144", r"diagonal, $\diag\Sigma_m$"),
      ("asvd@262144", r"ASVD, $\alpha=\frac12$"), ("sub@4096", r"$\Sigma_m$, $m=4096$"),
      ("sub@16384", r"$\Sigma_m$, $m=16384$"), ("sub@65536", r"$\Sigma_m$, $m=65536$"),
      ("sub@262144", r"$\Sigma_m$, $m=262144$"), ("sub@4096+r1e-4", r"$\Sigma_{4096}+\lambda I$, $10^{-4}$"),
      ("sub@16384+r1e-4", r"$\Sigma_{16384}+\lambda I$, $10^{-4}$"),
      ("sub@16384+r1e-2", r"$\Sigma_{16384}+\lambda I$, $10^{-2}$"),
      ("sub@65536+r1e-4", r"$\Sigma_{65536}+\lambda I$, $10^{-4}$"),
      ("cv@16384", r"CV ridge, $m=16384$"), ("cert@16384", r"certificate ridge, $m=16384$"),
      ("sub@4096!gels", r"$m=4096$, inverse (QR)")]
lr = {}
for pipe in ("independent", "sequential"):
    for keep in ("0.8", "0.6"):
        r = load("llama2-7b", pipe, f"keep{keep}", 0)
        if r:
            lr[(pipe, keep)] = r
            H["llama2_baseline_wt2"], H["llama2_baseline_c4"] = r["baseline"]["wt2"], r["baseline"]["c4"]
if lr:
    t = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{2pt}",
         r"\caption{End-to-end effect of the surrogate whitener on Llama-2-7B: every linear layer of every "
         r"block compressed to keep a fraction of its parameters; WikiText-2 and C4 perplexity "
         r"(uncompressed: " + f"{H.get('llama2_baseline_wt2', float('nan')):.2f} and "
         f"{H.get('llama2_baseline_c4', float('nan')):.2f}" + r"), with independent (ind.) and sequential "
         r"(seq.) calibration on $2048$-token windows. ``div.'' marks a non-finite perplexity: the "
         r"least-squares evaluation returns non-finite weights; --: with sequential calibration, that run did not "
         r"complete.}",
         r"\label{tab:ppl-llama}",
         r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{4}{c}{$80\%$ of parameters} & \multicolumn{4}{c}{$60\%$ of parameters} \\",
         r"\cmidrule(lr){2-5}\cmidrule(l){6-9}",
         r"& \multicolumn{2}{c}{WikiText-2} & \multicolumn{2}{c}{C4} & \multicolumn{2}{c}{WikiText-2} & "
         r"\multicolumn{2}{c}{C4} \\",
         r"Surrogate & ind. & seq. & ind. & seq. & ind. & seq. & ind. & seq. \\", r"\midrule"]
    for spec, name in L2:
        row = [name]
        for keep in ("0.8", "0.6"):
            for metric in ("ppl", "ppl_c4"):
                for pipe in ("independent", "sequential"):
                    r = lr.get((pipe, keep))
                    v = r["runs"][spec][metric] if (r and spec in r["runs"]) else None
                    if v is not None and isinstance(v, float) and math.isnan(v):
                        v = float("inf")
                    row.append(cell([v]) if v is not None else "--")
                    if v is not None:
                        H[f"llama2_{pipe[:3]}_{keep}_{metric}_{spec}"] = v
        # reorder: wt2 ind, wt2 seq, c4 ind, c4 seq per keep
        t.append(" & ".join(row) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_ppl_llama.tex", t)
    for keep in ("0.8", "0.6"):
        xs, ys = [], []
        for spec, _ in L2:
            if "!" in spec:
                continue
            a = lr.get(("independent", keep), {}).get("runs", {}).get(spec, {}).get("ppl")
            b = lr.get(("sequential", keep), {}).get("runs", {}).get(spec, {}).get("ppl")
            if a and b and math.isfinite(a) and math.isfinite(b):
                xs.append(a)
                ys.append(b)
        H[f"llama2_rankpres_{keep}"] = spearman(xs, ys)

# ------------------------------------------------------------------ depth profiles (figure data)
if runs:
    out = [r"% Generated by exp2/analysis/tables_downstream.py -- do not edit by hand.",
           r"\begin{figure}[tbp]", r"\centering",
           r"\pgfplotsset{every axis/.append style={font=\footnotesize, width=0.44\textwidth, height=4.6cm,"
           r" grid=both, grid style={line width=.2pt, draw=gray!25}, major grid style={line width=.2pt,draw=gray!45},"
           r" tick align=outside}}",
           r"\begin{tikzpicture}",
           r"\begin{groupplot}[group style={group size=2 by 2, horizontal sep=2.0cm, vertical sep=2.0cm}]"]
    sty = {"identity": "black", "diag@262144": "red!70!black", "sub@4096": "blue!70!black", "ref": "teal!80!black"}
    names = {"identity": "identity", "diag@262144": "diagonal", "sub@4096": r"$m=4096$", "ref": "reference"}
    out.append(r"\nextgroupplot[xlabel={block}, ylabel={relative error}, ymin=0, xmin=0.5, xmax=12.5,"
               r" title={(a) hidden-state error, $\varphi=0.25$}, ymax=1.6, legend style={font=\tiny, at={(0.03,0.97)},"
               r" anchor=north west, legend columns=2, fill=white, fill opacity=0.85, text opacity=1, draw=gray!50, row sep=-2pt},"
               r" legend cell align=left]")
    for pipe, dash in (("independent", "dashed"), ("sequential", "solid")):
        r = runs.get((pipe, "0.25", 0))
        if not r:
            continue
        for spec, col in sty.items():
            if spec in r["runs"]:
                prof = r["runs"][spec]["depth"]
                pts = " ".join(f"({i},{v:.5g})" for i, v in enumerate(prof) if i >= 1)
                opt = "" if pipe == "sequential" else ", forget plot"
                out.append(rf"\addplot[{dash}, thick, color={col}{opt}] coordinates {{{pts}}};")
                if pipe == "sequential":
                    out.append(rf"\addlegendentry{{{names[spec]}}}")
    out.append(r"\nextgroupplot[xlabel={compressed matrix (forward order)}, ylabel={$\rho(\Sigma_\ell\Vert\hat\Sigma_\ell)$},"
               r" ymode=log, title={(b) activation drift}, legend style={font=\tiny, at={(0.97,0.03)},"
               r" anchor=south east, fill=white, fill opacity=0.85, text opacity=1, draw=gray!50, row sep=-2pt},"
               r" legend columns=2, legend cell align=left]")
    for frac, col in (("0.5", "blue!70!black"), ("0.25", "red!70!black")):
        r = runs.get(("sequential", frac, 0))
        if not r or "ref" not in r["runs"]:
            continue
        lay = r["runs"]["ref"]["layers"]
        dr = [v["drift"]["rho"] for v in lay.values() if "drift" in v and v["drift"].get("rho")]
        pts = " ".join(f"({i},{x:.5g})" for i, x in enumerate(dr) if math.isfinite(x))
        out.append(rf"\addplot[thick, mark=*, mark size=1pt, color={col}] coordinates {{{pts}}};")
        out.append(rf"\addlegendentry{{$\varphi={frac}$}}")
        H[f"drift_max_{frac}"] = max(dr) if dr else None
        H[f"drift_first_{frac}"] = dr[0] if dr else None
    # (c) diagonal vs identity: local errors on clean and on compressed-network activations
    out.append(r"\nextgroupplot[xlabel={compressed matrix (forward order)}, ylabel={diagonal / identity},"
               r" ymin=0.5, ymax=1.85, title={(c) local error, diagonal vs.\ identity}, legend style={font=\tiny,"
               r" at={(0.03,0.97)}, anchor=north west, fill=white, fill opacity=0.85, text opacity=1, draw=gray!50,"
               r" row sep=-2pt}, legend columns=2, legend cell align=left]")
    for frac, col in (("0.5", "blue!70!black"), ("0.25", "red!70!black")):
        r = runs.get(("independent", frac, 0))
        if not r or "identity" not in r["runs"] or "diag@262144" not in r["runs"]:
            continue
        ri, rd = r["runs"]["identity"], r["runs"]["diag@262144"]
        keys = list(ri["local"])
        live = " ".join(f"({i},{rd['local'][k] / ri['local'][k]:.5g})" for i, k in enumerate(keys))
        clean = " ".join(f"({i},{math.sqrt((1 + rd['layers'][k]['excess']) / (1 + ri['layers'][k]['excess'])):.5g})"
                         for i, k in enumerate(keys))
        out.append(rf"\addplot[thick, mark=*, mark size=1pt, color={col}] coordinates {{{live}}};")
        out.append(rf"\addlegendentry{{$\varphi={frac}$}}")
        out.append(rf"\addplot[dashed, thick, color={col}, forget plot] coordinates {{{clean}}};")
        later = [rd["local"][k] / ri["local"][k] for k in keys[len(keys) // 2:]]
        H[f"diag_live_ratio_late_max_{frac}"] = max(later)
        H[f"diag_live_ratio_late_med_{frac}"] = st.median(later)
        H[f"diag_clean_ratio_max_{frac}"] = max(math.sqrt((1 + rd['layers'][k]['excess']) / (1 + ri['layers'][k]['excess']))
                                                for k in keys)
    out.append(r"\addplot[domain=0:23, samples=2, thin, color=gray, forget plot] {1};")
    # (d) downstream sensitivities
    if sens_fn.exists():
        out.append(r"\nextgroupplot[xlabel={compressed matrix (forward order)}, ylabel={$\hat L_\ell$},"
                   r" ymode=log, title={(d) downstream sensitivity}, legend style={font=\tiny, at={(0.03,0.03)},"
                   r" anchor=south west, fill=white, fill opacity=0.85, text opacity=1, draw=gray!50, row sep=-2pt},"
                   r" legend columns=2, legend cell align=left]")
        for frac, col in ((0.5, "blue!70!black"), (0.25, "red!70!black")):
            rows_ = [row for row in S["rows"] if row["frac"] == frac]
            pts = " ".join(f"({i},{row['alpha']:.5g})" for i, row in enumerate(rows_))
            out.append(rf"\addplot[thick, mark=*, mark size=1pt, color={col}] coordinates {{{pts}}};")
            out.append(rf"\addlegendentry{{$\varphi={frac}$}}")
    out += [r"\end{groupplot}", r"\end{tikzpicture}",
            r"\caption{GPT-2 with every MLP matrix compressed. (a) Relative error of the hidden state after each "
            r"block on held-out WikiText-2 at $\varphi=0.25$ (first block onwards), with sequential (solid) and independent (dashed) "
            r"calibration. (b) Discrepancy between the second moments of the uncompressed and of the compressed "
            r"prefix at the input of each compressed matrix, the whitener mismatch incurred by independent calibration "
            r"(Eq.~\eqref{eq:drift}), during sequential compression with the reference whitener. (c) Ratio of the local "
            r"errors $e_\ell$ of the diagonal and the identity whiteners (independent calibration), on the activations "
            r"of the compressed network (solid) and on clean activations (dashed); below one, the diagonal whitener is "
            r"better. (d) Downstream sensitivity $\hat L_\ell$ of each matrix, estimated by compressing it alone.}",
            r"\label{fig:depth}", r"\end{figure}"]
    (TEX / "fig_depth.tex").write_text("\n".join(out) + "\n")
    print("wrote", TEX / "fig_depth.tex")

json.dump(H, open(TEX / "headline_downstream.json", "w"), indent=1, default=float)
for k, v in H.items():
    print(f"{k:55s} {v}")
