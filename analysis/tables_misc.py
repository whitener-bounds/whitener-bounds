"""Tables for the numerical evaluation of the estimator, inference cost and ViT accuracy."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RES, TEX, sci, short_layer, write  # noqa: E402

H = {}
# ------------------------------------------------------------------ numerics
METH = [("proj64", "proj.\\,64"), ("sqrt64", "LU\\,64"), ("chol64", "Chol.\\,64"), ("pinv64", "pinv\\,64"),
        ("gels64", "QR\\,64"), ("proj32", "proj.\\,32"), ("cholinv32", "inv.\\,32")]
rows = []
for model, lab in (("gpt2", "GPT-2"), ("llama2-7b", "Llama-2-7B")):
    fn = RES / "numerics" / f"{model}.json"
    if not fn.exists():
        continue
    N = json.load(open(fn))
    for key, L in N["layers"].items():
        rows.append(r"\multicolumn{" + str(2 + len(METH)) + r"}{@{}l}{\emph{" + f"{lab}, {short_layer(model, key)}, "
                    + f"$d={L['d']}$, $d_2={L['d2']}$, $r={L['r']}$" + r"}} \\")
        for sname, row in L["surr"].items():
            if "+r" in sname:
                continue
            m = int(sname[3:])
            cells = []
            for k, _ in METH:
                v = row["methods"].get(k, {}).get("ratio")
                cells.append("--" if v is None else sci(v))
            cond = "sing." if row["rank_deficient"] else sci(row["cond"])
            rows.append(f"\\quad {m} & {cond} & " + " & ".join(cells) + r" \\")
            H[f"num_{model}_{key}_{m}"] = {k: row["methods"][k]["ratio"] for k, _ in METH if k in row["methods"]}
if rows:
    t = [r"\begin{table}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{The same estimator evaluated by seven algorithms, at $\varphi=0.25$: measured ratio "
         r"$\|X(W-\tM)\|_F/\mathcal R$ against a $2^{18}$-token reference, for undamped sample whiteners with $m$ "
         r"calibration tokens. ``proj.'' is the projection form; ``LU'', ``Chol.'', ``pinv'' and ``QR'' apply the "
         r"inverse of the symmetric root or of the Cholesky factor by an LU solve, a triangular solve, the SVD "
         r"pseudo-inverse and a GPU least-squares solve; ``inv.'' forms the inverse of a jittered Cholesky factor "
         r"explicitly. The suffix gives the precision (64 or 32 bits); ``sing.'' marks a singular $\Sigma_m$.}",
         r"\label{tab:numerics}",
         r"\begin{tabular}{@{}lr" + "r" * len(METH) + r"@{}}", r"\toprule",
         r"$m$ & cond. & " + " & ".join(l for _, l in METH) + r" \\", r"\midrule"] + rows + \
        [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_numerics.tex", t)

# ------------------------------------------------------------------ latency
fn = RES / "latency" / "llama2-7b.json"
if fn.exists():
    Lt = json.load(open(fn))
    H["lat_device"] = Lt["device"]
    t = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.5pt}",
         r"\caption{Inference cost of rank-$r$ factorizations on one " + Lt["device"].replace("NVIDIA ", "") +
         r" in half precision. Top: speed-up of $(xU)V$ over $xW$ for the Llama-2-7B shapes, for a single token and "
         r"for $8192$ tokens; bottom: Llama-2-7B with every linear layer of every block factorized, prefill time for "
         r"$2048$ tokens and greedy decoding throughput at batch size one, in eager mode and with each decoding step "
         r"replayed as a CUDA graph (static key--value cache, \texttt{torch.compile}). Ranks are rounded down to "
         r"multiples of $64$. The cost depends on the ranks only; every surrogate whitener produces factors of the same "
         r"shapes.}",
         r"\label{tab:latency}",
         r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{$4096\times4096$} & \multicolumn{2}{c}{$4096\times11008$} & \multicolumn{2}{c}{$11008\times4096$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
         r"parameters kept & 1 token & 8192 & 1 token & 8192 & 1 token & 8192 \\", r"\midrule"]
    for keep in (0.8, 0.6, 0.4):
        cells = []
        for (d, d2) in ((4096, 4096), (4096, 11008), (11008, 4096)):
            for n in (1, 8192):
                v = [x for x in Lt["layer"] if x["d"] == d and x["d2"] == d2 and x["tokens"] == n and x["keep"] == keep]
                cells.append(f"{v[0]['ms_dense'] / v[0]['ms_fact']:.2f}$\\times$" if v else "--")
                if v:
                    H[f"lat_layer_{d}x{d2}_{n}_{keep}"] = v[0]["ms_dense"] / v[0]["ms_fact"]
        t.append(f"{int(keep * 100)}\\% & " + " & ".join(cells) + r" \\")
    fc = RES / "latency" / "llama2-7b-compiled.json"
    G = {x["keep"]: x for x in json.load(open(fc))["model"]} if fc.exists() else {}
    if G:   # decoding from the run that also measured graph replay, so both columns share a node
        t += [r"\midrule", r"& params & prefill (ms) & \multicolumn{2}{c}{decode (tokens/s)} & & \\",
              r"\cmidrule(lr){4-5}", r"& & & eager & graphs & & \\", r"\midrule"]
    else:
        t += [r"\midrule", r"& params & prefill (ms) & decode (tokens/s) & & & \\", r"\midrule"]
    for x in Lt["model"]:
        g = G.get(x["keep"])
        if g:
            x = dict(x, decode_tok_s=g["eager_tok_s"], graph_tok_s=g.get("graph_tok_s", float("nan")))
            gs = "--" if math.isnan(x["graph_tok_s"]) else f"{x['graph_tok_s']:.1f}"
            t.append(f"{int(x['keep'] * 100)}\\% & {x['params'] / 1e9:.2f}B & {x['prefill_ms']:.0f} & "
                     f"{x['decode_tok_s']:.1f} & {gs} & & \\\\")
        else:
            t.append(f"{int(x['keep'] * 100)}\\% & {x['params'] / 1e9:.2f}B & {x['prefill_ms']:.0f} & "
                     f"{x['decode_tok_s']:.1f} & & & \\\\")
        H[f"lat_model_{x['keep']}"] = x
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_latency.tex", t)

# ------------------------------------------------------------------ ViT accuracy
SP = [("identity", "identity (plain SVD)"), ("diag@1024", r"diagonal, $\diag\Sigma_m$"),
      ("asvd@1024", r"ASVD, $\alpha=\frac12$"), ("sub@4", "$\\Sigma_m$, 4 images"), ("sub@16", "$\\Sigma_m$, 16 images"),
      ("sub@64", "$\\Sigma_m$, 64 images"), ("sub@256", "$\\Sigma_m$, 256 images"), ("sub@1024", "$\\Sigma_m$, 1024 images"),
      ("sub@4+r1e-4", r"$\Sigma_4+\lambda I$, $10^{-4}$"), ("sub@4+r1e-2", r"$\Sigma_4+\lambda I$, $10^{-2}$"),
      ("sub@16+r1e-4", r"$\Sigma_{16}+\lambda I$, $10^{-4}$"), ("sub@16+r1e-2", r"$\Sigma_{16}+\lambda I$, $10^{-2}$"),
      ("ref", "reference (4096 images)"), ("ref+r1e-4", r"reference $+\lambda I$, $10^{-4}$")]
V = {}
for pipe in ("independent", "sequential"):
    for frac in ("0.5", "0.25"):
        fn = RES / "vit" / f"down-{pipe}-frac{frac}-seed0.json"
        if fn.exists():
            V[(pipe, frac)] = json.load(open(fn))
if V:
    base = next(iter(V.values()))["baseline"]
    H["vit_baseline"] = base
    t = [r"\begin{table}[t]", r"\centering\footnotesize",
         r"\caption{ViT-B/16 on ImageNet: top-1 accuracy (\%, $10$ validation images per class) when every MLP matrix "
         r"($24$) is compressed to a fraction $\varphi$ of full rank, with independent (ind.) and sequential (seq.) "
         r"calibration on ImageNet training images; uncompressed: " + f"{100 * base:.1f}" + r"\%.}",
         r"\label{tab:vit}",
         r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
         r"& \multicolumn{2}{c}{$\varphi=0.5$} & \multicolumn{2}{c}{$\varphi=0.25$} \\",
         r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
         r"Surrogate & ind. & seq. & ind. & seq. \\", r"\midrule"]
    for spec, lab in SP:
        cells = []
        for frac in ("0.5", "0.25"):
            for pipe in ("independent", "sequential"):
                r = V.get((pipe, frac))
                v = r["runs"].get(spec, {}).get("top1") if r else None
                cells.append(f"{100 * v:.1f}" if v is not None else "--")
                if v is not None:
                    H[f"vit_{pipe[:3]}_{frac}_{spec}"] = v
        t.append(lab + " & " + " & ".join(cells) + r" \\")
    t += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write("tab_vit.tex", t)

json.dump(H, open(TEX / "headline_misc.json", "w"), indent=1, default=float)
print(json.dumps(H, indent=0, default=float)[:3000])
