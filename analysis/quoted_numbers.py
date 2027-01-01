"""The numbers that the text of the paper quotes, by section (tex/numbers.md)."""
from __future__ import annotations

import math
import statistics as st

from common import (CALIBRATIONS, FIXED, FRACTIONS, KEEP, MODELS, drift, error_ratios, layers, layerwise, load, mean_excess,
                    networks, perplexities, ratio, spearman, write)

ROWS: list[tuple[str, str, str]] = []


def quote(section: str, quantity: str, value: str) -> None:
    ROWS.append((section, quantity, value))


def span(values, form="{:.2f}") -> str:
    values = list(values)
    low, high = form.format(min(values)), form.format(max(values))
    return low if low == high else f"{low} to {high}"


def percent(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


# ------------------------------------------------------------------ Sections 4.1 and 6.1 to 6.4: single layers
def single_layers() -> None:
    every = [(m, layer) for m in MODELS for layer in layers(m)]
    one = layerwise("gpt2")["layers"]["b5.mlp_in"]
    quote("4.1", "largest over smallest eigenvalue of the second moment, GPT-2 layer of Table 4", f"{one['summary']['cond']:.2g}")
    inputs = [layer["summary"]["d"] for _, layer in every]
    quote("6.1", "profiled layers; their numbers of inputs", f"{len(every)}; {span(inputs, '{:,}')}")
    quote("6.2", "effective rank", span((layer["summary"]["erank"] for _, layer in every), "{:.3g}"))
    quote("6.2", "energy of the strongest direction over that of the average one",
          span((layer["summary"]["d"] / layer["summary"]["erank"] for _, layer in every), "{:,.0f}"))

    # Section 6.3
    eight = FIXED + tuple(f"sub{m}" for m in layerwise("gpt2")["m_levels"])
    error = {w: ratio(one, w, 96) for w in eight}
    quote("6.3", "error above the smallest possible one, Table 4: plain SVD, diagonal, ASVD, 2^14 and 2^18 tokens",
          ", ".join(percent(error[w] - 1, 1 if w.startswith("sub") else 0) for w in FIXED + ("sub16384", "sub262144")))
    same = sorted(eight, key=error.get) == sorted(eight, key=lambda w: one["whiteners"][w]["rho"])
    quote("6.3", "the bound ranks the eight whiteners of Table 4 like the error", "yes" if same else "no")
    cases = [(layer, w, int(r), x, e["rho"]) for _, layer in every for w, e in layer["whiteners"].items() if not w.startswith("ref")
             for r, x in e["ratio"].items()]
    finite = [c for c in cases if math.isfinite(c[4])]
    infinite = [c for c in cases if not math.isfinite(c[4])]
    quote("6.3", "combinations of layer, whitener and rank; with a finite and with an infinite bound",
          f"{len(cases)}; {len(finite)} and {len(infinite)}")
    quote("6.3", "combinations in which the bound holds", f"{sum(c[3] <= c[4] * (1 + 1e-7) for c in cases)}")
    for name, group in (("sample second moments", [c for c in finite if c[1] not in FIXED]), ("identity, diagonal, ASVD", [c for c in finite if c[1] in FIXED])):
        quote("6.3", f"median of the bound over the measured relative error, {name}", f"{st.median(c[4] / c[3] for c in group):.0f}")
    singular = [layer for _, layer in every if layer["summary"]["n_zero"]]
    others = [c for c in infinite if c[0] not in singular]
    small = [c for c in others if c[1] not in FIXED and int(c[1][3:]) <= c[0]["summary"]["d"]]
    quote("6.3", "layers whose reference second moment is singular", f"{len(singular)}")
    quote("6.3", "infinite bounds on the other layers; of these, sample second moments of no more tokens than inputs", f"{len(others)}; {len(small)}")

    # Section 6.4
    shown = ("gpt2", "opt-1.3b", "llama2-7b")
    curve = {m: [st.median(ratio(layer, f"sub{n}") - 1 for layer in layers(m)) for n in layerwise(m)["m_levels"]] for m in shown}
    for i, tokens in ((0, "2^10"), (-1, "2^18")):
        quote("6.4", f"median excess with {tokens} tokens, Figure 1(b)", span((100 * c[i] for c in curve.values()), "{:.1f}%"))
    quote("6.4", "factor by which it falls when the set grows fourfold", span(a / b for c in curve.values() for a, b in zip(c, c[1:])))
    quote("6.4", "consecutive tokens that reach the median error of one independent token, all layers and ranks",
          span((x for m in shown for x in token_ratios(m)), "{:.1f}"))
    for i, name in ((-1, "the largest calibration sets"), (2, "2^14 tokens or 64 images")):
        wins = [all(ratio(layer, f"sub{layerwise(m)['m_levels'][i]}", r) < ratio(layer, w, r) for w in FIXED)
                for m, layer in every for r in layer["ranks"]]
        quote("6.4", f"sample second moment better than identity, diagonal and ASVD, {name}", f"{sum(wins)} of {len(wins)}")
    sample = [c for c in cases if c[1].startswith("sub")]
    few = [c for c in sample if c[2] > int(c[1][3:])]
    worse = sum(c[3] > ratio(c[0], "identity", c[2]) for c in few)
    quote("6.4", "combinations with fewer tokens than the rank; median and largest relative error; worse than plain SVD",
          f"{len(few)}; {st.median(c[3] for c in few):.2f} and {max(c[3] for c in few):.0f}; {worse}")
    quote("6.4", "largest relative error with at least four times as many tokens as the rank",
          f"{max(c[3] for c in sample if 4 * c[2] <= int(c[1][3:])):.2f}")

    # Section 6.8: a reference of 16 times fewer tokens against the full one
    quote("6.8", "median excess of a reference with 16 times fewer tokens, by model",
          span((100 * st.median(ratio(layer, f"ref{layerwise(m)['ref_levels'][0]}") - 1 for layer in layers(m)) for m in MODELS), "{:.1f}%"))


def token_ratios(model: str) -> list[float]:
    """For m independent tokens: how many consecutive tokens reach the same median error, divided by m."""
    sizes = layerwise(model)["m_levels"]
    error = {k: [math.log(st.median(x - 1 for layer in layers(model) for x in layer["whiteners"][f"{k}{m}"]["ratio"].values()))
                 for m in sizes] for k in ("sub", "iid")}
    out = []
    for m, target in zip(sizes, error["iid"]):
        for a, b, high, low in zip(sizes, sizes[1:], error["sub"], error["sub"][1:]):
            if high >= target >= low:                    # linear interpolation in logarithms
                out.append(a * (b / a) ** ((high - target) / (high - low)) / m)
                break
    return out


# ------------------------------------------------------------------ Section 6.5: whole networks
TABLE = ("identity", "diag@262144", "asvd@262144", "sub@4096", "sub@16384", "sub@65536", "sub@262144")        # rows of Tables 5 and 6
NINE = TABLE + ("sub@1024", "ref")
SAMPLES = ("sub@4096", "sub@16384", "sub@65536", "sub@262144")
SETTINGS = [("gpt2", f) for f in FRACTIONS] + [("llama2-7b", k) for k in KEEP]


def whole_networks() -> None:
    def ppl(model, c, level, w, data="ppl"):
        return st.mean(perplexities(model, c, level, w, data))

    for model, name in (("gpt2", "GPT-2"), ("llama2-7b", "Llama-2-7B")):
        file = "gpt2-independent-frac0.5" if model == "gpt2" else "llama2-7b-independent-keep0.8"
        base = load(f"networks/{file}-seed0.json")["baseline"]
        quote("6.5", f"perplexity of the original {name} on WikiText-2 and C4", f"{base['wt2']:.2f} and {base['c4']:.2f}")
    for data, name in (("ppl", "WikiText-2"), ("ppl_c4", "C4")):
        for f in FRACTIONS:
            spread = [st.stdev(v) / st.mean(v) for c in CALIBRATIONS for w in TABLE if len(v := perplexities("gpt2", c, f, w, data)) > 1]
            quote("6.5", f"largest standard deviation over the calibration sets, GPT-2, {name}, fraction {f}", percent(max(spread), 1))
    wins = [max(ppl(m, c, x, w, d) for w in SAMPLES[1:]) < min(ppl(m, c, x, w, d) for w in TABLE[:3])
            for m, x in SETTINGS for c in CALIBRATIONS for d in ("ppl", "ppl_c4")]
    quote("6.5, 8", "columns of Tables 5 and 6 in which 2^14 tokens or more beat identity, diagonal and ASVD", f"{sum(wins)} of {len(wins)}")
    for data, name in (("ppl", "WikiText-2"), ("ppl_c4", "C4")):
        r = {(c, f): spearman([mean_excess(f, w) for w in NINE], [ppl("gpt2", c, f, w, data) for w in NINE]) for c in CALIBRATIONS for f in FRACTIONS}
        quote("6.5", f"rank correlation of mean excess and perplexity on {name}, nine whiteners on GPT-2",
              ", ".join(f"{v:.2f} ({c}, {f})" for (c, f), v in r.items()))
    quote("6.5", "mean excess at fraction 0.25: plain SVD, diagonal, ASVD", ", ".join(f"{mean_excess('0.25', w):.3f}" for w in TABLE[:3]))
    for f in reversed(FRACTIONS):
        compressed, original = error_ratios(f)
        late = compressed[12:]
        quote("6.5", f"diagonal over plain SVD, fraction {f}, compressed network, matrices 13 to 24: median, maximum, cases above one",
              f"{st.median(late):.2f}, {max(late):.2f}, {sum(x > 1 for x in late)} of 12")
        quote("6.5", f"diagonal over plain SVD, fraction {f}, original network: cases below one", f"{sum(x < 1 for x in original)} of 24")
    for f in FRACTIONS:
        d = drift(f)
        quote("6.5", f"largest activation drift, fraction {f}, and its matrix", f"{max(d):.{0 if max(d) >= 100 else 1}f}, matrix {d.index(max(d)) + 1}")
    lower = {w: [i for i, (a, b) in enumerate(zip(*(networks("gpt2", c, "0.25")[0][w]["hidden"] for c in ("sequential", "independent")))) if i and a < b]
             for w in ("sub@4096", "ref")}
    quote("6.5", "blocks after which sequential calibration lowers the error of the hidden states (2^12 tokens; reference)",
          "; ".join(f"{min(v)} to {max(v)}" for v in lower.values()))

    def gain(model, level, whiteners, data="ppl"):       # perplexity with independent over that with sequential calibration
        return [ppl(model, "independent", level, w, data) / ppl(model, "sequential", level, w, data) for w in whiteners]
    quote("6.5", "sequential calibration, GPT-2, WikiText-2, fraction 0.25: perplexity of the sample second moments divided by",
          span(gain("gpt2", "0.25", ("sub@1024",) + SAMPLES), "{:.1f}"))
    quote("6.5", "the same at fraction 0.5: lower by", span((100 * (1 - 1 / g) for g in gain("gpt2", "0.5", ("sub@1024",) + SAMPLES)), "{:.0f}%"))
    quote("6.5", "the same for Llama-2-7B, 60% of the parameters, diagonal and ASVD: divided by", span(gain("llama2-7b", "0.6", TABLE[1:3])))
    quote("6.5", "Llama-2-7B, WikiText-2, 2^14 tokens or more: largest difference between the two calibrations",
          percent(max(abs(g - 1) for k in KEEP for g in gain("llama2-7b", k, SAMPLES[1:])), 1))
    quote("6.5", "Llama-2-7B, C4, 60% of the parameters, 2^14 tokens or more: sequential calibration lower by",
          span((100 * (1 - 1 / g) for g in gain("llama2-7b", "0.6", SAMPLES[1:], "ppl_c4")), "{:.0f}%"))
    for data, name in (("ppl", "WikiText-2"), ("ppl_c4", "C4")):
        r = [spearman(*[[ppl(m, c, x, w, data) for w in (NINE if m == "gpt2" else TABLE)] for c in CALIBRATIONS]) for m, x in SETTINGS]
        quote("6.5", f"rank correlation of the perplexities of the two calibrations on {name}: GPT-2 0.5 and 0.25, Llama-2-7B 80% and 60%",
              ", ".join(f"{v:.2f}" for v in r))
    quote("6.5", "top-1 accuracy of the original ViT-B/16", percent(load("vision_transformer/independent-frac0.5.json")["baseline"], 1))


# ------------------------------------------------------------------ Sections 6.6 and 6.7
def computing_the_layer() -> None:
    runs = [e for m in ("gpt2", "llama2-7b") for layer in load(f"numerics/{m}.json")["layers"].values() for e in layer["whiteners"].values()]
    regular, singular = ([e for e in runs if e["singular"] is x] for x in (False, True))
    inverse = ("lu64", "gels64", "pinv64")               # LU solve, least squares, pseudo-inverse
    error = lambda e, method: e["methods"][method]["ratio"]
    quote("6.6", "largest deviation of the three methods from Eq. (4), invertible case", f"{max(e['methods'][k]['dev'] for e in regular for k in inverse):.2g}")
    quote("6.6", "largest ratio of the extreme eigenvalues in these cases", f"{max(e['cond'] for e in regular):.2g}")
    quote("6.6", "largest change of the relative error of Eq. (4) in single precision", f"{max(abs(error(e, 'proj32') - error(e, 'proj64')) for e in runs):.4f}")
    quote("6.6", "relative error of Eq. (4), singular case", span(error(e, "proj64") for e in singular))
    quote("6.6", "relative error of the LU and least-squares solves, singular case", span((error(e, k) for e in singular for k in inverse[:2]), "{:,.0f}"))
    quote("6.6", "largest error of the pseudo-inverse over that of Eq. (4)", f"{max(error(e, 'pinv64') / error(e, 'proj64') for e in singular):.2f}")
    first = networks("gpt2", "independent", "0.5")[0]
    quote("6.6", "perplexity of GPT-2 with 2^10 tokens, fraction 0.5, mean over the calibration sets", f"{st.mean(perplexities('gpt2', 'independent', '0.5', 'sub@1024')):.0f}")
    quote("6.6", "the same on the first set: Eq. (4), least squares, pseudo-inverse",
          f"{first['sub@1024']['ppl']:.0f}, {first['sub@1024!gels']['ppl']:.1e}, {first['sub@1024!pinv']['ppl']:.0f}")
    bad = [networks("llama2-7b", "independent", k)[0]["sub@4096!gels"]["ppl"] for k in KEEP]
    quote("6.6", "finite perplexities of Llama-2-7B with 4096 tokens and least squares", f"{sum(math.isfinite(x) for x in bad)} of {len(bad)}")


def inference_cost() -> None:
    prefill = {x["keep"]: x["prefill_ms"] for x in load("latency/prefill.json")["model"]}
    graph = {x["keep"]: x["graph_tok_s"] for x in load("latency/decoding.json")["model"]}
    quote("6.7", "prefill time at 100% and 40% of the parameters", f"{prefill[1.0]:.0f} and {prefill[0.4]:.0f} ms")
    quote("6.7", "decoding with CUDA graphs over the original model at 80%, 60% and 40%", ", ".join(f"{graph[k] / graph[1.0]:.2f}" for k in (0.8, 0.6, 0.4)))


if __name__ == "__main__":
    single_layers()
    whole_networks()
    computing_the_layer()
    inference_cost()
    order = sorted(ROWS, key=lambda r: [int(x) for x in r[0].split(",")[0].split(".")])         # stable within a section
    write("numbers.md", "\n".join(["# Numbers quoted in the text of the paper", "",
                                   "Generated by `analysis/quoted_numbers.py` from `results/`. The entries of the tables are in `tab_*.tex`.", "",
                                   "| Section | Quantity | Value |", "|---|---|---|"] + ["| %s | %s | %s |" % r for r in order]))
