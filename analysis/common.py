"""Shared helpers for turning results/*.json into tables and figures."""
from __future__ import annotations

import glob
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TEX = ROOT / "tex"
TEX.mkdir(exist_ok=True)

MODELS = ["gpt2", "opt-1.3b", "llama2-7b", "llama3.1-8b", "mistral-7b", "qwen2.5-7b", "vit-b16"]
PRETTY = {"gpt2": "GPT-2", "opt-1.3b": "OPT-1.3B", "llama2-7b": "Llama-2-7B",
          "llama3.1-8b": "Llama-3.1-8B", "mistral-7b": "Mistral-7B", "qwen2.5-7b": "Qwen2.5-7B",
          "vit-b16": "ViT-B/16"}
FAMILY = {"gpt2": "GPT-2", "opt-1.3b": "OPT", "llama2-7b": "Llama", "llama3.1-8b": "Llama",
          "mistral-7b": "Mistral", "qwen2.5-7b": "Qwen", "vit-b16": "ViT"}
GRID = ["1e-06", "0.0001", "0.001", "0.01", "0.1", "1"]


def layerwise(model, seed=0):
    for fn in [RES / "layerwise" / f"{model}-seed{seed}-iid.json", RES / "layerwise" / f"{model}-seed{seed}.json"]:
        if fn.exists():
            return json.load(open(fn))
    return None


def med(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return st.median(v) if v else float("nan")


def q(v, p):
    v = sorted(x for x in v if x is not None and math.isfinite(x))
    if not v:
        return float("nan")
    k = min(len(v) - 1, max(0, int(round(p * (len(v) - 1)))))
    return v[k]


def surr_class(name):
    if name in ("identity", "diag", "asvd"):
        return "fixed"
    if "+r" in name:
        return "damped"
    return "sample"


def short_layer(model, key):
    b, g = key.split(".")
    g = {"attn_in": "attn-in", "attn_out": "attn-out", "mlp_in": "mlp-in", "mlp_out": "mlp-out"}[g]
    return f"B{b[1:]}/{g}"


def sci(x, digits=2):
    """Compact LaTeX number: 3.95, 10.7, 397, 1.6x10^4."""
    if x is None or not math.isfinite(x):
        return r"$\infty$"
    a = abs(x)
    if a < 10:
        return f"{x:.2f}"
    if a < 100:
        return f"{x:.1f}"
    if a < 1e4:
        return f"{x:.0f}"
    e = int(math.floor(math.log10(a)))
    return f"${x / 10 ** e:.1f}\\times10^{{{e}}}$"


def fmt(x, nd=3):
    if x is None:
        return "--"
    if not math.isfinite(x):
        return r"$\infty$"
    return f"{x:.{nd}f}"


def write(name, lines):
    (TEX / name).write_text("\n".join(lines) + "\n")
    print("wrote", TEX / name)
