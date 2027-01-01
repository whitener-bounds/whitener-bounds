"""Shared helpers: read the result summaries and format the numbers of the paper."""
from __future__ import annotations

import json
import math
import statistics as st
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
TEX = ROOT / "tex"

MODELS = {"gpt2": "GPT-2", "opt-1.3b": "OPT-1.3B", "llama2-7b": "Llama-2-7B", "llama3.1-8b": "Llama-3.1-8B",
          "mistral-7b": "Mistral-7B", "qwen2.5-7b": "Qwen2.5-7B", "vit-b16": "ViT-B/16"}
FIXED = ("identity", "diag", "asvd")                    # plain SVD, and the two diagonal whiteners
CALIBRATIONS = ("independent", "sequential")
FRACTIONS = ("0.5", "0.25")                             # of the full rank: GPT-2 and ViT-B/16
KEEP = ("0.8", "0.6")                                   # of the parameters: Llama-2-7B


@lru_cache(maxsize=None)
def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


# ------------------------------------------------------------------ single layers
def layerwise(model: str) -> dict:
    return load(f"layerwise/{model}.json")


def layers(model: str) -> list[dict]:
    """The 12 layers of a model."""
    return list(layerwise(model)["layers"].values())


def ratio(layer: dict, whitener: str, rank=None) -> float:
    """Relative error e(M~) / e(M*) of a whitener, at one eighth of full rank unless another rank is given."""
    return layer["whiteners"][whitener]["ratio"][str(rank or layer["ranks"][1])]


# ------------------------------------------------------------------ whole networks
def networks(model: str, calibration: str, level: str) -> list[dict]:
    """The compressed networks of one setting: three calibration sets for GPT-2, one for Llama-2-7B."""
    if model == "gpt2":
        return [load(f"networks/gpt2-{calibration}-frac{level}-seed{s}.json")["runs"] for s in (0, 1, 2)]
    return [load(f"networks/llama2-7b-{calibration}-keep{level}-seed0.json")["runs"]]


def perplexities(model: str, calibration: str, level: str, whitener: str, data: str = "ppl") -> list[float]:
    """One value per calibration set (data: ppl for WikiText-2, ppl_c4 for C4). Plain SVD and the reference
    do not depend on the calibration set and were run once."""
    return [run[whitener][data] for run in networks(model, calibration, level) if whitener in run]


def mean_excess(level: str, whitener: str) -> float:
    """Mean excess over the 24 compressed matrices of GPT-2, on the inputs of the original network."""
    return st.mean(st.mean(layer["ratio"] - 1 for layer in run[whitener]["layers"].values())
                   for run in networks("gpt2", "independent", level) if whitener in run)


def error_ratios(level: str) -> tuple[list[float], list[float]]:
    """Error of the diagonal whitener divided by that of plain SVD for the 24 matrices of GPT-2 (Figure 2): on
    the inputs of the compressed network and on those of the original network."""
    run = networks("gpt2", "independent", level)[0]
    plain, diagonal = run["identity"], run["diag@262144"]
    return ([diagonal["error"][k] / plain["error"][k] for k in plain["error"]],
            [diagonal["layers"][k]["ratio"] / plain["layers"][k]["ratio"] for k in plain["error"]])


def drift(level: str) -> list[float]:
    """Discrepancy between the second moments of the inputs of the 24 matrices of GPT-2, before and after the
    compression of the previous ones (Figure 3a)."""
    return [layer["drift"] for layer in networks("gpt2", "sequential", level)[0]["ref"]["layers"].values()]


def spearman(x: list[float], y: list[float]) -> float:
    def ranks(v):
        return [sum(b < a for b in v) + (sum(b == a for b in v) - 1) / 2 for a in v]
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    return sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / math.sqrt(
        sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


# ------------------------------------------------------------------ output
def number(x: float) -> str:
    """Three or four digits, in the style of the paper: 8.61, 27.0 and 232.5, 2556, 18,268."""
    if x >= 10000:
        return f"{x:,.0f}"
    return f"{x:.0f}" if x >= 1000 else f"{x:.1f}" if x >= 100 else f"{x:.2f}"


def write(name: str, text: str) -> None:
    TEX.mkdir(exist_ok=True)
    (TEX / name).write_text(text.rstrip("\n") + "\n")
    print("wrote", (TEX / name).relative_to(ROOT))
