"""Write tex/numbers.tex: one LaTeX macro per number quoted in the text, so that the
text and the tables cannot drift apart."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import GRID, MODELS, RES, TEX, layerwise  # noqa: E402
RES_DIR = RES


def load(name):
    fn = TEX / name
    return json.load(open(fn)) if fn.exists() else {}


L = load("headline_layerwise.json")
D = load("headline_downstream.json")
X = load("headline_misc.json")
out = {}


def num(x, nd=2, sig=None):
    """LaTeX-ready number."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return r"\textbf{??}"
    if isinstance(x, int) and not isinstance(x, bool):
        return f"{x:,d}".replace(",", "{,}")
    if isinstance(x, float) and not math.isfinite(x):
        return r"\infty"
    a = abs(x)
    if a >= 1e4:
        e = int(math.floor(math.log10(a)))
        return f"{x / 10 ** e:.1f}\\times10^{{{e}}}"
    if a >= 1000:
        s = f"{x:,.0f}".replace(",", "{,}")
        return s
    if sig is not None:
        return f"{x:.{sig}g}"
    if a >= 100:
        return f"{x:.0f}"
    if a >= 10:
        return f"{x:.1f}"
    return f"{x:.{nd}f}"


def put(name, value):
    out[name] = value


def g(d, k, default=None):
    return d.get(k, default)


# ---------------- layer-wise
put("NLayers", num(int(L.get("n_layers_all", 0))))
put("NTriples", num(L.get("n_triples")))
put("ErankMin", num(L.get("erank_min_all")))
put("ErankMax", num(L.get("erank_max_all"), 1))
put("DerMin", num(L.get("der_min_all"), sig=2))
put("DerMax", num(L.get("der_max_all")))
put("NuMed", num(L.get("nu_med_all"), 1))
put("NuLo", num(L.get("nu_q10_all"), 1))
put("NuHi", num(L.get("nu_q90_all"), 1))
put("NuMaxEight", num(L.get("nu_max_all")))
put("NuMaxAll", num(L.get("nu_max_allranks")))
_x = L.get("nu_max_allranks_rrel")
if _x:
    _e = int(math.floor(math.log10(_x)))
    put("NuMaxAllRrel", f"{_x / 10 ** _e:.1f}\\times10^{{{_e}}}")
put("AmpMin", num(L.get("amp_min_all")))
put("AmpMax", num(L.get("amp_max_all")))
for b, nm in (("rho", "Rho"), ("rho_out", "RhoW"), ("add", "Add"), ("interp", "Interp"), ("damped", "Damped")):
    put(f"Valid{nm}", num(L.get(f"valid_{b}")))
    put(f"Total{nm}", num(L.get(f"total_{b}")))
    for c, cn in (("fixed", "Fixed"), ("sample", "Sample"), ("damped", "Damp")):
        put(f"Tight{cn}{nm}", num(L.get(f"tight_{c}_{b}_med"), 1))
        put(f"Tight{cn}{nm}Q", num(L.get(f"tight_{c}_{b}_q90"), 1))
put("NRhoInf", num(L.get("n_rho_inf")))
put("NRhoWFinite", num(int(L.get("n_rhoout_finite_rho_inf", 0))))
_nf = int(L.get("n_floor_layers", 0))
put("NFloorLayers", ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][_nf]
    if _nf <= 10 else num(_nf))
for c, cn in (("fixed", "Fixed"), ("sample", "Sample"), ("damped", "Damp")):
    put(f"Dec{cn}Excess", num(L.get(f"dec_{c}_excess_med")))
    put(f"Dec{cn}Regret", num(L.get(f"dec_{c}_slack_med")))
    put(f"Dec{cn}Canc", num(L.get(f"dec_{c}_canc_med")))
    put(f"Dec{cn}Opnorm", num(L.get(f"dec_{c}_opnorm_med")))
for k, nm in (("zero", "Zero"), ("1e-4", "Four"), ("1e-2", "Two"), ("1", "One"), ("cv", "CV"), ("cert", "Cert"),
              ("bnd", "Bnd")):
    put(f"Ridge{nm}Med", num(L.get(f"ridge_{k}_med")))
    put(f"Ridge{nm}Max", num(L.get(f"ridge_{k}_max")))
    put(f"Ridge{nm}Q", num(L.get(f"ridge_{k}_q90")))
    put(f"Ridge{nm}MaxLM", num(L.get(f"ridge_{k}_max_lm")))
ci = [L.get(f"{m}_cont_over_iid") for m in MODELS if L.get(f"{m}_cont_over_iid") is not None
      and math.isfinite(L.get(f"{m}_cont_over_iid"))]
put("ContIidMin", num(min(ci) if ci else None, 1))
put("ContIidMax", num(max(ci) if ci else None, 1))
put("EquivMin", num(L.get("token_equiv_min"), 1))
put("EquivMax", num(L.get("token_equiv_max"), 1))
bi = [L[f"{m}_Bmean"] / L[f"{m}_dT"] for m in MODELS if f"{m}_Bmean" in L and L.get(f"{m}_dT")]
put("BOverIidMin", num(min(bi) if bi else None, sig=2))
put("BOverIidMax", num(max(bi) if bi else None, sig=2))
r16 = [L[f"{m}_ref16_ratio_med"] - 1 for m in MODELS if f"{m}_ref16_ratio_med" in L]
put("RefSixteenExcMin", num(100 * min(r16) if r16 else None, 1))
put("RefSixteenExcMax", num(100 * max(r16) if r16 else None, 1))
rr16 = [L[f"{m}_ref16_rho_med"] for m in MODELS if f"{m}_ref16_rho_med" in L]
put("RefSixteenRhoMin", num(min(rr16) if rr16 else None, 1))
put("RefSixteenRhoMax", num(max(rr16) if rr16 else None, 1))
for b, nm in (("lt1e-3", "A"), ("1e-3to1e-2", "B"), ("1e-2to1e-1", "C"), ("gt1e-1", "D")):
    put(f"Factor{nm}", num(L.get(f"factor_over_excess_{b}_med")))
NAMES = {"identity": "Ident", "diag": "Diag", "sub1024": "SubA", "sub4096": "SubB", "sub16384": "SubC",
         "sub262144": "SubE", "ref+r0.0001": "RefFour", "ref+r0.1": "RefOne", "iid4096": "IidB", "iid16384": "IidC"}
for k, nm in NAMES.items():
    for q_, qn in (("ratio", "Ratio"), ("rho", "Rho"), ("add", "Add"), ("interp", "Interp"), ("factor", "Factor"),
                   ("damped", "Dmp")):
        v = L.get(f"b5fc_{k}_{q_}")
        if v is not None:
            put(f"BF{nm}{qn}", num(v, 4) if q_ in ("ratio", "damped") else num(v, 3 if q_ == "factor" else 2))

# per-layer constants of GPT-2 B5/mlp-in, and the damping envelope
R = layerwise("gpt2")
if R:
    Lb = R["layers"]["b5.mlp_in"]
    r96 = Lb["summary"]["ranks"]["96"]
    put("BFChi", num(r96["chi_star"]))
    put("BFNu", num(r96["nu_star"]))
    put("BFNuHigh", num(Lb["summary"]["ranks"]["192"]["nu_star"]))
    put("BFErank", num(Lb["summary"]["erank"]))
    put("BFDlamTwo", num(Lb["summary"]["dlam"]["0.01"]))
    chi, er, nu = r96["chi_star"], Lb["summary"]["erank"], r96["nu_star"]
    put("BFOldReq", num(chi ** 2 * er / 0.1 ** 2))
    lam_ok = 0.1 / (4 * nu)
    put("BFLamOk", num(lam_ok, sig=2))
    dl = Lb["summary"]["dlam"]["0.01"]
    put("BFNewReq", num(dl / 0.1 ** 2))
    put("BFSubSixteenExc", num(100 * (Lb["surr"]["sub16384"]["ranks"]["96"]["ratio"] - 1), 1))
env_n = env_bad = 0
for m in MODELS:
    Rm = layerwise(m)
    if not Rm:
        continue
    mm = Rm["m_levels"][-1]
    for Ly in Rm["layers"].values():
        for rr in map(str, Ly["ranks"]):
            nu = Ly["summary"]["ranks"][rr]["nu_star"]
            e0 = Ly["surr"][f"sub{mm}"]["ranks"][rr]["excess"]
            for gg in GRID:
                k = f"sub{mm}+r{gg}"
                if k in Ly["surr"]:
                    env_n += 1
                    env_bad += int(Ly["surr"][k]["ranks"][rr]["excess"] - e0 > float(gg) * nu)
put("EnvN", num(env_n))
# leverage tails and the i.i.d.-like floor (distribution shift between the two halves of the corpus)
levmed, levall, floor = [], [], []
import statistics as _st
for m in MODELS:
    Rm = layerwise(m)
    if not Rm:
        continue
    vals = [Ly["stats"]["0.01"]["lev_max"] / Ly["stats"]["0.01"]["dlam"] for Ly in Rm["layers"].values()
            if Ly.get("stats", {}).get("0.01")]
    if vals:
        levmed.append(_st.median(vals))
        levall.extend(vals)
    mm = Rm["m_levels"][-1]
    floor.extend(Ly["surr"][f"iid{mm}"]["gamma_rel"] for Ly in Rm["layers"].values() if f"iid{mm}" in Ly["surr"])
put("LevMedMin", num(min(levmed), 1))
put("LevMedMax", num(max(levmed), 1))
put("LevMaxAll", num(max(levall)))
# median effective dimension relative to the width, per model, at three ridges
for g_, nm_ in (("0.01", "Two"), ("0.1", "One"), ("1", "Zero")):
    meds = []
    for m in MODELS:
        Rm = layerwise(m)
        if Rm:
            v = [Ly["summary"]["dlam"][g_] / Ly["summary"]["d"] for Ly in Rm["layers"].values()
                 if isinstance(Ly["summary"].get("dlam"), dict) and g_ in Ly["summary"]["dlam"]]
            if v:
                meds.append(_st.median(v))
    if meds:
        put(f"DlamD{nm_}Min", f"{min(meds):.2f}")
        put(f"DlamD{nm_}Max", f"{max(meds):.2f}")
put("IidFloor", num(100 * _st.median(floor), 1))
put("EnvBad", num(env_bad))

# ---------------- downstream and misc (filled when available)
# explicit downstream/misc macros are added in numbers_downstream() below
exec(open(Path(__file__).with_name("numbers_downstream_part.py")).read()) if Path(__file__).with_name(
    "numbers_downstream_part.py").exists() else None

lines = ["% Generated by exp2/analysis/numbers.py -- do not edit by hand."]
for k, v in out.items():
    lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
(TEX / "numbers.tex").write_text("\n".join(lines) + "\n")
print(f"wrote {len(out)} macros to {TEX / 'numbers.tex'}")
for k, v in out.items():
    print(f"  \\{k} = {v}")
