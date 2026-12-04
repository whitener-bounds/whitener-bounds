# Executed inside make_numbers.py (shares D, X, put, num). Explicit macro names for the
# downstream, numerics, latency and ViT numbers quoted in the text.
SPEC = {"identity": "Ident", "diag@262144": "Diag", "asvd@262144": "Asvd", "sub@1024": "SubA", "sub@4096": "SubB",
        "sub@16384": "SubC", "sub@65536": "SubD", "sub@262144": "SubE", "sub@1024+r1e-2": "SubATwo",
        "sub@4096+r1e-4": "SubBFour", "sub@4096+r1e-2": "SubBTwo", "cv@4096": "CvB", "cert@4096": "CertB",
        "auto@4096": "AutoB", "cv@16384": "CvC", "ref": "Ref", "ref+r1e-4": "RefFour", "sub@1024!gels": "Gels",
        "sub@1024!pinv": "Pinv", "sub@16384+r1e-4": "SubCFour", "sub@16384+r1e-2": "SubCTwo",
        "sub@65536+r1e-4": "SubDFour", "cert@16384": "CertC", "sub@4096!gels": "GelsB"}
FR = {"0.5": "Half", "0.25": "Quarter"}
KP = {"0.8": "Eight", "0.6": "Six"}
PI = {"ind": "Ind", "seq": "Seq"}
for k, v in D.items():
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        continue
    parts = k.split("_")
    if k.startswith("gpt2_") and len(parts) >= 4 and parts[1] in PI and parts[2] in FR:
        spec = "_".join(parts[3:])
        if spec in SPEC:
            put(f"GT{PI[parts[1]]}{FR[parts[2]]}{SPEC[spec]}", num(v, 1))
    elif k.startswith("gpt2c4_") and len(parts) >= 4 and parts[1] in PI and parts[2] in FR:
        spec = "_".join(parts[3:])
        if spec in SPEC:
            put(f"GC{PI[parts[1]]}{FR[parts[2]]}{SPEC[spec]}", num(v, 1))
    elif k.startswith("llama2_") and len(parts) >= 5 and parts[1] in PI and parts[2] in KP:
        metric = parts[3] if parts[3] == "ppl" else "pplc"
        spec = "_".join(parts[5:]) if parts[3] == "ppl" and parts[4] == "c4" else "_".join(parts[4:])
        if parts[3] == "ppl" and parts[4] == "c4":
            metric = "C"
        else:
            metric = "W"
        if spec in SPEC:
            put(f"LL{metric}{PI[parts[1]]}{KP[parts[2]]}{SPEC[spec]}", num(v, 2))
for k, nm in (("gpt2_baseline_wt2", "GPTBaseW"), ("gpt2_baseline_c4", "GPTBaseC"), ("llama2_baseline_wt2", "LLBaseW"),
              ("llama2_baseline_c4", "LLBaseC")):
    if k in D:
        put(nm, f"{D[k]:.2f}")                    # as in the table captions
for k, nm in (("sens_alpha_min", "SensMin"), ("sens_alpha_max", "SensMax"),
              ("drift_max_0.5", "DriftMaxHalf"), ("drift_max_0.25", "DriftMaxQuarter"),
              ("drift_first_0.5", "DriftFirstHalf"), ("drift_first_0.25", "DriftFirstQuarter")):
    if k in D:
        put(nm, num(D[k], 2))
for pipe, pn in (("independent", "Ind"), ("sequential", "Seq")):
    for frac, fn_ in FR.items():
        for k, nm in ((f"gpt2_spearman_{pipe}_{frac}", f"Sp{pn}{fn_}"),
                      (f"sens_{pipe}_{frac}_rho_mean_final", f"SpMeanFinal{pn}{fn_}"),
                      (f"sens_{pipe}_{frac}_rho_weighted_final", f"SpWFinal{pn}{fn_}"),
                      (f"sens_{pipe}_{frac}_rho_mean_ppl", f"SpMeanPpl{pn}{fn_}"),
                      (f"sens_{pipe}_{frac}_rho_weighted_ppl", f"SpWPpl{pn}{fn_}")):
            if k in D and D[k] == D[k]:
                put(nm, num(D[k], 2))
for k, v in X.items():
    if k.startswith("lat_layer_") and isinstance(v, (int, float)):
        _, _, shp, n, keep = k.split("_")
        nm = {"4096x4096": "Sq", "4096x11008": "Up", "11008x4096": "Dn"}[shp]
        put(f"Lat{nm}{'One' if n == '1' else 'Many'}{KP.get(keep, 'Four')}", num(v, 2))
    if k.startswith("lat_model_") and isinstance(v, dict):
        keep = k.split("_")[-1]
        tag = {"1.0": "Full", "0.8": "Eight", "0.6": "Six", "0.4": "Four"}.get(keep, "X")
        put(f"LatPre{tag}", num(v["prefill_ms"], 1))
        put(f"LatDec{tag}", f"{v['decode_tok_s']:.1f}")
        if v.get("graph_tok_s") == v.get("graph_tok_s") and v.get("graph_tok_s") is not None:
            put(f"LatGraph{tag}", f"{v['graph_tok_s']:.1f}")
            full = X.get("lat_model_1.0", {}).get("graph_tok_s")
            if full and tag != "Full":
                put(f"LatGraphRatio{tag}", f"{v['graph_tok_s'] / full:.2f}")
if "vit_baseline" in X:
    put("VitBase", num(100 * X["vit_baseline"], 1))
for k, v in X.items():
    if k.startswith("vit_") and k != "vit_baseline" and isinstance(v, (int, float)):
        _, pipe, frac, spec = k.split("_", 3)
        sp = {"identity": "Ident", "diag@1024": "Diag", "asvd@1024": "Asvd", "sub@4": "SubA", "sub@16": "SubB",
              "sub@64": "SubC", "sub@256": "SubD", "sub@1024": "SubE", "sub@4+r1e-4": "SubAFour",
              "sub@4+r1e-2": "SubATwo", "sub@16+r1e-4": "SubBFour", "sub@16+r1e-2": "SubBTwo", "ref": "Ref",
              "ref+r1e-4": "RefFour"}.get(spec)
        if sp:
            put(f"VT{PI[pipe]}{FR[frac]}{sp}", num(100 * v, 1))
for k, nm in (("diag_live_ratio_late_max_0.25", "DiagLiveMaxQuarter"), ("diag_live_ratio_late_med_0.25", "DiagLiveMedQuarter"),
              ("diag_clean_ratio_max_0.25", "DiagCleanMaxQuarter"), ("diag_live_ratio_late_med_0.5", "DiagLiveMedHalf"),
              ("diag_clean_ratio_max_0.5", "DiagCleanMaxHalf")):
    if k in D:
        put(nm, num(D[k], 2))
# excess column of the GPT-2 table (independent, seed means) for the surrogates discussed in the text
import statistics as _st
for frac, fn_ in FR.items():
    for spec, sp in (("identity", "Ident"), ("diag@262144", "Diag"), ("asvd@262144", "Asvd"), ("sub@1024", "SubA"),
                     ("sub@4096", "SubB"), ("cv@4096", "CvB")):
        vals = []
        for seed in (0, 1, 2):
            fn = RES_DIR / "downstream" / f"gpt2-independent-frac{frac}-seed{seed}.json"
            if fn.exists():
                r = json.load(open(fn))["runs"].get(spec)
                if r:
                    ex = [math.sqrt(max(1 + x["excess"], 0)) - 1 for x in r["layers"].values() if "excess" in x]
                    if ex:
                        vals.append(sum(ex) / len(ex))
        if vals:
            put(f"GX{fn_}{sp}", num(_st.mean(vals), 3))
for k, nm in (("gpt2_rankpres_0.5", "RankPresHalf"), ("gpt2_rankpres_0.25", "RankPresQuarter"),
              ("llama2_rankpres_0.8", "RankPresEight"), ("llama2_rankpres_0.6", "RankPresSix")):
    if k in D:
        put(nm, num(D[k], 2))
for m_, nm in (("vit-b16", "Vit"),):
    for k, sfx in (("erank_min", "ErankMin"), ("erank_max", "ErankMax"), ("der_min", "DerMin"), ("der_max", "DerMax"),
                   ("nu_med", "NuMed")):
        v = L.get(f"{m_}_{k}")
        if v is not None:
            put(f"{nm}{sfx}", num(v, 1) if "erank" in k or "nu" in k else num(v, sig=2))
