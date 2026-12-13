"""Phase 1 (padding robustness), computed from the audit results file; appends to the analysis file."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.environ.get("AUDIT_RESULTS", os.path.join(REPO, "results", "audit_v2_results.json"))
ANAL = os.environ.get("ANALYSIS_RESULTS", os.path.join(REPO, "results", "analysis_v3.json"))
ARCHIVE = os.path.join(REPO, "data", "analysis_v3.json")   # predictions recorded before the analyses were run
import json, re, datetime
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy import stats

S = json.load(open(AUDIT, encoding="utf-8"))
L = json.load(open(ANAL, encoding="utf-8")) if os.path.exists(ANAL) else {}
L.setdefault("phase1_padding", {"predictions": json.load(open(ARCHIVE, encoding="utf-8"))["phase1_padding"]["predictions"]})
wc = S["q1_v3"]["stage4_in_context"]["results"]["window_counts"]
pad = {k: [r["file"] for r in v if r["padded"]] for k, v in wc.items()}
syn_src = S["q1_v3"]["suppdata"]["synthetic_sources"]

# which synthetic speech sources are shorter than 4 s (the corpus is 8 sources x 25 conditions)
short_src = sorted(r["source"] for r in syn_src if r["short"])
per_src = {s: 25 for s in short_src}          # every condition of a short source is padded

def fit(df):
    a = sm.stats.anova_lm(smf.ols("acc ~ C(rt60) * C(gain)", data=df).fit(), typ=2)
    res = a.loc["Residual", "sum_sq"]
    anova = {k: dict(F=float(r["F"]), p=float(r["PR(>F)"]), eta2p=float(r["sum_sq"] / (r["sum_sq"] + res)))
             for k, r in a.iterrows() if k != "Residual"}
    d = df.assign(rt60_c=df.rt60 - df.rt60.mean(), gain_c=df.gain - df.gain.mean())
    m = smf.mixedlm("acc ~ rt60_c * gain_c", d, groups=d["base"]).fit(reml=True)
    ci = m.conf_int()
    mm = {k: dict(est=float(m.params[k]), ci=[float(ci.loc[k, 0]), float(ci.loc[k, 1])], p=float(m.pvalues[k]))
          for k in ("rt60_c", "gain_c", "rt60_c:gain_c")}
    return dict(n=len(df), n_sources=int(df.source.nunique()), anova=anova, mixed=mm)

syn = {}
for name in ("pipeline_regen", "oracle"):
    df = pd.DataFrame(S["phase8"]["results"][name]["per_recording_table"])
    syn[name] = {"all": fit(df), "unpadded_only": fit(df[~df.source.isin(short_src)])}

# AQQD without padded recordings
aq = {}
for name in ("set_a", "set_b"):
    rows = pd.DataFrame(S["phase6"]["results"][name]["per_recording"])
    r5 = S["phase5"]["results"][f"{name}|full_pipeline"]
    acc = np.array([r5["per_recording_by_seed"][str(i)] for i in range(len(r5["recordings"]))])
    assert list(rows.file) == r5["recordings"]
    keep = ~rows.file.isin(pad[name]).values
    out = {}
    for lab, m in (("all", np.ones(len(rows), bool)), ("unpadded_only", keep)):
        nf = rows.noise_floor_db.values[m]
        per_seed = [stats.pearsonr(nf, acc[m, s])[0] for s in range(acc.shape[1])]
        out[lab] = dict(n=int(m.sum()), mean_per_recording_acc=float(acc[m].mean()),
                        r_seed_averaged=float(stats.pearsonr(nf, acc[m].mean(1))[0]),
                        r_mean_of_seeds=float(np.mean(per_seed)))
    aq[name] = out

L["phase1_padding"]["results"] = dict(
    padding_order="pipeline applied to the unpadded recording; padding after processing, identical for both arms; "
                  "noise floor and subtraction magnitude on unpadded audio",
    synthetic_short_sources=short_src, synthetic_padded_per_source=per_src, synthetic=syn, aqqd=aq,
    computed_at=datetime.datetime.now().isoformat())
json.dump(L, open(ANAL, "w", encoding="utf-8"), indent=2)

print("short synthetic sources:", short_src, per_src)
for name in ("pipeline_regen", "oracle"):
    for sub in ("all", "unpadded_only"):
        r = syn[name][sub]; mm = r["mixed"]
        print(f"{name:15s} {sub:14s} n={r['n']:3d} src={r['n_sources']} | RT60 {mm['rt60_c']['est']:+.3f} "
              f"[{mm['rt60_c']['ci'][0]:+.3f},{mm['rt60_c']['ci'][1]:+.3f}] p={mm['rt60_c']['p']:.2g} | gain "
              f"{mm['gain_c']['est']:+.3f} [{mm['gain_c']['ci'][0]:+.3f},{mm['gain_c']['ci'][1]:+.3f}] p={mm['gain_c']['p']:.2g} | "
              f"ANOVA RT60 F={r['anova']['C(rt60)']['F']:.2f} p={r['anova']['C(rt60)']['p']:.2g}, gain F={r['anova']['C(gain)']['F']:.2f} p={r['anova']['C(gain)']['p']:.2g}")
for name in ("set_a", "set_b"):
    for sub in ("all", "unpadded_only"):
        r = aq[name][sub]
        print(f"{name} {sub:14s} n={r['n']:3d} acc={100*r['mean_per_recording_acc']:.1f}% r_seedavg={r['r_seed_averaged']:.3f} r_mean_of_seeds={r['r_mean_of_seeds']:.3f}")
