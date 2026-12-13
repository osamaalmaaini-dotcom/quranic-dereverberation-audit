"""Phase 2: RT60 at zero noise, equivalence/non-superiority vs the oracle, tail-energy dose-response."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.environ.get("AUDIT_RESULTS", os.path.join(REPO, "results", "audit_v2_results.json"))
ANAL = os.environ.get("ANALYSIS_RESULTS", os.path.join(REPO, "results", "analysis_v3.json"))
ARCHIVE = os.path.join(REPO, "data", "analysis_v3.json")   # predictions recorded before the analyses were run
import json, datetime, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings("ignore")

S = json.load(open(AUDIT, encoding="utf-8"))
L = json.load(open(ANAL, encoding="utf-8")) if os.path.exists(ANAL) else {}
L.setdefault("phase2_reverberation", {"predictions": json.load(open(ARCHIVE, encoding="utf-8"))["phase2_reverberation"]["predictions"]})
p8 = S["phase8"]["results"]
pipe = pd.DataFrame(p8["pipeline_regen"]["per_recording_table"])
orac = pd.DataFrame(p8["oracle"]["per_recording_table"])
late = {float(k): v["late_energy_fraction"] for k, v in p8["rir_info"].items()}
SESOI = 0.25 * 0.18228  # 25% of the oracle slope from the full mixed model (Phase 8)
out = {"sesoi_per_s": SESOI}

# 1) gain = 0 only
g0 = {}
for name, df in (("pipeline", pipe), ("oracle", orac)):
    d = df[df.gain == 0.0].copy()
    lv = {}
    for rt, grp in d.groupby("rt60"):
        m, se = grp.acc.mean(), grp.acc.sem()
        h = stats.t.ppf(0.975, len(grp) - 1) * se
        lv[str(rt)] = dict(mean=float(m), ci=[float(m - h), float(m + h)], n=int(len(grp)))
    mm = smf.mixedlm("acc ~ rt60", d, groups=d["source"]).fit(reml=True)
    ci = mm.conf_int()
    g0[name] = dict(levels=lv, slope=float(mm.params["rt60"]), slope_ci=[float(ci.loc["rt60", 0]), float(ci.loc["rt60", 1])],
                    p=float(mm.pvalues["rt60"]))
out["gain0"] = g0

# 2) equivalence / non-superiority on the full design (mixed model, base random intercept)
def mm_slope(df):
    d = df.assign(rt60_c=df.rt60 - df.rt60.mean(), gain_c=df.gain - df.gain.mean())
    m = smf.mixedlm("acc ~ rt60_c * gain_c", d, groups=d["base"]).fit(reml=True)
    return float(m.params["rt60_c"]), float(m.bse["rt60_c"])
b_p, se_p = mm_slope(pipe)
b_o, se_o = mm_slope(orac)
z90, z95 = stats.norm.ppf(0.95), stats.norm.ppf(0.975)
tost_lower_p = float(1 - stats.norm.cdf((b_p + SESOI) / se_p))   # H0: slope <= -SESOI
tost_upper_p = float(stats.norm.cdf((b_p - SESOI) / se_p))       # H0: slope >= +SESOI
out["equivalence"] = dict(
    pipeline_slope=b_p, pipeline_se=se_p, ci90=[b_p - z90 * se_p, b_p + z90 * se_p], ci95=[b_p - z95 * se_p, b_p + z95 * se_p],
    oracle_slope=b_o, oracle_se=se_o,
    tost_two_sided=dict(p_lower=tost_lower_p, p_upper=tost_upper_p, p=max(tost_lower_p, tost_upper_p),
                        equivalent=bool(max(tost_lower_p, tost_upper_p) < 0.05)),
    non_superiority=dict(p=tost_upper_p, passed=bool(tost_upper_p < 0.05)),
    upper95_as_fraction_of_oracle=float((b_p + z95 * se_p) / b_o))

# bootstrap over bases (stratified by RT60 level), pipeline and oracle resampled jointly
rng = np.random.default_rng(2024)
bases = sorted(pipe.base.unique())
by_rt = {rt: [b for b in bases if float(b.split("_")[0]) == rt] for rt in sorted(pipe.rt60.unique())}
P = {b: g for b, g in pipe.groupby("base")}
O = {b: g for b, g in orac.groupby("base")}
def ols_slope(df):
    x = np.c_[np.ones(len(df)), df.rt60 - df.rt60.mean(), df.gain - df.gain.mean(),
              (df.rt60 - df.rt60.mean()) * (df.gain - df.gain.mean())]
    return np.linalg.lstsq(x, df.acc.values, rcond=None)[0][1]
ratios, ub = [], []
for _ in range(10000):
    pick = [b for rt, bl in by_rt.items() for b in rng.choice(bl, size=len(bl), replace=True)]
    dp = pd.concat([P[b] for b in pick]); do = pd.concat([O[b] for b in pick])
    ratios.append(ols_slope(dp) / ols_slope(do))
ratios = np.array(ratios)
out["bootstrap_ratio"] = dict(n=10000, median=float(np.median(ratios)), ci95=[float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))],
                              ci_one_sided_upper95=float(np.percentile(ratios, 95)))

# 3) dose-response against late-tail energy fraction
dr = {}
for name, df in (("pipeline", pipe), ("oracle", orac)):
    d = df.assign(late=df.rt60.map(late))
    d = d.assign(late_c=d.late - d.late.mean(), gain_c=d.gain - d.gain.mean())
    m = smf.mixedlm("acc ~ late_c * gain_c", d, groups=d["base"]).fit(reml=True)
    ci = m.conf_int()
    dr[name] = dict(slope_per_unit_late_fraction=float(m.params["late_c"]),
                    ci=[float(ci.loc["late_c", 0]), float(ci.loc["late_c", 1])], p=float(m.pvalues["late_c"]),
                    by_level={str(late[rt]): float(g.acc.mean()) for rt, g in d.groupby("rt60")})
out["late_fraction_dose_response"] = dr
out["late_fraction_by_rt60"] = {str(k): v for k, v in late.items()}
out["computed_at"] = datetime.datetime.now().isoformat()
L["phase2_reverberation"]["results"] = out
json.dump(L, open(ANAL, "w", encoding="utf-8"), indent=2)

print("SESOI =", round(SESOI, 4))
for n in ("pipeline", "oracle"):
    r = g0[n]; print(f"gain=0 {n:8s} slope {r['slope']:+.3f} [{r['slope_ci'][0]:+.3f},{r['slope_ci'][1]:+.3f}] p={r['p']:.2g}  levels",
                     {k: round(v['mean'], 3) for k, v in r['levels'].items()})
e = out["equivalence"]
print(f"pipeline slope {e['pipeline_slope']:+.4f} SE {e['pipeline_se']:.4f} 90%CI [{e['ci90'][0]:+.4f},{e['ci90'][1]:+.4f}] | oracle {e['oracle_slope']:+.4f}")
print("TOST two-sided:", e["tost_two_sided"], "| non-superiority:", e["non_superiority"], "| upper95/oracle =", round(e["upper95_as_fraction_of_oracle"], 3))
print("bootstrap ratio:", {k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in out["bootstrap_ratio"].items()})
for n in ("pipeline", "oracle"):
    r = dr[n]; print(f"late-fraction slope {n:8s} {r['slope_per_unit_late_fraction']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p={r['p']:.2g}")
