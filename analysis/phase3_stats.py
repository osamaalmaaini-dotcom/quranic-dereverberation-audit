"""Phase 3: recording-level bootstrap CIs, bootstrap CIs for correlations, cross-corpus model, Holm correction."""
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
L.setdefault("phase3_statistics", {"predictions": json.load(open(ARCHIVE, encoding="utf-8"))["phase3_statistics"]["predictions"]})
L3 = L["phase2_reverberation"]["results"]
rng = np.random.default_rng(12345)
B = 10000

def per_rec(r):
    n = len(r["per_recording_by_seed"])
    return np.array([r["per_recording_by_seed"][str(i)] for i in range(n)])  # (n_rec, n_seeds)

def boot_mean(v):
    idx = rng.integers(0, len(v), size=(B, len(v)))
    bm = v[idx].mean(axis=1)
    return [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))]

p4, p5, p7 = S["phase4"]["results"], S["phase5"]["results"], S["phase7"]["results"]
conds = {
    "primary|full_pipeline": p4["full_pipeline|per_window_converged"],
    "primary|stage1_only": p4["stage1_only|per_window_converged"],
    "primary|stage2_only": p4["stage2_only|per_window_converged"],
    "primary|stage3_only": p4["stage3_only|per_window_converged"],
    "primary|stage4_only": p4["stage4_only|per_window_converged"],
    "primary|stages_1_3_4": p4["stages_1_3_4|per_window_converged"],
    "set_a|full_pipeline": p5["set_a|full_pipeline"],
    "set_b|full_pipeline": p5["set_b|full_pipeline"],
    "primary|wiener": p5["primary|wiener"],
    "primary|boll": p5["primary|boll"],
    "primary|wpe_10_taps": p7["cnn_primary|wpe_fixed_t10"],
    "primary|wpe_100_taps": p7["cnn_primary|wpe_fixed_t100"],
}
acc_ci = {}
for k, r in conds.items():
    A = per_rec(r); v = A.mean(axis=1)
    acc_ci[k] = dict(seed_mean=r["mean"], seed_ci95=r["ci95"], per_recording_mean=float(v.mean()),
                     recording_bootstrap_ci95=boot_mean(v), n_recordings=int(len(v)))

# correlations with bootstrap over recordings
p6 = S["phase6"]["results"]
corr = {}
for name, key in (("primary", "primary|full_pipeline"), ("set_a", "set_a|full_pipeline"), ("set_b", "set_b|full_pipeline")):
    A = per_rec(conds[key]); rows = pd.DataFrame(p6[name]["per_recording"])
    assert np.allclose(rows.acc_seed_avg.values, A.mean(axis=1))
    res = {}
    for var in ("noise_floor_db", "subtraction_magnitude"):
        x = rows[var].values
        idx = rng.integers(0, len(x), size=(B, len(x)))
        def r_avg(ii): return stats.pearsonr(x[ii], A[ii].mean(axis=1))[0]
        def r_mos(ii): return np.mean([stats.pearsonr(x[ii], A[ii, s])[0] for s in range(A.shape[1])])
        ra = np.array([r_avg(ii) for ii in idx])
        rm = np.array([r_mos(ii) for ii in idx[:2000]])       # 2,000 resamples for the 10-correlation mean
        res[var] = dict(r_seed_averaged=float(r_avg(np.arange(len(x)))), boot_ci95_seed_averaged=[float(np.percentile(ra, 2.5)), float(np.percentile(ra, 97.5))],
                        r_mean_of_seeds=float(r_mos(np.arange(len(x)))), boot_ci95_mean_of_seeds=[float(np.percentile(rm, 2.5)), float(np.percentile(rm, 97.5))],
                        p_seed_averaged=float(stats.pearsonr(x, A.mean(axis=1))[1]))
    corr[name] = res

# cross-corpus models
pooled = pd.concat([pd.DataFrame(p6[n]["per_recording"]).assign(corpus=n) for n in ("primary", "set_a", "set_b")])
m_common = smf.ols("acc_seed_avg ~ noise_floor_db + C(corpus)", data=pooled).fit()
m_inter = smf.ols("acc_seed_avg ~ noise_floor_db * C(corpus)", data=pooled).fit()
from statsmodels.stats.anova import anova_lm
cmp = anova_lm(m_common, m_inter)
long = []
for name, key in (("primary", "primary|full_pipeline"), ("set_a", "set_a|full_pipeline"), ("set_b", "set_b|full_pipeline")):
    A = per_rec(conds[key]); rows = pd.DataFrame(p6[name]["per_recording"])
    for i in range(A.shape[0]):
        for s in range(A.shape[1]):
            long.append(dict(acc=A[i, s], nf=rows.noise_floor_db.values[i], corpus=name, seed=s, rec=f"{name}_{i}"))
long = pd.DataFrame(long)
mm = smf.mixedlm("acc ~ nf + C(corpus) + C(seed)", long, groups=long["rec"]).fit(reml=True)
ci = mm.conf_int()
per_corpus_slopes = {n: dict(slope=float(smf.ols("acc_seed_avg ~ noise_floor_db", data=pooled[pooled.corpus == n]).fit().params["noise_floor_db"]),
                             ci=[float(x) for x in smf.ols("acc_seed_avg ~ noise_floor_db", data=pooled[pooled.corpus == n]).fit().conf_int().loc["noise_floor_db"]])
                     for n in ("primary", "set_a", "set_b")}
cross = dict(
    ols_common_slope=dict(est=float(m_common.params["noise_floor_db"]), ci=[float(x) for x in m_common.conf_int().loc["noise_floor_db"]],
                          p=float(m_common.pvalues["noise_floor_db"])),
    interaction_test=dict(F=float(cmp["F"].iloc[1]), p=float(cmp["Pr(>F)"].iloc[1])),
    per_corpus_slopes=per_corpus_slopes,
    mixed_seed_level=dict(est=float(mm.params["nf"]), ci=[float(ci.loc["nf", 0]), float(ci.loc["nf", 1])], p=float(mm.pvalues["nf"]),
                          recording_variance=float(mm.cov_re.iloc[0, 0]), residual_variance=float(mm.scale)),
    units="accuracy (0-1) per dB of noise floor")

# Holm over confirmatory (rejection) claims
def one_sample(r): return float(stats.ttest_1samp(r["per_seed"], 0.5, alternative="greater").pvalue)
a4 = p4["ablation_stats_per_window"]
p8 = S["phase8"]["results"]
tests = {
    "primary full pipeline > chance (seeds)": one_sample(p4["full_pipeline|per_window_converged"]),
    "Set A > chance (seeds)": one_sample(p5["set_a|full_pipeline"]),
    "Set B > chance (seeds)": one_sample(p5["set_b|full_pipeline"]),
    "Stage 2 removal lowers accuracy (paired t)": a4["p"],
    "Stage 2 alone > chance (seeds)": one_sample(p4["stage2_only|per_window_converged"]),
    "Stage 3 alone > chance (seeds)": one_sample(p4["stage3_only|per_window_converged"]),
    "noise floor r, primary": corr["primary"]["noise_floor_db"]["p_seed_averaged"],
    "noise floor r, Set A": corr["set_a"]["noise_floor_db"]["p_seed_averaged"],
    "noise floor r, Set B": corr["set_b"]["noise_floor_db"]["p_seed_averaged"],
    "subtraction r, primary": corr["primary"]["subtraction_magnitude"]["p_seed_averaged"],
    "subtraction r, Set A": corr["set_a"]["subtraction_magnitude"]["p_seed_averaged"],
    "subtraction r, Set B": corr["set_b"]["subtraction_magnitude"]["p_seed_averaged"],
    "synthetic: noise gain raises pipeline accuracy (mixed)": p8["pipeline_regen"]["stats"]["mixed_effects"]["coefficients"]["gain_c"]["p"],
    "synthetic: oracle rises with RT60 (mixed)": p8["oracle"]["stats"]["mixed_effects"]["coefficients"]["rt60_c"]["p"],
    "synthetic: pipeline RT60 slope < 25% of oracle (non-superiority)": L3["equivalence"]["non_superiority"]["p"],
    "cross-corpus common noise-floor slope > 0": cross["ols_common_slope"]["p"],
}
names = sorted(tests, key=lambda k: tests[k]); m = len(names)
holm, running = {}, 0.0
for i, k in enumerate(names):
    adj = min(1.0, (m - i) * tests[k]); running = max(running, adj); holm[k] = dict(p=tests[k], p_holm=running, reject=bool(running < 0.05))
nulls = {"pipeline RT60 slope (mixed, two-sided)": p8["pipeline_regen"]["stats"]["mixed_effects"]["coefficients"]["rt60_c"]["p"],
         "beta 0.001 vs 0.1 (paired over seeds)": float(stats.ttest_rel(S["phase9"]["results"]["beta|0.001"]["per_seed"], S["phase9"]["results"]["beta|0.1"]["per_seed"]).pvalue)}

L["phase3_statistics"]["results"] = dict(accuracy_ci=acc_ci, correlations=corr, cross_corpus=cross, holm=holm,
                                         claims_of_no_effect_not_in_holm=nulls, computed_at=datetime.datetime.now().isoformat())
json.dump(L, open(ANAL, "w", encoding="utf-8"), indent=2)

print("=== accuracy: seed CI vs recording bootstrap CI ===")
for k, v in acc_ci.items():
    print(f"{k:24s} seed {100*v['seed_mean']:.1f} [{100*v['seed_ci95'][0]:.1f},{100*v['seed_ci95'][1]:.1f}] | per-rec mean {100*v['per_recording_mean']:.1f} boot [{100*v['recording_bootstrap_ci95'][0]:.1f},{100*v['recording_bootstrap_ci95'][1]:.1f}] n={v['n_recordings']}")
print("=== correlations (bootstrap over recordings) ===")
for n, r in corr.items():
    for var, v in r.items():
        print(f"{n:8s} {var:22s} seed-avg r {v['r_seed_averaged']:.3f} [{v['boot_ci95_seed_averaged'][0]:.3f},{v['boot_ci95_seed_averaged'][1]:.3f}] | mean-of-seeds {v['r_mean_of_seeds']:.3f} [{v['boot_ci95_mean_of_seeds'][0]:.3f},{v['boot_ci95_mean_of_seeds'][1]:.3f}]")
print("=== cross-corpus ===")
print(json.dumps(cross, indent=1))
print("=== Holm ===")
for k in names: print(f"{holm[k]['p']:.2e} -> {holm[k]['p_holm']:.2e} {'reject' if holm[k]['reject'] else 'KEEP H0'}  {k}")
print("no-effect claims:", nulls)
