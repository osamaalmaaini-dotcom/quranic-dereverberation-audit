"""Phase 3 item 2 (deferred): binomial model of per-window correctness ~ noise floor,
recording and seed random intercepts, corpus fixed. Uses per-recording accuracy per seed
(audit_v2 phases 4/5) x window counts (q1_v3.stage4_in_context) -> exact successes/trials."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.environ.get("AUDIT_RESULTS", os.path.join(REPO, "results", "audit_v2_results.json"))
ANAL = os.environ.get("ANALYSIS_RESULTS", os.path.join(REPO, "results", "analysis_v3.json"))
import json, numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
d = json.load(open(AUDIT, encoding='utf-8'))
wc = d['q1_v3']['stage4_in_context']['results']['window_counts']
src = {'primary': d['phase4']['results']['full_pipeline|per_window_converged'],
       'set_a': d['phase5']['results']['set_a|full_pipeline'], 'set_b': d['phase5']['results']['set_b|full_pipeline']}
nf = {(k, r['file']): r['noise_floor_db'] for k, v in d['phase6']['results'].items() if isinstance(v, dict) and 'per_recording' in v for r in v['per_recording']}
rows = []
for c, r in src.items():
    cnt = {x['file']: x['n_windows'] for x in wc[c]}
    for i, f in enumerate(r['recordings']):
        n = 2 * cnt[f]
        for s, a in zip(r['seeds'], r['per_recording_by_seed'][str(i)]):
            k = a * n
            assert abs(k - round(k)) < 1e-6, (c, f, a, n)
            rows.append(dict(corpus=c, rec=f'{c}/{f}', seed=s, nf=nf[(c, f)], k=int(round(k)), n=n))
df = pd.DataFrame(rows); df['nf_c'] = df.nf - df.nf.mean()
out = dict(n_rows=len(df), n_trials=int(df.n.sum()))
# (a) binomial GLM, cluster-robust SE by recording
g = smf.glm('k + I(n - k) ~ nf_c + C(corpus)', data=df, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(df.rec)[0]})
ci = g.conf_int().loc['nf_c']
out['glm_cluster_robust'] = dict(logit_slope_per_dB=float(g.params['nf_c']), ci95=[float(ci[0]), float(ci[1])], p=float(g.pvalues['nf_c']),
                                 odds_ratio_per_10dB=float(np.exp(10 * g.params['nf_c'])),
                                 or10_ci95=[float(np.exp(10 * ci[0])), float(np.exp(10 * ci[1]))])
# interaction: does the slope differ by corpus?
gi = smf.glm('k + I(n - k) ~ nf_c * C(corpus)', data=df, family=sm.families.Binomial()).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(df.rec)[0]})
w = gi.wald_test('nf_c:C(corpus)[T.set_a] = 0, nf_c:C(corpus)[T.set_b] = 0', scalar=True)
out['glm_slope_by_corpus_wald'] = dict(stat=float(w.statistic), p=float(w.pvalue))
# (b) binomial mixed model (variational Bayes): random intercepts for recording and seed; expand to Bernoulli rows
b = df.loc[df.index.repeat(df.n)].copy()
b['y'] = np.concatenate([np.r_[np.ones(k), np.zeros(n - k)] for k, n in zip(df.k, df.n)])
import warnings
with warnings.catch_warnings(record=True) as wlist:
    warnings.simplefilter("always")
    m = BinomialBayesMixedGLM.from_formula('y ~ nf_c + C(corpus)', {'rec': '0 + C(rec)', 'seed': '0 + C(seed)'}, b).fit_vb()
vb_converged = not any("did not converge" in str(w_.message) for w_ in wlist)
names = list(m.model.exog_names); j = names.index('nf_c')
est, sd = float(m.fe_mean[j]), float(m.fe_sd[j])
out['bayes_mixed_glm'] = dict(logit_slope_per_dB=est, cred95=[est - 1.96 * sd, est + 1.96 * sd],
                              odds_ratio_per_10dB=float(np.exp(10 * est)),
                              vc_sd={n_: float(np.exp(v)) for n_, v in zip(m.model.vcp_names, m.vcp_mean)},
                              corpus_effects={n_: float(v) for n_, v in zip(names, m.fe_mean) if 'corpus' in n_},
                              note='variational Bayes (statsmodels fit_vb); corpus fixed (3 levels cannot support a variance component)',
                              converged=vb_converged)
out['primary_estimate'] = ('glm_cluster_robust (converged); VB mixed model reported as a consistency check only'
                           + ('' if vb_converged else ' (did not converge)'))
print(json.dumps(out, indent=1))
R = json.load(open(ANAL, encoding='utf-8')) if os.path.exists(ANAL) else {}; R['phase3b_binomial_mixed'] = out; json.dump(R, open(ANAL, 'w', encoding='utf-8'), indent=1)
