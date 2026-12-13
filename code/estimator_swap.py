"""
estimator_swap.py  -  pre-specified causal test: does the pipeline respond to reverberation because late-tail
energy enters Stage 2's noise estimate?

Question. With no added noise, the published pipeline's detectability rose with RT60 on the dereverb24 sources
(CNN slope +0.084) but hardly on the replication24 sources (+0.020). Stage 2 estimates its "noise" spectrum N(f)
from the quietest 15% of frames and subtracts 2N from every frame; in reverberant recitation those frames hold
late reverberant tail as well as stationary noise.

Design (fixed before any computation). Items: the existing gain-0 items of replication24 (24 sources) and
dereverb24 (24 sources, ids offset by 24), RT60 0.3-1.5 s: 240 items, no new data. Two systems that differ ONLY
in where Stage 2 takes N(f):
  A "pipeline": the published pipeline (N from the reverberant input itself).
  B "swap"    : the same pipeline, but N is computed by the same rule from the ORACLE TWIN of the item (same dry
                source, RIR cut 50 ms after the direct peak: no late tail), scaled by the input's own peak factor.
                The subtraction is still applied to the reverberant input; Stages 1, 3 and 4 are unchanged.

    python estimator_swap.py check   # writes predictions FIRST; S1 (bit-exact A) and S2 (estimate energy) (CPU)
    python estimator_swap.py cnn     # audit CNN for A and B (GPU)
    python estimator_swap.py probe   # frozen PANNs CNN14 probe for A and B (GPU)
    python estimator_swap.py stats   # pre-specified evaluation and decision
Every command is resumable. Results: estimator_swap_results.json in OUTPUT_DIR.
Put this file next to audit.py, audit_q1.py, published_pipeline.py, replication24.py and dereverb24.py.
"""
import datetime
import json
import os
import sys
import warnings

import numpy as np
import soundfile as sf
import scipy.io.wavfile as wav_io
import scipy.signal as signal
from scipy.ndimage import uniform_filter1d, maximum_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as A                  # noqa: E402
import published_pipeline as pub   # noqa: E402

log, cfg = A.log, A.cfg
SR = A.REGEN_SR
OUT = cfg["output_dir"]
STORE = os.path.join(OUT, "estimator_swap_results.json")
CACHE = os.path.join(OUT, "_estimator_swap_cache")
REP_JSON = os.path.join(OUT, "replication24_results.json")
D24_JSON = os.path.join(OUT, "dereverb24_results.json")
REP_CACHE = os.path.join(OUT, "_replication24_cache")
D24_CACHE = os.path.join(OUT, "_dereverb24_cache")
SYSTEMS = ["pipeline", "swap"]
OFFSET = 24

PREDICTIONS = {
    "S1_implementation": "System A as implemented here reproduces published_pipeline.our_algorithm exactly "
                         "(np.array_equal) on every item. If not, the run stops and no instrument result is computed.",
    "S2_premise": "The energy of N_A exceeds that of N_B, and the log ratio 10*log10(sum N_A^2 / sum N_B^2) rises "
                  "with RT60 (source-clustered OLS on RT60, slope > 0, 95% CI excluding 0). Reported in every case.",
    "H1_primary": "CNN: the RT60 slope of B is smaller than that of A. acc ~ rt60_c * sys on stacked A and B rows, "
                  "errors clustered by source (G = 48), t with G-1 df; H1 holds if the 95% CI of rt60_c:sys "
                  "(B minus A) lies entirely below 0.",
    "H2_secondary": "CNN: B's RT60 slope has a 95% CI that includes 0.",
    "P_probe": "H1 and H2 repeated with the frozen PANNs probe; reported as agreement or disagreement.",
    "X_descriptive": "Slopes per corpus and per room; A and B slopes as fractions of the oracle's (oracle rows reused "
                     "from replication24 and dereverb24, gain 0); overall accuracy of A and B.",
}
ERROR_MODEL = ("OLS acc ~ rt60_c on seed-averaged per-recording accuracy (all items gain 0), errors clustered by "
               "source, t with G-1 df. Difference test: acc ~ rt60_c * sys on stacked rows, same clustering.")
DECISION_RULE = (
    "S1 fails: no result is reported; the implementation is fixed and the run repeated from scratch. "
    "H1 holds: the paper reports, as a pre-specified causal test, that the pipeline's response to reverberation "
    "arises from late-tail energy entering Stage 2's noise estimate. H1 fails: the paper reports that removing the "
    "tail from the estimate did not reduce the RT60 response, so it does not come (only) from the estimator. "
    "dereverb24 is reported in the paper in either case. Nothing is re-run with changed settings as confirmatory.")


def now():
    return datetime.datetime.now().isoformat()


def load():
    if os.path.exists(STORE):
        with open(STORE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save(st):
    tmp = STORE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2, ensure_ascii=False)
    os.replace(tmp, STORE)


def init():
    st = load()
    if "predictions" not in st:
        st["predictions"] = dict(written_at=now(), items=PREDICTIONS, error_model=ERROR_MODEL,
                                 decision_rule=DECISION_RULE)
        st["parameters"] = dict(corpora=["replication24 (gain 0)", "dereverb24"], source_offset=OFFSET,
                                rt60_levels=cfg["rt60_levels"], early_ms=A.EARLY_MS, seeds=A.SEEDS,
                                stage2=dict(quantile=15, alpha=2.0, beta=0.001))
        save(st)
        log("Predictions, error model and decision rule written BEFORE computing:", STORE)
    return st


# ───────────────────────────── items (existing caches only) ─────────────────────────────
def items():
    with open(REP_JSON, encoding="utf-8") as f:
        rep = json.load(f)
    with open(D24_JSON, encoding="utf-8") as f:
        d24 = json.load(f)
    out = []
    for s in rep["sources"]:
        for rt in cfg["rt60_levels"]:
            out.append(dict(corpus="replication24", rt60=rt, gain=0.0, source=s["source"], room=s["room"],
                            raw=os.path.join(REP_CACHE, f"raw_rt{rt}_g0.0_{s['source']}.wav"),
                            oracle=os.path.join(REP_CACHE, f"oracle_rt{rt}_g0.0_{s['source']}.wav")))
    for s in d24["sources"]:
        for rt in cfg["rt60_levels"]:
            out.append(dict(corpus="dereverb24", rt60=rt, gain=0.0, source=s["source"] + OFFSET, room=s["room"],
                            raw=os.path.join(D24_CACHE, f"raw_rt{rt}_{s['source']}.wav"),
                            oracle=os.path.join(D24_CACHE, f"oracle_rt{rt}_{s['source']}.wav")))
    missing = [p for it in out for p in (it["raw"], it["oracle"]) if not os.path.exists(p)]
    if missing:
        raise RuntimeError(f"{len(missing)} cached files missing, e.g. {missing[0]}")
    return out


def load_pair(it):
    """Input exactly as the published loader gives it; oracle twin scaled by the SAME peak factor."""
    y = pub.load_audio(it["raw"])
    _, raw = wav_io.read(it["raw"])
    _, orc = wav_io.read(it["oracle"])
    raw = raw[:, 0] if raw.ndim > 1 else raw
    orc = orc[:, 0] if orc.ndim > 1 else orc
    o = orc / (np.max(np.abs(raw)) + 1e-10) * 0.95
    return y, o


# ───────────────────────────── the pipeline with a swappable Stage-2 estimate ─────────────────────────────
FL, HL = 1024, 256


def stage1(audio, sr):
    f, _, Z = signal.stft(audio, fs=sr, nperseg=FL, noverlap=FL - HL, window='hann')
    M, P = np.abs(Z), np.angle(Z)
    gc = np.ones(len(f))
    for i, freq in enumerate(f):
        if   freq < 100:    gc[i] = 0.05
        elif freq < 300:    gc[i] = 0.10
        elif freq < 500:    gc[i] = 0.18
        elif freq < 1000:   gc[i] = 0.35
        elif freq < 2000:   gc[i] = 0.75
        elif freq < 4000:   gc[i] = 0.15
        elif freq <= 16000: gc[i] = 0.35
        else:               gc[i] = 0.0
    return M * gc[:, np.newaxis], P


def noise_estimate(Ms):
    fe = np.sum(Ms ** 2, axis=0)
    qf = fe < np.percentile(fe, 15)
    return np.mean(Ms[:, qf], axis=1, keepdims=True) if qf.sum() > 0 else np.min(Ms, axis=1, keepdims=True)


def pipeline_with_estimate(audio, sr, est_from=None):
    """Published pipeline, line for line; Stage 2 takes N from `est_from` (same scale) if given."""
    Ms, P = stage1(audio, sr)
    N = noise_estimate(Ms if est_from is None else stage1(est_from, sr)[0])
    Mc = np.maximum(Ms - 2.0 * N, 0.001 * Ms)

    edb = 10 * np.log10(np.sum(Mc ** 2, axis=0) + 1e-10)
    en = np.clip((edb - np.min(edb)) / (np.max(edb) - np.min(edb) + 1e-10), 0, 1)
    gate_min = 0.10
    gate_soft = gate_min + (1.0 - gate_min) * en
    gap_fill_frames = int(0.220 * sr / HL)
    gb = (en > 0.30).astype(np.float64)
    gf = maximum_filter1d(gb, size=gap_fill_frames)
    decay_frames, power_exp = 45, 2.0
    gd = gf.copy()
    for ei in np.where(np.diff(gf, prepend=0) < 0)[0]:
        for d in range(1, decay_frames + 1):
            idx = ei + d
            if idx >= len(gd):
                break
            gd[idx] = max(gd[idx], (1 - d / decay_frames) ** power_exp)
    gsm = np.clip(uniform_filter1d(gate_soft * gd, size=11), gate_min, 1.0)
    Mf = Mc * gsm[np.newaxis, :]

    Zn = Mf * np.exp(1j * P)
    for _ in range(10):
        _, tmp = signal.istft(Zn, fs=sr, nperseg=FL, noverlap=FL - HL, window='hann')
        tmp = tmp[:len(audio)]
        _, _, Zt = signal.stft(tmp, fs=sr, nperseg=FL, noverlap=FL - HL, window='hann')
        Zn = Mf * np.exp(1j * np.angle(Zt))
    _, out = signal.istft(Zn, fs=sr, nperseg=FL, noverlap=FL - HL, window='hann')
    out = out[:len(audio)]
    m = np.max(np.abs(out))
    return (out / m * 0.95 if m > 0 else out), N


def processed(it, system):
    """(y_a, y_b): normalised reverberant input (as in replication24/dereverb24) and the system's output."""
    os.makedirs(CACHE, exist_ok=True)
    fp = os.path.join(CACHE, f"{system}_{it['corpus']}_rt{it['rt60']}_{it['source']}.wav")
    ya = sf.read(it["raw"])[0]
    ya = ya / (np.max(np.abs(ya)) + 1e-10) * 0.95
    if os.path.exists(fp):
        return ya, sf.read(fp)[0]
    y, o = load_pair(it)
    yb, _ = pipeline_with_estimate(y, SR, None if system == "pipeline" else o)
    sf.write(fp + ".tmp.wav", yb, SR, subtype="FLOAT")
    os.replace(fp + ".tmp.wav", fp)
    return ya, yb


# ───────────────────────────── S1 and S2 ─────────────────────────────
def cmd_check():
    st = init()
    its = items()
    s1 = st.setdefault("S1", {})
    if not s1.get("done"):
        worst, bad = 0.0, []
        for i, it in enumerate(its):
            y, _ = load_pair(it)
            a, _ = pipeline_with_estimate(y, SR)
            b = pub.our_algorithm(y, SR)
            if not np.array_equal(a, b):
                bad.append(f"{it['corpus']}|{it['source']}|{it['rt60']}")
                worst = max(worst, float(np.max(np.abs(a - b))))
            if (i + 1) % 40 == 0:
                log(f"   S1 {i + 1}/{len(its)}  mismatches so far: {len(bad)}")
        s1.update(done=True, n_items=len(its), n_mismatch=len(bad), max_abs_diff=worst, examples=bad[:5],
                  holds=bool(len(bad) == 0))
        save(st)
    log("S1 (A reproduces the published pipeline exactly):", {k: v for k, v in s1.items() if k != "examples"})
    if not s1["holds"]:
        log("STOP: S1 failed. Do not run cnn/probe; send this output.")
        return
    s2 = st.setdefault("S2_rows", [])
    if len(s2) < len(its):
        done = {(r["corpus"], r["source"], r["rt60"]) for r in s2}
        for it in its:
            if (it["corpus"], it["source"], it["rt60"]) in done:
                continue
            y, o = load_pair(it)
            NA = noise_estimate(stage1(y, SR)[0])
            NB = noise_estimate(stage1(o, SR)[0])
            s2.append(dict(corpus=it["corpus"], source=it["source"], rt60=it["rt60"],
                           log_ratio_db=float(10 * np.log10((np.sum(NA ** 2) + 1e-30) / (np.sum(NB ** 2) + 1e-30)))))
        save(st)
    fit = _fit("log_ratio_db ~ rt60_c", _centre(s2), "rt60_c")
    st["S2"] = dict(mean_log_ratio_db=float(np.mean([r["log_ratio_db"] for r in s2])), rt60_slope=fit,
                    holds=bool(np.mean([r["log_ratio_db"] for r in s2]) > 0 and fit["ci95"][0] > 0))
    save(st)
    log("S2 (N_A vs N_B):", st["S2"])


# ───────────────────────────── instruments ─────────────────────────────
def _require_s1():
    s1 = load().get("S1", {})
    if not s1.get("holds"):
        sys.exit("run 'check' first; S1 must hold before any instrument is run")


def _safe_stats():
    f = getattr(A, "synthetic_stats", None)
    if f is None or getattr(f, "_guarded", False):
        return

    def g(*a, **k):
        try:
            return f(*a, **k)
        except Exception as e:                    # noqa: BLE001  (gain-0 only: the built-in model is singular)
            return {"skipped": repr(e)}
    g._guarded = True
    A.synthetic_stats = g


def pairs_for(its, system):
    out = []
    for it in its:
        ya, yb = processed(it, system)
        out.append(dict(rt60=it["rt60"], gain=0.0, source=it["source"], y_a=ya, y_b=yb))
    return out


def cmd_cnn():
    init()
    _require_s1()
    _safe_stats()
    its = items()
    for system in SYSTEMS:
        st = load()
        res = st.setdefault("cnn", {})
        if system in res:
            continue
        log(f"\n=== CNN | {system} ===")
        r = A.pooled_generic(pairs_for(its, system), f"es_{system}")
        res[system] = {k: r[k] for k in ("mean", "sd", "per_seed", "rt60_means", "per_recording_table") if k in r}
        save(st)
        v = _fit("acc ~ rt60_c", _centre(res[system]["per_recording_table"]), "rt60_c")
        log(f"   rt60 slope {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  (G={v['n_clusters']})")


def cmd_probe():
    import audit_q1 as Q
    init()
    _require_s1()
    its = items()
    for system in SYSTEMS:
        st = load()
        res = st.setdefault("probe", {})
        if system in res:
            continue
        log(f"\n=== probe | {system} ===")
        ppr = [A.window_pairs(p["y_a"], p["y_b"], SR, Q.MODE)[0] for p in pairs_for(its, system)]
        E, y, rec, grp = Q.embed_pairs(f"es|{system}", ppr, SR, groups_of_rec=[it["source"] for it in its])
        r = Q.probe(E, y, rec, grp)
        rows = Q.synthetic_rows_from_probe(r, its)
        res[system] = dict(mean=r["mean"], per_recording_table=rows)
        save(st)
        v = _fit("acc ~ rt60_c", _centre(rows), "rt60_c")
        log(f"   rt60 slope {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")


# ───────────────────────────── statistics ─────────────────────────────
def _centre(rows):
    import pandas as pd
    d = pd.DataFrame(rows)
    d["rt60_c"] = d.rt60 - d.rt60.mean()
    return d


def _fit(formula, d, term):
    import pandas as pd
    import statsmodels.formula.api as smf
    warnings.filterwarnings("ignore")
    g = pd.factorize(d["source"])[0]
    f = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
    ci = f.conf_int()
    return dict(estimate=float(f.params[term]), ci95=[float(ci.loc[term, 0]), float(ci.loc[term, 1])],
                p=float(f.pvalues[term]), n_clusters=int(len(set(g))))


def _difference(rows_b, rows_a):
    import pandas as pd
    a, b = _centre(rows_a), _centre(rows_b)
    a["sys"], b["sys"] = 0, 1
    d = pd.concat([a, b], ignore_index=True)
    d["rt60_c"] = d.rt60 - d.rt60.mean()
    return _fit("acc ~ rt60_c * sys", d, "rt60_c:sys")


def _oracle_rows(inst):
    with open(REP_JSON, encoding="utf-8") as f:
        rep = json.load(f)
    with open(D24_JSON, encoding="utf-8") as f:
        d24 = json.load(f)
    rows = [dict(r) for r in rep[inst]["oracle"]["per_recording_table"] if float(r["gain"]) == 0.0]
    rows += [dict(r, source=r["source"] + OFFSET) for r in d24[inst]["oracle"]["per_recording_table"]]
    return rows


def cmd_stats():
    st = load()
    its = items()
    corpus_of = {it["source"]: it["corpus"] for it in its}
    room_of = {it["source"]: it["room"] for it in its}
    ev = dict(computed_at=now(), S1=st.get("S1", {}).get("holds"), S2=st.get("S2"))
    for inst in ("cnn", "probe"):
        res = st.get(inst, {})
        if not all(s in res for s in SYSTEMS):
            continue
        ra, rb = res["pipeline"]["per_recording_table"], res["swap"]["per_recording_table"]
        sl = {s: _fit("acc ~ rt60_c", _centre(res[s]["per_recording_table"]), "rt60_c") for s in SYSTEMS}
        diff = _difference(rb, ra)
        e = dict(slopes=sl, swap_minus_pipeline=diff, means={s: res[s]["mean"] for s in SYSTEMS},
                 H1=bool(diff["ci95"][1] < 0),
                 H2=bool(sl["swap"]["ci95"][0] <= 0 <= sl["swap"]["ci95"][1]))
        try:
            o = _fit("acc ~ rt60_c", _centre(_oracle_rows(inst)), "rt60_c")
            e["oracle_slope_reused"] = o
            e["frac_of_oracle"] = {s: sl[s]["estimate"] / o["estimate"] for s in SYSTEMS}
        except Exception as ex:                  # noqa: BLE001  (descriptive only)
            e["oracle_slope_reused"] = {"error": repr(ex)}
        desc = {}
        for s in SYSTEMS:
            d = _centre(res[s]["per_recording_table"])
            d["corpus"] = [corpus_of[int(x)] for x in d.source]
            d["room"] = [room_of[int(x)] for x in d.source]
            desc[s] = dict(by_corpus={c: _fit("acc ~ rt60_c", _centre(d[d.corpus == c].drop(columns="rt60_c")),
                                              "rt60_c") for c in ("replication24", "dereverb24")},
                           by_room={r: _fit("acc ~ rt60_c", _centre(d[d.room == r].drop(columns="rt60_c")),
                                            "rt60_c") for r in ("small", "medium", "large")})
        e["descriptive"] = desc
        ev[inst] = e
        log(f"\n=== {inst} ===  H1 {e['H1']}  H2 {e['H2']}")
        for s in SYSTEMS:
            v = sl[s]
            log(f"   {s:8s} slope {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]   mean acc {res[s]['mean']:.3f}")
        log(f"   swap - pipeline: {diff['estimate']:+.4f} [{diff['ci95'][0]:+.4f}, {diff['ci95'][1]:+.4f}]  p={diff['p']:.3g}")
    if "cnn" in ev:
        if not ev["S1"]:
            ev["decision"] = "S1 failed: no result reported"
        elif ev["cnn"]["H1"]:
            ev["decision"] = "H1 held: the RT60 response arises from late-tail energy entering Stage 2's estimate"
        else:
            ev["decision"] = "H1 failed: removing the tail from the estimate did not reduce the RT60 response"
        if "probe" in ev:
            ev["probe_agrees_on_H1"] = bool(ev["probe"]["H1"] == ev["cnn"]["H1"])
        log("\nDECISION:", ev["decision"])
    st["evaluation"] = ev
    save(st)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fns = dict(check=cmd_check, cnn=cmd_cnn, probe=cmd_probe, stats=cmd_stats)
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd]()
