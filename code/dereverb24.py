"""
dereverb24.py  -  pre-registered test: does adding WPE (delay 6) before the pipeline make it act on reverberation?

Question. The audit showed that the published pipeline acts on the noise floor and not on reverberation.
An exploratory diagnosis (15 Nov, development set = the replication24 sources) showed that single-channel WPE
with a prediction delay of 6 frames (48 ms at hop 128) improved on the reverberant input in most cases, whereas
delay 3 did not. This experiment tests, ONCE and on NEW sources, whether
  (a) WPE with delay 6 improves reverberant recitation against the oracle twin, and
  (b) the combined system  WPE(delay 6) -> pipeline  leaves a trace whose detectability rises with RT60,
      i.e. acts on reverberation, unlike the pipeline alone.

Design (fixed before any computation):
  sources : 24 NEW AQQD recordings from the audit's pool (Set A + Set B), >= 4.0 s, excluding the eight
            original sources, the 24 replication24 sources and every file sharing a (session, surah, aya)
            with them; at most one file per verse; the 24 cleanest by the audit's cleanliness score.
  rooms   : the three replication24 rooms; source k uses room k mod 3.
  RT60    : 0.3, 0.6, 0.9, 1.2, 1.5 s. No added noise (gain 0): the question is reverberation, and with
            added noise the pipeline is detected at ceiling.  120 items.
  oracle  : RIR cut 50 ms after the direct-path peak (the audit's definition).
  systems : oracle; pipeline (published); WPE_d6 (taps 30, delay 6, 3 iterations, 512-point STFT, hop 128);
            WPE_d6 -> pipeline ("combined").
  WPE choice: delay 6 frames = 48 ms, the conventional early/late boundary (C50); it is not tuned per file.
            Taps 30 is the only delay-6 setting run in development. Taps 10 and 100 at delay 6 are run on the
            waveform measures only, as a descriptive sweep.

    python dereverb24.py select     # writes predictions FIRST, then selects and lists the sources (CPU)
    python dereverb24.py corpus     # builds 120 reverberant items + oracle twins (CPU)
    python dereverb24.py wave       # WPE outputs + oracle-referenced SI-SDR / ESTOI (CPU)
    python dereverb24.py cnn        # audit CNN for all four systems (GPU)
    python dereverb24.py probe      # frozen PANNs CNN14 linear probe for all four systems (GPU)
    python dereverb24.py stats      # pre-registered evaluation and decision
Every command is resumable. Results: dereverb24_results.json in OUTPUT_DIR.
Put this file next to audit.py, audit_q1.py and replication24.py.
"""
import datetime
import json
import os
import sys
import warnings

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as A              # noqa: E402
import replication24 as R      # noqa: E402  (same rooms, RIR simulator, verse key and cleanliness score)

log, cfg = A.log, A.cfg
SR = A.REGEN_SR
STORE = os.path.join(cfg["output_dir"], "dereverb24_results.json")
CACHE = os.path.join(cfg["output_dir"], "_dereverb24_cache")
N_SOURCES = 24
MIN_DUR_S = 4.0
SEED = 20261118
WPE_NFFT, WPE_HOP, WPE_ITERS = 512, 128, 3
WPE_MAIN = dict(taps=30, delay=6)
WPE_SWEEP = [dict(taps=10, delay=6), dict(taps=100, delay=6)]
SYSTEMS = ["oracle", "pipeline", "wpe_d6", "combined"]
N_BOOT = 10000

PREDICTIONS = {
    "D1_manipulation_check": "CNN: the oracle's RT60 coefficient is positive (source-clustered OLS, t with G-1 df, "
                             "95% CI excluding 0).",
    "D2_wpe_helps": "WPE_d6 (30 taps) improves on the reverberant input against the oracle twin: SI-SDR higher than "
                    "the input's in at least 90 of the 120 cases (75%), AND the mean ESTOI change has a 95% "
                    "source-bootstrap CI above 0.",
    "D3_wpe_acts_on_reverberation": "CNN: WPE_d6's RT60 coefficient of detectability is positive (source-clustered "
                                    "95% CI excluding 0).",
    "D4_combined_acts_on_reverberation": "CNN: the combined system's RT60 coefficient is positive (CI excluding 0) AND "
                                         "larger than the pipeline's alone (difference test with a system indicator, "
                                         "source-clustered, 95% CI of the difference above 0).",
    "P_probe": "D1, D3 and D4 repeated with the frozen PANNs probe; reported as agreement or disagreement.",
    "X_descriptive": "Not part of the decision: tap sweep (10, 100) at delay 6; per-room slopes; measured-RT60 "
                     "sensitivity; RT60 slope as a fraction of the oracle's; oracle-referenced SI-SDR/ESTOI by RT60 "
                     "for every system; the pipeline's slope compared with the audit's gain-0 result.",
}
ERROR_MODEL = ("OLS acc ~ rt60_c on seed-averaged per-recording accuracy (all items have gain 0), errors clustered "
               "by source, t reference with G-1 df. Difference test: acc ~ rt60_c * system on the stacked rows of "
               "two systems, same clustering; the rt60_c:system coefficient is the slope difference. Waveform CIs: "
               "bootstrap over sources (10,000 resamples, seed fixed).")
DECISION_RULE = (
    "If D1 fails the corpus cannot assess reverberation: the experiment is reported as inconclusive and nothing "
    "else is claimed. If D1, D2 and D4 hold: the thesis reports that WPE with delay 6 placed before the pipeline "
    "yields a system that acts on reverberation as well as on the noise floor, as a confirmed, pre-registered result. "
    "If D2 holds and D4 fails: the thesis reports that WPE helps on its own but its effect is not visible to the "
    "audit after the pipeline. If D2 fails: the thesis reports a pre-registered negative result for WPE on "
    "recitation. D3 is reported in every case. No setting is changed and re-run on these 120 items as a "
    "confirmatory result.")
SELECTION_RULE = (
    "Pool: Set A + Set B. Exclude the eight original sources, the 24 replication24 sources and every file sharing "
    "their (session, surah, aya). Keep files of at least 4.0 s and at most one file per verse (the cleanest). Rank "
    "by the audit's cleanliness score and take the 24 cleanest. Room = ROOM_ORDER[k mod 3].")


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
                                 decision_rule=DECISION_RULE, selection_rule=SELECTION_RULE)
        st["parameters"] = dict(n_sources=N_SOURCES, min_duration_s=MIN_DUR_S, seed=SEED, rooms=R.ROOMS,
                                room_order=R.ROOM_ORDER, rt60_levels=cfg["rt60_levels"], gain=0.0,
                                early_ms=A.EARLY_MS, seeds=A.SEEDS, wpe_main=WPE_MAIN, wpe_sweep=WPE_SWEEP,
                                wpe_stft=[WPE_NFFT, WPE_HOP], wpe_iterations=WPE_ITERS, systems=SYSTEMS)
        save(st)
        log("Predictions, error model and decision rule written BEFORE computing:", STORE)
    return st


# ───────────────────────────── source selection ─────────────────────────────
def select_sources():
    ds = A.datasets()
    pool = ds["set_a"] + ds["set_b"]
    with open(cfg["manifest_path"], encoding="utf-8") as fh:
        original = json.load(fh)["synthetic_sources"]
    rep = R.load().get("sources")
    if not rep:
        raise RuntimeError("replication24_results.json with its 'sources' list is needed to exclude them")
    used = set(original) | {s["file"] for s in rep}
    banned = {R.verse_key(f) for f in used}
    scored = sorted(((R.cleanliness(f), f) for f in pool), key=lambda t: t[0])
    chosen, seen = [], set()
    rejected = dict(used_or_same_verse=0, too_short=0, duplicate_verse=0)
    for score, f in scored:
        k = R.verse_key(f)
        if os.path.basename(f) in used or k in banned:
            rejected["used_or_same_verse"] += 1
            continue
        dur = sf.info(f).duration
        if dur < MIN_DUR_S:
            rejected["too_short"] += 1
            continue
        if k in seen:
            rejected["duplicate_verse"] += 1
            continue
        seen.add(k)
        chosen.append(dict(file=os.path.basename(f), score=score, duration_s=float(dur)))
        if len(chosen) == N_SOURCES:
            break
    if len(chosen) < N_SOURCES:
        raise RuntimeError(f"only {len(chosen)} eligible sources")
    for k, c in enumerate(chosen):
        c["source"] = k
        c["room"] = R.ROOM_ORDER[k % len(R.ROOM_ORDER)]
    return chosen, rejected


def cmd_select():
    st = init()
    if "sources" not in st:
        chosen, rejected = select_sources()
        st["sources"], st["selection_counts"] = chosen, rejected
        save(st)
    for c in st["sources"]:
        log(f"{c['source']:2d}  {c['room']:6s}  {c['duration_s']:5.1f} s  "
            f"{10 * np.log10(c['score'] + 1e-30):7.1f} dB  {c['file']}")
    log("rejected before reaching 24:", st["selection_counts"])


# ───────────────────────────── corpus ─────────────────────────────
def build():
    import librosa
    st = load()
    if "sources" not in st:
        sys.exit("run 'select' first")
    ds = A.datasets()
    paths = {os.path.basename(f): f for f in ds["set_a"] + ds["set_b"]}
    os.makedirs(CACHE, exist_ok=True)
    rirs, rir_info = {}, {}
    for room in R.ROOM_ORDER:
        for rt in cfg["rt60_levels"]:
            rir, measured = R.simulate_rir(rt, room)
            peak = int(np.argmax(np.abs(rir)))
            early = rir[:peak + int(A.EARLY_MS / 1000 * SR)]
            rirs[(room, rt)] = (rir, early)
            rir_info[f"{room}|{rt}"] = dict(measured_rt60=measured,
                                            late_energy_fraction=float(np.sum(rir[len(early):] ** 2) / np.sum(rir ** 2)))
    items = []
    for s in st["sources"]:
        y, sr = sf.read(paths[s["file"]])
        y = y.mean(axis=1) if y.ndim > 1 else y
        dry = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
        for rt in cfg["rt60_levels"]:
            rir, early_rir = rirs[(s["room"], rt)]
            p = {}
            for tag, h in (("raw", rir), ("oracle", early_rir)):
                fp = os.path.join(CACHE, f"{tag}_rt{rt}_{s['source']}.wav")
                if not os.path.exists(fp):
                    sf.write(fp + ".tmp.wav", np.convolve(dry, h)[:len(dry)], SR, subtype="FLOAT")
                    os.replace(fp + ".tmp.wav", fp)
                p[tag] = fp
            items.append(dict(rt60=rt, gain=0.0, source=s["source"], room=s["room"],
                              measured_rt60=rir_info[f"{s['room']}|{rt}"]["measured_rt60"],
                              raw=p["raw"], oracle=p["oracle"]))
    return items, rir_info


def cmd_corpus():
    init()
    items, rir_info = build()
    st = load()
    st["corpus"] = dict(n_items=len(items), rir_info=rir_info)
    save(st)
    log(f"{len(items)} items;", {k: round(v["measured_rt60"], 2) for k, v in rir_info.items()})


# ───────────────────────────── WPE and waveform measures ─────────────────────────────
def wpe_file(raw_path, taps, delay):
    """WPE output for one reverberant file, cached as a wav (peak-normalised input, as in wpe_diag)."""
    from scipy.signal import stft, istft
    from nara_wpe.wpe import wpe
    fp = raw_path.replace("raw_", f"wpe_t{taps}_d{delay}_", 1)
    if os.path.exists(fp):
        return fp
    x = sf.read(raw_path)[0]
    x = x / (np.max(np.abs(x)) + 1e-10)
    X = stft(x, SR, "hann", WPE_NFFT, WPE_NFFT - WPE_HOP)[2]
    Y = wpe(X[:, None, :], taps=taps, delay=delay, iterations=WPE_ITERS)[:, 0, :]
    y = istft(Y, SR, "hann", WPE_NFFT, WPE_NFFT - WPE_HOP)[1]
    y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
    sf.write(fp + ".tmp.wav", y, SR, subtype="FLOAT")
    os.replace(fp + ".tmp.wav", fp)
    return fp


def sisdr(est, ref):
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-20)
    return float(10 * np.log10(((a * ref) ** 2).sum() / (((est - a * ref) ** 2).sum() + 1e-20)))


def processed(it, system):
    """Return (y_a, y_b): normalised reverberant input and the system's output."""
    ya = sf.read(it["raw"])[0]
    ya = ya / (np.max(np.abs(ya)) + 1e-10) * 0.95
    if system == "oracle":
        return ya, sf.read(it["oracle"])[0]
    if system == "wpe_d6":
        return ya, sf.read(wpe_file(it["raw"], **WPE_MAIN))[0]
    src = it["raw"] if system == "pipeline" else wpe_file(it["raw"], **WPE_MAIN)
    yb = A.get_processed("published", f"d24_{system}_rt{it['rt60']}", "full_pipeline", it["source"], src, {})
    return ya, yb


def cmd_wave():
    from pystoi import stoi
    init()
    items, _ = build()
    st = load()
    wv = st.setdefault("wave", {})
    variants = {f"wpe_t{c['taps']}_d{c['delay']}": c for c in [WPE_MAIN] + WPE_SWEEP}
    for i, it in enumerate(items):
        key = f"{it['source']}|{it['rt60']}"
        if key in wv:
            continue
        o = sf.read(it["oracle"])[0]
        x = sf.read(it["raw"])[0]
        n = min(len(o), len(x))
        row = dict(source=it["source"], rt60=it["rt60"], room=it["room"], methods={})
        outs = {"input": x}
        for name, c in variants.items():
            outs[name] = sf.read(wpe_file(it["raw"], **c))[0]
        outs["pipeline"] = processed(it, "pipeline")[1]
        outs["combined"] = processed(it, "combined")[1]
        for name, y in outs.items():
            m = min(n, len(y))
            row["methods"][name] = dict(sisdr=sisdr(y[:m], o[:m]), estoi=float(stoi(o[:m], y[:m], SR, extended=True)))
        wv[key] = row
        save(st)
        q = row["methods"]
        log(f"[{i + 1}/{len(items)}] src {it['source']:2d} rt {it['rt60']}  SI-SDR in {q['input']['sisdr']:+6.2f}  "
            f"wpe30d6 {q['wpe_t30_d6']['sisdr']:+6.2f}  comb {q['combined']['sisdr']:+6.2f}")


# ───────────────────────────── audit instruments ─────────────────────────────
def pairs_for(items, system):
    out = []
    for it in items:
        ya, yb = processed(it, system)
        out.append(dict(rt60=it["rt60"], gain=0.0, source=it["source"], y_a=ya, y_b=yb))
    return out


def _safe_stats():
    """All items have gain 0, so the audit's built-in RT60 x gain model is singular. Its output is not used here
    (this script fits its own registered model), so guard it instead of letting it stop the run."""
    f = getattr(A, "synthetic_stats", None)
    if f is None or getattr(f, "_guarded", False):
        return

    def g(*a, **k):
        try:
            return f(*a, **k)
        except Exception as e:                    # noqa: BLE001
            return {"skipped": repr(e)}
    g._guarded = True
    A.synthetic_stats = g


def cmd_cnn():
    init()
    _safe_stats()
    items, _ = build()
    for system in SYSTEMS:
        st = load()
        res = st.setdefault("cnn", {})
        if system in res:
            continue
        log(f"\n=== CNN | {system} ===")
        r = A.pooled_generic(pairs_for(items, system), f"d24_{system}")
        res[system] = {k: r[k] for k in ("mean", "sd", "per_seed", "rt60_means", "per_recording_table") if k in r}
        save(st)
        log_slope(slope(res[system]["per_recording_table"]))


def cmd_probe():
    import audit_q1 as Q
    init()
    items, _ = build()
    for system in SYSTEMS:
        st = load()
        res = st.setdefault("probe", {})
        if system in res:
            continue
        log(f"\n=== probe | {system} ===")
        ppr = [A.window_pairs(p["y_a"], p["y_b"], SR, Q.MODE)[0] for p in pairs_for(items, system)]
        E, y, rec, grp = Q.embed_pairs(f"d24|{system}", ppr, SR, groups_of_rec=[it["source"] for it in items])
        r = Q.probe(E, y, rec, grp)
        rows = Q.synthetic_rows_from_probe(r, items)
        res[system] = dict(mean=r["mean"], per_recording_table=rows)
        save(st)
        log_slope(slope(rows))


# ───────────────────────────── statistics ─────────────────────────────
def _frame(rows, items=None):
    import pandas as pd
    d = pd.DataFrame(rows)
    d["rt60_c"] = d.rt60 - d.rt60.mean()
    if items is not None:
        meta = {(it["rt60"], it["source"]): it for it in items}
        d["room"] = [meta[(r.rt60, r.source)]["room"] for r in d.itertuples()]
        d["mrt"] = [meta[(r.rt60, r.source)]["measured_rt60"] for r in d.itertuples()]
        d["mrt_c"] = d.mrt - d.mrt.mean()
    return d


def _fit(formula, d, term):
    import pandas as pd
    import statsmodels.formula.api as smf
    g = pd.factorize(d["source"])[0]
    f = smf.ols(formula, d).fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
    ci = f.conf_int()
    return dict(estimate=float(f.params[term]), ci95=[float(ci.loc[term, 0]), float(ci.loc[term, 1])],
                p=float(f.pvalues[term]), n_clusters=int(len(set(g))))


def slope(rows, items=None):
    warnings.filterwarnings("ignore")
    d = _frame(rows, items)
    out = dict(rt60=_fit("acc ~ rt60_c", d, "rt60_c"))
    if items is not None:
        out["measured_rt60"] = _fit("acc ~ mrt_c", d, "mrt_c")
        out["by_room"] = {room: _fit("acc ~ rt60_c", d[d.room == room], "rt60_c") for room in R.ROOM_ORDER}
    return out


def slope_difference(rows_a, rows_b):
    """Slope of system A minus slope of system B (system indicator, source-clustered)."""
    import pandas as pd
    a, b = _frame(rows_a), _frame(rows_b)
    a["sys"], b["sys"] = 1, 0
    d = pd.concat([a, b], ignore_index=True)
    d["rt60_c"] = d.rt60 - d.rt60.mean()
    return _fit("acc ~ rt60_c * sys", d, "rt60_c:sys")


def log_slope(o):
    v = o["rt60"]
    log(f"   rt60_c: {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  p={v['p']:.3g}  (G={v['n_clusters']})")


def boot_mean(per_source, rng):
    v = np.array(list(per_source.values()))
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    b = v[idx].mean(axis=1)
    return float(v.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def wave_summary(wv):
    rng = np.random.default_rng(SEED)
    cases = list(wv.values())
    names = [m for m in cases[0]["methods"] if m != "input"]
    out = {}
    for m in names:
        res = {}
        for k in ("sisdr", "estoi"):
            diffs = [(c["source"], c["methods"][m][k] - c["methods"]["input"][k]) for c in cases]
            per_src = {}
            for s, v in diffs:
                per_src.setdefault(s, []).append(v)
            per_src = {s: float(np.mean(v)) for s, v in per_src.items()}
            mean, ci = boot_mean(per_src, rng)
            res[k] = dict(mean_change=mean, ci95=ci, wins=int(sum(v > 0 for _, v in diffs)), n=len(diffs),
                          by_rt60={str(rt): float(np.mean([v for (s, v), c in zip(diffs, cases) if c["rt60"] == rt]))
                                   for rt in cfg["rt60_levels"]})
        out[m] = res
    return out


def cmd_stats():
    st = load()
    items, _ = build()
    ev = dict(computed_at=now())
    if "wave" in st and len(st["wave"]) == len(items):
        ws = wave_summary(st["wave"])
        ev["wave"] = ws
        w = ws["wpe_t30_d6"]
        ev["D2"] = bool(w["sisdr"]["wins"] >= 90 and w["estoi"]["ci95"][0] > 0)
        log(f"\nWAVE  WPE d6/30: SI-SDR wins {w['sisdr']['wins']}/120, mean {w['sisdr']['mean_change']:+.2f} dB "
            f"{w['sisdr']['ci95']};  ESTOI {w['estoi']['mean_change']:+.3f} {w['estoi']['ci95']}   ->  D2 {ev['D2']}")
    for inst in ("cnn", "probe"):
        res = st.get(inst, {})
        if not all(s in res for s in SYSTEMS):
            continue
        sl = {s: slope(res[s]["per_recording_table"], items) for s in SYSTEMS}
        diff = slope_difference(res["combined"]["per_recording_table"], res["pipeline"]["per_recording_table"])
        o = sl["oracle"]["rt60"]["estimate"]
        e = dict(slopes=sl, combined_minus_pipeline=diff,
                 frac_of_oracle={s: sl[s]["rt60"]["estimate"] / o for s in SYSTEMS if s != "oracle"},
                 D1=bool(sl["oracle"]["rt60"]["ci95"][0] > 0),
                 D3=bool(sl["wpe_d6"]["rt60"]["ci95"][0] > 0),
                 D4=bool(sl["combined"]["rt60"]["ci95"][0] > 0 and diff["ci95"][0] > 0),
                 means={s: res[s]["mean"] for s in SYSTEMS})
        ev[inst] = e
        log(f"\n=== {inst} ===  D1 {e['D1']}  D3 {e['D3']}  D4 {e['D4']}")
        for s in SYSTEMS:
            v = sl[s]["rt60"]
            log(f"   {s:9s} slope {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]   mean acc {res[s]['mean']:.3f}")
        log(f"   combined - pipeline: {diff['estimate']:+.4f} [{diff['ci95'][0]:+.4f}, {diff['ci95'][1]:+.4f}]")
    if "cnn" in ev and "D2" in ev:
        c = ev["cnn"]
        if not c["D1"]:
            ev["decision"] = "D1 failed: inconclusive, nothing claimed"
        elif ev["D2"] and c["D4"]:
            ev["decision"] = "CONFIRMED: WPE(d6) -> pipeline acts on reverberation as well as on the noise floor"
        elif ev["D2"]:
            ev["decision"] = "WPE(d6) helps alone, but its effect is not visible to the audit after the pipeline"
        else:
            ev["decision"] = "Pre-registered negative result: WPE(d6) did not improve recitation on new sources"
        log("\nDECISION:", ev["decision"])
    st["evaluation"] = ev
    save(st)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fns = dict(select=cmd_select, corpus=cmd_corpus, wave=cmd_wave, cnn=cmd_cnn, probe=cmd_probe, stats=cmd_stats)
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd]()
