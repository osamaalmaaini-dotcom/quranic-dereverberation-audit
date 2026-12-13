"""
replication24.py  -  pre-registered controlled corpus with 24 sources and three rooms.

The controlled corpus of the audit has eight sources (five shorter than one analysis window) and one
room, so errors clustered by source rest on eight clusters. This experiment builds a larger corpus
with the same protocol and decides IN ADVANCE that it becomes the primary controlled corpus for the
CNN and probe results, whatever its outcome (unless the oracle manipulation check R1 fails).

  sources : 24 AQQD recordings from the same pool (Set A + Set B), >= 4.0 s, none of the eight
            original sources, at most one file per (session, surah, aya), ranked by the audit's own
            cleanliness score (mean power of the quietest 15% of STFT frames); the 24 cleanest.
  rooms   : three shoebox rooms; source k (in cleanliness order) uses room k mod 3.
  RT60    : 0.3, 0.6, 0.9, 1.2, 1.5 s (targets, inverse Sabine), as in the audit.
  noise   : pink noise, one segment per base (RT60 x source), fixed across gains, scaled so that at
            gain 1 it lies SNR1_DB below the reverberant speech; gains 0, 0.3, 0.6, 1.2, 2.5.
            SNR1_DB = 3.0 dB reproduces the original corpus's median SNR per gain (13.5, 7.5, 1.5, -4.9 dB).
  oracle  : RIR cut 50 ms after the direct-path peak; noise identical.

    python replication24.py select     # writes predictions, selects and lists the sources (CPU)
    python replication24.py corpus     # builds the 600 items + oracle twins (CPU)
    python replication24.py cnn        # CNN protocol, pipeline and oracle (GPU)
    python replication24.py probe      # frozen PANNs CNN14 linear probe, pipeline and oracle (GPU)
    python replication24.py stats      # pre-registered evaluation
Every command is resumable. Results go to replication24_results.json in OUTPUT_DIR.
"""
import datetime
import json
import os
import re
import sys
import warnings

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as A            # noqa: E402

log, cfg, ua = A.log, A.cfg, A.ua
SR = A.REGEN_SR
STORE = os.path.join(cfg["output_dir"], "replication24_results.json")
CACHE = os.path.join(cfg["output_dir"], "_replication24_cache")
N_SOURCES = 24
MIN_DUR_S = 4.0
SNR1_DB = 3.0
SEED = 20261025
ROOMS = {  # name: (dimensions, source position, microphone position), metres
    "small": ([4.0, 3.5, 2.7], [1.0, 1.0, 1.5], [3.0, 2.5, 1.5]),
    "medium": ([6.0, 5.0, 3.0], [1.5, 1.5, 1.5], [4.0, 3.5, 1.5]),     # the audit's room
    "large": ([9.0, 7.0, 3.5], [2.0, 2.0, 1.5], [6.5, 5.0, 1.5]),
}
ROOM_ORDER = ["small", "medium", "large"]

PREDICTIONS = {
    "R1_oracle_check": "CNN: the oracle's RT60 coefficient is positive, with the 95% CI from OLS with errors "
                       "clustered by source (t, G-1 df) excluding 0. This is the manipulation check.",
    "R2_pipeline_noise": "CNN: the pipeline's noise-gain coefficient is positive, source-clustered 95% CI "
                         "excluding 0.",
    "R3_pipeline_rt60_bound": "CNN: the upper bound of the pipeline's RT60 coefficient (source-clustered 95% CI) "
                              "is below 25% of the oracle's RT60 coefficient estimated on this corpus.",
    "P_probe": "The same three checks for the frozen PANNs probe; reported as agreement or disagreement.",
    "D_descriptive": "Not part of the decision: base-clustered OLS, LMM with base intercept (the audit's model), "
                     "nested LMM (source + base), measured-RT60 sensitivity, per-room oracle slopes, "
                     "comparison with the original corpus.",
}
ERROR_MODEL = ("Primary error model, fixed before computing: OLS acc ~ rt60_c * gain_c on per-recording accuracy "
               "(seeds averaged), cluster-robust SEs clustered by source, t distribution with G-1 df. "
               "Predictors: target RT60 and gain, centred.")
DECISION_RULE = (
    "If R1 holds, this corpus becomes the primary controlled corpus for the CNN and probe results in the paper, "
    "whatever R2 and R3 show, and the original eight-source corpus is reported in the supplement. R2 and R3 are "
    "reported as they come out: if R3 holds, the paper states that the pipeline's RT60 effect was below 25% of the "
    "oracle's under the most conservative error model; if R3 fails, the paper gives the bound and states that 25% "
    "was not excluded. If R1 fails, the corpus cannot assess reverberation, it is reported as inconclusive in the "
    "supplement, and the original corpus stays primary. The perceptual metrics, MetricGAN+ and WPE analyses stay "
    "on the original corpus.")
SELECTION_RULE = (
    "Pool: Set A + Set B (as in the audit). Exclude the eight original sources and every file sharing their "
    "(session, surah, aya). Keep files of at least 4.0 s. Keep at most one file per (session, surah, aya), the "
    "cleanest. Rank by the audit's cleanliness score and take the 24 cleanest. Room = ROOM_ORDER[k mod 3] for the "
    "k-th source in cleanliness order (k from 0).")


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
        st["parameters"] = dict(n_sources=N_SOURCES, min_duration_s=MIN_DUR_S, snr_at_gain1_db=SNR1_DB, seed=SEED,
                                rooms=ROOMS, room_order=ROOM_ORDER, rt60_levels=cfg["rt60_levels"],
                                noise_gain_levels=cfg["noise_gain_levels"], early_ms=A.EARLY_MS, seeds=A.SEEDS)
        save(st)
        log("Predictions, error model and decision rule written BEFORE computing:", STORE)
    return st


# ───────────────────────────── source selection ─────────────────────────────
_PAT = re.compile(r"^(R\d+)_S(\d+)_Surah_(\d+)_Aya([0-9\-]+)(?:_C\d+)?\.wav$", re.IGNORECASE)


def verse_key(fname):
    m = _PAT.match(os.path.basename(fname))
    return (m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)) if m else (os.path.basename(fname),)


def cleanliness(path):
    """Identical to study_config._select_cleanest's score (native rate)."""
    import librosa
    y, _ = sf.read(path)
    if y.ndim > 1:
        raise RuntimeError(f"expected mono audio: {path}")
    S = np.abs(librosa.stft(y, n_fft=1024))
    power = (S ** 2).mean(axis=0)
    n_quiet = max(1, int(0.15 * len(power)))
    return float(np.sort(power)[:n_quiet].mean())


def select_sources():
    ds = A.datasets()
    pool = ds["set_a"] + ds["set_b"]
    with open(cfg["manifest_path"], encoding="utf-8") as fh:
        original = json.load(fh)["synthetic_sources"]
    scored = sorted(((cleanliness(f), f) for f in pool), key=lambda t: t[0])
    top8 = [os.path.basename(f) for _, f in scored[:len(original)]]
    if top8 != original:                                    # same scorer as the audit, or stop
        raise RuntimeError("scorer does not reproduce the audit's eight sources -- check the AQQD files")
    banned = {verse_key(f) for f in original}
    chosen, seen, rejected = [], set(), dict(original_or_same_verse=0, too_short=0, duplicate_verse=0)
    for score, f in scored:
        k = verse_key(f)
        if os.path.basename(f) in original or k in banned:
            rejected["original_or_same_verse"] += 1
            continue
        dur = sf.info(f).duration
        if dur < MIN_DUR_S:
            rejected["too_short"] += 1
            continue
        if k in seen:
            rejected["duplicate_verse"] += 1
            continue
        seen.add(k)
        chosen.append(dict(file=os.path.basename(f), path=f, score=score, duration_s=float(dur)))
        if len(chosen) == N_SOURCES:
            break
    if len(chosen) < N_SOURCES:
        raise RuntimeError(f"only {len(chosen)} eligible sources")
    for k, c in enumerate(chosen):
        c["source"] = k
        c["room"] = ROOM_ORDER[k % len(ROOM_ORDER)]
    return chosen, rejected


def cmd_select():
    st = init()
    if "sources" not in st:
        chosen, rejected = select_sources()
        st["sources"] = [{k: v for k, v in c.items() if k != "path"} for c in chosen]
        st["selection_counts"] = rejected
        save(st)
    for c in st["sources"]:
        log(f"{c['source']:2d}  {c['room']:6s}  {c['duration_s']:5.1f} s  {10 * np.log10(c['score'] + 1e-30):7.1f} dB  {c['file']}")
    log("rejected before reaching 24:", st["selection_counts"])


# ───────────────────────────── corpus ─────────────────────────────
def simulate_rir(rt60, room):
    import pyroomacoustics as pra
    dim, src, mic = ROOMS[room]
    e_abs, max_order = pra.inverse_sabine(rt60, dim)
    r = pra.ShoeBox(dim, fs=SR, materials=pra.Material(e_abs), max_order=max_order)
    r.add_source(src)
    r.add_microphone(mic)
    r.compute_rir()
    rir = r.rir[0][0]
    return rir, float(ua._schroeder_rt60(rir, SR))


def pink(n, rng):
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.arange(len(X), dtype=float)
    f[0] = 1.0
    x = np.fft.irfft(X / np.sqrt(f), n)
    return x / (np.std(x) + 1e-20)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x) ** 2) + 1e-30))


def build():
    import librosa
    st = load()
    if "sources" not in st:
        sys.exit("run 'select' first")
    ds = A.datasets()
    paths = {os.path.basename(f): f for f in ds["set_a"] + ds["set_b"]}

    def load16(path):
        y, sr = sf.read(path)
        y = y.mean(axis=1) if y.ndim > 1 else y
        return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y

    os.makedirs(CACHE, exist_ok=True)
    items, rir_info = [], {}
    rirs = {}
    for room in ROOM_ORDER:
        for rt in cfg["rt60_levels"]:
            rir, measured = simulate_rir(rt, room)
            peak = int(np.argmax(np.abs(rir)))
            early = rir[:peak + int(A.EARLY_MS / 1000 * SR)]
            rirs[(room, rt)] = (rir, early)
            rir_info[f"{room}|{rt}"] = dict(measured_rt60=measured,
                                            late_energy_fraction=float(np.sum(rir[len(early):] ** 2) / np.sum(rir ** 2)))
    n_rt = len(cfg["rt60_levels"])
    for s in st["sources"]:
        dry = load16(paths[s["file"]])
        for j, rt in enumerate(cfg["rt60_levels"]):
            rir, early_rir = rirs[(s["room"], rt)]
            full = np.convolve(dry, rir)[:len(dry)]
            early = np.convolve(dry, early_rir)[:len(dry)]
            rng = np.random.default_rng(SEED + s["source"] * n_rt + j)          # one noise per base
            nz = pink(len(dry), rng) * rms(full) / 10 ** (SNR1_DB / 20)
            for gn in cfg["noise_gain_levels"]:
                p = {}
                for tag, sig in (("raw", full + gn * nz), ("oracle", early + gn * nz)):
                    fp = os.path.join(CACHE, f"{tag}_rt{rt}_g{gn}_{s['source']}.wav")
                    if not os.path.exists(fp):
                        sf.write(fp + ".tmp.wav", sig, SR, subtype="FLOAT")
                        os.replace(fp + ".tmp.wav", fp)
                    p[tag] = fp
                items.append(dict(rt60=rt, gain=gn, source=s["source"], room=s["room"],
                                  measured_rt60=rir_info[f"{s['room']}|{rt}"]["measured_rt60"],
                                  raw=p["raw"], oracle=p["oracle"]))
    return items, rir_info


def cmd_corpus():
    st = init()
    items, rir_info = build()
    st = load()
    st["corpus"] = dict(n_items=len(items), rir_info=rir_info)
    save(st)
    log(f"{len(items)} items;", {k: round(v["measured_rt60"], 2) for k, v in rir_info.items()})


def pairs_for(items, system):
    out = []
    for it in items:
        ya = sf.read(it["raw"])[0]
        if system == "pipeline":
            ya = ya / (np.max(np.abs(ya)) + 1e-10) * 0.95                  # the published loader's normalisation
            yb = A.get_processed("published", f"r24_rt{it['rt60']}_g{it['gain']}", "full_pipeline",
                                 it["source"], it["raw"], {})
        else:
            yb = sf.read(it["oracle"])[0]
        out.append(dict(rt60=it["rt60"], gain=it["gain"], source=it["source"], y_a=ya, y_b=yb))
    return out


def cmd_cnn():
    init()
    items, _ = build()
    for system in ("oracle", "pipeline"):
        st = load()
        res = st.setdefault("cnn", {})
        if system in res:
            continue
        log(f"\n=== CNN | {system} ===")
        r = A.pooled_generic(pairs_for(items, system), f"r24_{system}")
        res[system] = {k: r[k] for k in ("mean", "sd", "per_seed", "rt60_means", "gain_means", "cell_means",
                                         "stats", "per_recording_table") if k in r}
        save(st)
        log_coefs(robust(res[system]["per_recording_table"], items)["ols_source"])


def cmd_probe():
    import pandas as pd
    import audit_q1 as Q
    init()
    items, _ = build()
    for system in ("oracle", "pipeline"):
        st = load()
        res = st.setdefault("probe", {})
        if system in res:
            continue
        log(f"\n=== probe | {system} ===")
        ppr, meta = [], []
        for p, it in zip(pairs_for(items, system), items):
            ppr.append(A.window_pairs(p["y_a"], p["y_b"], SR, Q.MODE)[0])
            meta.append(it)
        E, y, rec, grp = Q.embed_pairs(f"r24|{system}", ppr, SR, groups_of_rec=[m["source"] for m in meta])
        r = Q.probe(E, y, rec, grp)
        rows = Q.synthetic_rows_from_probe(r, meta)
        res[system] = dict(mean=r["mean"], per_recording_table=rows,
                           rt60_means={str(rt): float(np.mean([r["acc"] for r in rows if r["rt60"] == rt]))
                                       for rt in cfg["rt60_levels"]},
                           stats=A.synthetic_stats(pd.DataFrame(rows)))
        save(st)
        log_coefs(robust(rows, items)["ols_source"])


# ───────────────────────────── statistics ─────────────────────────────
def robust(rows, items):
    import pandas as pd
    import statsmodels.formula.api as smf
    warnings.filterwarnings("ignore")                     # convergence chatter from the descriptive LMM
    meta = {(it["rt60"], it["gain"], it["source"]): it for it in items}
    d = pd.DataFrame(rows)
    d["room"] = [meta[(r.rt60, r.gain, r.source)]["room"] for r in d.itertuples()]
    d["mrt"] = [meta[(r.rt60, r.gain, r.source)]["measured_rt60"] for r in d.itertuples()]
    d["rt60_c"] = d.rt60 - d.rt60.mean()
    d["gain_c"] = d.gain - d.gain.mean()
    d["mrt_c"] = d.mrt - d.mrt.mean()

    def pack(fit, terms=("rt60_c", "gain_c", "rt60_c:gain_c")):
        ci = fit.conf_int()
        return {t: dict(estimate=float(fit.params[t]), ci95=[float(ci.loc[t, 0]), float(ci.loc[t, 1])],
                        p=float(fit.pvalues[t])) for t in terms}

    out = {}
    for cl in ("source", "base"):
        g = pd.factorize(d[cl])[0]
        f = smf.ols("acc ~ rt60_c * gain_c", d).fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
        out[f"ols_{cl}"] = dict(n_clusters=int(len(set(g))), **pack(f))
    try:
        m = smf.mixedlm("acc ~ rt60_c * gain_c", d, groups=d["source"], re_formula="1",
                        vc_formula={"base": "0+C(base)"}).fit(reml=True)
        out["lmm_nested"] = pack(m)
    except Exception as e:
        out["lmm_nested"] = {"error": repr(e)}
    g = pd.factorize(d["source"])[0]
    f = smf.ols("acc ~ mrt_c * gain_c", d).fit(cov_type="cluster", cov_kwds={"groups": g}, use_t=True)
    out["measured_rt60_ols_source"] = pack(f, ("mrt_c", "gain_c"))
    out["oracle_like_rt60_by_room"] = {}
    for room in ROOM_ORDER:
        dd = d[d.room == room]
        gg = pd.factorize(dd["source"])[0]
        ff = smf.ols("acc ~ rt60_c * gain_c", dd).fit(cov_type="cluster", cov_kwds={"groups": gg}, use_t=True)
        out["oracle_like_rt60_by_room"][room] = pack(ff, ("rt60_c",))["rt60_c"]
    return out


def log_coefs(o):
    for t in ("rt60_c", "gain_c"):
        v = o[t]
        log(f"   {t}: {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  (source-clustered, G={o['n_clusters']})")


def evaluate(res, items):
    if "oracle" not in res or "pipeline" not in res:
        return None
    ro = robust(res["oracle"]["per_recording_table"], items)
    rp = robust(res["pipeline"]["per_recording_table"], items)
    o, p = ro["ols_source"], rp["ols_source"]
    sesoi = 0.25 * o["rt60_c"]["estimate"]
    return dict(
        R1=bool(o["rt60_c"]["ci95"][0] > 0),
        R2=bool(p["gain_c"]["ci95"][0] > 0),
        R3=bool(p["rt60_c"]["ci95"][1] < sesoi),
        sesoi=sesoi,
        pipeline_upper_frac_of_oracle=p["rt60_c"]["ci95"][1] / o["rt60_c"]["estimate"],
        oracle=ro, pipeline=rp,
        lmm_base=dict(oracle=res["oracle"]["stats"].get("mixed_effects", {}).get("coefficients"),
                      pipeline=res["pipeline"]["stats"].get("mixed_effects", {}).get("coefficients")))


def cmd_stats():
    st = load()
    items, _ = build()
    out = {}
    for inst in ("cnn", "probe"):
        e = evaluate(st.get(inst, {}), items)
        if e:
            out[inst] = e
            log(f"\n=== {inst} ===  R1 {e['R1']}  R2 {e['R2']}  R3 {e['R3']}   SESOI {e['sesoi']:.4f}   "
                f"upper bound = {100 * e['pipeline_upper_frac_of_oracle']:.0f}% of oracle")
            for sysname in ("oracle", "pipeline"):
                for mdl in ("ols_source", "ols_base", "lmm_nested"):
                    v = e[sysname].get(mdl, {}).get("rt60_c")
                    if v:
                        log(f"   {sysname:8s} {mdl:11s} rt60_c {v['estimate']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]")
    if "cnn" in out:
        c = out["cnn"]
        out["decision"] = ("new corpus is primary for CNN and probe; " +
                           ("R3 held: bound below 25% under the most conservative model" if c["R3"]
                            else "R3 failed: report the bound; 25% not excluded")) if c["R1"] \
            else "R1 failed: inconclusive; original corpus stays primary"
        log("\nDECISION:", out["decision"])
    st["evaluation"] = dict(computed_at=now(), **out)
    save(st)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fns = dict(select=cmd_select, corpus=cmd_corpus, cnn=cmd_cnn, probe=cmd_probe, stats=cmd_stats)
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd]()
