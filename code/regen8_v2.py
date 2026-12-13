"""
regen8_v2.py  -  pre-registered rerun of the eight-source controlled corpus with one noise file per base.

Why. In audit.py (regen_corpus) the 40 bases (5 RT60 x 8 sources) took their additive signal from the 25 noisiest
AQQD recordings in turn (noisiest[b % 25]), so 15 noise files were used twice, for two DIFFERENT sources. Because the
CNN and the probe are cross-validated by source, the same noise could appear in a training fold and in a test fold.
This rerun gives every base its own noise file, as the code comment in audit.py already intended.

What changes, and nothing else:
  bases 0-24  keep exactly the noise file they had (noisiest[b], the 25 noisiest recordings);
  bases 25-39 get the next 15 noisiest recordings (ranks 26-40) instead of reusing files 0-14.
Same sources (the 8 cleanest), same room, RT60s, gains, mixing rule, oracle, pipeline, CNN, seeds, probe, metrics.
New file names (cache 'regen16k_v2', processed-audio tag 'regen2_') so no old output is reused.

    python regen8_v2.py check     # writes predictions FIRST; checks packages and the noise assignment (CPU)
    python regen8_v2.py corpus    # builds the 200 items + oracle twins (CPU)
    python regen8_v2.py cnn       # audit CNN: oracle, pipeline, MetricGAN+, WPE-100 (GPU)
    python regen8_v2.py probe     # PANNs probe, same four systems (GPU)
    python regen8_v2.py metrics   # PESQ-WB, ESTOI, SI-SDR, SRMR against the dry source (CPU)
    python regen8_v2.py stats     # mixed models, as in the paper, and comparison with the old corpus
Every command is resumable. Results: regen8_v2_results.json in OUTPUT_DIR.
Put this file next to audit.py and audit_q1.py.
"""
import datetime
import json
import os
import sys

import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as A              # noqa: E402

log, cfg, ua = A.log, A.cfg, A.ua
SR = A.REGEN_SR
STORE = os.path.join(cfg["output_dir"], "regen8_v2_results.json")
CDIR = os.path.join(A.CACHE, "regen16k_v2")
TAG = "regen2"
SYSTEMS = ["oracle", "pipeline", "metricgan", "wpe_fixed_t100"]
METRIC_SYSTEMS = ["oracle", "pipeline", "stage2_only", "metricgan", "wpe_fixed_t100"]
PROCESSED = {"pipeline": "full_pipeline", "stage2_only": "stage2_only", "metricgan": "metricgan",
             "wpe_fixed_t100": "wpe_fixed_t100"}

PREDICTIONS = {
    "R_replication": "Every analysis of the eight-source corpus in the paper (CNN and probe for the oracle, the published "
                     "pipeline, MetricGAN+ and WPE with 100 taps; PESQ-WB, ESTOI, SI-SDR and SRMR changes for the oracle, "
                     "the pipeline, Stage 2 alone, MetricGAN+ and WPE) is repeated unchanged on the corrected corpus.",
    "O1_oracle": "CNN: the oracle's RT60 coefficient is positive (mixed model, 95% CI excluding 0). Manipulation check.",
    "O2_pipeline": "CNN: the pipeline's noise-gain coefficient is positive (CI excluding 0) and its RT60 coefficient is "
                   "below the oracle's (point estimate).",
    "X_descriptive": "Not a decision: every coefficient and metric change, old corpus vs corrected corpus.",
}
ERROR_MODEL = "As in the paper: A.synthetic_stats (centred RT60 x gain, random intercept per base) on per-recording rows."
DECISION_RULE = (
    "The corrected corpus REPLACES the old one in the paper and the supplement for every analysis listed in "
    "R_replication, whatever the results. If O1 fails, the corpus cannot assess reverberation and its reverberation "
    "results are reported as inconclusive. No setting is changed and re-run as a confirmatory result.")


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


# ───────────────────────────── noise assignment ─────────────────────────────
def scored_pool(ds):
    """The audit's cleanliness score (study_config._select_cleanest), for the whole pool, ascending."""
    import librosa
    out = []
    for f in ds["set_a"] + ds["set_b"]:
        y, _ = sf.read(f)
        S = np.abs(librosa.stft(y, n_fft=1024))
        power = (S ** 2).mean(axis=0)
        out.append((float(np.sort(power)[:max(1, int(0.15 * len(power)))].mean()), f))
    out.sort(key=lambda t: t[0])
    return out


def assignment(st, ds):
    if "assignment" in st:
        return st["assignment"]
    n_rep = cfg["n_synthetic_replicates"]
    n_bases = len(cfg["rt60_levels"]) * n_rep
    sc = scored_pool(ds)
    cleanest = [os.path.basename(f) for _, f in sc[:n_rep]]
    with open(cfg["manifest_path"], encoding="utf-8") as fh:
        expected = json.load(fh).get("synthetic_sources")
    if expected and cleanest != expected:
        sys.exit("STOP: the eight cleanest files do not match data/manifest.json -- check the AQQD files")
    old25 = [f for _, f in sc[-25:]]                          # exactly study_config's 'noisiest'
    extra = [f for _, f in sc[-25 - (n_bases - 25):-25]]      # the next noisiest, ranks 26..40
    noise = [old25[b] if b < 25 else extra[b - 25] for b in range(n_bases)]
    names = [os.path.basename(f) for f in noise]
    if len(set(names)) != n_bases:
        sys.exit("STOP: noise files are not all distinct")
    if set(names) & set(cleanest):
        sys.exit("STOP: a noise file is also a source")
    old = [os.path.basename(old25[b % 25]) for b in range(n_bases)]
    st["assignment"] = dict(sources=cleanest, noise=names, old_noise=old,
                            changed_bases=[b for b in range(n_bases) if names[b] != old[b]],
                            noise_scores_db=[float(10 * np.log10(s + 1e-30)) for s, _ in sc[-40:]])
    save(st)
    return st["assignment"]


def corpus(ds, st):
    import librosa
    asg = assignment(st, ds)
    pool = {os.path.basename(p): p for p in ds["set_a"] + ds["set_b"]}

    def load16(path):
        y, sr = sf.read(path)
        y = y.mean(axis=1) if y.ndim > 1 else y
        return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y

    os.makedirs(CDIR, exist_ok=True)
    items, rir_info, b = [], {}, 0
    for rt in cfg["rt60_levels"]:
        rir, measured = ua._simulate_rir(rt, SR)
        peak = int(np.argmax(np.abs(rir)))
        rir_early = rir[:peak + int(A.EARLY_MS / 1000 * SR)]
        rir_info[str(rt)] = dict(measured_rt60=float(measured), peak=peak,
                                 late_energy_fraction=float(np.sum(rir[len(rir_early):] ** 2) / np.sum(rir ** 2)))
        for i, src in enumerate(asg["sources"]):
            dry = load16(pool[src])
            noise = np.resize(load16(pool[asg["noise"][b]]), len(dry))
            full = np.convolve(dry, rir)[:len(dry)]
            early = np.convolve(dry, rir_early)[:len(dry)]
            for gn in cfg["noise_gain_levels"]:
                p = {}
                for tag, sig in (("raw", full + gn * noise), ("oracle", early + gn * noise)):
                    fp = os.path.join(CDIR, f"{tag}_rt{rt}_g{gn}_{i}.wav")
                    if not os.path.exists(fp):
                        sf.write(fp + ".tmp.wav", sig, SR, subtype="FLOAT")
                        os.replace(fp + ".tmp.wav", fp)
                    p[tag] = fp
                items.append(dict(rt60=rt, gain=gn, source=i, base=b, raw=p["raw"], oracle=p["oracle"]))
            b += 1
    return items, rir_info


def output(it, system):
    """(y_a, y_b) exactly as audit.py phase 8 / audit_q1.py generality pair them."""
    ya = sf.read(it["raw"])[0]
    if system == "oracle":
        return ya, sf.read(it["oracle"])[0]
    ya = ya / (np.max(np.abs(ya)) + 1e-10) * 0.95
    return ya, processed(it, system)


def processed(it, system, tries=10):
    import time
    name = PROCESSED[system]
    for k in range(tries):
        try:
            return A.get_processed("published", f"{TAG}_rt{it['rt60']}_g{it['gain']}", name, it["source"], it["raw"], {})
        except PermissionError:
            time.sleep(k + 1)
    return A.get_processed("published", f"{TAG}_rt{it['rt60']}_g{it['gain']}", name, it["source"], it["raw"], {})


# ───────────────────────────── commands ─────────────────────────────
def init():
    st = load()
    if "predictions" not in st:
        st["predictions"] = dict(written_at=now(), items=PREDICTIONS, error_model=ERROR_MODEL,
                                 decision_rule=DECISION_RULE)
        save(st)
        log("Predictions, error model and decision rule written BEFORE computing:", STORE)
    return st


def cmd_check():
    import importlib.util
    st = init()
    for mod in ("torch", "pyroomacoustics", "nara_wpe", "speechbrain", "panns_inference", "pesq", "pystoi",
                "srmrpy", "statsmodels"):
        log(f"   {mod:16s} {'ok' if importlib.util.find_spec(mod) else 'MISSING'}")
    asg = assignment(st, A.datasets())
    log("sources:", asg["sources"])
    log(f"40 distinct noise files; bases whose noise changes: {asg['changed_bases']}")


def cmd_corpus():
    st = init()
    items, info = corpus(A.datasets(), st)
    st = load()
    st["corpus"] = dict(n_items=len(items), rir_info=info)
    save(st)
    log(f"{len(items)} items; measured RT60:", {k: round(v["measured_rt60"], 3) for k, v in info.items()})


def cmd_cnn():
    st = init()
    items, _ = corpus(A.datasets(), st)
    for system in SYSTEMS:
        if system in load().get("cnn", {}):
            continue
        if system == "metricgan":
            import audit_q1  # noqa: F401  (registers the MetricGAN+ system in A.SYSTEMS)
        log(f"\n=== CNN | {system} ===")
        pairs = [dict(rt60=it["rt60"], gain=it["gain"], source=it["source"],
                      **dict(zip(("y_a", "y_b"), output(it, system)))) for it in items]
        r = A.pooled_generic(pairs, f"{TAG}_{system}")
        st = load()
        st.setdefault("cnn", {})[system] = {k: r[k] for k in ("mean", "sd", "per_seed", "rt60_means", "gain_means",
                                                              "cell_means", "stats", "per_recording_table")}
        save(st)


def cmd_probe():
    import pandas as pd
    import audit_q1 as Q
    st = init()
    items, _ = corpus(A.datasets(), st)
    for system in SYSTEMS:
        if system in load().get("probe", {}):
            continue
        log(f"\n=== probe | {system} ===")
        ppr = [A.window_pairs(*output(it, system), SR, Q.MODE)[0] for it in items]
        E, y, rec, grp = Q.embed_pairs(f"{TAG}|{system}", ppr, SR, groups_of_rec=[it["source"] for it in items])
        r = Q.probe(E, y, rec, grp)
        rows = Q.synthetic_rows_from_probe(r, items)
        df = pd.DataFrame(rows)
        st = load()
        st.setdefault("probe", {})[system] = dict(
            mean=r["mean"], per_recording_table=rows,
            rt60_means={str(rt): float(df[df.rt60 == rt].acc.mean()) for rt in cfg["rt60_levels"]},
            gain_means={str(g): float(df[df.gain == g].acc.mean()) for g in cfg["noise_gain_levels"]},
            stats=A.synthetic_stats(df))
        save(st)


def cmd_metrics():
    import audit_q1 as Q
    st = init()
    ds = A.datasets()
    items, info = corpus(ds, st)
    pool = {os.path.basename(p): p for p in ds["set_a"] + ds["set_b"]}
    srcs = load()["assignment"]["sources"]
    rows = st.setdefault("metric_rows", [])
    done = {(r["rt60"], r["gain"], r["source"]) for r in rows}
    dry = {}
    for n, it in enumerate(items):
        k = (it["rt60"], it["gain"], it["source"])
        if k in done:
            continue
        if it["source"] not in dry:
            dry[it["source"]] = Q.load16(pool[srcs[it["source"]]])
        d = dry[it["source"]]
        ref = np.concatenate([np.zeros(info[str(it["rt60"])]["peak"]), d])[:len(d)]
        sig = {"raw": sf.read(it["raw"])[0], "oracle": sf.read(it["oracle"])[0]}
        for s in METRIC_SYSTEMS[1:]:
            if s == "metricgan":
                import audit_q1  # noqa: F401
            sig[s] = processed(it, s)
        m = min([len(ref)] + [len(v) for v in sig.values()])
        row = dict(rt60=it["rt60"], gain=it["gain"], source=it["source"], base=f"{it['rt60']}_{it['source']}")
        for lab, v in sig.items():
            for mk, val in Q.intrusive(ref[:m], np.asarray(v[:m], dtype=np.float64)).items():
                row[f"{lab}|{mk}"] = val
        rows.append(row)
        if len(rows) % 10 == 0:
            save(st)
            log(f"   metrics {len(rows)}/{len(items)}")
    save(st)


def cmd_stats():
    import pandas as pd
    st = load()
    ev = dict(computed_at=now())
    coef = lambda s: {c: v for c, v in s.get("mixed_effects", {}).get("coefficients", {}).items() if c != "Intercept"}
    for inst in ("cnn", "probe"):
        ev[inst] = {s: dict(mean=v["mean"], coefficients=coef(v["stats"])) for s, v in st.get(inst, {}).items()}
    c = ev["cnn"]
    if "oracle" in c and "pipeline" in c:
        o, p = c["oracle"]["coefficients"], c["pipeline"]["coefficients"]
        ev["O1"] = bool(o["rt60_c"]["ci95"][0] > 0)
        ev["O2"] = bool(p["gain_c"]["ci95"][0] > 0 and p["rt60_c"]["estimate"] < o["rt60_c"]["estimate"])
    if st.get("metric_rows"):
        df = pd.DataFrame(st["metric_rows"])
        ms = {}
        for m in ("pesq_wb", "estoi", "si_sdr", "srmr"):
            for s in METRIC_SYSTEMS:
                d = df[["rt60", "gain", "source", "base"]].copy()
                d["acc"] = df[f"{s}|{m}"] - df[f"raw|{m}"]
                d = d.dropna()
                ms[f"{s}|{m}"] = dict(mean_delta=float(d.acc.mean()), coefficients=coef(A.synthetic_stats(d)))
        ev["metrics"] = ms
    st["evaluation"] = ev
    save(st)
    for inst in ("cnn", "probe"):
        for s, v in ev[inst].items():
            t = "  ".join(f"{k}={x['estimate']:+.4f}[{x['ci95'][0]:+.4f},{x['ci95'][1]:+.4f}]"
                          for k, x in v["coefficients"].items() if k in ("rt60_c", "gain_c"))
            log(f"{inst:5s} {s:15s} mean {v['mean']:.4f}  {t}")
    if "O1" in ev:
        log(f"\nO1 (oracle RT60 > 0): {ev['O1']}   O2 (pipeline noise > 0, RT60 below oracle): {ev['O2']}")
    for k, v in ev.get("metrics", {}).items():
        t = "  ".join(f"{a}={x['estimate']:+.3f}" for a, x in v["coefficients"].items() if a in ("rt60_c", "gain_c"))
        log(f"metric {k:24s} delta {v['mean_delta']:+.3f}  {t}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fns = dict(check=cmd_check, corpus=cmd_corpus, cnn=cmd_cnn, probe=cmd_probe, metrics=cmd_metrics, stats=cmd_stats)
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd]()
