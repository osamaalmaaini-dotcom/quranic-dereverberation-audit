"""
session_generality.py  -  pre-registered rerun, on AQQD Set A and Set B, of the analyses that the paper still runs
with cross-validation grouped by FILE: MetricGAN+ (energy-only controls, CNN, probe) and the energy-only controls
of the published pipeline. Here every fold is grouped by recording SESSION, as for the pipeline in grouping_check.py.

Nothing else changes: same files, same cached MetricGAN+ and pipeline outputs, same per-window equalisation,
same CNN, seeds and probe. The negative controls (pairs of unrelated recordings) are not rerun: each pair joins
two recordings, so they stay grouped by pair, and the paper says so.

    python session_generality.py energy   # writes the predictions FIRST, then energy-only controls (CPU)
    python session_generality.py cnn      # MetricGAN+ CNN, 10 seeds (GPU)
    python session_generality.py probe    # MetricGAN+ PANNs probe (GPU)
    python session_generality.py stats    # pre-registered evaluation and decision
Every command is resumable. Results: session_generality_results.json in OUTPUT_DIR.
Put this file next to audit.py, audit_q1.py and grouping_check.py.
"""
import datetime
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as A               # noqa: E402
import audit_q1 as Q            # noqa: E402  (registers the MetricGAN+ system)
import grouping_check as GC     # noqa: E402  (session names and session groups)

log, cfg = A.log, A.cfg
SR = 16000
MODE = "per_window_converged"
DATASETS = ("set_a", "set_b")
STORE = os.path.join(cfg["output_dir"], "session_generality_results.json")

# values in the submitted manuscript (file-grouped), kept for the comparison only
PAPER = dict(mg_cnn=dict(set_a=0.950, set_b=0.830), mg_r=dict(set_a=0.16, set_b=-0.07),
             mg_probe=dict(set_a=0.939, set_b=0.929), energy_max=0.509)

PREDICTIONS = {
    "E_energy": "Energy-only models (abs7 and tilt6, linear and MLP), session grouping, for MetricGAN+ and for the "
                "published pipeline on Set A and Set B: every accuracy is at most 0.55.",
    "M1_detected": "MetricGAN+, CNN, session grouping: the lower bound of the 95% CI over the 10 seeds of the pooled "
                   "accuracy is above 0.55 on Set A and on Set B.",
    "M2_no_nf_relation_set_b": "MetricGAN+, CNN, session grouping, Set B: the 95% CI (Fisher z) of the seed-averaged "
                               "Pearson r between noise floor and per-recording accuracy includes 0 or lies below it.",
    "P_probe": "M1 and M2 repeated with the PANNs probe (bootstrap CI of r); reported as agreement or disagreement.",
    "X_descriptive": "Not part of the decision: Set A r for MetricGAN+ (near ceiling in the paper); the change from "
                     "the manuscript's file-grouped values.",
}
ERROR_MODEL = ("As in grouping_check.py. CNN: pooled accuracy per seed, t-based 95% CI over the 10 seeds; "
               "per-recording accuracy averaged over seeds; Pearson r with a Fisher-z 95% CI (audit.py corr_block). "
               "Probe: deterministic; Pearson r with a bootstrap CI over recordings (audit_q1.py boot_r_ci). "
               "Energy-only: audit.py evaluate, folds grouped by session. GroupKFold, min(5, sessions) folds.")
DECISION_RULE = (
    "The paper reports the session-grouped values in place of the file-grouped ones, whatever they show, and the "
    "methods sentence drops 'on AQQD, the comparison systems and controls were grouped by file' (keeping that the "
    "negative controls are grouped by pair). If E fails: the affected result is flagged in the text, as the paper's "
    "rule for energy controls requires. If M1 fails on a set: MetricGAN+ is not shown to be detectable there. If M2 "
    "fails (a positive noise-floor relation for MetricGAN+ on Set B): the sentence that MetricGAN+ showed no relation "
    "to the noise floor, and the conclusion drawn from it, are revised. No setting is changed and re-run.")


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
                                 decision_rule=DECISION_RULE, manuscript_values=PAPER)
        st["parameters"] = dict(datasets=list(DATASETS), grouping="session", matching=MODE, seeds=A.SEEDS)
        save(st)
        log("Predictions, error model and decision rule written BEFORE computing:", STORE)
    return st


def system_output(dname, system, i, p, tries=10):
    import time
    label = "full_pipeline" if system == "pipeline" else "metricgan"
    for k in range(tries):
        try:
            return A.get_processed("published", dname, label, i, p, {})
        except PermissionError:
            time.sleep(k + 1)
    return A.get_processed("published", dname, label, i, p, {})


def window_pairs(dname, files):
    ppr = []
    for i, p in enumerate(files):
        y, _ = A.read_raw(p, "published")
        ppr.append(A.window_pairs(y, system_output(dname, "metricgan", i, p), SR, MODE)[0])
    return ppr


def session_of_index(files):
    names = [GC.session_of(p) for p in files]
    ids = {s: k for k, s in enumerate(sorted(set(names)))}
    return np.array([ids[s] for s in names])


# ───────────────────────────── commands ─────────────────────────────
def cmd_energy():
    init()
    ds = GC.datasets()
    for d, files in ds.items():
        sess = session_of_index(files)
        for system in ("metricgan", "pipeline"):
            key = f"{d}|{system}"
            if key in load().get("energy", {}):
                continue
            fps = []
            for i, p in enumerate(files):
                y, _ = A.read_raw(p, "published")
                fps.append(A.pair_features(y, system_output(d, system, i, p), SR, MODE))
            X, yy, g = A.stack(fps)
            r = A.evaluate(X, yy, sess[g])
            st = load(); st.setdefault("energy", {})[key] = r; save(st)
            A.show(f"energy | {key} | session", r)


def cmd_cnn():
    init()
    for d, files in GC.datasets().items():
        if d in load().get("cnn", {}):
            continue
        X, y, rec = A.cnn_samples(window_pairs(d, files), SR)
        grp = GC.group_ids(files, "session", rec)
        log(f"\n=== MetricGAN+ CNN | {d} | {len(np.unique(grp))} sessions ===")
        r = A.run_cnn(X, y, grp, tag=f"sg|{d}|metricgan", rec=rec)
        prs = r["per_recording_by_seed"]
        st = load()
        st.setdefault("cnn", {})[d] = dict(
            mean=r["mean"], sd=r["sd"], ci95=r["ci95"], per_seed=r["per_seed"], n_groups=r["n_groups"],
            recordings=[os.path.basename(p) for p in files],
            per_recording_by_seed=[prs.get(i, prs.get(str(i))) for i in range(len(files))])
        save(st)
        log(f"{d}: mean {r['mean']:.4f}  95% CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")


def cmd_probe():
    init()
    for d, files in GC.datasets().items():
        if d in load().get("probe", {}):
            continue
        E, y, rec, _ = Q.embed_pairs(f"sg|{d}|metricgan", window_pairs(d, files), SR)
        r = Q.probe(E, y, rec, GC.group_ids(files, "session", rec))
        st = load()
        st.setdefault("probe", {})[d] = dict(
            mean=r["mean"], per_recording_mean=r["per_recording_mean"], n_groups=r["n_groups"],
            recordings=[os.path.basename(p) for p in files],
            per_recording=[r["per_recording"].get(i, r["per_recording"].get(str(i))) for i in range(len(files))])
        save(st)
        log(f"probe {d}: mean {r['mean']:.4f}  per-recording {r['per_recording_mean']:.4f}")


def cmd_stats():
    st = load()
    ds = GC.datasets()
    nf = st.setdefault("noise_floor_db", {})
    for d, files in ds.items():
        if len(nf.get(d, {})) != len(files):
            nf[d] = {os.path.basename(p): A.noise_floor_db(*A.read_raw(p, "published")) for p in files}
    save(st)
    ev = dict(computed_at=now())
    if "energy" in st and len(st["energy"]) == 4:
        mx = {k: max(max(v[f]["linear"], v[f]["mlp_mean"]) for f in ("abs7", "tilt6")) for k, v in st["energy"].items()}
        ev["energy_max"] = mx
        ev["E"] = bool(max(mx.values()) <= 0.55)
        log("energy-only maxima:", {k: round(v, 4) for k, v in mx.items()}, "-> E", ev["E"])
    for inst in ("cnn", "probe"):
        if not all(d in st.get(inst, {}) for d in DATASETS):
            log(f"{inst}: not complete, skipped")
            continue
        out = {}
        for d in DATASETS:
            r = st[inst][d]
            x = [nf[d][f] for f in r["recordings"]]
            if inst == "cnn":
                acc = np.array(r["per_recording_by_seed"], float)
                c = A.corr_block(x, acc)
                o = dict(mean=r["mean"], ci95=r["ci95"], per_recording_mean=float(acc.mean()),
                         r=c["seed_averaged_r"], r_ci95=c["seed_averaged_r_ci95"])
                o["M1"] = bool(r["ci95"][0] > 0.55)
            else:
                acc = np.array(r["per_recording"], float)
                c = Q.boot_r_ci(x, acc)
                o = dict(mean=r["mean"], per_recording_mean=float(acc.mean()), r=c["r"], r_ci95=c["ci95"])
                o["M1"] = bool(r["mean"] > 0.55)
            if d == "set_b":
                o["M2"] = bool(o["r_ci95"][0] <= 0)
            out[d] = o
            ci = f" [{o['ci95'][0]:.3f}, {o['ci95'][1]:.3f}]" if "ci95" in o else ""
            log(f"[{inst} | {d}] acc {o['mean']:.3f}{ci}  r(NF) {o['r']:+.3f} "
                f"[{o['r_ci95'][0]:+.3f}, {o['r_ci95'][1]:+.3f}]  M1 {o['M1']}" + (f"  M2 {o['M2']}" if "M2" in o else ""))
        ev[inst] = out
    st["evaluation"] = ev
    save(st)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fns = dict(energy=cmd_energy, cnn=cmd_cnn, probe=cmd_probe, stats=cmd_stats)
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd]()
