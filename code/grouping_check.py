"""
grouping_check.py  -  pre-registered check: do the AQQD results hold when the cross-validation folds are grouped
by recording SESSION instead of by file?

Why. In audit.py the real datasets are split into five folds grouped by FILE. AQQD Set A and Set B come from one
reciter (R000) in 9 and 10 recording sessions, and many files are chunks (_C1, _C2, ...) of the same recording
(Set A: 46 chunk files from 17 recordings; Set B: 12 from 6). With file grouping, windows from the same recording or
the same session (same microphone, room and background noise) can sit in both the training and the test folds.
Grouping by session removes that possibility. Nothing else changes: same files, same published pipeline output,
same per-window equalisation, same CNN, seeds and probe as in the paper.

Both groupings are run here, on the same machine and code, so that the difference between them is not confounded
by hardware or software versions.

    python grouping_check.py cnn      # writes the predictions FIRST, then the CNN, session then file grouping (GPU)
    python grouping_check.py probe    # frozen PANNs CNN14 linear probe, both groupings (GPU)
    python grouping_check.py stats    # pre-registered evaluation and decision
Every command is resumable. Results: grouping_check_results.json in OUTPUT_DIR.
Put this file next to audit.py and audit_q1.py.
"""
import datetime
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit as A              # noqa: E402

log, cfg = A.log, A.cfg
SR = 16000
STORE = os.path.join(cfg["output_dir"], "grouping_check_results.json")
DATASETS = ("set_a", "set_b")
GROUPINGS = ("session", "file")          # session first: it is the question
MODE = "per_window_converged"
N_BOOT = 10000
SEED = 20261208
_SESS = re.compile(r"^(R\d+)_S(\d+)_", re.IGNORECASE)

PREDICTIONS = {
    "G1_still_detected": "CNN, session grouping: the published pipeline remains detectable on Set A and on Set B, i.e. "
                         "the lower bound of the 95% CI over the 10 seeds of the pooled accuracy is above 0.55.",
    "G2_noise_floor": "CNN, session grouping: per-recording accuracy (mean of 10 seeds) rises with the recording's noise "
                      "floor on Set A and on Set B, i.e. the seed-averaged Pearson r has a 95% CI (Fisher z) above 0.",
    "P_probe": "G1 and G2 repeated with the frozen PANNs probe (bootstrap CI of r); reported as agreement or "
               "disagreement with the CNN.",
    "X_descriptive": "Not part of the decision: accuracy and r under file grouping (this run); the difference session "
                     "minus file in accuracy and in r, as the size of any inflation from file grouping; the number of "
                     "folds and the share of recordings in the largest session; Spearman rho.",
}
ERROR_MODEL = ("CNN: pooled accuracy per seed (mean over folds), t-based 95% CI over the 10 seeds; per-recording "
               "accuracy averaged over seeds; Pearson r between noise floor and per-recording accuracy with a Fisher-z "
               "95% CI, as in audit.py phase 6. Probe: deterministic; per-recording accuracy; Pearson r with a "
               f"bootstrap CI over recordings ({N_BOOT} resamples), as in audit_q1.py. Folds: GroupKFold, "
               "min(5, number of groups) folds, groups = recording session (R###_S#) or file.")
DECISION_RULE = (
    "If G1 and G2 hold on both datasets: the paper adopts session grouping for AQQD as its primary analysis, reports "
    "the new numbers, and gives the file-grouped numbers and their difference in the supplement. If G1 holds but G2 "
    "fails on a dataset: the noise-floor claim is restricted to the datasets where it holds, and the text says so. If "
    "G1 fails on a dataset: detectability on that dataset is not shown under session grouping, and the real-data "
    "claims are revised to rest on what holds. The results are reported whatever they show. No setting is changed "
    "and re-run as a confirmatory result.")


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


def session_of(fname):
    m = _SESS.match(os.path.basename(fname))
    if not m:
        raise RuntimeError(f"no session in file name: {fname}")
    return f"{m.group(1).upper()}_S{int(m.group(2))}"


def datasets():
    ds = A.datasets()
    if len(ds["set_a"]) != 100 or len(ds["set_b"]) != 104:
        sys.exit(f"STOP: Set A / Set B should have 100 / 104 files, found {len(ds['set_a'])} / {len(ds['set_b'])}. "
                 "Check AQQD_DIR and the manifest.")
    return {d: ds[d] for d in DATASETS}


def init():
    st = load()
    if "predictions" not in st:
        ds = datasets()
        sess = {}
        for d, files in ds.items():
            names = [session_of(p) for p in files]
            counts = {s: names.count(s) for s in sorted(set(names))}
            sess[d] = dict(n_sessions=len(counts), sizes=counts,
                           largest_share=max(counts.values()) / len(names))
        st["predictions"] = dict(written_at=now(), items=PREDICTIONS, error_model=ERROR_MODEL,
                                 decision_rule=DECISION_RULE)
        st["parameters"] = dict(datasets=list(DATASETS), groupings=list(GROUPINGS), matching=MODE, seeds=A.SEEDS,
                                cnn="audit.py paper CNN", probe="audit_q1.py PANNs CNN14 linear probe",
                                sessions=sess, n_boot=N_BOOT, seed=SEED)
        save(st)
        log("Predictions, error model and decision rule written BEFORE computing:", STORE)
        for d, s in sess.items():
            log(f"   {d}: {s['n_sessions']} sessions, largest holds {100 * s['largest_share']:.0f}% of the files")
    return st


def window_pairs(dname, files):
    ppr = []
    for i, p in enumerate(files):
        y, _ = A.read_raw(p, "published")
        yp = A.get_processed("published", dname, "full_pipeline", i, p, {})
        ppr.append(A.window_pairs(y, yp, SR, MODE)[0])
    return ppr


def group_ids(files, grouping, rec):
    """rec: recording index of every window (from cnn_samples / embed_pairs)."""
    if grouping == "file":
        return np.asarray(rec).copy()
    names = [session_of(p) for p in files]
    ids = {s: k for k, s in enumerate(sorted(set(names)))}
    per_file = np.array([ids[s] for s in names])
    return per_file[np.asarray(rec)]


# ───────────────────────────── instruments ─────────────────────────────
def cmd_cnn():
    init()
    ds = datasets()
    for d, files in ds.items():
        todo = [g for g in GROUPINGS if f"{d}|{g}" not in load().get("cnn", {})]
        if not todo:
            continue
        log(f"\n=== CNN | {d} : building windows ===")
        X, y, rec = A.cnn_samples(window_pairs(d, files), SR)
        for g in todo:
            key = f"{d}|{g}"
            grp = group_ids(files, g, rec)
            log(f"\n=== CNN | {key} | {len(np.unique(grp))} groups ===")
            r = A.run_cnn(X, y, grp, tag=key, rec=rec)
            prs = r["per_recording_by_seed"]
            st = load()
            st.setdefault("cnn", {})[key] = dict(
                mean=r["mean"], sd=r["sd"], ci95=r["ci95"], per_seed=r["per_seed"], n_groups=r["n_groups"],
                recordings=[os.path.basename(p) for p in files],
                per_recording_by_seed=[prs.get(i, prs.get(str(i))) for i in range(len(files))])
            save(st)
            log(f"{key}: mean {r['mean']:.4f}  95% CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")


def cmd_probe():
    import audit_q1 as Q
    init()
    ds = datasets()
    for d, files in ds.items():
        todo = [g for g in GROUPINGS if f"{d}|{g}" not in load().get("probe", {})]
        if not todo:
            continue
        E, y, rec, _ = Q.embed_pairs(f"gc|{d}|full_pipeline", window_pairs(d, files), SR)
        for g in todo:
            key = f"{d}|{g}"
            r = Q.probe(E, y, rec, group_ids(files, g, rec))
            st = load()
            st.setdefault("probe", {})[key] = dict(
                mean=r["mean"], per_recording_mean=r["per_recording_mean"], n_groups=r["n_groups"],
                recordings=[os.path.basename(p) for p in files],
                per_recording=[r["per_recording"].get(i, r["per_recording"].get(str(i))) for i in range(len(files))])
            save(st)
            log(f"probe {key}: mean {r['mean']:.4f}  per-recording {r['per_recording_mean']:.4f}")


# ───────────────────────────── statistics ─────────────────────────────
def boot_diff(a, b, rng):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = d[rng.integers(0, len(d), size=(N_BOOT, len(d)))].mean(axis=1)
    return dict(mean=float(d.mean()), ci95=[float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))])


def cmd_stats():
    import audit_q1 as Q
    st = load()
    ds = datasets()
    nf = st.setdefault("noise_floor_db", {})
    for d, files in ds.items():
        if len(nf.get(d, {})) != len(files):
            nf[d] = {os.path.basename(p): A.noise_floor_db(*A.read_raw(p, "published")) for p in files}
    save(st)
    rng = np.random.default_rng(SEED)
    ev = dict(computed_at=now())
    for inst in ("cnn", "probe"):
        res = st.get(inst, {})
        if not all(f"{d}|{g}" in res for d in DATASETS for g in GROUPINGS):
            log(f"{inst}: not complete, skipped")
            continue
        out = {}
        for d in DATASETS:
            x = [nf[d][f] for f in res[f"{d}|session"]["recordings"]]
            o = {}
            for g in GROUPINGS:
                r = res[f"{d}|{g}"]
                if inst == "cnn":
                    acc = np.array(r["per_recording_by_seed"], float)          # (n_rec, n_seeds)
                    c = A.corr_block(x, acc)
                    o[g] = dict(mean=r["mean"], ci95=r["ci95"], per_recording_mean=float(acc.mean()),
                                r=c["seed_averaged_r"], r_ci95=c["seed_averaged_r_ci95"],
                                mean_of_seeds_r=c["mean_of_seeds_r"], spearman=c["spearman_rho"],
                                n_groups=r["n_groups"], per_rec=acc.mean(axis=1).tolist())
                else:
                    acc = np.array(r["per_recording"], float)
                    c = Q.boot_r_ci(x, acc)
                    o[g] = dict(mean=r["mean"], per_recording_mean=float(acc.mean()), r=c["r"], r_ci95=c["ci95"],
                                n_groups=r["n_groups"], per_rec=acc.tolist())
            s = o["session"]
            o["G1"] = bool(s["ci95"][0] > 0.55) if inst == "cnn" else bool(s["mean"] > 0.55)
            o["G2"] = bool(s["r_ci95"][0] > 0)
            o["session_minus_file"] = dict(accuracy=boot_diff(o["session"]["per_rec"], o["file"]["per_rec"], rng),
                                           r=o["session"]["r"] - o["file"]["r"])
            out[d] = o
            log(f"\n[{inst} | {d}]")
            for g in GROUPINGS:
                v = o[g]
                ci = f" [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]" if "ci95" in v else ""
                log(f"   {g:8s} acc {v['mean']:.3f}{ci}  groups {v['n_groups']:3d}  "
                    f"r(NF) {v['r']:+.3f} [{v['r_ci95'][0]:+.3f}, {v['r_ci95'][1]:+.3f}]")
            dd = o["session_minus_file"]
            log(f"   session - file: accuracy {100 * dd['accuracy']['mean']:+.1f} points "
                f"[{100 * dd['accuracy']['ci95'][0]:+.1f}, {100 * dd['accuracy']['ci95'][1]:+.1f}], r {dd['r']:+.3f}"
                f"   ->  G1 {o['G1']}  G2 {o['G2']}")
        ev[inst] = out
    if "cnn" in ev:
        c = ev["cnn"]
        g1 = all(c[d]["G1"] for d in DATASETS)
        g2 = all(c[d]["G2"] for d in DATASETS)
        if g1 and g2:
            ev["decision"] = "G1 and G2 hold on both datasets: adopt session grouping for AQQD; claims stand with new numbers"
        elif g1:
            ev["decision"] = ("G1 holds, G2 fails on " + ", ".join(d for d in DATASETS if not c[d]["G2"]) +
                              ": restrict the noise-floor claim accordingly")
        else:
            ev["decision"] = ("G1 fails on " + ", ".join(d for d in DATASETS if not c[d]["G1"]) +
                              ": revise the real-data claims")
        if "probe" in ev:
            ev["probe_agrees"] = {d: dict(G1=ev["probe"][d]["G1"] == c[d]["G1"], G2=ev["probe"][d]["G2"] == c[d]["G2"])
                                  for d in DATASETS}
        log("\nDECISION:", ev["decision"])
    st["evaluation"] = ev
    save(st)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    fns = dict(cnn=cmd_cnn, probe=cmd_probe, stats=cmd_stats)
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd]()
