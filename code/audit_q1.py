"""
audit_q1.py -- second instrument, perceptual/functional correlates, Stage 4 in context.

Run from the code/ folder after audit.py (all phases):

    python audit_q1.py check        (installs nothing; reports what is available; downloads models)
    python audit_q1.py stage4ctx    (CNN: Stages 1+2+3 without Griffin-Lim; window counts)
    python audit_q1.py panns        (second classifier: frozen PANNs CNN14 + linear probe)
    python audit_q1.py synth        (PESQ-WB / ESTOI / SI-SDR / SRMR against the dry source)
    python audit_q1.py dnsmos       (DNSMOS P.835 and UTMOS on the real recordings)
    python audit_q1.py asr          (Qur'anic ASR, character error rate, AQQD)

Every command first writes its predictions and decision rules into the results file, then
computes. Results go to the same results file as audit.py, under the key "q1_v3".
Every command is resumable: finished conditions are skipped when a command is re-run.
Same 10 seeds, manifest, per-window equalisation and grouped CV as audit.py.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import re
import sys
import types
import unicodedata
import urllib.request
import warnings

import numpy as np
import soundfile as sf
import librosa

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
import audit as A                                     # noqa: E402  (same config, cache, seeds, CNN)

from sklearn.linear_model import LogisticRegression   # noqa: E402
from sklearn.preprocessing import StandardScaler      # noqa: E402
from sklearn.model_selection import GroupKFold        # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
log, cfg, SEEDS = A.log, A.cfg, A.SEEDS
SR = 16000
KEY = "q1_v3"
MODE = "per_window_converged"
CACHE3 = os.path.join(cfg["output_dir"], "_audit_v3_cache")
N_BOOT = 10000

# Stage 4 in context: the full pipeline with Griffin-Lim switched off (Stages 1+2+3)
A.SYSTEMS["published"]["stages_1_2_3"] = lambda y, sr: A.pub.our_algorithm_staged(y, sr, stage4=False)


def now():
    return datetime.datetime.now().isoformat()


def section(store, name, predictions, protocol):
    """Predictions and protocol are written to disk BEFORE anything is computed."""
    ph = store.setdefault(KEY, {}).setdefault(name, {})
    if "predictions" not in ph:
        ph["predictions"] = dict(written_at=now(), items=predictions)
        ph["protocol"] = protocol
        A.save_store(store)
        log(f"[{name}] predictions written to the results file before computing.")
    return ph.setdefault("results", {})


def boot_mean_ci(v, n=N_BOOT, seed=0):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def boot_r_ci(x, y, n=N_BOOT, seed=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    from scipy import stats
    if len(x) < 4 or np.std(x) == 0 or np.std(y) == 0:
        return dict(r=float("nan"), ci95=[float("nan")] * 2, p=float("nan"), n=int(len(x)))
    r, p = stats.pearsonr(x, y)
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.std(x[i]) > 0 and np.std(y[i]) > 0:
            rs.append(np.corrcoef(x[i], y[i])[0, 1])
    return dict(r=float(r), ci95=[float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))],
                p=float(p), n=int(len(x)))


def noise_floor_map(store):
    """file name -> noise floor (dB), as computed in audit.py phase 6 (unpadded audio)."""
    out = {}
    for name, r in store.get("phase6", {}).get("results", {}).items():
        if isinstance(r, dict) and "per_recording" in r:
            for row in r["per_recording"]:
                out[(name, row["file"])] = row["noise_floor_db"]
    return out


def cnn_per_recording(store):
    """(dataset, file) -> CNN per-recording accuracy (mean of 10 seeds), full pipeline."""
    src = {"primary": store.get("phase4", {}).get("results", {}).get("full_pipeline|per_window_converged"),
           "set_a": store.get("phase5", {}).get("results", {}).get("set_a|full_pipeline"),
           "set_b": store.get("phase5", {}).get("results", {}).get("set_b|full_pipeline")}
    out = {}
    for name, r in src.items():
        if not r:
            continue
        prs = r["per_recording_by_seed"]
        for i, f in enumerate(r["recordings"]):
            v = prs.get(str(i), prs.get(i))
            if v is not None:
                out[(name, f)] = float(np.mean(v))
    return out


CACHED_NAME = {"stages_1_3_4": "stage2_skipped"}      # audit.py caches Stages 1+3+4 as "stage2_skipped"


def processed(dname, label, i, path):
    return A.get_processed("published", dname, CACHED_NAME.get(label, label), i, path, {})


def real_window_pairs(dname, system, files):
    ppr = []
    for i, p in enumerate(files):
        y, sr = A.read_raw(p, "published")
        yp = processed(dname, system, i, p)
        ppr.append(A.window_pairs(y, yp, sr, MODE)[0])
    return ppr


# ═══════════════════════════════════ check ═══════════════════════════════════════
def cmd_check():
    import torch
    rep = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    ds = A.datasets()
    rep["datasets"] = {k: len(v) for k, v in ds.items()}
    rep["quran_text"] = os.path.exists(os.path.join(HERE, "quran_text_subset.json"))
    for mod in ("panns_inference", "torchlibrosa", "torchmetrics", "onnxruntime", "pesq", "pystoi",
                "srmrpy", "gammatone", "transformers", "statsmodels"):
        rep[mod] = importlib.util.find_spec(mod) is not None
    try:
        _, _, info = load_panns()
        rep["panns_checkpoint"] = info
    except Exception as e:
        rep["panns_checkpoint"] = f"FAILED: {e!r}"
    try:
        dnsmos_scores(np.random.default_rng(0).standard_normal(SR * 3).astype(np.float32) * 0.05)
        rep["dnsmos"] = "ok"
    except Exception as e:
        rep["dnsmos"] = f"FAILED: {e!r}"
    try:
        u = load_utmos()
        rep["utmos"] = "ok" if u is not None else "unavailable"
    except Exception as e:
        rep["utmos"] = f"FAILED: {e!r}"
    try:
        asr, info = load_asr()
        rep["asr"] = info
    except Exception as e:
        rep["asr"] = f"FAILED: {e!r}"
    for k, v in rep.items():
        log(f"  {k:18s} {v}")
    store = A.load_store()
    store.setdefault(KEY, {})["check"] = dict(rep, at=now())
    A.save_store(store)


# ═══════════════════════════════ Stage 4 in context ══════════════════════════════
STAGE4_PREDICTIONS = [
    "Stages 1+2+3 (Griffin-Lim off) on the primary dataset: seed-mean accuracy within +-0.03 of the full "
    "pipeline (0.858). Decision rule: paired t over the 10 seeds; |difference| < 0.03 -> 'Stage 4 adds no "
    "material trace in context'; difference >= +0.03 -> Griffin-Lim partly masks the trace; <= -0.03 -> "
    "Griffin-Lim adds a detectable trace of its own. Reported whichever way it falls.",
    "Window counts per recording are bookkeeping only (for the binomial mixed model); no prediction.",
]


def cmd_stage4ctx():
    store = A.load_store()
    res = section(store, "stage4_in_context", STAGE4_PREDICTIONS,
                  dict(system="our_algorithm_staged(stage4=False)", matching=MODE, cnn="paper 3-block CNN",
                       seeds=SEEDS, dataset="primary (n=48)"))
    ds = A.datasets()
    if "window_counts" not in res:
        wc = {}
        for name, files in ds.items():
            rows = []
            for i, p in enumerate(files):
                y, _ = A.read_raw(p, "published")
                yp = A.get_processed("published", name, "full_pipeline", i, p, {})
                n = min(len(y), len(yp))
                rows.append(dict(file=os.path.basename(p), n_samples=int(n),
                                 n_windows=len(A.window_audio_fixed(y[:n], SR, A.WIN_S, A.HOP_S)),
                                 padded=bool(n < int(A.WIN_S * SR))))
            wc[name] = rows
        res["window_counts"] = wc
        A.save_store(store)
    log("window counts:", {k: sum(r["n_windows"] for r in v) for k, v in res["window_counts"].items()})

    if "primary|stages_1_2_3" not in res:
        ppr = real_window_pairs("primary", "stages_1_2_3", ds["primary"])
        r = A.run_cnn(*A.cnn_samples(ppr, SR), tag="primary|stages_1_2_3")
        r["recordings"] = [os.path.basename(p) for p in ds["primary"]]
        res["primary|stages_1_2_3"] = r
        A.save_store(store)
    r = res["primary|stages_1_2_3"]
    full = store.get("phase4", {}).get("results", {}).get("full_pipeline|per_window_converged")
    if full and full["seeds"] == r["seeds"]:
        from scipy import stats
        d = np.array(r["per_seed"]) - np.array(full["per_seed"])
        t = stats.ttest_rel(r["per_seed"], full["per_seed"])
        half = float(stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        res["vs_full_pipeline"] = dict(mean_diff=float(d.mean()), ci95=[float(d.mean() - half), float(d.mean() + half)],
                                       t=float(t.statistic), p=float(t.pvalue))
        A.save_store(store)
    log(f"\nStages 1+2+3: {r['mean']:.4f} +- {r['sd']:.4f}  95%CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")
    if "vs_full_pipeline" in res:
        v = res["vs_full_pipeline"]
        log(f"minus full pipeline: {v['mean_diff']:+.4f}  95%CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  p={v['p']:.3g}")
    log("Saved:", A.AUDIT_JSON)


# ═══════════════════════════════════ PANNs probe ═════════════════════════════════
PANNS_URLS = ["https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1",
              "https://zenodo.org/record/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"]
PANNS_SR = 32000
C_GRID = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_PANNS = {}


def load_panns():
    """Frozen CNN14 (Kong et al., 2020), AudioSet checkpoint Cnn14_mAP=0.431.
    The package's __init__ calls `wget` to fetch a label file (fails on Windows), so only
    its model definition is imported, and the checkpoint is downloaded with urllib."""
    if "model" in _PANNS:
        return _PANNS["model"], _PANNS["dev"], _PANNS["info"]
    import torch
    if not hasattr(sys.modules.get("panns_inference"), "__path__"):     # not yet set up in this kernel
        sys.modules.pop("panns_inference", None)
        spec = importlib.util.find_spec("panns_inference")
        if spec is None:
            raise RuntimeError("panns_inference is not installed:  pip install panns_inference")
        pkg = types.ModuleType("panns_inference")
        pkg.__path__ = [os.path.dirname(spec.origin)]
        pkg.__spec__ = spec
        sys.modules["panns_inference"] = pkg
    from panns_inference.models import Cnn14
    model = Cnn14(sample_rate=PANNS_SR, window_size=1024, hop_size=320, mel_bins=64, fmin=50, fmax=14000,
                  classes_num=527)
    if os.environ.get("AUDIT_PANNS_RANDOM"):                  # sandbox test only
        info = dict(weights="RANDOM INITIALISATION -- TEST ONLY, NOT A RESULT")
    else:
        ck = os.path.join(os.path.expanduser("~"), "panns_data", "Cnn14_mAP=0.431.pth")
        if not os.path.exists(ck) or os.path.getsize(ck) < 3e8:
            os.makedirs(os.path.dirname(ck), exist_ok=True)
            err = None
            for u in PANNS_URLS:
                try:
                    log("downloading the CNN14 checkpoint (~330 MB) from Zenodo ...")
                    urllib.request.urlretrieve(u, ck + ".part")
                    os.replace(ck + ".part", ck)
                    break
                except Exception as e:
                    err = e
            if not os.path.exists(ck) or os.path.getsize(ck) < 3e8:
                raise RuntimeError(f"checkpoint download failed ({err!r}); download it manually from "
                                   f"https://zenodo.org/records/3987831 and save it as {ck}")
        try:
            state = torch.load(ck, map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(ck, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])                  # strict: every weight must match
        info = dict(weights="Cnn14_mAP=0.431.pth (Zenodo record 3987831)", path=ck,
                    bytes=os.path.getsize(ck), sha256=_sha256(ck))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev).eval()
    _PANNS.update(model=model, dev=dev, info=info)
    return model, dev, info


def embed(windows, sr):
    import torch
    model, dev, _ = load_panns()
    X = np.stack([librosa.resample(np.asarray(w, dtype=np.float32), orig_sr=sr, target_sr=PANNS_SR)
                  for w in windows]).astype(np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            out.append(model(torch.from_numpy(X[i:i + 32]).to(dev))["embedding"].float().cpu().numpy())
    return np.concatenate(out)


def embed_pairs(tag, ppr, sr, groups_of_rec=None):
    """ppr: list over recordings of [(a, b), ...]. Returns E, y, rec, grp (cached on disk)."""
    d = os.path.join(CACHE3, "panns_emb")
    os.makedirs(d, exist_ok=True)
    fp = os.path.join(d, re.sub(r"[^A-Za-z0-9_.-]", "_", tag) + ".npz")
    if os.path.exists(fp):
        z = np.load(fp)
        return z["E"], z["y"], z["rec"], z["grp"]
    wins, y, rec = [], [], []
    for k, pairs in enumerate(ppr):
        for a, b in pairs:
            wins += [a, b]
            y += [0, 1]
            rec += [k, k]
    E = embed(wins, sr)
    y, rec = np.array(y), np.array(rec)
    grp = rec.copy() if groups_of_rec is None else np.array([groups_of_rec[k] for k in rec])
    np.savez(fp + ".tmp.npz", E=E, y=y, rec=rec, grp=grp)
    os.replace(fp + ".tmp.npz", fp)
    return E, y, rec, grp


def probe(E, y, rec, grp):
    """Linear probe: standardise + L2 logistic regression. C chosen on the TRAINING folds only
    (inner GroupKFold, 3 folds, grid C_GRID). Outer GroupKFold with 5 folds by `grp`, as for the CNN.
    Deterministic (convex problem, fixed folds): the 10 seeds would give identical numbers."""
    k = min(5, len(np.unique(grp)))
    pred = np.full(len(y), -1)
    fold_acc, chosen = [], []
    for tr, te in GroupKFold(n_splits=k).split(E, y, grp):
        sc = StandardScaler().fit(E[tr])
        Xtr, Xte, ytr, gtr = sc.transform(E[tr]), sc.transform(E[te]), y[tr], grp[tr]
        ki = min(3, len(np.unique(gtr)))
        best, best_acc = C_GRID[0], -1.0
        for C in C_GRID:
            accs = []
            for a, b in GroupKFold(n_splits=ki).split(Xtr, ytr, gtr):
                m = LogisticRegression(C=C, max_iter=5000).fit(Xtr[a], ytr[a])
                accs.append(float((m.predict(Xtr[b]) == ytr[b]).mean()))
            if np.mean(accs) > best_acc + 1e-12:
                best, best_acc = C, float(np.mean(accs))
        m = LogisticRegression(C=best, max_iter=5000).fit(Xtr, ytr)
        pred[te] = m.predict(Xte)
        fold_acc.append(float((pred[te] == y[te]).mean()))
        chosen.append(best)
    correct = pred == y
    per_rec = {int(r): float(correct[rec == r].mean()) for r in np.unique(rec)}
    prv = np.array(list(per_rec.values()))
    n = len(y)
    return dict(mean=float(np.mean(fold_acc)), fold_acc=fold_acc, pooled=float(correct.mean()),
                per_recording_mean=float(prv.mean()), recording_bootstrap_ci95=boot_mean_ci(prv),
                per_recording=per_rec, chosen_C=chosen, n_windows_per_class=int((y == 0).sum()),
                n_groups=int(len(np.unique(grp))), chance_upper95=round(0.5 + 1.96 * np.sqrt(0.25 / n), 4))


PANNS_PREDICTIONS = [
    "INSTRUMENT CHECK FIRST (decision rule): the oracle's probe accuracy must rise with RT60 (mixed-model RT60 "
    "coefficient > 0, CI excluding 0). If it does not, the probe is not sensitive enough and every null below "
    "is reported as INCONCLUSIVE, not as agreement.",
    "negative control (unrelated pairs, primary and Set A): probe accuracy <= its binomial chance bound "
    "(about 0.55). Above it -> the probe exploits content differences; the probe results are then flagged.",
    "full pipeline: primary, Set A and Set B above chance (>= 0.60). Expected lower than the trained CNN "
    "(frozen AudioSet features, global pooling), so absolute values are NOT compared with the CNN.",
    "stage decomposition (primary): Stage 2 only >= Stages 1+3+4 + 0.10; Stages 1+3+4 < 0.60; "
    "Stage 1 only and Stage 4 only at chance.",
    "synthetic pipeline: noise-gain coefficient > 0 (CI excluding 0); RT60 coefficient's CI includes 0 or its "
    "upper bound is below 25% of the oracle's RT60 coefficient.",
    "per-recording probe accuracy correlates positively with the noise floor in each real dataset "
    "(bootstrap CI of r excluding 0) -- the key test that the noise-floor dependence is not CNN-specific.",
    "ACCEPTANCE (from the plan): the qualitative pattern holds (Stage 2 drives the trace; noise gain matters; "
    "RT60 does not for the pipeline; the oracle scales with RT60). Any disagreement is reported as such.",
]

PANNS_REAL = [("primary", s) for s in ("full_pipeline", "stage2_only", "stages_1_3_4", "stages_1_2_3",
                                       "stage1_only", "stage3_only", "stage4_only", "wiener", "boll",
                                       "wpe_fixed_t10", "wpe_fixed_t100")] + \
             [("set_a", "full_pipeline"), ("set_b", "full_pipeline")]


def synthetic_rows_from_probe(pr, meta):
    return [dict(rt60=meta[j]["rt60"], gain=meta[j]["gain"], source=meta[j]["source"],
                 base=f"{meta[j]['rt60']}_{meta[j]['source']}", acc=float(a))
            for j, a in pr["per_recording"].items()]


def cmd_panns():
    import pandas as pd
    store = A.load_store()
    res = section(store, "phase4_panns_probe", PANNS_PREDICTIONS,
                  dict(model="PANNs CNN14 (AudioSet, Cnn14_mAP=0.431), frozen; 2048-d embedding; input = the SAME "
                             "per-window-equalised 4 s windows, resampled 16 -> 32 kHz",
                       probe="StandardScaler + L2 logistic regression; C in " + str(C_GRID) +
                             " chosen by inner 3-fold GroupKFold on the training folds only",
                       cv="outer 5-fold GroupKFold by recording (real) / by speech source (synthetic), as the CNN",
                       seeds="not applicable: deterministic probe with fixed folds (identical for every seed)",
                       uncertainty="bootstrap over recordings (10,000 resamples)"))
    _, _, info = load_panns()
    res["checkpoint"] = info
    A.save_store(store)
    ds = A.datasets()

    for dname, system in PANNS_REAL:
        key = f"{dname}|{system}"
        if key in res:
            continue
        E, y, rec, grp = embed_pairs(key, real_window_pairs(dname, system, ds[dname]), SR)
        r = probe(E, y, rec, grp)
        r["recordings"] = [os.path.basename(p) for p in ds[dname]]
        res[key] = r
        A.save_store(store)
        log(f"{key:32s} probe acc {r['mean']:.4f}  per-rec {r['per_recording_mean']:.4f} "
            f"[{r['recording_bootstrap_ci95'][0]:.4f}, {r['recording_bootstrap_ci95'][1]:.4f}]  C={r['chosen_C']}")

    # negative control: unrelated recordings paired at random (same pairings as audit.py)
    for dname in ("primary", "set_a"):
        key = f"negative_control|{dname}"
        if key in res:
            continue
        files = ds[dname]
        runs = []
        for p in range(5):
            rng = np.random.default_rng(1000 + p)
            idx = rng.permutation(len(files))
            h = len(idx) // 2
            ppr = []
            for ia, ib in zip(idx[:h], idx[h:2 * h]):
                ya, _ = A.read_raw(files[ia], "published")
                yb, _ = A.read_raw(files[ib], "published")
                ppr.append(A.window_pairs(ya, yb, SR, MODE)[0])
            E, y, rec, grp = embed_pairs(f"{key}|pairing{p}", ppr, SR)
            runs.append(probe(E, y, rec, grp))
        res[key] = dict(mean=float(np.mean([r["mean"] for r in runs])), per_pairing=[r["mean"] for r in runs],
                        chance_upper95=float(np.mean([r["chance_upper95"] for r in runs])))
        A.save_store(store)
        log(f"{key:32s} probe acc {res[key]['mean']:.4f}  per pairing {np.round(res[key]['per_pairing'], 3).tolist()}")

    # synthetic grid (controlled 16 kHz corpus of audit.py phase 8): pipeline and oracle
    items, rir_info, _ = A.regen_corpus(ds)
    for name in ("pipeline_regen", "oracle"):
        key = f"synthetic|{name}"
        if key in res:
            continue
        ppr, meta = [], []
        for it in items:
            ya = sf.read(it["raw"])[0]
            if name == "oracle":
                yb = sf.read(it["oracle"])[0]
            else:
                ya = ya / (np.max(np.abs(ya)) + 1e-10) * 0.95            # as in audit.py phase 8
                yb = A.get_processed("published", f"regen_rt{it['rt60']}_g{it['gain']}", "full_pipeline",
                                     it["source"], it["raw"], {})
            ppr.append(A.window_pairs(ya, yb, SR, MODE)[0])
            meta.append(it)
        E, y, rec, grp = embed_pairs(key, ppr, SR, groups_of_rec=[m["source"] for m in meta])
        r = probe(E, y, rec, grp)
        rows = synthetic_rows_from_probe(r, meta)
        df = pd.DataFrame(rows)
        r["per_recording_table"] = rows
        r["cell_means"] = {f"rt{rt}_g{gn}": float(df[(df.rt60 == rt) & (df.gain == gn)].acc.mean())
                           for rt in cfg["rt60_levels"] for gn in cfg["noise_gain_levels"]}
        r["rt60_means"] = {str(rt): float(df[df.rt60 == rt].acc.mean()) for rt in cfg["rt60_levels"]}
        r["gain_means"] = {str(gn): float(df[df.gain == gn].acc.mean()) for gn in cfg["noise_gain_levels"]}
        r["stats"] = A.synthetic_stats(df)
        res[key] = r
        A.save_store(store)

    # per-recording probe accuracy vs noise floor (the noise-floor dependence, second instrument)
    nf = noise_floor_map(store)
    corr = {}
    for dname in ("primary", "set_a", "set_b"):
        r = res[f"{dname}|full_pipeline"]
        x = [nf.get((dname, f), np.nan) for f in r["recordings"]]
        a = [r["per_recording"].get(i, r["per_recording"].get(str(i), np.nan)) for i in range(len(r["recordings"]))]
        corr[dname] = boot_r_ci(x, a)
    res["noise_floor_correlation"] = corr
    cnn = cnn_per_recording(store)
    agree = {}
    for dname in ("primary", "set_a", "set_b"):
        r = res[f"{dname}|full_pipeline"]
        c = [cnn.get((dname, f), np.nan) for f in r["recordings"]]
        a = [r["per_recording"].get(i, r["per_recording"].get(str(i), np.nan)) for i in range(len(r["recordings"]))]
        agree[dname] = boot_r_ci(c, a)
    res["agreement_with_cnn_per_recording"] = agree
    A.save_store(store)

    # ---------- summary ----------
    log("\n=== Phase 4 summary: frozen PANNs CNN14 + linear probe ===")
    log("checkpoint:", {k: v for k, v in res["checkpoint"].items() if k != "path"})
    for dname, system in PANNS_REAL:
        r = res[f"{dname}|{system}"]
        log(f"{dname + '|' + system:32s} {r['mean']:.4f}   per-recording {r['per_recording_mean']:.4f} "
            f"[{r['recording_bootstrap_ci95'][0]:.4f}, {r['recording_bootstrap_ci95'][1]:.4f}]   chance<={r['chance_upper95']}")
    for dname in ("primary", "set_a"):
        r = res[f"negative_control|{dname}"]
        log(f"{'negative control ' + dname:32s} {r['mean']:.4f}   chance<={r['chance_upper95']:.4f}")
    for name in ("oracle", "pipeline_regen"):
        r = res[f"synthetic|{name}"]
        log(f"\nsynthetic {name}: overall {r['mean']:.4f}; by RT60 {({k: round(v, 3) for k, v in r['rt60_means'].items()})}")
        log(f"   by gain {({k: round(v, 3) for k, v in r['gain_means'].items()})}")
        for k, v in r["stats"].get("mixed_effects", {}).get("coefficients", {}).items():
            log(f"   mixed {k:14s} {v['estimate']:+.4f}  95%CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  p={v['p']:.3g}")
    for dname, c in corr.items():
        log(f"noise floor vs probe accuracy, {dname}: r={c['r']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}] n={c['n']}")
    for dname, c in agree.items():
        log(f"probe vs CNN per-recording accuracy, {dname}: r={c['r']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]")
    log("Saved:", A.AUDIT_JSON)


# ═══════════════════════════ Phase 5a: synthetic intrusive ═══════════════════════
SYNTH_PREDICTIONS = [
    "Reference = the dry source delayed to the direct-path peak. Metrics: PESQ-WB, ESTOI, SI-SDR (intrusive) and "
    "SRMR (non-intrusive). Systems: reverberant input (raw), published pipeline, Stage 2 only, oracle "
    "(late tail removed). Effects are modelled on the difference system - raw with the phase-8 mixed model "
    "(centred RT60 x gain, random intercept per base).",
    "ORACLE: delta-SRMR > 0 and its RT60 coefficient > 0 (CI excluding 0); delta-ESTOI and delta-SI-SDR also "
    "grow with RT60. This is the manipulation check for the metrics.",
    "PIPELINE: RT60 coefficient of delta-SRMR has a CI including 0 or is below 25% of the oracle's; the "
    "gain coefficient of delta-ESTOI and delta-PESQ is positive (benefit, or smaller harm, as noise rises).",
    "PIPELINE at gain 0: delta-SI-SDR < 0 (Stage 1's fixed band gains colour the spectrum and are not undone), "
    "so the pipeline is NOT expected to improve fidelity to the dry source in low noise. Reported either way.",
    "STAGE 2 ONLY: gain coefficient of delta-PESQ/ESTOI positive; smaller colouration than the full pipeline "
    "(delta-SI-SDR at gain 0 closer to 0).",
]


def si_sdr(ref, est):
    ref, est = ref - ref.mean(), est - est.mean()
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-20)
    t = a * ref
    return float(10 * np.log10((np.dot(t, t) + 1e-20) / (np.dot(est - t, est - t) + 1e-20)))


def intrusive(ref, deg):
    out = {}
    try:
        from pesq import pesq
        out["pesq_wb"] = float(pesq(SR, ref.astype(np.float64), deg.astype(np.float64), "wb"))
    except Exception as e:
        out["pesq_wb"] = float("nan")
        out["pesq_error"] = type(e).__name__
    try:
        from pystoi import stoi
        out["estoi"] = float(stoi(ref, deg, SR, extended=True))
    except Exception as e:
        out["estoi"] = float("nan")
        out["estoi_error"] = type(e).__name__
    out["si_sdr"] = si_sdr(ref, deg)
    out["srmr"] = srmr_value(deg)
    return out


def srmr_value(x):
    try:
        from srmrpy import srmr
        return float(srmr(np.asarray(x, dtype=np.float64), SR)[0])
    except Exception:
        return float("nan")


def load16(path):
    y, sr = sf.read(path)
    y = y.mean(axis=1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


def cmd_synth():
    import pandas as pd
    ua = A.ua
    store = A.load_store()
    res = section(store, "phase5_synthetic_intrusive", SYNTH_PREDICTIONS,
                  dict(corpus="16 kHz controlled corpus of audit.py phase 8 (8 sources x 5 RT60 x 5 gains)",
                       reference="dry source delayed by the RIR direct-path peak index",
                       pesq="pesq package, wide-band, 16 kHz", estoi="pystoi, extended=True",
                       srmr="SRMRpy (Falk et al. 2010), default settings, 16 kHz", si_sdr="Le Roux et al. 2019"))
    ds = A.datasets()
    items, rir_info, sources = A.regen_corpus(ds)
    pool = {os.path.basename(p): p for p in ds["set_a"] + ds["set_b"]}
    peaks = {}
    for rt in cfg["rt60_levels"]:
        rir, _ = ua._simulate_rir(rt, SR)
        pk = int(np.argmax(np.abs(rir)))
        late = float(np.sum(rir[pk + int(A.EARLY_MS / 1000 * SR):] ** 2) / np.sum(rir ** 2))
        if abs(late - rir_info[str(rt)]["late_energy_fraction"]) > 1e-9:
            raise RuntimeError(f"RIR for RT60={rt} is not reproducible; stop.")
        peaks[rt] = pk
    rows = res.setdefault("rows", [])
    done = {(r["rt60"], r["gain"], r["source"]) for r in rows}
    dry_cache = {}
    for n_it, it in enumerate(items):
        k = (it["rt60"], it["gain"], it["source"])
        if k in done:
            continue
        if it["source"] not in dry_cache:
            dry_cache[it["source"]] = load16(pool[sources[it["source"]]])
        dry = dry_cache[it["source"]]
        ref = np.concatenate([np.zeros(peaks[it["rt60"]]), dry])[:len(dry)]
        raw = sf.read(it["raw"])[0]
        sig = {"raw": raw, "oracle": sf.read(it["oracle"])[0]}
        for system, label in (("full_pipeline", "pipeline"), ("stage2_only", "stage2_only")):
            sig[label] = A.get_processed("published", f"regen_rt{it['rt60']}_g{it['gain']}", system,
                                         it["source"], it["raw"], {})
        n = min([len(ref)] + [len(v) for v in sig.values()])
        row = dict(rt60=it["rt60"], gain=it["gain"], source=it["source"], base=f"{it['rt60']}_{it['source']}",
                   n_samples=int(n), srmr_dry=srmr_value(dry[:n]))
        for label, v in sig.items():
            for m, val in intrusive(ref[:n], np.asarray(v[:n], dtype=np.float64)).items():
                row[f"{label}|{m}"] = val
        rows.append(row)
        if len(rows) % 10 == 0:
            A.save_store(store)
            log(f"   synthetic metrics: {len(rows)}/{len(items)}")
    A.save_store(store)

    df = pd.DataFrame(rows)
    summary = {}
    for m in ("pesq_wb", "estoi", "si_sdr", "srmr"):
        for label in ("pipeline", "stage2_only", "oracle"):
            d = df[["rt60", "gain", "source", "base"]].copy()
            d["acc"] = df[f"{label}|{m}"] - df[f"raw|{m}"]          # synthetic_stats models the column 'acc'
            d = d.dropna()
            s = dict(n=int(len(d)), mean_delta=float(d.acc.mean()), ci95=boot_mean_ci(d.acc.values),
                     cell_means={f"rt{rt}_g{gn}": float(d[(d.rt60 == rt) & (d.gain == gn)].acc.mean())
                                 for rt in cfg["rt60_levels"] for gn in cfg["noise_gain_levels"]},
                     gain0_by_rt60={str(rt): float(d[(d.rt60 == rt) & (d.gain == 0)].acc.mean())
                                    for rt in cfg["rt60_levels"]} if (d.gain == 0).any() else None)
            if len(d) > 10:
                s["stats"] = A.synthetic_stats(d)
            summary[f"{label}|{m}"] = s
        summary[f"raw|{m}"] = dict(cell_means={f"rt{rt}_g{gn}": float(df[(df.rt60 == rt) & (df.gain == gn)][f"raw|{m}"].mean())
                                               for rt in cfg["rt60_levels"] for gn in cfg["noise_gain_levels"]})
    res["summary"] = summary
    res["pesq_failures"] = int(sum(1 for r in rows for k in r if k.endswith("pesq_error")))
    A.save_store(store)

    log("\n=== Phase 5a: synthetic corpus, metric change (system - reverberant input) ===")
    for key, s in summary.items():
        if key.startswith("raw|"):
            continue
        co = s.get("stats", {}).get("mixed_effects", {}).get("coefficients", {})
        txt = "  ".join(f"{c}={co[c]['estimate']:+.4f}[{co[c]['ci95'][0]:+.4f},{co[c]['ci95'][1]:+.4f}]"
                        for c in ("rt60_c", "gain_c") if c in co)
        log(f"{key:24s} mean delta {s['mean_delta']:+.4f} [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]   {txt}")
    log("PESQ failures:", res["pesq_failures"])
    log("Saved:", A.AUDIT_JSON)


# ═══════════════════════════ Phase 5b: DNSMOS / UTMOS ════════════════════════════
DNSMOS_PREDICTIONS = [
    "DNSMOS P.835 and UTMOS were trained on conversational speech, not recitation: they are used only as "
    "within-recording CHANGES (processed - original), never as absolute quality.",
    "full pipeline: delta-BAK > 0 (background judged cleaner) and delta-BAK > delta-SIG on every dataset; "
    "delta-SIG <= 0 or near 0.",
    "delta-BAK grows with the noise floor (bootstrap CI of r excluding 0) on at least 2 of 3 datasets, "
    "and correlates positively with the CNN per-recording discriminability.",
    "Stage 2 only reproduces most of the full pipeline's delta-BAK; Stages 1+3+4 give a smaller delta-BAK.",
    "UTMOS: no prediction on sign (out-of-domain); reported for completeness with the caveat.",
]
DNSMOS_CONDITIONS = [("primary", "full_pipeline"), ("primary", "stage2_only"), ("primary", "stages_1_3_4"),
                     ("set_a", "full_pipeline"), ("set_b", "full_pipeline")]


def dnsmos_scores(y):
    import torch
    from torchmetrics.functional.audio.dnsmos import deep_noise_suppression_mean_opinion_score as dn
    v = dn(torch.tensor(np.asarray(y, dtype=np.float32)), SR, personalized=False, device="cpu").numpy()
    return dict(p808=float(v[0]), sig=float(v[1]), bak=float(v[2]), ovrl=float(v[3]))


_UT = {}


def load_utmos():
    if "m" in _UT:
        return _UT["m"]
    import torch
    try:
        m = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
        m.eval()
    except Exception as e:
        log("UTMOS unavailable:", repr(e))
        m = None
    _UT["m"] = m
    return m


def utmos_score(y):
    import torch
    m = load_utmos()
    if m is None:
        return float("nan")
    with torch.no_grad():
        return float(m(torch.tensor(np.asarray(y, dtype=np.float32))[None], SR).item())


def cmd_dnsmos():
    store = A.load_store()
    res = section(store, "phase5_dnsmos_utmos", DNSMOS_PREDICTIONS,
                  dict(dnsmos="torchmetrics deep_noise_suppression_mean_opinion_score, personalized=False "
                              "(Microsoft DNS-Challenge sig_bak_ovr.onnx), 16 kHz",
                       utmos="SpeechMOS v1.2.0 utmos22_strong (torch.hub), optional",
                       signals="original = published loader output (16 kHz, peak 0.95); processed = cached output"))
    ds = A.datasets()
    rows = res.setdefault("rows", {})
    for dname, system in [(d, "original") for d in ("primary", "set_a", "set_b")] + DNSMOS_CONDITIONS:
        key = f"{dname}|{system}"
        if key in rows and len(rows[key]) == len(ds[dname]):
            continue
        out = []
        for i, p in enumerate(ds[dname]):
            y, _ = A.read_raw(p, "published")
            if system != "original":
                y = processed(dname, system, i, p)
            s = dnsmos_scores(y)
            s["utmos"] = utmos_score(y)
            s["file"] = os.path.basename(p)
            out.append(s)
        rows[key] = out
        A.save_store(store)
        log(f"{key:28s} DNSMOS OVRL {np.mean([r['ovrl'] for r in out]):.3f}  BAK {np.mean([r['bak'] for r in out]):.3f}")

    nf, cnn = noise_floor_map(store), cnn_per_recording(store)
    summary = {}
    for dname, system in DNSMOS_CONDITIONS:
        o, pr = rows[f"{dname}|original"], rows[f"{dname}|{system}"]
        s = {}
        for m in ("sig", "bak", "ovrl", "p808", "utmos"):
            d = np.array([b[m] - a[m] for a, b in zip(o, pr)])
            s[m] = dict(mean_delta=float(np.nanmean(d)), ci95=boot_mean_ci(d))
        dbak = np.array([b["bak"] - a["bak"] for a, b in zip(o, pr)])
        s["delta_bak_vs_noise_floor"] = boot_r_ci([nf.get((dname, r["file"]), np.nan) for r in o], dbak)
        if system == "full_pipeline":
            s["delta_bak_vs_cnn_accuracy"] = boot_r_ci([cnn.get((dname, r["file"]), np.nan) for r in o], dbak)
            dsig = np.array([b["sig"] - a["sig"] for a, b in zip(o, pr)])
            s["delta_sig_vs_cnn_accuracy"] = boot_r_ci([cnn.get((dname, r["file"]), np.nan) for r in o], dsig)
        summary[f"{dname}|{system}"] = s
    res["summary"] = summary
    A.save_store(store)

    log("\n=== Phase 5b: DNSMOS / UTMOS, change processed - original (bootstrap 95% CI) ===")
    for k, s in summary.items():
        log(f"{k:26s} " + "  ".join(f"d{m.upper()} {s[m]['mean_delta']:+.3f}[{s[m]['ci95'][0]:+.3f},{s[m]['ci95'][1]:+.3f}]"
                                    for m in ("sig", "bak", "ovrl", "utmos")))
        c = s["delta_bak_vs_noise_floor"]
        log(f"{'':26s} r(dBAK, noise floor)={c['r']:.3f} [{c['ci95'][0]:.3f},{c['ci95'][1]:.3f}]"
            + (f"   r(dBAK, CNN acc)={s['delta_bak_vs_cnn_accuracy']['r']:.3f} "
               f"[{s['delta_bak_vs_cnn_accuracy']['ci95'][0]:.3f},{s['delta_bak_vs_cnn_accuracy']['ci95'][1]:.3f}]"
               if "delta_bak_vs_cnn_accuracy" in s else ""))
    log("Saved:", A.AUDIT_JSON)


# ═══════════════════════════════ Phase 5c: Qur'anic ASR ══════════════════════════
ASR_MODEL = "tarteel-ai/whisper-base-ar-quran"
ASR_PREDICTIONS = [
    f"Model: {ASR_MODEL} (Whisper-base fine-tuned on Qur'anic recitation), greedy decoding. Reference: the "
    "Uthmani text of the surah/ayah in the file name (only files that hold complete ayat; '_C' chunk files "
    "have no known reference and enter only the original-vs-processed consistency measure).",
    "Primary measure: CER on normalised text (diacritics and Qur'anic annotation marks removed, alef/ya/ta "
    "marbuta variants unified). Orthography differences between the Uthmani reference and the model's output "
    "inflate CER equally for original and processed audio, so the PAIRED DIFFERENCE is the quantity of interest.",
    "Decision rule: paired difference CER(processed) - CER(original); bootstrap 95% CI over recordings. "
    "CI inside [-0.02, +0.02] -> 'neutral for recognisability'; CI above +0.02 -> harmful; below -0.02 -> helpful.",
    "Expected: neutral or slightly harmful (CI touching or inside the +-0.02 band), and no clear dependence on "
    "the noise-floor bin.",
]
_AR_MARKS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ࣓-ࣿـ]")


def normalise_ar(t):
    t = unicodedata.normalize("NFC", t)
    t = _AR_MARKS.sub("", t)
    for a, b in (("ٱ", "ا"), ("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي")):
        t = t.replace(a, b)
    t = re.sub(r"[^ء-ي ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def plain(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip()


def cer(ref, hyp):
    r, h = list(ref), list(hyp)
    if not r:
        return float("nan")
    prev = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        cur = [i] + [0] * len(h)
        for j in range(1, len(h) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
        prev = cur
    return prev[-1] / len(r)


def reference_text(fname, quran):
    m = re.search(r"Surah_(\d+)_Aya(\d+)(?:-(\d+))?(_C\d+)?", fname)
    if not m or m.group(4):
        return None
    s, a0 = str(int(m.group(1))), int(m.group(2))
    a1 = int(m.group(3)) if m.group(3) else a0
    try:
        return " ".join(quran[s][str(a)] for a in range(a0, a1 + 1))
    except KeyError:
        return None


_ASR = {}


def load_asr():
    """The checkpoint is published only as pytorch_model.bin. transformers refuses torch.load
    with torch < 2.6 (CVE-2025-32434), so the weights are loaded here with
    torch.load(weights_only=True) from the named repository, into a WhisperForConditionalGeneration
    built from the repository's own config. Missing/unexpected keys are checked and recorded."""
    if "p" in _ASR:
        return _ASR["p"], _ASR["info"]
    import torch
    import transformers
    from huggingface_hub import hf_hub_download, list_repo_files
    from transformers import (WhisperConfig, WhisperForConditionalGeneration, WhisperProcessor,
                              GenerationConfig, pipeline)
    files = list_repo_files(ASR_MODEL)
    wfile = "model.safetensors" if "model.safetensors" in files else "pytorch_model.bin"
    wpath = hf_hub_download(ASR_MODEL, wfile)
    if wfile.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(wpath)
    else:
        sd = torch.load(wpath, map_location="cpu", weights_only=True)
    model = WhisperForConditionalGeneration(WhisperConfig.from_pretrained(ASR_MODEL))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if k != "proj_out.weight"]      # proj_out is tied to the token embedding
    if bad or unexpected:
        raise RuntimeError(f"ASR checkpoint does not match the architecture: missing={bad[:5]} unexpected={unexpected[:5]}")
    model.tie_weights()
    try:
        model.generation_config = GenerationConfig.from_pretrained(ASR_MODEL)
        gen_src = ASR_MODEL
    except Exception:
        model.generation_config = GenerationConfig.from_pretrained("openai/whisper-base")
        gen_src = "openai/whisper-base (the fine-tuned repository has no generation_config.json)"
    proc = WhisperProcessor.from_pretrained(ASR_MODEL)
    model.eval()
    dev = 0 if torch.cuda.is_available() else -1
    p = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
                 feature_extractor=proc.feature_extractor, device=dev)
    h = hashlib.sha256()
    with open(wpath, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    info = dict(model=ASR_MODEL, weights_file=wfile, sha256=h.hexdigest(), generation_config=gen_src,
                transformers=transformers.__version__, torch=torch.__version__, device=str(dev),
                missing_keys=list(missing))
    _ASR.update(p=p, info=info)
    return p, info


ASR_CALLS = [dict(generate_kwargs={"language": "arabic", "task": "transcribe"}, chunk_length_s=30),
             dict(chunk_length_s=30), dict()]


def transcribe(y):
    """Greedy decoding. Tries the call variants in order and keeps the first one that works
    (older fine-tuned Whisper checkpoints reject the language argument); the variant used is recorded."""
    p, info = load_asr()
    x = np.asarray(y, dtype=np.float32)
    for k in range(info.get("call_variant", 0), len(ASR_CALLS)):
        try:
            text = p({"raw": x, "sampling_rate": SR}, **ASR_CALLS[k])["text"]
            info["call_variant"] = k
            info["call_kwargs"] = repr(ASR_CALLS[k])
            return text
        except Exception as e:
            info.setdefault("call_errors", []).append(repr(e)[:300])
    raise RuntimeError("every ASR call variant failed: " + " | ".join(info["call_errors"]))


def cmd_asr():
    from scipy import stats
    store = A.load_store()
    res = section(store, "phase5_asr", ASR_PREDICTIONS,
                  dict(model=ASR_MODEL, datasets="AQQD Set A and Set B (manifest membership)",
                       systems="original vs published full pipeline",
                       text_source="quran_text_subset.json (risan/quran-json, Uthmani)"))
    with open(os.path.join(HERE, "quran_text_subset.json"), encoding="utf-8") as f:
        quran = json.load(f)
    _, info = load_asr()
    res["model_info"] = info
    ds = A.datasets()
    rows = res.setdefault("rows", {})
    for dname in ("set_a", "set_b"):
        rr = rows.setdefault(dname, [])
        done = {r["file"] for r in rr}
        for i, p in enumerate(ds[dname]):
            f = os.path.basename(p)
            if f in done:
                continue
            y, _ = A.read_raw(p, "published")
            yp = A.get_processed("published", dname, "full_pipeline", i, p, {})
            ho, hp = transcribe(y), transcribe(yp)
            ref = reference_text(f, quran)
            row = dict(file=f, hyp_original=ho, hyp_processed=hp, reference=ref,
                       consistency_cer=cer(normalise_ar(ho), normalise_ar(hp)))
            if ref:
                row.update(cer_original=cer(normalise_ar(ref), normalise_ar(ho)),
                           cer_processed=cer(normalise_ar(ref), normalise_ar(hp)),
                           cer_original_diacritics=cer(plain(ref), plain(ho)),
                           cer_processed_diacritics=cer(plain(ref), plain(hp)))
            rr.append(row)
            if len(rr) % 10 == 0:
                A.save_store(store)
                log(f"   {dname}: {len(rr)}/{len(ds[dname])}")
        A.save_store(store)
    res["model_info"] = info
    nf = noise_floor_map(store)
    summary = {}
    for dname in ("set_a", "set_b", "both"):
        rr = rows["set_a"] + rows["set_b"] if dname == "both" else rows[dname]
        wr = [r for r in rr if r.get("reference")]
        s = dict(n_with_reference=len(wr), n_total=len(rr),
                 consistency_cer_mean=float(np.mean([r["consistency_cer"] for r in rr])),
                 consistency_cer_ci95=boot_mean_ci([r["consistency_cer"] for r in rr]))
        for suffix in ("", "_diacritics"):
            o = np.array([r["cer_original" + suffix] for r in wr])
            pz = np.array([r["cer_processed" + suffix] for r in wr])
            if len(o) > 1:
                d = pz - o
                w = stats.wilcoxon(pz, o).pvalue if np.any(d != 0) else 1.0
                s["cer" + suffix] = dict(original=float(o.mean()), processed=float(pz.mean()),
                                         diff=float(d.mean()), diff_ci95=boot_mean_ci(d),
                                         diff_median=float(np.median(d)), wilcoxon_p=float(w))
        if dname != "both":
            def nf_bin(v):            # same bins as audit.py phase 6
                if v is None or np.isnan(v):
                    return None
                return "above_-45" if v > -45 else ("-45_to_-55" if v >= -55 else "below_-55")
            bins = {}
            for label in ("above_-45", "-45_to_-55", "below_-55"):
                d = [r["cer_processed"] - r["cer_original"] for r in wr
                     if nf_bin(nf.get((dname, r["file"]), np.nan)) == label]
                bins[label] = dict(n=len(d), diff=float(np.mean(d)) if d else None,
                                   ci95=boot_mean_ci(d) if len(d) > 1 else None)
            s["by_noise_floor_bin"] = bins
        summary[dname] = s
    res["summary"] = summary
    A.save_store(store)

    log("\n=== Phase 5c: ASR, CER processed vs original ===")
    log("model:", info)
    for k, s in summary.items():
        c = s.get("cer", {})
        if c:
            log(f"{k:6s} n={s['n_with_reference']:3d}  CER original {c['original']:.3f}  processed {c['processed']:.3f}  "
                f"diff {c['diff']:+.3f} [{c['diff_ci95'][0]:+.3f}, {c['diff_ci95'][1]:+.3f}]  Wilcoxon p={c['wilcoxon_p']:.3g}   "
                f"consistency CER {s['consistency_cer_mean']:.3f}")
        if "by_noise_floor_bin" in s:
            log("        by noise-floor bin:", {b: (v["n"], None if v["diff"] is None else round(v["diff"], 3))
                                              for b, v in s["by_noise_floor_bin"].items()})
    log("Saved:", A.AUDIT_JSON)



# ═══════════════════════ supplementary data + audio manifest (release) ═══════════════════════
def cmd_suppdata():
    """(1) per-band equalisation residuals for every primary window pair (full pipeline);
    (2) mel spectrograms of one window pair for the lowest- and highest-noise-floor primary recordings;
    (3) SHA-256 manifest of every audio file the study reads. Writes supp_examples.npz and
    audio_manifest.csv next to the results file; summary statistics go into the results file."""
    store = A.load_store()
    res = store.setdefault(KEY, {}).setdefault("suppdata", {})
    ds = A.datasets()
    masks = A.band_masks(SR)
    resid, passes = [], []
    for i, p in enumerate(ds["primary"]):
        y, _ = A.read_raw(p, "published")
        yp = processed("primary", "full_pipeline", i, p)
        prs, ps = A.window_pairs(y, yp, SR, MODE)
        passes += ps
        for a, b in prs:
            resid.append(10 * np.log10((A.band_power(A.stft(b), masks) + 1e-20) / (A.band_power(A.stft(a), masks) + 1e-20)))
    R = np.abs(np.array(resid))
    res["residual_abs_db"] = dict(bands=A.BAND_NAMES, median=np.median(R, axis=0).tolist(),
                                  p95=np.percentile(R, 95, axis=0).tolist(), max=R.max(axis=0).tolist(),
                                  n_windows=int(len(R)), passes_median=float(np.median(passes)), passes_max=int(max(passes)))
    nf = noise_floor_map(store)
    names = [os.path.basename(p) for p in ds["primary"]]
    order = sorted(range(len(names)), key=lambda i: nf.get(("primary", names[i]), 0))
    ex = {}
    for tag, i in (("low", order[0]), ("high", order[-1])):
        y, _ = A.read_raw(ds["primary"][i], "published")
        yp = processed("primary", "full_pipeline", i, ds["primary"][i])
        prs, _ = A.window_pairs(y, yp, SR, MODE)
        a, b = prs[len(prs) // 2]
        ex[f"{tag}_original"] = A.mel_input(a, SR)
        ex[f"{tag}_processed"] = A.mel_input(b, SR)
        res[f"example_{tag}"] = dict(file=names[i], noise_floor_db=nf.get(("primary", names[i])), window_index=len(prs) // 2)
    np.savez_compressed(os.path.join(cfg["output_dir"], "supp_examples.npz"), **ex)
    items, _, sources = A.regen_corpus(ds)
    pool = {os.path.basename(p): p for p in ds["set_a"] + ds["set_b"]}
    res["synthetic_sources"] = [dict(source=k, file=f_, n_samples=int(len(load16(pool[f_]))),
                                     short=bool(len(load16(pool[f_])) < int(A.WIN_S * SR))) for k, f_ in enumerate(sources)]
    rows = ["dataset,file,sha256,bytes"]
    for name, files in ds.items():
        for p in files:
            rows.append(f"{name},{os.path.basename(p)},{_sha256(p)},{os.path.getsize(p)}")
    for p in sorted({s_ for it in items for s_ in (it["raw"], it["oracle"])}):
        rows.append(f"synthetic,{os.path.basename(p)},{_sha256(p)},{os.path.getsize(p)}")
    with open(os.path.join(cfg["output_dir"], "audio_manifest.csv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows) + "\n")
    res["manifest_rows"] = len(rows) - 1
    import importlib.metadata as md
    vers = {"python": sys.version.split()[0]}
    for pk in ("numpy", "scipy", "librosa", "soundfile", "scikit-learn", "statsmodels", "pandas", "torch", "torchaudio",
               "nara_wpe", "panns_inference", "torchlibrosa", "torchmetrics", "onnxruntime", "pesq", "pystoi", "SRMRpy",
               "gammatone", "transformers", "huggingface_hub", "matplotlib", "pyroomacoustics", "ruptures"):
        try:
            vers[pk] = md.version(pk)
        except Exception:
            vers[pk] = None
    res["package_versions"] = vers
    A.save_store(store)
    log("residual |dB| p95 per band:", np.round(res["residual_abs_db"]["p95"], 3).tolist(), " max:", round(float(R.max()), 3))
    log("examples:", res["example_low"], res["example_high"])
    log("synthetic sources shorter than one window:", [r["source"] for r in res["synthetic_sources"] if r["short"]])
    log("wrote supp_examples.npz and audio_manifest.csv (", res["manifest_rows"], "files ) in", cfg["output_dir"])



# ═══════════════════════ generality: a neural denoiser and a classical dereverberator ═══════════════════════
GEN_PREDICTIONS = [
    "CONTROLS: per-window-equalised energy-only baselines for MetricGAN+ on every real dataset <= 0.55 "
    "(abs7 and tilt6, linear and MLP). Above that -> the MetricGAN+ results are flagged, not interpreted.",
    "MetricGAN+ (neural denoiser trained on VoiceBank-DEMAND): CNN accuracy above 0.60 on the primary dataset, Set A "
    "and Set B; the probe agrees in direction.",
    "MetricGAN+ on the controlled corpus: noise-gain coefficient > 0 (CI excluding 0); RT60 coefficient's CI includes 0 "
    "or its upper bound is below 25% of the oracle's (0.046 per s) -> the protocol classifies it, like the published "
    "pipeline, as a noise-type processor.",
    "MetricGAN+ per-recording CNN accuracy rises with the noise floor (bootstrap CI of r excluding 0) on at least 2 of 3 "
    "real datasets.",
    "WPE (100 taps) on the controlled corpus: NO directional commitment (the Schroeder check showed only a "
    "small tail reduction on short single-channel clips). Decision rule: RT60 coefficient > 0 with CI excluding 0 -> "
    "the protocol registers the reverberation-specific change of a real dereverberation algorithm; otherwise -> "
    "consistent with WPE removing little late energy here, and the oracle stays the only reverberation control.",
    "Metrics: MetricGAN+ delta-PESQ > 0 on the controlled corpus; delta-SRMR RT60 coefficient <= 0; DNSMOS delta-BAK > 0.",
    "Whatever the outcome, results are reported as they are; no system or dataset is dropped after seeing results.",
]
_MG = {}


def load_metricgan():
    if "m" in _MG:
        return _MG["m"]
    import torch
    from speechbrain.inference.enhancement import SpectralMaskEnhancement
    kw = dict(source="speechbrain/metricgan-plus-voicebank",
              savedir=os.path.join(CACHE3, "pretrained_metricgan"),
              run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"})
    try:
        from speechbrain.utils.fetching import LocalStrategy
        kw["local_strategy"] = LocalStrategy.COPY            # Windows: no symlinks
    except Exception:
        pass
    m = SpectralMaskEnhancement.from_hparams(**kw)
    m.eval()
    _MG["m"] = m
    return m


def metricgan_system(y, sr):
    import torch
    m = load_metricgan()
    x = torch.tensor(np.asarray(y, dtype=np.float32))[None].to(m.device)
    with torch.no_grad():
        z = m.enhance_batch(x, lengths=torch.tensor([1.0]).to(m.device))[0].float().cpu().numpy()
    z = z[:len(y)]
    return np.pad(z, (0, len(y) - len(z))) if len(z) < len(y) else z


A.SYSTEMS["published"]["metricgan"] = metricgan_system


def cmd_generality():
    import pandas as pd
    store = A.load_store()
    res = section(store, "generality", GEN_PREDICTIONS,
                  dict(systems={"metricgan": "SpeechBrain speechbrain/metricgan-plus-voicebank (MetricGAN+, VoiceBank-DEMAND), "
                                             "16 kHz, no fine-tuning",
                                "wpe_fixed_t100": "nara_wpe, (F,1,T) layout, 100 taps, delay 3, 3 iterations"},
                       protocol="identical to the published-pipeline analyses: per-window equalisation, paper CNN (10 seeds), "
                                "PANNs probe, controlled corpus with pooled CNN and mixed model, metrics against the dry source"))
    ds = A.datasets()
    import speechbrain
    res["versions"] = dict(speechbrain=speechbrain.__version__)
    A.save_store(store)

    # A. real datasets, MetricGAN+: energy controls, CNN, probe
    for dname in ("primary", "set_a", "set_b"):
        files = ds[dname]
        key = f"{dname}|metricgan"
        if f"{key}|energy" not in res:
            fps, passes = [], []
            for i, p in enumerate(files):
                y, _ = A.read_raw(p, "published")
                fps.append(A.pair_features(y, processed(dname, "metricgan", i, p), SR, MODE, passes))
            r = A.evaluate(*A.stack(fps))
            r["matching_passes"] = dict(median=float(np.median(passes)), max=int(np.max(passes)), n_windows=len(passes),
                                        n_hit_cap=int(np.sum(np.array(passes) == 150)))
            res[f"{key}|energy"] = r
            A.save_store(store)
            A.show(f"{key}|energy", r)
        ppr = None
        if f"{key}|cnn" not in res:
            ppr = real_window_pairs(dname, "metricgan", files)
            r = A.run_cnn(*A.cnn_samples(ppr, SR), tag=f"{key}|cnn")
            r["recordings"] = [os.path.basename(p) for p in files]
            res[f"{key}|cnn"] = r
            A.save_store(store)
        if f"{key}|probe" not in res:
            ppr = ppr or real_window_pairs(dname, "metricgan", files)
            E, y_, rec, grp = embed_pairs(f"gen|{key}", ppr, SR)
            r = probe(E, y_, rec, grp)
            r["recordings"] = [os.path.basename(p) for p in files]
            res[f"{key}|probe"] = r
            A.save_store(store)
        log(f"{key}: CNN {res[key + '|cnn']['mean']:.4f}  probe {res[key + '|probe']['mean']:.4f}")

    # B. controlled corpus: MetricGAN+ and WPE, CNN (pooled) + probe
    items, rir_info, sources = A.regen_corpus(ds)
    for system in ("metricgan", "wpe_fixed_t100"):
        pairs = None
        if f"synthetic|{system}|cnn" not in res or f"synthetic|{system}|probe" not in res:
            pairs = []
            for it in items:
                ya = sf.read(it["raw"])[0]
                ya = ya / (np.max(np.abs(ya)) + 1e-10) * 0.95
                yb = A.get_processed("published", f"regen_rt{it['rt60']}_g{it['gain']}", system, it["source"], it["raw"], {})
                pairs.append(dict(rt60=it["rt60"], gain=it["gain"], source=it["source"], y_a=ya, y_b=yb))
        if f"synthetic|{system}|cnn" not in res:
            res[f"synthetic|{system}|cnn"] = A.pooled_generic(pairs, f"synthetic|{system}")
            A.save_store(store)
        if f"synthetic|{system}|probe" not in res:
            ppr = [A.window_pairs(p["y_a"], p["y_b"], SR, MODE)[0] for p in pairs]
            E, y_, rec, grp = embed_pairs(f"gen|synthetic|{system}", ppr, SR, groups_of_rec=[p["source"] for p in pairs])
            r = probe(E, y_, rec, grp)
            rows = synthetic_rows_from_probe(r, pairs)
            df = pd.DataFrame(rows)
            r["per_recording_table"] = rows
            r["rt60_means"] = {str(rt): float(df[df.rt60 == rt].acc.mean()) for rt in cfg["rt60_levels"]}
            r["gain_means"] = {str(g): float(df[df.gain == g].acc.mean()) for g in cfg["noise_gain_levels"]}
            r["stats"] = A.synthetic_stats(df)
            res[f"synthetic|{system}|probe"] = r
            A.save_store(store)

    # C. metrics against the dry source (same reference and metrics as the synth command)
    syn_rows = {(r["rt60"], r["gain"], r["source"]): r
                for r in store[KEY]["phase5_synthetic_intrusive"]["results"]["rows"]}
    pool = {os.path.basename(p): p for p in ds["set_a"] + ds["set_b"]}
    peaks = {rt: int(np.argmax(np.abs(A.ua._simulate_rir(rt, SR)[0]))) for rt in cfg["rt60_levels"]}
    mrows = res.setdefault("synthetic_metric_rows", [])
    done = {(r["system"], r["rt60"], r["gain"], r["source"]) for r in mrows}
    dry_cache = {}
    for system in ("metricgan", "wpe_fixed_t100"):
        for it in items:
            k = (system, it["rt60"], it["gain"], it["source"])
            if k in done:
                continue
            if it["source"] not in dry_cache:
                dry_cache[it["source"]] = load16(pool[sources[it["source"]]])
            dry = dry_cache[it["source"]]
            ref = np.concatenate([np.zeros(peaks[it["rt60"]]), dry])[:len(dry)]
            deg = A.get_processed("published", f"regen_rt{it['rt60']}_g{it['gain']}", system, it["source"], it["raw"], {})
            n = min(len(ref), len(deg), syn_rows[k[1:]]["n_samples"])
            row = dict(system=system, rt60=it["rt60"], gain=it["gain"], source=it["source"],
                       base=f"{it['rt60']}_{it['source']}")
            for m, v in intrusive(ref[:n], np.asarray(deg[:n], dtype=np.float64)).items():
                if m in ("pesq_wb", "estoi", "si_sdr", "srmr"):
                    row[m] = v
                    row[f"delta_{m}"] = v - syn_rows[k[1:]][f"raw|{m}"]
            mrows.append(row)
            if len(mrows) % 20 == 0:
                A.save_store(store)
    A.save_store(store)
    msum = {}
    dfm = pd.DataFrame(mrows)
    for system in ("metricgan", "wpe_fixed_t100"):
        for m in ("pesq_wb", "estoi", "si_sdr", "srmr"):
            d = dfm[dfm.system == system][["rt60", "gain", "source", "base"]].copy()
            d["acc"] = dfm[dfm.system == system][f"delta_{m}"].values
            d = d.dropna()
            msum[f"{system}|{m}"] = dict(mean_delta=float(d.acc.mean()), ci95=boot_mean_ci(d.acc.values),
                                         stats=A.synthetic_stats(d) if len(d) > 10 else None)
    res["synthetic_metric_summary"] = msum
    A.save_store(store)

    # D. DNSMOS on the real recordings, MetricGAN+
    dn = store[KEY]["phase5_dnsmos_utmos"]["results"]["rows"]
    for dname in ("primary", "set_a", "set_b"):
        key = f"dnsmos|{dname}|metricgan"
        if key in res:
            continue
        out = []
        for i, p in enumerate(ds[dname]):
            s = dnsmos_scores(processed(dname, "metricgan", i, p))
            s["file"] = os.path.basename(p)
            out.append(s)
        orig = {r["file"]: r for r in dn[f"{dname}|original"]}
        res[key] = dict(rows=out, **{f"delta_{m}": dict(mean=float(np.mean([r[m] - orig[r["file"]][m] for r in out])),
                                                        ci95=boot_mean_ci([r[m] - orig[r["file"]][m] for r in out]))
                                     for m in ("sig", "bak", "ovrl")})
        A.save_store(store)

    # E. noise-floor dependence of MetricGAN+ detectability
    nf = noise_floor_map(store)
    corr = {}
    for dname in ("primary", "set_a", "set_b"):
        rc, rp = res[f"{dname}|metricgan|cnn"], res[f"{dname}|metricgan|probe"]
        x = [nf.get((dname, f), np.nan) for f in rc["recordings"]]
        prs = rc["per_recording_by_seed"]
        c = [float(np.mean(prs.get(str(i), prs.get(i)))) for i in range(len(rc["recordings"]))]
        pp = [rp["per_recording"].get(i, rp["per_recording"].get(str(i), np.nan)) for i in range(len(rp["recordings"]))]
        corr[dname] = dict(cnn=boot_r_ci(x, c), probe=boot_r_ci(x, pp))
    res["noise_floor_correlation"] = corr
    A.save_store(store)

    # ---------- summary ----------
    log("\n=== Generality: MetricGAN+ and WPE through the same protocol ===")
    for dname in ("primary", "set_a", "set_b"):
        e = res[f"{dname}|metricgan|energy"]
        emax = max(max(e[f_]["linear"], e[f_]["mlp_mean"]) for f_ in ("abs7", "tilt6"))
        c, p = res[f"{dname}|metricgan|cnn"], res[f"{dname}|metricgan|probe"]
        log(f"MetricGAN+ {dname:8s} energy max {emax:.3f} | CNN {c['mean']:.4f} [{c['ci95'][0]:.4f}, {c['ci95'][1]:.4f}] | "
            f"probe {p['mean']:.4f} | r(NF) CNN {corr[dname]['cnn']['r']:.2f} {np.round(corr[dname]['cnn']['ci95'], 2).tolist()}"
            f" probe {corr[dname]['probe']['r']:.2f}")
    for system in ("metricgan", "wpe_fixed_t100"):
        for inst in ("cnn", "probe"):
            r = res[f"synthetic|{system}|{inst}"]
            co = r["stats"]["mixed_effects"].get("coefficients", {})
            txt = "  ".join(f"{c_}={co[c_]['estimate']:+.4f}[{co[c_]['ci95'][0]:+.4f},{co[c_]['ci95'][1]:+.4f}]"
                            for c_ in ("rt60_c", "gain_c") if c_ in co)
            log(f"controlled corpus {system:15s} {inst:5s} mean {r['mean']:.4f}  {txt}")
    for k, v in msum.items():
        co = (v["stats"] or {}).get("mixed_effects", {}).get("coefficients", {})
        txt = "  ".join(f"{c_}={co[c_]['estimate']:+.3f}" for c_ in ("rt60_c", "gain_c") if c_ in co)
        log(f"metric {k:24s} delta {v['mean_delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  {txt}")
    for dname in ("primary", "set_a", "set_b"):
        v = res[f"dnsmos|{dname}|metricgan"]
        log(f"DNSMOS MetricGAN+ {dname:8s} dSIG {v['delta_sig']['mean']:+.3f}  dBAK {v['delta_bak']['mean']:+.3f}  "
            f"dOVRL {v['delta_ovrl']['mean']:+.3f}")
    log("Saved:", A.AUDIT_JSON)


COMMANDS = dict(check=cmd_check, stage4ctx=cmd_stage4ctx, panns=cmd_panns, synth=cmd_synth,
                dnsmos=cmd_dnsmos, asr=cmd_asr, suppdata=cmd_suppdata, generality=cmd_generality)

if __name__ == "__main__" and "__file__" not in globals():
    log("audit_q1 loaded. Run e.g.  cmd_check(), cmd_stage4ctx(), cmd_panns(), cmd_synth(), cmd_dnsmos(), cmd_asr()")
elif __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=list(COMMANDS))
    args = ap.parse_args()
    log(f"audit_q1 {args.command} | seeds={SEEDS} | output={A.AUDIT_JSON}")
    COMMANDS[args.command]()
