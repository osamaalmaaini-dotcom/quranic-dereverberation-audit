"""
audit.py -- confound-controlled discriminability audit of the published four-stage pipeline.

Put study_config.py, published_pipeline.py and this file in one folder, set the paths in
study_config.py (or the environment variables it reads), then run the commands in order:

    python audit.py verify     equalisation and pipeline self-checks
    python audit.py phase3     energy-only baselines and negative controls
    python audit.py phase2     CNN unit tests
    python audit.py phase4     stage decomposition (CNN)
    python audit.py phase5     replication on AQQD Set A / Set B; comparison systems
    python audit.py phase6     per-recording accuracy vs noise floor
    python audit.py phase7     WPE: signal checks, energy baselines, CNN, tail RT60
    python audit.py phase8     controlled RT60 x noise corpus with the oracle late-reverberation control
    python audit.py phase9     Grad-CAM, occlusion and the spectral-floor sweep

Every result is written to <output_dir>/audit_v2_results.json as soon as it is computed, and each
command skips conditions already stored. Protocol: 4 s windows, 2 s hop, 3-frame edge trim,
n_fft 1024, hop 256, ten seeds.
"""
import argparse
import datetime
import json
import os
import sys
import warnings

import numpy as np
import soundfile as sf
import librosa

# works both as a script / %run (``__file__`` set) and when pasted into a notebook cell
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
import study_config as ua              # noqa: E402
import published_pipeline as pub       # noqa: E402

from sklearn.linear_model import LogisticRegression          # noqa: E402
from sklearn.neural_network import MLPClassifier             # noqa: E402
from sklearn.preprocessing import StandardScaler             # noqa: E402
from sklearn.pipeline import make_pipeline                   # noqa: E402
from sklearn.model_selection import GroupKFold               # noqa: E402
from sklearn.exceptions import ConvergenceWarning            # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ───────────────────────────────── configuration ─────────────────────────────────
cfg = dict(ua.CONFIG)
cfg["dry_run"] = False
cfg["output_dir"] = cfg["output_dir_real"]
cfg["primary_dataset_dir"] = os.environ.get(
    "PRIMARY_DIR", ua.CONFIG["primary_dataset_dir"])

WIN_S, HOP_S = 4.0, 2.0          # paper protocol
N_FFT, HOP, TRIM = 1024, 256, 3
EDGES = ua.BAND_EDGES_HZ
BAND_NAMES = ["<100", "100-300", "300-500", "500-1k", "1k-2k", "2k-4k", "4k-8k"]
SEEDS = list(cfg["seeds"])
if os.environ.get("AUDIT_SEEDS"):          # test-only override, e.g. AUDIT_SEEDS=0,1
    SEEDS = [int(v) for v in os.environ["AUDIT_SEEDS"].split(",")]
MODES = ["per_recording", "per_window_converged"]
AUDIT_JSON = os.path.join(cfg["output_dir"], "audit_v2_results.json")
CACHE = os.path.join(cfg["output_dir"], "_audit_v2_cache")


def log(*a):
    print(*a, flush=True)


# ─────────────────────────────── JSON store (atomic) ─────────────────────────────
def load_store():
    if os.path.exists(AUDIT_JSON):
        with open(AUDIT_JSON, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_store(store):
    tmp = AUDIT_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2, ensure_ascii=False)
    os.replace(tmp, AUDIT_JSON)


# ─────────────────────────────────── datasets ────────────────────────────────────
def primary_files():
    d = cfg["primary_dataset_dir"]
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith(".wav"))


def aqqd_files(key):
    with open(cfg["manifest_path"], encoding="utf-8") as f:
        manifest = json.load(f)
    out = []
    for e in manifest[key]:
        p = os.path.join(cfg["aqqd_dir"], e["filename"] if isinstance(e, dict) else e)
        if os.path.exists(p):
            out.append(p)
    return out


def datasets():
    ds = {"primary": primary_files(), "set_a": aqqd_files(cfg["aqqd_set_a_key"]),
          "set_b": aqqd_files(cfg["aqqd_set_b_key"])}
    counts = {k: len(v) for k, v in ds.items()}
    log("dataset sizes:", counts)
    if counts != {"primary": 48, "set_a": 100, "set_b": 104}:
        log("WARNING: dataset sizes differ from the manifest's 48/100/104")
    return ds


# ─────────────────────────────── audio + pipelines ───────────────────────────────
def read_raw(path, pipeline="published"):
    """The published loader: 16 kHz, channel 0, peak 0.95."""
    return pub.load_audio(path), pub.TARGET_SR


def wpe_fixed(audio, sr, taps=10, delay=3, iterations=3):
    """Single-channel WPE with the axes nara_wpe expects: (frequency, channels=1, frames).
    The published wrapper passes (1, frequency, frames), i.e. it treats the 257 frequency
    bins as 257 channels of one 'frequency', which is not WPE dereverberation."""
    from nara_wpe.wpe import wpe
    from nara_wpe.utils import stft as ws, istft as wi
    Y = ws(np.asarray(audio, dtype=np.float64), size=512, shift=128).T[:, None, :]
    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations)
    z = wi(Z[:, 0, :].T, size=512, shift=128)[:len(audio)]
    if len(z) < len(audio):
        z = np.pad(z, (0, len(audio) - len(z)))
    m = np.max(np.abs(z))
    return z / m * 0.95 if m > 0 else z


SYSTEMS = {
    "published": {
        "full_pipeline":  lambda y, sr: pub.our_algorithm(y, sr),
        "stage2_skipped": lambda y, sr: pub.our_algorithm_staged(y, sr, stage2=False),
        "stage1_only":    lambda y, sr: pub.our_algorithm_staged(y, sr, stage2=False, stage3=False, stage4=False),
        "wiener":         lambda y, sr: pub.wiener_filter(y, sr),
        "boll":           lambda y, sr: pub.spectral_subtraction(y, sr),
        "stage2_only":    lambda y, sr: pub.our_algorithm_staged(y, sr, stage1=False, stage3=False, stage4=False),
        "stage3_only":    lambda y, sr: pub.our_algorithm_staged(y, sr, stage1=False, stage2=False, stage4=False),
        "stage4_only":    lambda y, sr: pub.our_algorithm_staged(y, sr, stage1=False, stage2=False, stage3=False),
        "wpe_fixed_t10":  lambda y, sr: wpe_fixed(y, sr, taps=10, delay=3, iterations=3),
        "wpe_fixed_t100": lambda y, sr: wpe_fixed(y, sr, taps=100, delay=3, iterations=3),
    },
}


def get_processed(pipeline, dataset, system, i, raw_path, clip_log):
    d = os.path.join(CACHE, pipeline, dataset, system)
    os.makedirs(d, exist_ok=True)
    fp = os.path.join(d, f"{i:04d}.wav")
    if os.path.exists(fp):
        try:
            y, _ = sf.read(fp)
            return y
        except Exception:
            log(f"   cache file unreadable, recomputing: {fp}")
    y, sr = read_raw(raw_path, pipeline)
    yp = np.asarray(SYSTEMS[pipeline][system](y, sr), dtype=np.float64)
    clip_log.setdefault(f"{dataset}|{system}", []).append(float(np.mean(np.abs(yp) > 1.0)))
    tmp = fp[:-4] + ".tmp.wav"
    sf.write(tmp, yp, sr, subtype="FLOAT")          # float WAV: no quantisation or clipping
    os.replace(tmp, fp)                             # atomic: no half-written cache files
    return yp


# ─────────────────────────────────── matching ────────────────────────────────────
def band_masks(sr):
    f = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    return [(f >= lo) & (f < hi) for lo, hi in zip(EDGES[:-1], EDGES[1:])]


def stft(x):
    return librosa.stft(x, n_fft=N_FFT, hop_length=HOP)


def istft(S, n):
    return librosa.istft(S, hop_length=HOP, n_fft=N_FFT, length=n)


def band_power(S, masks):
    P = np.abs(S[:, TRIM:S.shape[1] - TRIM]) ** 2      # the frames the CNN sees after the trim
    return np.array([P[m].mean() if m.any() else np.nan for m in masks])


def match_geomean_conv(a, b, sr, max_iter=150, tol_db=0.05, omega=1.5, eps=1e-20):
    """Iterated geometric-mean matching. omega > 1 is over-relaxation: it only speeds up
    convergence (the fixed point is the same). Needed because the published Stage 1 cuts
    <100 Hz to 0.05x, so that band's measured power is dominated by leakage from 100-300 Hz."""
    masks = band_masks(sr)
    n = len(a)
    for it in range(max_iter + 1):
        A, B = stft(a), stft(b)
        pa, pb = band_power(A, masks), band_power(B, masks)
        worst = np.nanmax(np.abs(10 * np.log10((pb + eps) / (pa + eps))))
        if worst < tol_db or it == max_iter:
            return a, b, it
        for m, ea, eb in zip(masks, pa, pb):
            if not m.any():
                continue
            t = np.sqrt((ea + eps) * (eb + eps))
            A[m] *= (t / (ea + eps)) ** (0.5 * omega)
            B[m] *= (t / (eb + eps)) ** (0.5 * omega)
        a, b = istft(A, n), istft(B, n)


def window_audio_fixed(y, sr, win_s, hop_s):
    """Fixed 4-s/2-s windows at identical positions, except that a recording shorter than
    one window is zero-padded to the full window length. (window_audio has a padding branch
    for this case, but it never runs: for a short signal its loop returns one SHORT window,
    which gives spectrograms of a different size.)"""
    win, hop = int(win_s * sr), int(hop_s * sr)
    if len(y) < win:
        pad = np.zeros(win)
        pad[:len(y)] = y
        return [pad]
    return [y[st:st + win] for st in range(0, len(y) - win + 1, hop)]


def window_pairs(y_a, y_b, sr, mode, hop_s=None):
    n = min(len(y_a), len(y_b))
    y_a, y_b = y_a[:n], y_b[:n]
    if mode == "per_recording":
        y_a, y_b = ua.band_match_pair(y_a, y_b, sr)
    hop_s = HOP_S if hop_s is None else hop_s
    wa = window_audio_fixed(y_a, sr, WIN_S, hop_s)
    wb = window_audio_fixed(y_b, sr, WIN_S, hop_s)
    pairs, passes = [], []
    for a, b in zip(wa, wb):
        k = 0
        if mode == "per_window_converged":
            a, b, k = match_geomean_conv(a, b, sr)
        elif mode == "per_window_1pass":
            a, b, k = match_geomean_conv(a, b, sr, max_iter=1, omega=1.0)
        pairs.append((a, b))
        passes.append(k)
    return pairs, passes


def residual_db(pairs, sr):
    masks = band_masks(sr)
    return np.array([10 * np.log10((band_power(stft(b), masks) + 1e-20) /
                                   (band_power(stft(a), masks) + 1e-20)) for a, b in pairs])


# ─────────────────────────────── features + models ───────────────────────────────
def pair_features(y_a, y_b, sr, mode, passes_out=None):
    pairs, passes = window_pairs(y_a, y_b, sr, mode)
    if passes_out is not None:
        passes_out.extend(passes)
    masks = band_masks(sr)
    fa = np.array([10 * np.log10(band_power(stft(a), masks) + 1e-20) for a, _ in pairs])
    fb = np.array([10 * np.log10(band_power(stft(b), masks) + 1e-20) for _, b in pairs])
    return fa, fb


def stack(feature_pairs):
    X, y, g = [], [], []
    for k, (fa, fb) in enumerate(feature_pairs):
        if len(fa) == 0:
            continue
        X += [fa, fb]
        y += [np.zeros(len(fa)), np.ones(len(fb))]
        g += [np.full(len(fa), k), np.full(len(fb), k)]
    return np.vstack(X), np.concatenate(y).astype(int), np.concatenate(g)


def tilt6(X):
    """The part the CNN can see: bands >= 100 Hz minus the window's mean level
    (power_to_db(ref=np.max) removes any common per-window offset)."""
    Z = X[:, 1:]
    return Z - Z.mean(axis=1, keepdims=True)


def cv_acc(make_model, X, y, g):
    k = min(5, len(np.unique(g)))
    accs = []
    for tr, te in GroupKFold(n_splits=k).split(X, y, g):
        m = make_model()
        m.fit(X[tr], y[tr])                      # scaler is fitted inside, on the train fold only
        accs.append(float((m.predict(X[te]) == y[te]).mean()))
    return float(np.mean(accs))


def make_linear():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def make_mlp(seed):
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(32, 32), max_iter=2000, random_state=seed))


def evaluate(X, y, g, seeds=None):
    seeds = SEEDS if seeds is None else seeds
    n_test = int(len(y))            # every window is tested exactly once across the folds
    out = {"n_windows_per_class": int((y == 0).sum()), "n_groups": int(len(np.unique(g))),
           "chance_upper95": round(0.5 + 1.96 * np.sqrt(0.25 / n_test), 4)}
    for fname, F in (("abs7", X), ("tilt6", tilt6(X))):
        lin = cv_acc(make_linear, F, y, g)       # deterministic: same value for every seed
        m = [cv_acc(lambda s=s: make_mlp(s), F, y, g) for s in seeds]
        out[fname] = dict(linear=lin, mlp_mean=float(np.mean(m)), mlp_sd=float(np.std(m)),
                          mlp_per_seed=m)
    return out


def flagged(r):
    return any(r[f][k] > 0.55 for f in ("abs7", "tilt6") for k in ("linear", "mlp_mean"))


def show(key, r):
    a, t = r["abs7"], r["tilt6"]
    log(f"{key:58s} abs7 lin={a['linear']:.3f} mlp={a['mlp_mean']:.3f}±{a.get('mlp_sd', 0):.3f} | "
        f"tilt6 lin={t['linear']:.3f} mlp={t['mlp_mean']:.3f}{'   <-- FLAG' if flagged(r) else ''}"
        + (f"   [chance<={r['chance_upper95']:.3f}]" if "chance_upper95" in r else "")
        + (f"   [passes med={r['matching_passes']['median']:.0f} max={r['matching_passes']['max']}"
           f" capped={r['matching_passes']['n_hit_cap']}]" if r.get("matching_passes", {}).get("max") else ""))


def negative_control(raw_list, mode, pipeline, n_pairings=5):
    runs = []
    for p in range(n_pairings):
        rng = np.random.default_rng(1000 + p)
        idx = rng.permutation(len(raw_list))
        h = len(idx) // 2
        fps = []
        for ia, ib in zip(idx[:h], idx[h:2 * h]):
            ya, sr = read_raw(raw_list[ia], pipeline)
            yb, _ = read_raw(raw_list[ib], pipeline)
            fps.append(pair_features(ya, yb, sr, mode))
        runs.append(evaluate(*stack(fps), seeds=[SEEDS[p % len(SEEDS)]]))
    return {f: dict(linear=float(np.mean([r[f]["linear"] for r in runs])),
                    mlp_mean=float(np.mean([r[f]["mlp_mean"] for r in runs])),
                    per_pairing_linear=[r[f]["linear"] for r in runs])
            for f in ("abs7", "tilt6")}


# ───────────────────────────────────── verify ────────────────────────────────────
def magdist(ref, y):
    Min = np.abs(stft(ref))
    Mo = np.abs(stft(y[:len(ref)]))
    Mo = Mo * (Min.sum() / Mo.sum())
    m = Min > np.percentile(Min, 50)
    d = np.abs(20 * np.log10((Mo[m] + 1e-9) / (Min[m] + 1e-9)))
    return [round(float(np.median(d)), 3), round(float(np.percentile(d, 95)), 3)]


def cmd_verify():
    from collections import Counter
    store = load_store()
    out = {"written_at": datetime.datetime.now().isoformat(), "seeds": SEEDS}

    st = pub.self_test()
    log("1) staged == verbatim:", st)
    out["self_test"] = st
    if not st["identical"]:
        log("STOP: the stage-switchable copy does not reproduce the published pipeline.")
        store["verify"] = out; save_store(store); return

    ds = datasets()
    fmt = Counter()
    for name, files in ds.items():
        for p in files:
            i = sf.info(p)
            fmt[f"{name}|sr={i.samplerate}|ch={i.channels}|{i.subtype}"] += 1
    log("2) file formats:")
    for k, v in sorted(fmt.items()):
        log("   ", k, v)
    out["formats"] = dict(fmt)

    s4 = {}
    for rf in ds["primary"][:5]:
        y = pub.load_audio(rf)
        p4 = pub.our_algorithm_staged(y, 16000, stage1=False, stage2=False, stage3=False, stage4=True)
        f4 = librosa.griffinlim(np.abs(stft(y)), n_iter=10, hop_length=HOP, win_length=N_FFT,
                                init="random", random_state=0)
        s4[os.path.basename(rf)] = {"published": magdist(y, p4), "griffin_lim_random_init": magdist(y, f4)}
        log(f"4) Stage-4-only |STFT| change, median/p95 dB  {os.path.basename(rf)}: {s4[os.path.basename(rf)]}")
    out["stage4_only_magdist"] = s4

    # Phase-1 acceptance re-check, now on the PUBLISHED pipeline's output
    p1 = {}
    for cname, fn in (("full_pipeline", SYSTEMS["published"]["full_pipeline"]),
                      ("stage2_skipped", SYSTEMS["published"]["stage2_skipped"])):
        for mode in ("per_recording", "per_window_1pass", "per_window_converged"):
            rows, passes = [], []
            for rf in ds["primary"][:5]:
                y, sr = read_raw(rf, "published")
                pairs, ps = window_pairs(y, fn(y, sr), sr, mode)
                rows.append(residual_db(pairs, sr))
                passes += ps
            D = np.vstack(rows)
            R = np.abs(D)
            med, mx = np.nanmedian(R, axis=0), np.nanmax(R, axis=0)
            tilt = np.abs(D[:, 1:] - np.nanmean(D[:, 1:], axis=1, keepdims=True))
            ok = bool(np.all(med < 0.5) and np.all(mx < 1.5))
            p1[f"{cname}|{mode}"] = dict(
                n_windows=int(R.shape[0]), median_abs_db=med.round(3).tolist(),
                max_abs_db=mx.round(3).tolist(),
                tilt_median_abs_db_bands2to7=np.nanmedian(tilt, axis=0).round(3).tolist(),
                tilt_max_abs_db_bands2to7=np.nanmax(tilt, axis=0).round(3).tolist(),
                pass_acceptance=ok,
                passes=dict(median=float(np.median(passes)), max=int(np.max(passes)),
                            n_hit_cap=int(np.sum(np.array(passes) == 150))))
            log(f"\n6) published {cname} | {mode} | windows={R.shape[0]} | PASS={ok}")
            for i, bn in enumerate(BAND_NAMES):
                extra = (f"   tilt med={np.nanmedian(tilt[:, i - 1]):6.3f} max={np.nanmax(tilt[:, i - 1]):6.3f}"
                         if i > 0 else "")
                log(f"   {bn:>8s}  median|dB|={med[i]:6.3f}   max|dB|={mx[i]:6.3f}{extra}")
            if mode == "per_window_converged":
                log("   passes:", p1[f"{cname}|{mode}"]["passes"])
    out["phase1_published"] = p1

    store["verify"] = out
    save_store(store)
    log("\nSaved:", AUDIT_JSON)


# ───────────────────────────────────── phase 3 ───────────────────────────────────
PREDICTIONS = {
    "published": [
        "per_window_converged: every condition <= 0.55 (features identical by construction)",
        "stage1_only: <= 0.55 under both matching schemes (time-invariant gain on exactly the 7 bands)",
        "stage2_skipped (Stages 1+3+4): whole-recording abs7 > 0.55 (the gate varies level over time), tilt6 ~0.50",
        "full_pipeline, wiener, boll, set_a, set_b: whole-recording matching > 0.55",
        "negative controls ~0.50 under both schemes",
    ],
}


def cmd_phase3(pipeline="published"):
    store = load_store()
    ph = store.setdefault("phase3", {}).setdefault(pipeline, {})
    if "predictions" not in ph:                           # written before any result exists
        ph["predictions"] = dict(written_at=datetime.datetime.now().isoformat(),
                                 rule="linear or MLP > 0.55 => residual energy information survives matching",
                                 items=PREDICTIONS[pipeline])
        ph["protocol"] = dict(win_s=WIN_S, hop_s=HOP_S, trim_frames=TRIM, n_fft=N_FFT, hop=HOP, seeds=SEEDS)
    res = ph.setdefault("results", {})
    clips = ph.setdefault("clipping", {})
    save_store(store)

    def done(key):
        if key in res:
            show(key + "  (stored)", res[key])
            return True
        return False

    def record(key, r, clip_log=None, passes=None):
        if passes:
            r["matching_passes"] = dict(median=float(np.median(passes)), max=int(np.max(passes)),
                                        n_windows=len(passes), n_hit_cap=int(np.sum(np.array(passes) == 150)))
        res[key] = r
        if clip_log:
            for k, v in clip_log.items():
                clips[k] = max(clips.get(k, 0.0), float(np.max(v)))
        save_store(store)
        show(key, r)

    ds = datasets()
    conditions = [("primary", s) for s in ["full_pipeline", "stage2_skipped", "stage1_only", "wiener", "boll"]] \
               + [("set_a", "full_pipeline"), ("set_b", "full_pipeline")]

    for dname, system in conditions:
        for mode in MODES:
            key = f"{dname}|{system}|{mode}"
            if done(key):
                continue
            clip_log, fps, passes = {}, [], []
            for i, rf in enumerate(ds[dname]):
                yr, sr = read_raw(rf, pipeline)
                yp = get_processed(pipeline, dname, system, i, rf, clip_log)
                fps.append(pair_features(yr, yp, sr, mode, passes))
            record(key, evaluate(*stack(fps)), clip_log, passes)

    for dname in ds:
        for mode in MODES:
            key = f"{dname}|negative_control|{mode}"
            if done(key):
                continue
            record(key, negative_control(ds[dname], mode, pipeline))

    log("\nclipping (max fraction of samples over full scale, before float caching):", clips)
    log("Saved:", AUDIT_JSON)


# ─────────────────────────────── CNN (paper Section 3.6) ─────────────────────────
N_MELS, FMIN, BATCH, EPOCHS, LR, N_FOLDS = 128, 100.0, 32, 15, 1e-3, 5


def mel_input(w, sr):
    """Paper protocol: 128 mels, n_fft 1024, hop 256, fmin 100 Hz, 3-frame edge trim.
    dB relative to each window's own maximum (ref=np.max)."""
    S = librosa.feature.melspectrogram(y=np.asarray(w, dtype=np.float32), sr=sr, n_fft=N_FFT,
                                       hop_length=HOP, n_mels=N_MELS, fmin=FMIN)
    D = librosa.power_to_db(S, ref=np.max)
    return D[:, TRIM:D.shape[1] - TRIM].astype(np.float32)


def build_paper_cnn():
    import torch.nn as nn

    class PaperCNN(nn.Module):
        """Three conv blocks (1->16->32->64), each Conv3x3 + BatchNorm + ReLU + MaxPool2,
        then global average pooling and a linear layer to 2 classes."""
        def __init__(self):
            super().__init__()
            layers, ch = [], [1, 16, 32, 64]
            for i in range(3):
                layers += [nn.Conv2d(ch[i], ch[i + 1], 3, padding=1), nn.BatchNorm2d(ch[i + 1]),
                           nn.ReLU(), nn.MaxPool2d(2)]
            self.features = nn.Sequential(*layers)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.fc = nn.Linear(64, 2)

        def forward(self, x):
            return self.fc(self.pool(self.features(x)).flatten(1))

    return PaperCNN


def set_seeds(seed):
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cnn_samples(pairs_per_recording, sr):
    """pairs_per_recording: list over recordings of [(window_a, window_b), ...]."""
    X, y, g = [], [], []
    for k, pairs in enumerate(pairs_per_recording):
        for a, b in pairs:
            X += [mel_input(a, sr), mel_input(b, sr)]
            y += [0, 1]
            g += [k, k]
    return np.stack(X)[:, None, :, :], np.array(y, dtype=np.int64), np.array(g)


def run_cnn(X, y, g, seeds=None, tag="", rec=None):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    seeds = SEEDS if seeds is None else seeds
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CNN = build_paper_cnn()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    per_seed, per_rec = [], {}
    for s in seeds:
        fold_acc = []
        for f, (tr, te) in enumerate(GroupKFold(n_splits=min(N_FOLDS, len(np.unique(g)))).split(X, y, g)):
            set_seeds(s * 1000 + f)
            model = CNN().to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            crit = torch.nn.CrossEntropyLoss()
            loader = DataLoader(TensorDataset(Xt[tr], yt[tr]), batch_size=BATCH, shuffle=True,
                                generator=torch.Generator().manual_seed(s * 1000 + f))
            model.train()
            for _ in range(EPOCHS):
                for xb, yb in loader:
                    xb, yb = xb.to(dev), yb.to(dev)
                    opt.zero_grad()
                    crit(model(xb), yb).backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                pred = torch.cat([model(Xt[te[i:i + 256]].to(dev)).argmax(1).cpu()
                                  for i in range(0, len(te), 256)]).numpy()
            correct = pred == y[te]
            fold_acc.append(float(correct.mean()))
            ids = g[te] if rec is None else rec[te]
            for rid in np.unique(ids):
                per_rec.setdefault(int(rid), []).append(float(correct[ids == rid].mean()))
        per_seed.append(float(np.mean(fold_acc)))
        log(f"   {tag} seed {s}: {per_seed[-1]:.4f}")
    m, sd = float(np.mean(per_seed)), float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0
    from scipy import stats
    half = float(stats.t.ppf(0.975, len(per_seed) - 1) * sd / np.sqrt(len(per_seed))) if len(per_seed) > 1 else 0.0
    return dict(mean=m, sd=sd, ci95=[m - half, m + half], per_seed=per_seed, seeds=list(seeds),
                per_recording_by_seed=per_rec, n_windows_per_class=int((y == 0).sum()),
                n_groups=int(len(np.unique(g))), device=str(dev))


# ───────────────────────────────────── phase 2 ───────────────────────────────────
TILT_W = np.array([-1.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.0])   # per-band weights of the tilt test


def blockwise_gain(y, sr, gains_db):
    """Apply a per-band gain that is constant within each non-overlapping 4 s block.
    gains_db: (n_blocks, 7). Every block (also for the untouched arm, with zero gain)
    goes through the same STFT -> ISTFT round trip, so both arms are treated alike."""
    B = int(WIN_S * sr)
    masks = band_masks(sr)
    out = []
    for b in range(len(y) // B):
        S = stft(y[b * B:(b + 1) * B])
        for k, m in enumerate(masks):
            S[m] *= 10 ** (gains_db[b][k] / 20.0)
        out.append(istft(S, B))
    return np.concatenate(out) if out else np.zeros(0)


def phase2_manipulations(y, sr, i):
    nb = len(y) // int(WIN_S * sr)
    rng = np.random.default_rng(2024 + i)
    broadband = np.repeat(rng.uniform(-6, 6, size=(nb, 1)), 7, axis=1)
    B = int(WIN_S * sr)
    lev = np.array([10 * np.log10(np.mean(y[b * B:(b + 1) * B] ** 2) + 1e-12) for b in range(nb)])
    t = np.clip(0.5 * (lev - np.median(lev)), -6, 6) if nb else lev
    tilt = t[:, None] * TILT_W[None, :]
    return {"broadband_random": broadband, "content_tilt": tilt}


def am_gate(y, sr, period_s=0.5, depth_db=-20.0, ramp_s=0.01):
    """Positive control for the CNN itself: square-wave amplitude modulation (250 ms on,
    250 ms at -20 dB, 10 ms ramps). Band energies are equalised by matching, but the
    temporal pattern inside every window is not, so a working CNN must detect it."""
    t = np.arange(len(y)) / sr
    sq = (np.floor(t / (period_s / 2)) % 2 == 0).astype(float)
    k = max(1, int(ramp_s * sr))
    sm = np.convolve(sq, np.ones(k) / k, mode="same")
    low = 10 ** (depth_db / 20.0)
    return y * (low + (1 - low) * sm)


PHASE2_PREDICTIONS = [
    "sanity_am_gate (CNN positive control, 250 ms on/off at -20 dB): >= 0.90 under BOTH methods; "
    "if it fails, the CNN/training is not working and no ~0.50 result in this phase counts",
    "broadband_random (random +-6 dB per 4 s block, all bands): ~0.50 under BOTH methods, because the "
    "CNN input is dB relative to each window's own maximum (ref=np.max), which removes any broadband gain; "
    "this test therefore cannot separate the two methods",
    "content_tilt (per-block spectral tilt that follows the block's loudness, up to +-6 dB): "
    "per_window_converged within 0.50 +- 0.03; per_recording clearly above 0.50",
    "published stage1_only: per_window_converged within 0.50 +- 0.03; per_recording at most marginally "
    "above 0.50 (feature-level test gave 0.55)",
]


def cmd_phase2():
    store = load_store()
    ph = store.setdefault("phase2", {})
    if "predictions" not in ph:
        ph["predictions"] = dict(written_at=datetime.datetime.now().isoformat(), items=PHASE2_PREDICTIONS,
                                 acceptance="per_window_converged within 0.50 +- 0.03 for content_tilt "
                                            "and stage1_only")
        ph["protocol"] = dict(pipeline="published", cnn="paper 3-block CNN + BatchNorm + GAP",
                              n_mels=N_MELS, fmin=FMIN, trim=TRIM, batch=BATCH, epochs=EPOCHS, lr=LR,
                              folds=N_FOLDS, seeds=SEEDS, windows_manipulation_tests="4 s, hop 4 s "
                              "(aligned to the gain blocks)", windows_stage1_only="4 s, hop 2 s")
    res = ph.setdefault("results", {})
    save_store(store)

    prim = datasets()["primary"]
    raws = [read_raw(p, "published") for p in prim]
    sr = raws[0][1]

    for mode in MODES:                                   # CNN positive control first
        key = f"sanity_am_gate|{mode}"
        if key in res:
            log(f"{key}: stored, mean={res[key]['mean']:.4f}")
        else:
            ppr = [window_pairs(y, am_gate(y, sr), sr, mode)[0] for y, _ in raws]
            r = run_cnn(*cnn_samples(ppr, sr), tag=key)
            r["recordings"] = [os.path.basename(p) for p in prim]
            res[key] = r
            save_store(store)
            log(f"{key}: mean={r['mean']:.4f} sd={r['sd']:.4f} 95%CI=[{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]")
        if res[key]["mean"] < 0.90:
            log(f"STOP: CNN positive control failed ({key} = {res[key]['mean']:.4f} < 0.90). "
                "The CNN is not learning; ~0.50 results would be meaningless.")
            return

    for test in ("broadband_random", "content_tilt"):
        for mode in MODES:
            key = f"{test}|{mode}"
            if key in res:
                log(f"{key}: stored, mean={res[key]['mean']:.4f}")
                continue
            ppr = []
            for i, (y, _) in enumerate(raws):
                gains = phase2_manipulations(y, sr, i)[test]
                a = blockwise_gain(y, sr, np.zeros_like(gains))
                b = blockwise_gain(y, sr, gains)
                pairs, _ = window_pairs(a, b, sr, mode, hop_s=WIN_S)
                ppr.append(pairs)
            r = run_cnn(*cnn_samples(ppr, sr), tag=key)
            r["recordings"] = [os.path.basename(p) for p in prim]
            res[key] = r
            save_store(store)
            log(f"{key}: mean={r['mean']:.4f} sd={r['sd']:.4f} 95%CI=[{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]")

    for mode in MODES:
        key = f"stage1_only|{mode}"
        if key in res:
            log(f"{key}: stored, mean={res[key]['mean']:.4f}")
            continue
        ppr = []
        for i, (p, (y, _)) in enumerate(zip(prim, raws)):
            yp = get_processed("published", "primary", "stage1_only", i, p, {})
            pairs, _ = window_pairs(y, yp, sr, mode)
            ppr.append(pairs)
        r = run_cnn(*cnn_samples(ppr, sr), tag=key)
        r["recordings"] = [os.path.basename(p) for p in prim]
        res[key] = r
        save_store(store)
        log(f"{key}: mean={r['mean']:.4f} sd={r['sd']:.4f} 95%CI=[{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]")

    log("\n=== Phase 2 summary (CNN, 10 seeds) ===")
    for k, r in res.items():
        ok = ""
        if k.startswith("sanity"):
            ok = "   PASS" if r["mean"] >= 0.90 else "   FAIL (< 0.90)"
        elif k.endswith("per_window_converged") and not k.startswith("broadband"):
            ok = "   PASS" if abs(r["mean"] - 0.5) <= 0.03 else "   FAIL (outside 0.50 +- 0.03)"
        log(f"{k:44s} {r['mean']:.4f} ± {r['sd']:.4f}   95%CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]{ok}")
    log("Saved:", AUDIT_JSON)


# ───────────────────────────────────── phase 4 ───────────────────────────────────
def boll_with_stage2_params(audio, sr):
    """Boll/Berouti subtraction with EXACTLY Stage 2's parameters: pipeline STFT
    (1024/256 Hann, scipy), noise = mean magnitude of the quietest 15% of frames,
    alpha = 2.0, floor = 0.001 x magnitude, original phase, peak 0.95."""
    import scipy.signal as ssig
    fl, hl = 1024, 256
    _, _, Z = ssig.stft(audio, fs=sr, nperseg=fl, noverlap=fl - hl, window="hann")
    M, P = np.abs(Z), np.angle(Z)
    fe = np.sum(M ** 2, axis=0)
    qf = fe < np.percentile(fe, 15)
    N = np.mean(M[:, qf], axis=1, keepdims=True) if qf.sum() > 0 else np.min(M, axis=1, keepdims=True)
    Mc = np.maximum(M - 2.0 * N, 0.001 * M)
    _, out = ssig.istft(Mc * np.exp(1j * P), fs=sr, nperseg=fl, noverlap=fl - hl, window="hann")
    out = out[:len(audio)]
    m = np.max(np.abs(out))
    return out / m * 0.95 if m > 0 else out


PHASE4_CONDITIONS = [          # (label, cached published system name, matching mode)
    ("stage1_only",    "stage1_only",    "per_window_converged"),
    ("stage2_only",    "stage2_only",    "per_window_converged"),
    ("stage3_only",    "stage3_only",    "per_window_converged"),
    ("stage4_only",    "stage4_only",    "per_window_converged"),
    ("stages_1_3_4",   "stage2_skipped", "per_window_converged"),
    ("full_pipeline",  "full_pipeline",  "per_window_converged"),
    ("stages_1_3_4",   "stage2_skipped", "per_recording"),     # comparison: does the matching method matter for the CNN?
    ("full_pipeline",  "full_pipeline",  "per_recording"),
]

PHASE4_PREDICTIONS = [
    "stage4_only ~0.50 (published Griffin-Lim starts from the original phase: identity, 0.000 dB change)",
    "stage1_only ~0.50 (fixed gain on exactly the 7 matching bands)",
    "stage3_only above 0.55 (the soft gate changes the within-window envelope, which matching does not remove)",
    "stage2_only above 0.55",
    "stages_1_3_4 within 5 points of stage3_only (Stages 1 and 4 alone are invisible)",
    "full_pipeline above stages_1_3_4",
    "boll_with_stage2_params produces output identical to stage2_only (max abs difference 0)",
    "per_recording vs per_window_converged differ by less than 3 points for full_pipeline and stages_1_3_4",
]


def cmd_phase4():
    store = load_store()
    ph = store.setdefault("phase4", {})
    if "predictions" not in ph:
        ph["predictions"] = dict(written_at=datetime.datetime.now().isoformat(), items=PHASE4_PREDICTIONS)
        ph["protocol"] = dict(pipeline="published (our_algorithm_staged; full = verbatim our_algorithm)",
                              reference="the untouched raw recording from the published loader "
                                        "(16 kHz, channel 0, peak 0.95); it is NOT passed through STFT/ISTFT "
                                        "or Griffin-Lim before matching",
                              cnn="paper 3-block CNN", seeds=SEEDS, windows="4 s, hop 2 s, trim 3")
    res = ph.setdefault("results", {})
    save_store(store)

    prim = datasets()["primary"]
    raws = [read_raw(p, "published") for p in prim]
    sr = raws[0][1]

    # Boll with Stage 2's exact parameters vs Stage 2 alone: compare the audio itself
    if "boll_with_stage2_params_vs_stage2_only" not in res:
        diffs = []
        for i, (p, (y, _)) in enumerate(zip(prim, raws)):
            a = boll_with_stage2_params(y, sr)
            b = get_processed("published", "primary", "stage2_only", i, p, {})
            n = min(len(a), len(b))
            diffs.append(float(np.max(np.abs(a[:n] - b[:n]))))
        res["boll_with_stage2_params_vs_stage2_only"] = dict(max_abs_diff=max(diffs),
                                                             identical=bool(max(diffs) < 1e-6))
        save_store(store)
    log("Boll with Stage-2 parameters vs Stage 2 alone:", res["boll_with_stage2_params_vs_stage2_only"])

    for label, system, mode in PHASE4_CONDITIONS:
        key = f"{label}|{mode}"
        if key in res:
            log(f"{key}: stored, mean={res[key]['mean']:.4f}")
            continue
        ppr = []
        for i, (p, (y, _)) in enumerate(zip(prim, raws)):
            yp = get_processed("published", "primary", system, i, p, {})
            ppr.append(window_pairs(y, yp, sr, mode)[0])
        r = run_cnn(*cnn_samples(ppr, sr), tag=key)
        r["recordings"] = [os.path.basename(p) for p in prim]
        res[key] = r
        save_store(store)
        log(f"{key}: mean={r['mean']:.4f} sd={r['sd']:.4f} 95%CI=[{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]")

    log("\n=== Phase 4 summary (published pipeline, primary dataset, CNN, 10 seeds) ===")
    for label, _, mode in PHASE4_CONDITIONS:
        r = res[f"{label}|{mode}"]
        log(f"{label + ' | ' + mode:44s} {r['mean']:.4f} ± {r['sd']:.4f}   95%CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")
    a, b = res["full_pipeline|per_window_converged"], res["stages_1_3_4|per_window_converged"]
    d = np.array(a["per_seed"]) - np.array(b["per_seed"])
    from scipy import stats
    t = stats.ttest_rel(a["per_seed"], b["per_seed"])
    try:
        w = stats.wilcoxon(a["per_seed"], b["per_seed"]).pvalue
    except ValueError:
        w = float("nan")
    abl = dict(mean_diff=float(d.mean()), t=float(t.statistic), p=float(t.pvalue), wilcoxon_p=float(w),
               cohens_d=float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("nan"),
               seeds_full_gt_ablated=int((d > 0).sum()), n_seeds=len(d))
    res["ablation_stats_per_window"] = abl
    save_store(store)
    log("Stage-2 ablation (full vs stages 1+3+4, per-window):", abl)
    log("Saved:", AUDIT_JSON)


# ───────────────────────────────────── phase 5 ───────────────────────────────────
PHASE5_PREDICTIONS = [
    "set_a and set_b (full pipeline): clearly above 0.50",
    "comparison systems on the primary dataset: wiener ~0.50; boll between 0.50 and 0.60",
]


def _f(x, fmt=".3f"):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else format(x, fmt)


def synthetic_stats(df):
    """df columns: rt60, gain, source, base, acc (one row per recording, accuracy averaged over seeds)."""
    import pandas as pd
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    out = {}
    m = smf.ols("acc ~ C(rt60) * C(gain)", data=df).fit()
    a = sm.stats.anova_lm(m, typ=2)
    ss_res = float(a.loc["Residual", "sum_sq"])
    out["anova_two_way"] = {idx: dict(F=None if np.isnan(row["F"]) else float(row["F"]),
                                      p=None if np.isnan(row["PR(>F)"]) else float(row["PR(>F)"]),
                                      df=float(row["df"]),
                                      partial_eta2=(float(row["sum_sq"] / (row["sum_sq"] + ss_res))
                                                    if idx != "Residual" and (row["sum_sq"] + ss_res) > 0 else None))
                            for idx, row in a.iterrows()}
    d = df.copy()
    d["rt60_c"] = d["rt60"] - d["rt60"].mean()
    d["gain_c"] = d["gain"] - d["gain"].mean()
    try:
        mm = smf.mixedlm("acc ~ rt60_c * gain_c", d, groups=d["base"]).fit(reml=True)
        ci = mm.conf_int()
        out["mixed_effects"] = dict(
            formula="acc ~ rt60_c * gain_c + (1 | base)   [centred predictors; base = RT60 x source]",
            coefficients={k: dict(estimate=float(mm.params[k]), ci95=[float(ci.loc[k, 0]), float(ci.loc[k, 1])],
                                  p=float(mm.pvalues[k]))
                          for k in ["Intercept", "rt60_c", "gain_c", "rt60_c:gain_c"]},
            base_variance=float(mm.cov_re.iloc[0, 0]), converged=bool(mm.converged))
    except Exception as e:
        out["mixed_effects"] = {"error": repr(e)}
    return out


def cmd_phase5():
    store = load_store()
    ph = store.setdefault("phase5", {})
    if "predictions" not in ph:
        ph["predictions"] = dict(written_at=datetime.datetime.now().isoformat(), items=PHASE5_PREDICTIONS)
        ph["protocol"] = dict(pipeline="published", matching="per_window_converged", cnn="paper 3-block CNN",
                              seeds=SEEDS, windows="4 s, hop 2 s, trim 3")
    res = ph.setdefault("results", {})
    ds = datasets()
    mode = "per_window_converged"
    save_store(store)

    def run_condition(key, dname, system, files):
        if key in res:
            log(f"{key}: stored, mean={res[key]['mean']:.4f}")
            return
        ppr = []
        for i, p in enumerate(files):
            y, sr = read_raw(p, "published")
            yp = get_processed("published", dname, system, i, p, {})
            ppr.append(window_pairs(y, yp, sr, mode)[0])
        r = run_cnn(*cnn_samples(ppr, sr), tag=key)
        r["recordings"] = [os.path.basename(p) for p in files]
        res[key] = r
        save_store(store)
        log(f"{key}: mean={r['mean']:.4f} sd={r['sd']:.4f} 95%CI=[{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]")

    run_condition("set_a|full_pipeline", "set_a", "full_pipeline", ds["set_a"])
    run_condition("set_b|full_pipeline", "set_b", "full_pipeline", ds["set_b"])
    for system in ("wiener", "boll"):
        run_condition(f"primary|{system}", "primary", system, ds["primary"])
    log("\n=== Phase 5 summary (published pipeline, per-window equalisation, paper CNN) ===")
    for k in ("set_a|full_pipeline", "set_b|full_pipeline", "primary|wiener", "primary|boll"):
        r = res[k]
        log(f"{k:36s} {r['mean']:.4f} ± {r['sd']:.4f}   95%CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")
    log("Saved:", AUDIT_JSON)


# ───────────────────────────────────── phase 6 ───────────────────────────────────
def noise_floor_db(y, sr, frame_s=0.02, q=0.15):
    """Paper Section 3.4: mean energy of the quietest 15% of 20 ms frames, in dB
    (non-overlapping frames, computed on the published loader's signal)."""
    n = int(frame_s * sr)
    m = len(y) // n
    e = (np.asarray(y[:m * n]).reshape(m, n) ** 2).mean(axis=1)
    k = max(1, int(np.floor(q * m)))
    return float(10 * np.log10(np.mean(np.sort(e)[:k]) + 1e-20))


def subtraction_magnitude(y, sr):
    """Stage 2's share of the Stage-1 magnitude that it removes: mean(Ms - Mc) / mean(Ms),
    with Stage 1 and Stage 2 exactly as in the published code. The paper does not define
    this quantity; this definition is ours and is checked against the manifest's values."""
    import scipy.signal as ssig
    fl, hl = 1024, 256
    f, _, Z = ssig.stft(y, fs=sr, nperseg=fl, noverlap=fl - hl, window="hann")
    M = np.abs(Z)
    gc = np.select([f < 100, f < 300, f < 500, f < 1000, f < 2000, f < 4000, f <= 16000],
                   [0.05, 0.10, 0.18, 0.35, 0.75, 0.15, 0.35], 0.0)
    Ms = M * gc[:, None]
    fe = np.sum(Ms ** 2, axis=0)
    qf = fe < np.percentile(fe, 15)
    N = np.mean(Ms[:, qf], axis=1, keepdims=True) if qf.sum() > 0 else np.min(Ms, axis=1, keepdims=True)
    Mc = np.maximum(Ms - 2.0 * N, 0.001 * Ms)
    return float(np.mean(Ms - Mc) / (np.mean(Ms) + 1e-20))


def single_changepoint(x_sorted_acc):
    """Least-squares single mean-shift changepoint (what ruptures.Dynp(model='l2'),
    n_bkps=1, min_size=2 computes). Returns the index of the first point after the break."""
    a = np.asarray(x_sorted_acc, dtype=float)
    best, arg = np.inf, None
    for k in range(2, len(a) - 1):
        sse = ((a[:k] - a[:k].mean()) ** 2).sum() + ((a[k:] - a[k:].mean()) ** 2).sum()
        if sse < best:
            best, arg = sse, k
    return arg


def corr_block(x, acc_by_seed):
    """x: (n_rec,), acc_by_seed: (n_rec, n_seeds)."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    per_seed_r = [float(stats.pearsonr(x, acc_by_seed[:, s])[0]) for s in range(acc_by_seed.shape[1])
                  if np.std(acc_by_seed[:, s]) > 0]
    n_s = len(per_seed_r)
    m = float(np.mean(per_seed_r)) if n_s else float("nan")
    half = float(stats.t.ppf(0.975, n_s - 1) * np.std(per_seed_r, ddof=1) / np.sqrt(n_s)) if n_s > 1 else float("nan")
    avg = acc_by_seed.mean(axis=1)
    r, p = stats.pearsonr(x, avg)
    z, se = np.arctanh(r), 1 / np.sqrt(len(x) - 3)
    rho, prho = stats.spearmanr(x, avg)
    return dict(mean_of_seeds_r=m, mean_of_seeds_r_ci95=[m - half, m + half], per_seed_r=per_seed_r,
                seed_averaged_r=float(r), seed_averaged_r_ci95=[float(np.tanh(z - 1.96 * se)), float(np.tanh(z + 1.96 * se))],
                seed_averaged_p=float(p), spearman_rho=float(rho), spearman_p=float(prho))


PHASE6_PREDICTIONS = [
    "primary: accuracy rises with noise floor; seed-averaged Pearson r >= 0.5 with CI excluding 0",
    "primary: single changepoint in noise floor between -50 and -42 dB (original: -46.67 dB)",
    "primary: recordings below -55 dB have mean accuracy within 0.50 +- 0.05; above -45 dB is the highest bin",
    "AQQD Set A and Set B: positive correlation, weaker than primary; the below -55 dB bin stays above 0.55",
]


def cmd_phase6():
    import pandas as pd
    from scipy import stats
    store = load_store()
    ph = store.setdefault("phase6", {})
    ph["predictions"] = ph.get("predictions") or dict(written_at=datetime.datetime.now().isoformat(),
                                                      items=PHASE6_PREDICTIONS)
    sources = {
        "primary": store.get("phase4", {}).get("results", {}).get("full_pipeline|per_window_converged"),
        "set_a": store.get("phase5", {}).get("results", {}).get("set_a|full_pipeline"),
        "set_b": store.get("phase5", {}).get("results", {}).get("set_b|full_pipeline"),
    }
    missing = [k for k, v in sources.items() if not v]
    if missing:
        log("STOP: per-recording CNN accuracies missing for", missing, "- run phase4 and phase5 first.")
        return
    ds = datasets()
    with open(cfg["manifest_path"], encoding="utf-8") as f:
        manifest = json.load(f)
    man = {}
    for key in (cfg["aqqd_set_a_key"], cfg["aqqd_set_b_key"]):
        for e in manifest[key]:
            if isinstance(e, dict):
                man[e["filename"]] = e

    out, frames = {}, {}
    for name, r in sources.items():
        files = ds[name]
        assert [os.path.basename(f) for f in files] == r["recordings"], f"recording order mismatch in {name}"
        prs = r["per_recording_by_seed"]
        n_seeds = len(r["per_seed"])
        acc = np.array([prs[str(i)] if str(i) in prs else prs[i] for i in range(len(files))])
        assert acc.shape == (len(files), n_seeds), f"{name}: unexpected per-recording shape {acc.shape}"
        rows = []
        for i, fpath in enumerate(files):
            y, sr = read_raw(fpath, "published")
            base = os.path.basename(fpath)
            rows.append(dict(file=base, noise_floor_db=noise_floor_db(y, sr), subtraction_magnitude=subtraction_magnitude(y, sr),
                             manifest_noise_floor_db=man.get(base, {}).get("noise_floor_db"),
                             manifest_subtraction_magnitude=man.get(base, {}).get("subtraction_magnitude"),
                             acc_seed_avg=float(acc[i].mean())))
        df = pd.DataFrame(rows)
        frames[name] = df
        o = dict(n=len(df),
                 noise_floor=corr_block(df.noise_floor_db, acc),
                 subtraction_magnitude=corr_block(df.subtraction_magnitude, acc),
                 nf_vs_subtraction_r=float(stats.pearsonr(df.noise_floor_db, df.subtraction_magnitude)[0]))
        if df.manifest_noise_floor_db.notna().all():
            o["check_vs_manifest"] = dict(
                noise_floor_r=float(stats.pearsonr(df.noise_floor_db, df.manifest_noise_floor_db.astype(float))[0]),
                noise_floor_mean_abs_diff_db=float(np.mean(np.abs(df.noise_floor_db - df.manifest_noise_floor_db.astype(float)))))
            if df.manifest_subtraction_magnitude.notna().all():
                o["check_vs_manifest"]["subtraction_magnitude_r"] = float(
                    stats.pearsonr(df.subtraction_magnitude, df.manifest_subtraction_magnitude.astype(float))[0])
            o["noise_floor_manifest"] = corr_block(df.manifest_noise_floor_db.astype(float), acc)
        bins = {}
        for label, sel in (("above_-45", df.noise_floor_db > -45),
                           ("-45_to_-55", (df.noise_floor_db <= -45) & (df.noise_floor_db >= -55)),
                           ("below_-55", df.noise_floor_db < -55)):
            v = df.acc_seed_avg[sel].values
            half = float(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")
            bins[label] = dict(n=int(len(v)), mean=float(v.mean()) if len(v) else None,
                               ci95=[float(v.mean() - half), float(v.mean() + half)] if len(v) > 1 else None)
        o["bins"] = bins
        d = df.sort_values("noise_floor_db").reset_index(drop=True)
        k = single_changepoint(d.acc_seed_avg.values)
        if k is not None:
            o["changepoint"] = dict(threshold_db=float((d.noise_floor_db[k - 1] + d.noise_floor_db[k]) / 2),
                                    mean_below=float(d.acc_seed_avg[:k].mean()), mean_above=float(d.acc_seed_avg[k:].mean()),
                                    n_below=int(k), n_above=int(len(d) - k))
        o["per_recording"] = rows
        out[name] = o
        log(f"\n[{name}]  n={o['n']}")
        nf = o["noise_floor"]
        log(f"  noise floor vs accuracy: mean-of-seeds r={nf['mean_of_seeds_r']:.3f} "
            f"[{nf['mean_of_seeds_r_ci95'][0]:.3f},{nf['mean_of_seeds_r_ci95'][1]:.3f}] | seed-averaged r={nf['seed_averaged_r']:.3f} "
            f"[{nf['seed_averaged_r_ci95'][0]:.3f},{nf['seed_averaged_r_ci95'][1]:.3f}] p={nf['seed_averaged_p']:.2g} | Spearman={nf['spearman_rho']:.3f}")
        sm_ = o["subtraction_magnitude"]
        log(f"  subtraction magnitude vs accuracy: mean-of-seeds r={sm_['mean_of_seeds_r']:.3f} | seed-averaged r={sm_['seed_averaged_r']:.3f} "
            f"[{sm_['seed_averaged_r_ci95'][0]:.3f},{sm_['seed_averaged_r_ci95'][1]:.3f}]   (noise floor vs subtraction r={o['nf_vs_subtraction_r']:.3f})")
        if "check_vs_manifest" in o:
            log("  check against manifest values:", {k: round(v, 3) for k, v in o["check_vs_manifest"].items()})
        for label, b in bins.items():
            ci = f"[{b['ci95'][0]:.3f},{b['ci95'][1]:.3f}]" if b["ci95"] else ""
            log(f"  bin {label:11s} n={b['n']:3d}  mean acc={b['mean'] if b['mean'] is None else round(b['mean'], 4)} {ci}")
        if "changepoint" in o:
            c = o["changepoint"]
            log(f"  changepoint: {c['threshold_db']:.2f} dB  (below: {c['mean_below']:.3f}, n={c['n_below']}; above: {c['mean_above']:.3f}, n={c['n_above']})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for ax, (name, df) in zip(axes, frames.items()):
            ax.scatter(df.noise_floor_db, df.acc_seed_avg, s=18, color="#2E5395", alpha=0.8)
            for xline in (-45, -55):
                ax.axvline(xline, color="grey", lw=0.8, ls=":")
            if "changepoint" in out[name]:
                ax.axvline(out[name]["changepoint"]["threshold_db"], color="#C0392B", lw=1.2, ls="--",
                           label=f"changepoint {out[name]['changepoint']['threshold_db']:.1f} dB")
                ax.legend(loc="upper left", fontsize=8, frameon=False)
            ax.axhline(0.5, color="black", lw=0.6)
            ax.set_title({"primary": "Primary dataset", "set_a": "AQQD Set A", "set_b": "AQQD Set B"}[name] + f" (n={len(df)})")
            ax.set_xlabel("Noise floor (dB)")
        axes[0].set_ylabel("Per-recording accuracy (mean of 10 seeds)")
        fig.tight_layout()
        fig_path = os.path.join(cfg["output_dir"], "figure1_noise_floor_audit.png")
        fig.savefig(fig_path, dpi=200)
        out["figure"] = fig_path
        log("\nFigure saved:", fig_path)
    except Exception as e:
        log("figure not produced:", repr(e))

    ph["results"] = out
    save_store(store)
    log("Saved:", AUDIT_JSON)


# ───────────────────────────────────── phase 7 ───────────────────────────────────
def lag_samples(ref, y, max_lag=1600):
    import scipy.signal as ssig
    n = min(len(ref), len(y))
    c = ssig.correlate(y[:n], ref[:n], mode="full", method="fft")
    lags = ssig.correlation_lags(n, n, mode="full")
    sel = np.abs(lags) <= max_lag
    return int(lags[sel][np.argmax(np.abs(c[sel]))])


PHASE7_PREDICTIONS = [
    "WPE (taps=10 and taps=100): correlation with the input > 0.7, lag 0, no NaN/Inf, length preserved",
    "WPE: energy features after per-window equalisation at chance (<= 0.55)",
    "Schroeder: WPE shortens the measured tail RT60; taps=100 more than taps=10 at RT60 >= 0.9 s",
]


def cmd_phase7():
    store = load_store()
    ph = store.setdefault("phase7", {})
    if "predictions" not in ph:
        ph["predictions"] = dict(written_at=datetime.datetime.now().isoformat(), items=PHASE7_PREDICTIONS)
        ph["protocol"] = dict(wpe="nara_wpe, STFT 512/128, input shaped (F, 1, T); "
                                            "config A taps=10, config B taps=100; delay=3, iterations=3",
                              matching="per_window_converged", cnn="paper 3-block CNN", seeds=SEEDS)
    res = ph.setdefault("results", {})
    save_store(store)
    ds = datasets()
    prim = ds["primary"]
    raws = [read_raw(p, "published") for p in prim]
    sr = raws[0][1]

    # A. what each WPE variant does to the real recordings
    if "signal_checks" not in res:
        chk = {}
        for system in ("wpe_fixed_t10", "wpe_fixed_t100"):
            rows = []
            for i, (p, (y, _)) in enumerate(zip(prim, raws)):
                yp = get_processed("published", "primary", system, i, p, {})
                n = min(len(y), len(yp))
                rows.append(dict(len_equal=bool(len(yp) == len(y)),
                                 corr=float(np.corrcoef(y[:n], yp[:n])[0, 1]),
                                 first50ms_energy=float(np.sum(yp[:int(0.05 * sr)] ** 2) / (np.sum(yp ** 2) + 1e-20)),
                                 lag=lag_samples(y, yp), rms_ratio=float(np.sqrt(np.mean(yp[:n] ** 2)) / (np.sqrt(np.mean(y[:n] ** 2)) + 1e-20)),
                                 finite=bool(np.all(np.isfinite(yp)))))
            c = np.array([r["corr"] for r in rows]); e = np.array([r["first50ms_energy"] for r in rows])
            chk[system] = dict(corr_median=float(np.median(c)), corr_min=float(c.min()),
                               first50ms_energy_median=float(np.median(e)),
                               lag_nonzero=int(sum(r["lag"] != 0 for r in rows)),
                               len_equal_all=bool(all(r["len_equal"] for r in rows)),
                               all_finite=bool(all(r["finite"] for r in rows)),
                               rms_ratio_median=float(np.median([r["rms_ratio"] for r in rows])))
            log(f"A) {system:15s}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in chk[system].items()})
        res["signal_checks"] = chk
        save_store(store)

    # B. energy baselines (Phase 3 rules) for the WPE
    for system in ("wpe_fixed_t10", "wpe_fixed_t100"):
        for mode in MODES:
            key = f"energy_baseline|{system}|{mode}"
            if key in res:
                continue
            fps = [pair_features(y, get_processed("published", "primary", system, i, p, {}), sr, mode)
                   for i, (p, (y, _)) in enumerate(zip(prim, raws))]
            res[key] = evaluate(*stack(fps))
            save_store(store)
            show(key, res[key])

    # C. CNN on the primary dataset
    for system in ("wpe_fixed_t10", "wpe_fixed_t100"):
        key = f"cnn_primary|{system}"
        if key in res:
            log(f"{key}: stored, mean={res[key]['mean']:.4f}")
            continue
        ppr = [window_pairs(y, get_processed("published", "primary", system, i, p, {}), sr, "per_window_converged")[0]
               for i, (p, (y, _)) in enumerate(zip(prim, raws))]
        r = run_cnn(*cnn_samples(ppr, sr), tag=key)
        r["recordings"] = [os.path.basename(p) for p in prim]
        res[key] = r
        save_store(store)
        log(f"{key}: mean={r['mean']:.4f} sd={r['sd']:.4f} 95%CI=[{r['ci95'][0]:.4f},{r['ci95'][1]:.4f}]")

    # E. measured RT60 reduction (Schroeder) on dry speech + silent tail
    if "schroeder" not in res:
        pool = ds["set_a"] + ds["set_b"]
        cleanest, _ = ua._select_cleanest(pool, cfg["n_synthetic_replicates"], cfg["sr"])
        sch = {}
        for rt in cfg["rt60_levels"]:
            rir, _ = ua._simulate_rir(rt, 16000)
            vals = {k: [] for k in ("input", "wpe_fixed_t10", "wpe_fixed_t100")}
            for f in cleanest:
                dry = pub.load_audio(f)[:int(4.0 * 16000)].copy()
                fade = int(0.02 * 16000)
                dry[-fade:] *= np.linspace(1, 0, fade)
                onset = len(dry)
                x = np.concatenate([dry, np.zeros(int(1.5 * 16000))])
                rev = np.convolve(x, rir)[:len(x)]
                rev = rev / (np.max(np.abs(rev)) + 1e-12) * 0.95
                vals["input"].append(ua._schroeder_rt60(rev[onset:], 16000))
                for system in ("wpe_fixed_t10", "wpe_fixed_t100"):
                    vals[system].append(ua._schroeder_rt60(SYSTEMS["published"][system](rev, 16000)[onset:], 16000))
            sch[str(rt)] = {k: float(np.nanmedian(v)) for k, v in vals.items()}
            log(f"E) RT60 {rt}s  median measured tail RT60:", {k: round(v, 3) for k, v in sch[str(rt)].items()})
        res["schroeder"] = sch
        save_store(store)

    # ---------- summary ----------
    log("\n=== Phase 7 summary ===")
    for system, c in res["signal_checks"].items():
        log(f"{system:15s} corr with input (median) {c['corr_median']:.3f} | lag != 0: {c['lag_nonzero']}/{len(prim)}"
            f" | finite: {c['all_finite']}")
    for system in ("wpe_fixed_t10", "wpe_fixed_t100"):
        r = res[f"cnn_primary|{system}"]
        log(f"CNN primary, {system}: {r['mean']:.4f} ± {r['sd']:.4f}  95%CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]")
    log("\nMeasured tail RT60 (Schroeder, median over sources):")
    for rt, v in res["schroeder"].items():
        log(f"{rt:>7} input {v['input']:7.3f}  WPE t10 {v['wpe_fixed_t10']:7.3f}  WPE t100 {v['wpe_fixed_t100']:7.3f}")
    log("Saved:", AUDIT_JSON)


# ───────────────────────────────────── phase 8 ───────────────────────────────────
REGEN_SR = 16000
EARLY_MS = 50.0


def regen_corpus(ds):
    """Rebuild the synthetic RT60 x noise-gain corpus with speech, noise and RIR all at 16 kHz.
    Mixing rule: y = conv(dry, rir)[:len(dry)] + gain * noise (no normalisation), plus an ORACLE twin
    whose RIR is cut EARLY_MS after the direct-path peak (late reverberation removed; the
    direct path, early reflections and the noise are identical to the raw clip)."""
    pool = ds["set_a"] + ds["set_b"]
    n_rep = cfg["n_synthetic_replicates"]
    cleanest, noisiest = ua._select_cleanest(pool, n_rep, cfg["sr"])
    # paper Section 3.10 invariant: every base (RT60 x source) gets its OWN noise segment, fixed across
    # that base's gain levels; bases cycle through the 25 noisiest recordings (implemented here so the
    # rule does not depend on the installed configuration)
    n_bases = len(cfg["rt60_levels"]) * n_rep
    noise_files = [noisiest[b % len(noisiest)] for b in range(n_bases)]

    def load16(path):
        y, sr = sf.read(path)
        y = y.mean(axis=1) if y.ndim > 1 else y
        return librosa.resample(y, orig_sr=sr, target_sr=REGEN_SR) if sr != REGEN_SR else y

    d = os.path.join(CACHE, "regen16k")
    os.makedirs(d, exist_ok=True)
    items, rir_info, base_idx = [], {}, 0
    for rt in cfg["rt60_levels"]:
        rir, measured = ua._simulate_rir(rt, REGEN_SR)
        peak = int(np.argmax(np.abs(rir)))
        rir_early = rir[:peak + int(EARLY_MS / 1000 * REGEN_SR)]
        late_frac = float(np.sum(rir[len(rir_early):] ** 2) / np.sum(rir ** 2))
        rir_info[str(rt)] = dict(measured_rt60=float(measured), late_energy_fraction=late_frac)
        for i, dry_f in enumerate(cleanest):
            dry = load16(dry_f)
            noise = np.resize(load16(noise_files[base_idx]), len(dry))
            base_idx += 1
            full = np.convolve(dry, rir)[:len(dry)]
            early = np.convolve(dry, rir_early)[:len(dry)]
            for gn in cfg["noise_gain_levels"]:
                paths = {}
                for tag, sig in (("raw", full + gn * noise), ("oracle", early + gn * noise)):
                    fp = os.path.join(d, f"{tag}_rt{rt}_g{gn}_{i}.wav")
                    if not os.path.exists(fp):
                        sf.write(fp, sig, REGEN_SR, subtype="FLOAT")
                    paths[tag] = fp
                items.append(dict(rt60=rt, gain=gn, source=i, raw=paths["raw"], oracle=paths["oracle"]))
    return items, rir_info, [os.path.basename(f) for f in cleanest]


def pooled_generic(pairs, tag):
    """pairs: list of dict(rt60, gain, source, y_a, y_b). One CNN over all pairs,
    GroupKFold by speech source, per-recording accuracy from held-out predictions."""
    import pandas as pd
    ppr = [window_pairs(p["y_a"], p["y_b"], REGEN_SR, "per_window_converged")[0] for p in pairs]
    X, y, k = cnn_samples(ppr, REGEN_SR)
    g = np.array([pairs[j]["source"] for j in k])
    r = run_cnn(X, y, g, tag=tag, rec=k)
    rows = [dict(rt60=pairs[j]["rt60"], gain=pairs[j]["gain"], source=pairs[j]["source"],
                 base=f"{pairs[j]['rt60']}_{pairs[j]['source']}", acc=float(np.mean(v)))
            for j, v in r["per_recording_by_seed"].items()]
    df = pd.DataFrame(rows)
    r["per_recording_table"] = rows
    r["cell_means"] = {f"rt{rt}_g{gn}": float(df[(df.rt60 == rt) & (df.gain == gn)].acc.mean())
                       for rt in cfg["rt60_levels"] for gn in cfg["noise_gain_levels"]}
    r["rt60_means"] = {str(rt): float(df[df.rt60 == rt].acc.mean()) for rt in cfg["rt60_levels"]}
    r["gain_means"] = {str(gn): float(df[df.gain == gn].acc.mean()) for gn in cfg["noise_gain_levels"]}
    r["stats"] = synthetic_stats(df)
    return r


PHASE8_PREDICTIONS = [
    "ORACLE late-reverberation removal: detectability rises with RT60 (mixed-model RT60 coefficient positive, "
    "95% CI excluding 0) -> the protocol is sensitive to reverberation-specific structure",
    "published pipeline: RT60 coefficient's CI includes 0 and the noise-gain coefficient is positive",
]


def cmd_phase8():
    store = load_store()
    ph = store.setdefault("phase8", {})
    if "predictions" not in ph:
        ph["predictions"] = dict(written_at=datetime.datetime.now().isoformat(), items=PHASE8_PREDICTIONS)
        ph["protocol"] = dict(corpus="16 kHz speech, noise and RIR; 8 sources x 5 RT60 x 5 noise gains",
                              oracle=f"RIR truncated {EARLY_MS:.0f} ms after the direct-path peak; noise identical",
                              matching="per_window_converged", cnn="paper 3-block CNN", seeds=SEEDS,
                              cv="GroupKFold by speech source")
    res = ph.setdefault("results", {})
    save_store(store)
    ds = datasets()

    items, rir_info, sources = regen_corpus(ds)
    res["rir_info"], res["sources"] = rir_info, sources
    save_store(store)
    log("RIR check (16 kHz):", {k: {a: round(b, 3) for a, b in v.items()} for k, v in rir_info.items()})

    if "oracle" not in res:
        pairs = [dict(rt60=it["rt60"], gain=it["gain"], source=it["source"],
                      y_a=sf.read(it["raw"])[0], y_b=sf.read(it["oracle"])[0]) for it in items]
        res["oracle"] = pooled_generic(pairs, "oracle")
        save_store(store)
    if "pipeline_regen" not in res:
        pairs = []
        for it in items:
            ya = sf.read(it["raw"])[0]
            ya = ya / (np.max(np.abs(ya)) + 1e-10) * 0.95          # the published loader's peak normalisation
            yb = get_processed("published", f"regen_rt{it['rt60']}_g{it['gain']}", "full_pipeline",
                               it["source"], it["raw"], {})
            pairs.append(dict(rt60=it["rt60"], gain=it["gain"], source=it["source"], y_a=ya, y_b=yb))
        res["pipeline_regen"] = pooled_generic(pairs, "pipeline_regen")
        save_store(store)

    log("\n=== Phase 8 summary (16 kHz corpus, pooled CNN, 10 seeds) ===")
    log(f"\n{'RT60':>6} {'late-energy':>12} {'oracle':>8} {'pipeline':>9}")
    for rt in cfg["rt60_levels"]:
        log(f"{rt:>6} {rir_info[str(rt)]['late_energy_fraction']:12.3f} "
            f"{res['oracle']['rt60_means'][str(rt)]:8.3f} {res['pipeline_regen']['rt60_means'][str(rt)]:9.3f}")
    log("\nby noise gain:", {k: {a: round(b, 3) for a, b in res[k]["gain_means"].items()} for k in ("oracle", "pipeline_regen")})
    for name in ("oracle", "pipeline_regen"):
        st = res[name]["stats"]
        log(f"\n{name}: overall {res[name]['mean']:.4f} ± {res[name]['sd']:.4f}")
        for k, v in st["anova_two_way"].items():
            if k != "Residual":
                log(f"   ANOVA {k:18s} F={_f(v['F'])}  p={_f(v['p'], '.3g')}  partial eta2={_f(v['partial_eta2'])}")
        for k, v in st.get("mixed_effects", {}).get("coefficients", {}).items():
            log(f"   mixed {k:14s} {v['estimate']:+.4f}  95%CI [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]  p={v['p']:.3g}")
    log("Saved:", AUDIT_JSON)


# ───────────────────────────────────── phase 9 ───────────────────────────────────
GC_SEEDS = 3          # Grad-CAM models per fold (the paper averaged 3 fixed seeds)
N_OCC = 8             # occlusion groups of 16 mel bins each


def gradcam_and_occlusion(X, y, g, seeds):
    """Grad-CAM (last conv block) and band-occlusion importance, both on HELD-OUT windows
    (GroupKFold by recording), plus a model-randomisation sanity check (untrained network)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CNN = build_paper_cnn()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    prof = {0: [], 1: []}          # trained model, per class: list of (n_windows, 128) band profiles
    prof_rand = {0: [], 1: []}     # untrained model
    per_seed_prof = {}
    occ_drop = []                  # (seeds*folds, N_OCC)

    def cam(model, xb, target):
        acts = {}
        h1 = model.features[10].register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
        xb = xb.clone().requires_grad_(False)
        out = model(xb)
        a = acts["a"]
        a.retain_grad()
        score = out[:, target].sum()
        model.zero_grad()
        score.backward()
        w = a.grad.mean(dim=(2, 3), keepdim=True)
        c = F.relu((w * a).sum(dim=1, keepdim=True))
        c = F.interpolate(c, size=xb.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        h1.remove()
        p = c.mean(dim=2)                                  # average over time -> (n, 128 mel bins)
        return (p / (p.sum(dim=1, keepdim=True) + 1e-12)).detach().cpu().numpy()

    for s in seeds:
        seed_prof = []
        for f, (tr, te) in enumerate(GroupKFold(n_splits=min(N_FOLDS, len(np.unique(g)))).split(X, y, g)):
            set_seeds(s * 1000 + f)
            rand_model = CNN().to(dev).eval()               # same architecture, never trained
            model = CNN().to(dev)
            opt = torch.optim.Adam(model.parameters(), lr=LR)
            crit = torch.nn.CrossEntropyLoss()
            loader = DataLoader(TensorDataset(Xt[tr], yt[tr]), batch_size=BATCH, shuffle=True,
                                generator=torch.Generator().manual_seed(s * 1000 + f))
            model.train()
            for _ in range(EPOCHS):
                for xb, yb in loader:
                    xb, yb = xb.to(dev), yb.to(dev)
                    opt.zero_grad()
                    crit(model(xb), yb).backward()
                    opt.step()
            model.eval()
            for cls in (0, 1):
                idx = te[y[te] == cls]
                for i in range(0, len(idx), 64):
                    xb = Xt[idx[i:i + 64]].to(dev)
                    pc = cam(model, xb, cls)
                    prof[cls].append(pc)
                    prof_rand[cls].append(cam(rand_model, xb, cls))
                    if cls == 1:
                        seed_prof.append(pc)
            # occlusion: fill one group of 16 mel bins with the window's minimum, re-score
            with torch.no_grad():
                xte = Xt[te].to(dev)
                base = (model(xte).argmax(1).cpu().numpy() == y[te]).mean()
                drops = []
                for b in range(N_OCC):
                    xo = xte.clone()
                    lo, hi = b * (N_MELS // N_OCC), (b + 1) * (N_MELS // N_OCC)
                    mins = xo.amin(dim=(2, 3), keepdim=True)
                    xo[:, :, lo:hi, :] = mins.expand(-1, -1, hi - lo, xo.shape[-1])
                    drops.append(float(base - (model(xo).argmax(1).cpu().numpy() == y[te]).mean()))
                occ_drop.append(drops)
        per_seed_prof[s] = np.concatenate(seed_prof).mean(axis=0)

    from scipy import stats
    mel_f = librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=FMIN, fmax=REGEN_SR / 2)[1:-1]
    thirds = [(0, 43), (43, 86), (86, 128)]
    out = {"mel_centre_hz_thirds": [[float(mel_f[a]), float(mel_f[b - 1])] for a, b in thirds]}
    for cls, name in ((0, "raw_class"), (1, "processed_class")):
        pt = np.concatenate(prof[cls]).mean(axis=0)
        pr = np.concatenate(prof_rand[cls]).mean(axis=0)
        out[name] = dict(profile=pt.tolist(),
                         thirds_share=[float(pt[a:b].sum()) for a, b in thirds],
                         random_model_thirds_share=[float(pr[a:b].sum()) for a, b in thirds],
                         spearman_trained_vs_random=float(stats.spearmanr(pt, pr)[0]))
    keys = list(per_seed_prof)
    out["seed_stability_spearman"] = [float(stats.spearmanr(per_seed_prof[a], per_seed_prof[b])[0])
                                      for i, a in enumerate(keys) for b in keys[i + 1:]]
    occ = np.array(occ_drop)
    out["occlusion"] = dict(group_hz=[[float(mel_f[b * 16]), float(mel_f[b * 16 + 15])] for b in range(N_OCC)],
                            mean_accuracy_drop=occ.mean(axis=0).tolist(), sd=occ.std(axis=0).tolist())
    return out


BETAS = [0.001, 0.01, 0.05, 0.1]


def musical_noise_index(y, sr, beta):
    """Manipulation check for the beta-sweep, on the published Stage 1 + 2 magnitudes:
    floored = share of time-frequency bins held at the floor (beta x magnitude);
    isolated = share of bins that survive subtraction while all 8 neighbours are floored
    (isolated spectral peaks, the physical form of musical noise)."""
    import scipy.signal as ssig
    from scipy.ndimage import uniform_filter
    fl, hl = 1024, 256
    f, _, Z = ssig.stft(y, fs=sr, nperseg=fl, noverlap=fl - hl, window="hann")
    M = np.abs(Z)
    gc = np.select([f < 100, f < 300, f < 500, f < 1000, f < 2000, f < 4000, f <= 16000],
                   [0.05, 0.10, 0.18, 0.35, 0.75, 0.15, 0.35], 0.0)
    Ms = M * gc[:, None]
    fe = np.sum(Ms ** 2, axis=0)
    qf = fe < np.percentile(fe, 15)
    N = np.mean(Ms[:, qf], axis=1, keepdims=True) if qf.sum() > 0 else np.min(Ms, axis=1, keepdims=True)
    floored = (Ms - 2.0 * N) <= beta * Ms
    surv = ~floored
    neigh_floored = uniform_filter(floored.astype(float), size=3, mode="nearest") * 9 - floored
    isolated = surv & (neigh_floored >= 8 - 1e-9)
    Mc = np.maximum(Ms - 2.0 * N, beta * Ms)
    iso_contrast = (20 * np.log10((Mc[isolated].mean() + 1e-20) / (Mc[floored].mean() + 1e-20))
                    if isolated.any() and floored.any() else float("nan"))
    return float(floored.mean()), float(isolated.mean()), float(iso_contrast)


PHASE9_PREDICTIONS = [
    "Grad-CAM sanity: trained-vs-untrained band profiles are clearly different (Spearman < 0.5) and "
    "seed-to-seed profiles agree (median Spearman > 0.7); otherwise the maps are not interpretable",
    "if the original localisation holds, the processed-class Grad-CAM mass and the largest occlusion drops "
    "sit in the upper mel third on the primary dataset",
    "beta-sweep manipulation check: the isolated-peak (musical-noise) share and its contrast fall as beta rises",
    "beta-sweep: detectability does NOT fall as beta rises (accuracy at beta=0.1 >= accuracy at beta=0.001 "
    "minus 3 points), i.e. musical noise is not what the CNN detects",
]


def cmd_phase9():
    store = load_store()
    ph = store.setdefault("phase9", {})
    if "predictions" not in ph:
        ph["predictions"] = dict(written_at=datetime.datetime.now().isoformat(), items=PHASE9_PREDICTIONS)
        ph["protocol"] = dict(gradcam="last conv block (block 3 ReLU), class score gradient, time-averaged band "
                                      "profile, held-out windows only (GroupKFold by recording)",
                              gradcam_seeds=SEEDS[:GC_SEEDS], sanity="untrained network with the same "
                              "architecture (randomly initialised, never trained)", occlusion=f"{N_OCC} groups of 16 mel bins "
                              "set to the window minimum", beta_values=BETAS, matching="per_window_converged")
    res = ph.setdefault("results", {})
    save_store(store)
    ds = datasets()

    for name in ("primary", "set_a", "set_b"):
        key = f"gradcam|{name}"
        if key in res:
            continue
        ppr = []
        for i, p in enumerate(ds[name]):
            y, sr = read_raw(p, "published")
            ppr.append(window_pairs(y, get_processed("published", name, "full_pipeline", i, p, {}), sr,
                                    "per_window_converged")[0])
        res[key] = gradcam_and_occlusion(*cnn_samples(ppr, sr), seeds=SEEDS[:GC_SEEDS])
        save_store(store)
        r = res[key]
        log(f"{key}: processed-class thirds {np.round(r['processed_class']['thirds_share'], 3).tolist()} | "
            f"untrained {np.round(r['processed_class']['random_model_thirds_share'], 3).tolist()} | "
            f"trained-vs-untrained rho={r['processed_class']['spearman_trained_vs_random']:.2f} | "
            f"seed stability {np.round(r['seed_stability_spearman'], 2).tolist()}")

    prim = ds["primary"]
    raws = [read_raw(p, "published") for p in prim]
    sr = raws[0][1]
    for beta in BETAS:
        key = f"beta|{beta}"
        if key in res:
            continue
        sysname = "full_pipeline" if beta == 0.001 else f"full_beta{beta}"
        SYSTEMS["published"].setdefault(sysname, lambda yy, ss, b=beta: pub.our_algorithm_staged(yy, ss, beta=b))
        mni = np.array([musical_noise_index(y, sr, beta) for y, _ in raws])
        if beta == 0.001 and "full_pipeline|per_window_converged" in store.get("phase4", {}).get("results", {}):
            r = dict(store["phase4"]["results"]["full_pipeline|per_window_converged"])
            r = {k: r[k] for k in ("mean", "sd", "ci95", "per_seed")}
            r["source"] = "phase4 (identical configuration)"
        else:
            ppr = [window_pairs(y, get_processed("published", "primary", sysname, i, p, {}), sr, "per_window_converged")[0]
                   for i, (p, (y, _)) in enumerate(zip(prim, raws))]
            full = run_cnn(*cnn_samples(ppr, sr), tag=key)
            r = {k: full[k] for k in ("mean", "sd", "ci95", "per_seed")}
        r.update(floored_share=float(np.median(mni[:, 0])), isolated_peak_share=float(np.median(mni[:, 1])),
                 isolated_peak_contrast_db=float(np.nanmedian(mni[:, 2])))
        res[key] = r
        save_store(store)
        log(f"{key}: acc {r['mean']:.4f} ± {r['sd']:.4f} | floored {r['floored_share']:.3f} | "
            f"isolated peaks {r['isolated_peak_share']:.4f} | isolated-peak contrast {r['isolated_peak_contrast_db']:.1f} dB")

    log("\n=== Phase 9 summary ===")
    for name in ("primary", "set_a", "set_b"):
        r = res[f"gradcam|{name}"]
        pc = r["processed_class"]
        log(f"[{name}] Grad-CAM share low/mid/upper mel third: processed {np.round(pc['thirds_share'], 3).tolist()} "
            f"| raw {np.round(r['raw_class']['thirds_share'], 3).tolist()} | untrained {np.round(pc['random_model_thirds_share'], 3).tolist()}")
        log(f"         sanity: trained-vs-untrained rho={pc['spearman_trained_vs_random']:.2f}; seed-to-seed rho "
            f"{np.round(r['seed_stability_spearman'], 2).tolist()}")
        log("         occlusion accuracy drop by band (Hz): " + ", ".join(
            f"{int(a)}-{int(b)}:{d:+.3f}" for (a, b), d in zip(r["occlusion"]["group_hz"], r["occlusion"]["mean_accuracy_drop"])))
    log("mel thirds (Hz):", [[int(a), int(b)] for a, b in res["gradcam|primary"]["mel_centre_hz_thirds"]])
    log(f"\nbeta-sweep (primary, full pipeline, per-window matching, {len(SEEDS)} seeds):")
    for beta in BETAS:
        r = res[f"beta|{beta}"]
        log(f"   beta={beta:<6} acc {r['mean']:.4f} ± {r['sd']:.4f}  95%CI [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | "
            f"floored {r['floored_share']:.3f} | isolated peaks {r['isolated_peak_share']:.4f} | contrast {r['isolated_peak_contrast_db']:.1f} dB")
    log("Saved:", AUDIT_JSON)


COMMANDS = dict(verify=cmd_verify, phase3=cmd_phase3, phase2=cmd_phase2, phase4=cmd_phase4, phase5=cmd_phase5,
                phase6=cmd_phase6, phase7=cmd_phase7, phase8=cmd_phase8, phase9=cmd_phase9)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=list(COMMANDS))
    args = ap.parse_args()
    log(f"audit {args.command} | seeds={SEEDS} | output={AUDIT_JSON}")
    COMMANDS[args.command]()
