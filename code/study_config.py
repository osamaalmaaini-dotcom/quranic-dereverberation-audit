"""Paths, constants and room-acoustics helpers shared by audit.py and audit_q1.py.

Set the four paths below (or the environment variables of the same name) before running.
Sample membership is fixed by data/manifest.json; do not edit it."""
import json
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)

CONFIG = {
    "dry_run": False,
    "primary_dataset_dir": os.environ.get("PRIMARY_DIR", r"C:\path\to\primary_48_recordings"),
    "aqqd_dir": os.environ.get("AQQD_DIR", r"C:\path\to\AQQD_R000_wav"),
    "manifest_path": os.environ.get("MANIFEST", os.path.join(_REPO, "data", "manifest.json")),
    "output_dir_real": os.environ.get("OUTPUT_DIR", os.path.join(_REPO, "results")),
    "aqqd_set_a_key": "set_a",
    "aqqd_set_b_key": "set_b",
    "seeds": [0, 1, 2, 3, 4, 42, 123, 777, 2024, 999999],
    "alpha_oversubtraction": 2.0,
    "beta_floor_default": 0.001,
    "rt60_levels": [0.3, 0.6, 0.9, 1.2, 1.5],
    "noise_gain_levels": [0.0, 0.3, 0.6, 1.2, 2.5],
    "n_synthetic_replicates": 8,
    "sr": 16000,
}
os.makedirs(CONFIG["output_dir_real"], exist_ok=True)

# seven matching bands (Hz)
BAND_EDGES_HZ = [0, 100, 300, 500, 1000, 2000, 4000, 8000]


def band_match_pair(raw, proc, sr):
    """Whole-recording, one-directional band matching (shown only as a comparison with the
    per-window equalisation used in every analysis): scales each band of `proc` to `raw`."""
    import librosa
    n_fft = 1024
    S_raw, S_proc = librosa.stft(raw, n_fft=n_fft), librosa.stft(proc, n_fft=n_fft)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    mag_proc, phase_proc = np.abs(S_proc).copy(), np.angle(S_proc)
    for lo, hi in zip(BAND_EDGES_HZ[:-1], BAND_EDGES_HZ[1:]):
        band = (freqs >= lo) & (freqs < hi)
        if not band.any():
            continue
        e_raw = np.sqrt((np.abs(S_raw[band, :]) ** 2).mean() + 1e-12)
        e_proc = np.sqrt((mag_proc[band, :] ** 2).mean() + 1e-12)
        mag_proc[band, :] *= e_raw / e_proc if e_proc > 1e-12 else 1.0
    proc_matched = librosa.istft(mag_proc * np.exp(1j * phase_proc), win_length=n_fft)
    n = min(len(raw), len(proc_matched))
    return raw[:n], proc_matched[:n]


def _select_cleanest(files, n, sr):
    """Ranks files by the mean power of their quietest 15% of STFT frames (native rate) and
    returns (n cleanest, 25 noisiest). The cleanest eight must equal data/manifest.json."""
    import soundfile as sf
    import librosa
    scored = []
    for f in files:
        y, _ = sf.read(f)
        S = np.abs(librosa.stft(y, n_fft=1024))
        power = (S ** 2).mean(axis=0)
        n_quiet = max(1, int(0.15 * len(power)))
        scored.append((np.sort(power)[:n_quiet].mean(), f))
    scored.sort(key=lambda t: t[0])
    cleanest = [f for _, f in scored[:n]]
    with open(CONFIG["manifest_path"], encoding="utf-8") as fh:
        expected = json.load(fh).get("synthetic_sources")
    if expected and [os.path.basename(f) for f in cleanest] != expected:
        raise RuntimeError("the cleanest-source selection does not match data/manifest.json -- check the AQQD files")
    return cleanest, [f for _, f in scored[-25:]]


def _simulate_rir(rt60, sr):
    """Image-source RIR (pyroomacoustics), 6 x 5 x 3 m room, inverse-Sabine absorption."""
    import pyroomacoustics as pra
    room_dim = [6, 5, 3]
    e_absorption, max_order = pra.inverse_sabine(rt60, room_dim)
    room = pra.ShoeBox(room_dim, fs=sr, materials=pra.Material(e_absorption), max_order=max_order)
    room.add_source([1.5, 1.5, 1.5])
    room.add_microphone([4.0, 3.5, 1.5])
    room.compute_rir()
    rir = room.rir[0][0]
    return rir, _schroeder_rt60(rir, sr)


def _schroeder_rt60(rir, sr):
    """RT60 from the -5 to -25 dB range of the Schroeder backward integral."""
    energy = rir[::-1] ** 2
    sch = np.cumsum(energy)[::-1]
    sch_db = 10 * np.log10(sch / (sch[0] + 1e-12) + 1e-12)
    try:
        i5 = np.where(sch_db <= -5)[0][0]
        i25 = np.where(sch_db <= -25)[0][0]
        slope = (sch_db[i25] - sch_db[i5]) / ((i25 - i5) / sr)
        return -60 / slope if slope != 0 else np.nan
    except IndexError:
        return np.nan
