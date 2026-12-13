"""
published_pipeline.py

Verbatim copy of the PUBLISHED four-stage pipeline and its baselines, taken from
the Colab code behind the MDPI Information paper (17(7):714, CELL 3), plus:

  * our_algorithm_staged(): the same code with on/off switches per stage, for
    ablation / stage decomposition. With every stage on it must reproduce the
    verbatim function bit-for-bit -- run self_test() before using it.
  * wpe_dereverb_strict(): the published WPE baseline WITHOUT the bare
    `except: return audio.copy()` fallback, so a failing WPE raises instead of
    silently returning the unprocessed input.

Nothing in the verbatim functions has been changed. Do not edit them.
"""
import numpy as np
import scipy.io.wavfile as wav_io
import scipy.signal as signal
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.signal import resample_poly
from math import gcd

TARGET_SR = 16000


# ───────────────────────────── verbatim: loading ─────────────────────────────
def load_audio(path):
    """Load WAV file, normalize, resample to 16 kHz, convert to mono."""
    sr, audio = wav_io.read(path)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float64) / 32768.0
    elif audio.dtype == np.int32:
        audio = audio.astype(np.float64) / 2147483648.0
    if audio.ndim > 1:
        audio = audio[:, 0]
    if sr != TARGET_SR:
        g = gcd(TARGET_SR, sr)
        audio = resample_poly(audio, TARGET_SR // g, sr // g)
    audio = audio / (np.max(np.abs(audio)) + 1e-10) * 0.95
    return audio


# ───────────────────────────── verbatim: baselines ───────────────────────────
def spectral_subtraction(audio, sr):
    fl, hl = 512, 128
    _, _, Z = signal.stft(audio, fs=sr, nperseg=fl, noverlap=fl-hl)
    M, P    = np.abs(Z), np.angle(Z)
    N       = np.mean(M[:, :20], axis=1, keepdims=True)
    Mc      = np.maximum(M - 6.0 * N, 0.001 * M)
    _, out  = signal.istft(Mc * np.exp(1j * P), fs=sr,
                           nperseg=fl, noverlap=fl-hl)
    out = out[:len(audio)]
    m   = np.max(np.abs(out))
    return out / m * 0.95 if m > 0 else out


def wiener_filter(audio, sr):
    fl, hl = 512, 128
    _, _, Z = signal.stft(audio, fs=sr, nperseg=fl, noverlap=fl-hl)
    M, P    = np.abs(Z), np.angle(Z)
    pw      = M ** 2
    np_     = np.mean(pw[:, :20], axis=1, keepdims=True)
    snr_e   = np.maximum(pw / (np_ + 1e-10) - 1, 0)
    g       = snr_e / (snr_e + 0.5)
    _, out  = signal.istft(g * M * np.exp(1j * P), fs=sr,
                           nperseg=fl, noverlap=fl-hl)
    out = out[:len(audio)]
    m   = np.max(np.abs(out))
    return out / m * 0.95 if m > 0 else out


def wpe_dereverb(audio, sr):
    try:
        from nara_wpe.wpe   import wpe
        from nara_wpe.utils import stft as ws, istft as wi
        Y = ws(audio, size=512, shift=128).T[np.newaxis, :, :]
        Z = wpe(Y, taps=10, delay=3, iterations=5)
        z = wi(Z[0].T, size=512, shift=128)[:len(audio)]
        m = np.max(np.abs(z))
        return z / m * 0.95 if m > 0 else z
    except:  # noqa: E722  (verbatim -- silently returns the input on failure)
        return audio.copy()


def wpe_dereverb_strict(audio, sr, taps=10, delay=3, iterations=5):
    """Published WPE baseline, but raises on failure instead of returning the input."""
    from nara_wpe.wpe   import wpe
    from nara_wpe.utils import stft as ws, istft as wi
    Y = ws(audio, size=512, shift=128).T[np.newaxis, :, :]
    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations)
    z = wi(Z[0].T, size=512, shift=128)[:len(audio)]
    m = np.max(np.abs(z))
    return z / m * 0.95 if m > 0 else z


# ───────────────────────────── verbatim: pipeline ────────────────────────────
def our_algorithm(audio, sr):
    """
    Four-stage phase-coherent pipeline for Quranic audio enhancement.

    Stage 1 : Domain-Adapted Spectral Shaping
    Stage 2 : Adaptive Noise Floor Subtraction
    Stage 3 : Soft VAD with Power-Law Decay
    Stage 4 : Griffin-Lim Phase Reconstruction
    """
    fl, hl = 1024, 256

    f, _, Z = signal.stft(audio, fs=sr, nperseg=fl,
                          noverlap=fl-hl, window='hann')
    M, P = np.abs(Z), np.angle(Z)

    # ── STAGE 1: Domain-Adapted Spectral Shaping ───────────────────
    gc = np.ones(len(f))
    for i, freq in enumerate(f):
        if   freq < 100:    gc[i] = 0.05
        elif freq < 300:    gc[i] = 0.10
        elif freq < 500:    gc[i] = 0.18
        elif freq < 1000:   gc[i] = 0.35
        elif freq < 2000:   gc[i] = 0.75   # vowel formants (Madd)
        elif freq < 4000:   gc[i] = 0.15
        elif freq <= 16000: gc[i] = 0.35   # fricatives
        else:               gc[i] = 0.0
    Ms = M * gc[:, np.newaxis]

    # ── STAGE 2: Adaptive Noise Floor Subtraction ──────────────────
    fe = np.sum(Ms ** 2, axis=0)
    qf = fe < np.percentile(fe, 15)
    N  = np.mean(Ms[:, qf], axis=1, keepdims=True) if qf.sum() > 0 \
         else np.min(Ms, axis=1, keepdims=True)

    alpha = 2.0
    beta  = 0.001
    Mc    = np.maximum(Ms - alpha * N, beta * Ms)

    # ── STAGE 3: Soft VAD with Power-Law Decay ─────────────────────
    edb = 10 * np.log10(np.sum(Mc ** 2, axis=0) + 1e-10)
    en  = np.clip((edb - np.min(edb)) /
                  (np.max(edb) - np.min(edb) + 1e-10), 0, 1)

    gate_min  = 0.10
    gate_soft = gate_min + (1.0 - gate_min) * en

    gap_fill_frames = int(0.220 * sr / hl)
    gb = (en > 0.30).astype(np.float64)
    gf = maximum_filter1d(gb, size=gap_fill_frames)

    decay_frames = 45
    power_exp    = 2.0
    gd = gf.copy()
    for ei in np.where(np.diff(gf, prepend=0) < 0)[0]:
        for d in range(1, decay_frames + 1):
            idx = ei + d
            if idx >= len(gd):
                break
            gd[idx] = max(gd[idx], (1 - d / decay_frames) ** power_exp)

    gsm = np.clip(uniform_filter1d(gate_soft * gd, size=11),
                  gate_min, 1.0)
    Mf  = Mc * gsm[np.newaxis, :]

    # ── STAGE 4: Griffin-Lim Phase Reconstruction ──────────────────
    Zn = Mf * np.exp(1j * P)
    for _ in range(10):
        _, tmp = signal.istft(Zn, fs=sr, nperseg=fl,
                              noverlap=fl-hl, window='hann')
        tmp = tmp[:len(audio)]
        _, _, Zt = signal.stft(tmp, fs=sr, nperseg=fl,
                               noverlap=fl-hl, window='hann')
        Zn = Mf * np.exp(1j * np.angle(Zt))

    _, out = signal.istft(Zn, fs=sr, nperseg=fl,
                          noverlap=fl-hl, window='hann')
    out = out[:len(audio)]
    m   = np.max(np.abs(out))
    return out / m * 0.95 if m > 0 else out


# ─────────────────────── stage-switchable variant (ablation) ─────────────────
def our_algorithm_staged(audio, sr, stage1=True, stage2=True, stage3=True,
                         stage4=True, alpha=2.0, beta=0.001, gl_iters=10):
    """Identical to our_algorithm() when all stages are on (checked by self_test()).

    A stage that is switched off passes its input through unchanged:
      stage1 off -> Ms = M          stage2 off -> Mc = Ms
      stage3 off -> Mf = Mc         stage4 off -> 0 Griffin-Lim iterations
                                                  (direct ISTFT with the original phase)
    The final peak normalisation to 0.95 is kept in every configuration.
    """
    fl, hl = 1024, 256

    f, _, Z = signal.stft(audio, fs=sr, nperseg=fl,
                          noverlap=fl-hl, window='hann')
    M, P = np.abs(Z), np.angle(Z)

    # ── STAGE 1 ──
    if stage1:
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
        Ms = M * gc[:, np.newaxis]
    else:
        Ms = M

    # ── STAGE 2 ──
    if stage2:
        fe = np.sum(Ms ** 2, axis=0)
        qf = fe < np.percentile(fe, 15)
        N  = np.mean(Ms[:, qf], axis=1, keepdims=True) if qf.sum() > 0 \
             else np.min(Ms, axis=1, keepdims=True)
        Mc = np.maximum(Ms - alpha * N, beta * Ms)
    else:
        Mc = Ms

    # ── STAGE 3 ──
    if stage3:
        edb = 10 * np.log10(np.sum(Mc ** 2, axis=0) + 1e-10)
        en  = np.clip((edb - np.min(edb)) /
                      (np.max(edb) - np.min(edb) + 1e-10), 0, 1)
        gate_min  = 0.10
        gate_soft = gate_min + (1.0 - gate_min) * en
        gap_fill_frames = int(0.220 * sr / hl)
        gb = (en > 0.30).astype(np.float64)
        gf = maximum_filter1d(gb, size=gap_fill_frames)
        decay_frames = 45
        power_exp    = 2.0
        gd = gf.copy()
        for ei in np.where(np.diff(gf, prepend=0) < 0)[0]:
            for d in range(1, decay_frames + 1):
                idx = ei + d
                if idx >= len(gd):
                    break
                gd[idx] = max(gd[idx], (1 - d / decay_frames) ** power_exp)
        gsm = np.clip(uniform_filter1d(gate_soft * gd, size=11),
                      gate_min, 1.0)
        Mf  = Mc * gsm[np.newaxis, :]
    else:
        Mf = Mc

    # ── STAGE 4 ──
    Zn = Mf * np.exp(1j * P)
    for _ in range(gl_iters if stage4 else 0):
        _, tmp = signal.istft(Zn, fs=sr, nperseg=fl,
                              noverlap=fl-hl, window='hann')
        tmp = tmp[:len(audio)]
        _, _, Zt = signal.stft(tmp, fs=sr, nperseg=fl,
                               noverlap=fl-hl, window='hann')
        Zn = Mf * np.exp(1j * np.angle(Zt))

    _, out = signal.istft(Zn, fs=sr, nperseg=fl,
                          noverlap=fl-hl, window='hann')
    out = out[:len(audio)]
    m   = np.max(np.abs(out))
    return out / m * 0.95 if m > 0 else out


# ─────────────────────────────────── check ───────────────────────────────────
def self_test(seed=0, seconds=6.0):
    """The staged variant with all stages on must equal the verbatim pipeline exactly."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * TARGET_SR)) / TARGET_SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 1.5 * t))
         + 0.05 * rng.standard_normal(len(t)))
    x = x / np.max(np.abs(x)) * 0.95
    a = our_algorithm(x, TARGET_SR)
    b = our_algorithm_staged(x, TARGET_SR)
    return {"identical": bool(np.array_equal(a, b)),
            "max_abs_diff": float(np.max(np.abs(a - b))),
            "len_in": len(x), "len_out": len(a)}


if __name__ == "__main__":
    print(self_test())
