"""
Plain-NumPy implementation of the 48-feature pipeline in features.py.

No librosa / scipy dependency. Every step is written out explicitly so it can
be ported line-for-line to MicroPython (ulab) or C on the ESP32.

Pipeline per clip (sr=8000, n_fft=512, hop=128):
    1. Centre-pad the signal by n_fft/2 on both sides, split into frames
    2. Hann window -> real FFT -> magnitude |X| and power |X|^2
    3. Power -> 128 Slaney Mel bands -> dB (ref=1, amin=1e-10, top_db=80)
    4. DCT-II (orthonormal) -> first 13 coefficients = MFCC
    5. Delta MFCC (9-frame Savitzky-Golay slope, 'interp' edges)
    6. Spectral centroid and 85% rolloff from magnitude spectrum
    7. Zero-crossing rate on edge-padded frames
    8. Summary statistics over frames -> 48-dim vector
"""

import numpy as np

SR = 8000
N_FFT = 512
HOP = 128
N_MELS = 128
N_MFCC = 13
ROLL_PERCENT = 0.85
TOP_DB = 80.0
AMIN = 1e-10
DELTA_WIDTH = 9


# ---------------------------------------------------------------------------
# Constant tables (computed once; baked into firmware later)
# ---------------------------------------------------------------------------

def hann_window(n=N_FFT):
    """Periodic Hann window (matches scipy get_window('hann', n, fftbins=True))."""
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


def _hz_to_mel_slaney(hz):
    hz = np.asarray(hz, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    mel = hz / f_sp
    above = hz >= min_log_hz
    mel = np.where(above, min_log_mel + np.log(np.maximum(hz, 1e-12) / min_log_hz) / logstep, mel)
    return mel


def _mel_to_hz_slaney(mel):
    mel = np.asarray(mel, dtype=np.float64)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    hz = f_sp * mel
    above = mel >= min_log_mel
    hz = np.where(above, min_log_hz * np.exp(logstep * (mel - min_log_mel)), hz)
    return hz


def mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0.0, fmax=None):
    """Slaney-scale, Slaney-normalised triangular Mel filterbank, shape (n_mels, n_fft//2+1)."""
    if fmax is None:
        fmax = sr / 2.0
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_bins)

    mel_min = _hz_to_mel_slaney(fmin)
    mel_max = _hz_to_mel_slaney(fmax)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]

    weights = np.zeros((n_mels, n_bins), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


def dct_matrix(n_out=N_MFCC, n_in=N_MELS):
    """Orthonormal DCT-II basis, shape (n_out, n_in)."""
    n = np.arange(n_in)
    k = np.arange(n_out)[:, None]
    basis = np.cos(np.pi * k * (2 * n + 1) / (2.0 * n_in))
    basis *= np.sqrt(2.0 / n_in)
    basis[0] *= 1.0 / np.sqrt(2.0)
    return basis


def fft_frequencies(sr=SR, n_fft=N_FFT):
    return np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)


# ---------------------------------------------------------------------------
# Framing
# ---------------------------------------------------------------------------

def frame_signal(y, n_fft=N_FFT, hop=HOP, pad_mode="constant"):
    """Centre-pad by n_fft//2 and slice into overlapping frames, shape (n_frames, n_fft)."""
    pad = n_fft // 2
    if pad_mode == "constant":
        y_pad = np.pad(y, (pad, pad), mode="constant")
    elif pad_mode == "edge":
        y_pad = np.pad(y, (pad, pad), mode="edge")
    elif pad_mode == "reflect":
        y_pad = np.pad(y, (pad, pad), mode="reflect")
    else:
        raise ValueError(pad_mode)
    n_frames = 1 + (len(y_pad) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return y_pad[idx]


# ---------------------------------------------------------------------------
# Per-frame spectral features
# ---------------------------------------------------------------------------

def spectra(frames, window):
    """Return magnitude and power spectra, shape (n_frames, n_fft//2+1)."""
    X = np.fft.rfft(frames * window[None, :], axis=1)
    mag = np.abs(X)
    power = mag ** 2
    return mag, power


def log_mel(power, mel_fb, top_db=TOP_DB, amin=AMIN):
    """Power spectrum -> Mel -> dB with global top_db floor, shape (n_frames, n_mels)."""
    mel = power @ mel_fb.T.astype(np.float64)
    log_spec = 10.0 * np.log10(np.maximum(amin, mel))
    if top_db is not None:
        log_spec = np.maximum(log_spec, log_spec.max() - top_db)
    return log_spec


def delta(feat, width=DELTA_WIDTH):
    """
    First-order delta along time (axis 0), matching
    savgol_filter(window=width, polyorder=1, deriv=1, mode='interp').

    Interior frames: weighted slope sum(k * x[t+k]) / sum(k^2), k=-h..h.
    Edge frames: slope of the least-squares line through the first/last
    `width` frames, which equals the interior slope at t=h / t=n-1-h.
    """
    n = feat.shape[0]
    h = width // 2
    if n < width:
        raise ValueError(f"Need at least {width} frames for delta, got {n}")
    k = np.arange(-h, h + 1, dtype=np.float64)
    denom = np.sum(k ** 2)

    out = np.zeros_like(feat, dtype=np.float64)
    for t in range(h, n - h):
        out[t] = np.tensordot(k, feat[t - h : t + h + 1], axes=(0, 0)) / denom
    out[:h] = out[h]
    out[n - h :] = out[n - h - 1]
    return out


def spectral_centroid(mag, freqs):
    """Magnitude-weighted mean frequency per frame (0 for silent frames)."""
    s = mag.sum(axis=1)
    tiny = np.finfo(mag.dtype).tiny
    safe = np.where(s > tiny, s, 1.0)
    cent = (mag @ freqs) / safe
    return np.where(s > tiny, cent, (mag @ freqs))


def spectral_rolloff(mag, freqs, roll_percent=ROLL_PERCENT):
    """Lowest frequency below which `roll_percent` of the magnitude sum lies."""
    cum = np.cumsum(mag, axis=1)
    thresh = roll_percent * cum[:, -1:]
    above = cum >= thresh
    first = np.argmax(above, axis=1)
    return freqs[first]


def zero_crossing_rate(y, frame_length=N_FFT, hop=HOP, threshold=1e-10):
    """Fraction of sign changes per frame (edge-padded, sign bit based)."""
    frames = frame_signal(y, frame_length, hop, pad_mode="edge")
    f = np.where(np.abs(frames) <= threshold, 0.0, frames)
    sb = np.signbit(f)
    crossings = sb[:, 1:] != sb[:, :-1]
    return crossings.sum(axis=1) / float(frame_length)


# ---------------------------------------------------------------------------
# Full 48-dim feature vector
# ---------------------------------------------------------------------------

_WINDOW = hann_window()
_MEL_FB = mel_filterbank()
_DCT = dct_matrix()
_FREQS = fft_frequencies()


def extract_features(y, sr=SR, pad_mode="constant"):
    """Return the 48-dim feature vector for one mono clip (float64 numpy array)."""
    if sr != SR:
        raise ValueError(f"Expected sr={SR}, got {sr}")
    y = np.asarray(y, dtype=np.float64)
    if len(y) < N_FFT:
        y = np.pad(y, (0, N_FFT - len(y)))

    frames = frame_signal(y, N_FFT, HOP, pad_mode=pad_mode)
    mag, power = spectra(frames, _WINDOW)

    mel_db = log_mel(power, _MEL_FB)
    mfcc = mel_db @ _DCT.T                     # (n_frames, 13)
    d_mfcc = delta(mfcc)

    cent = spectral_centroid(mag, _FREQS)
    roll = spectral_rolloff(mag, _FREQS)
    zcr = zero_crossing_rate(y)

    return np.concatenate([
        mfcc.mean(axis=0),
        mfcc.std(axis=0),
        d_mfcc.mean(axis=0),
        [cent.mean(), cent.std(), np.median(cent), cent.min(), cent.max()],
        [roll.mean(), roll.std()],
        [zcr.mean(), zcr.std()],
    ])
