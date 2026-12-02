"""
On-chip 48-feature acoustic DSP for ESP32 MicroPython with ulab.

Matches src/dsp_reference.py (and librosa) for sr=8000, n_fft=512, hop=128.
Loads precomputed tables (~12 KB) from dsp_tables.bin to keep SRAM usage low.
"""

import gc
import math
import struct
from ulab import numpy as np

SR = 8000
N_FFT = 512
HOP = 128
N_BINS = N_FFT // 2 + 1  # 257
N_MELS = 128
N_MFCC = 13
ROLL_PERCENT = 0.85
TOP_DB = 80.0
AMIN = 1e-10
DELTA_WIDTH = 9


def _read_f32(f, count):
    raw = f.read(count * 4)
    if len(raw) != count * 4:
        raise ValueError("Short read from dsp_tables.bin")
    return np.frombuffer(raw, dtype=np.float)


def load_dsp_tables(path="dsp_tables.bin"):
    """Load Hann window, FFT freqs, DCT-II matrix, and sparse Mel filterbank."""
    with open(path, "rb") as f:
        window = _read_f32(f, N_FFT)
        freqs = _read_f32(f, N_BINS)
        dct_flat = _read_f32(f, N_MFCC * N_MELS)
        dct_t = dct_flat.reshape((N_MFCC, N_MELS)).transpose()

        mel_meta_raw = f.read(N_MELS * 4)
        mel_starts = []
        mel_counts = []
        for i in range(N_MELS):
            s, c = struct.unpack_from("<HH", mel_meta_raw, i * 4)
            mel_starts.append(s)
            mel_counts.append(c)

        nnz = struct.unpack("<I", f.read(4))[0]
        mel_weights = _read_f32(f, nnz)

    gc.collect()
    return window, freqs, dct_t, mel_starts, mel_counts, mel_weights


def load_wav_mono(path):
    """Read 16-bit PCM mono WAV into float32 ulab array in [-1.0, 1.0)."""
    with open(path, "rb") as f:
        header = f.read(44)
        if header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError("Not a valid WAV file")
        raw = f.read()
    samples = np.frombuffer(raw, dtype=np.int16)
    return samples * (1.0 / 32768.0)


def _pad_signal(y, pad, mode="constant"):
    n = len(y)
    out = np.zeros(n + 2 * pad, dtype=np.float)
    out[pad : pad + n] = y
    if mode == "edge" and n > 0:
        out[:pad] = y[0]
        out[pad + n :] = y[n - 1]
    return out


def _delta_mean(mfcc_frames):
    """Mean of 9-frame Savitzky-Golay first-order delta across time (axis 0)."""
    n_frames = mfcc_frames.shape[0]
    h = DELTA_WIDTH // 2  # 4
    if n_frames < DELTA_WIDTH:
        raise ValueError("Need at least 9 frames for delta")

    # k = [-4, -3, -2, -1, 0, 1, 2, 3, 4], sum(k^2) = 60.0
    k = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float)
    denom = 60.0

    acc = np.zeros(N_MFCC, dtype=np.float)
    first_slope = None
    last_slope = None

    for t in range(h, n_frames - h):
        window_slice = mfcc_frames[t - h : t + h + 1]
        slope = np.dot(k, window_slice) / denom
        acc += slope
        if t == h:
            first_slope = slope
        if t == n_frames - h - 1:
            last_slope = slope

    # Edge frames replicate first/last interior slope ('interp' mode)
    acc += first_slope * h
    acc += last_slope * h
    return acc / float(n_frames)


def _median(arr):
    s = np.sort(arr)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return float(s[mid])
    return 0.5 * (float(s[mid - 1]) + float(s[mid]))


def extract_features(y, tables):
    """Extract the 48-dim feature vector from a mono float32 ulab array (sr=8000)."""
    window, freqs, dct_t, mel_starts, mel_counts, mel_weights = tables

    if len(y) < N_FFT:
        padded = np.zeros(N_FFT, dtype=np.float)
        padded[: len(y)] = y
        y = padded

    pad = N_FFT // 2
    n_samples = len(y)
    n_frames = 1 + n_samples // HOP

    mel_db = np.zeros((n_frames, N_MELS), dtype=np.float)
    centroids = np.zeros(n_frames, dtype=np.float)
    rolloffs = np.zeros(n_frames, dtype=np.float)
    frame_buf = np.zeros(N_FFT, dtype=np.float)

    global_max_db = -1e9
    log10_inv = 10.0 / math.log(10.0)

    for t in range(n_frames):
        if (t & 7) == 0:
            gc.collect()
        s = t * HOP - pad
        e = s + N_FFT
        if s >= 0 and e <= n_samples:
            frame = y[s:e] * window
        else:
            frame_buf[:] = 0.0
            ys = 0 if s < 0 else s
            ye = n_samples if e > n_samples else e
            bs = -s if s < 0 else 0
            frame_buf[bs : bs + (ye - ys)] = y[ys:ye]
            frame = frame_buf * window
        spec = np.fft.fft(frame)
        if isinstance(spec, tuple):
            re_h = spec[0][:N_BINS]
            im_h = spec[1][:N_BINS]
            power = re_h * re_h + im_h * im_h
            mag = np.sqrt(power)
        else:
            mag = abs(spec[:N_BINS])
            power = mag * mag

        # Sparse Mel filterbank (505 non-zeros across 128 bands)
        off = 0
        for m in range(N_MELS):
            s = mel_starts[m]
            c = mel_counts[m]
            e = float(np.sum(power[s : s + c] * mel_weights[off : off + c]))
            off += c
            if e < AMIN:
                e = AMIN
            db = math.log(e) * log10_inv
            mel_db[t, m] = db
            if db > global_max_db:
                global_max_db = db

        # Spectral centroid
        mag_sum = float(np.sum(mag))
        if mag_sum > 1e-30:
            centroids[t] = float(np.sum(mag * freqs)) / mag_sum
        else:
            centroids[t] = 0.0

        # Spectral rolloff (85% cumulative magnitude)
        thresh = ROLL_PERCENT * mag_sum
        cum = 0.0
        ro_idx = 0
        for b in range(N_BINS):
            cum += mag[b]
            if cum >= thresh:
                ro_idx = b
                break
        rolloffs[t] = freqs[ro_idx]

    del frame_buf
    gc.collect()

    # Apply global top_db floor in-place (avoids 20 KB copy) and DCT-II -> MFCC
    floor_db = global_max_db - TOP_DB
    mfcc = np.zeros((n_frames, N_MFCC), dtype=np.float)
    for t in range(n_frames):
        row = np.maximum(mel_db[t], floor_db)
        mfcc[t] = np.dot(row, dct_t)
    del mel_db
    gc.collect()

    mfcc_mean = np.mean(mfcc, axis=0)
    mfcc_std = np.std(mfcc, axis=0)
    delta_mean = _delta_mean(mfcc)

    # Zero-crossing rate (edge padding adds 0 crossings inside pad regions)
    zcrs = np.zeros(n_frames, dtype=np.float)
    neg_y = y < -1e-10
    diff_y = neg_y[1:] != neg_y[:-1]
    del neg_y
    n_diff = len(diff_y)
    for t in range(n_frames):
        if (t & 7) == 0:
            gc.collect()
        s = t * HOP - pad
        e = s + N_FFT - 1
        if s < 0:
            s = 0
        if e > n_diff:
            e = n_diff
        if e > s:
            zcrs[t] = float(np.sum(diff_y[s:e])) / float(N_FFT)
    del diff_y

    out = np.zeros(48, dtype=np.float)
    out[0:13] = mfcc_mean
    out[13:26] = mfcc_std
    out[26:39] = delta_mean
    out[39] = float(np.mean(centroids))
    out[40] = float(np.std(centroids))
    out[41] = _median(centroids)
    out[42] = float(np.min(centroids))
    out[43] = float(np.max(centroids))
    out[44] = float(np.mean(rolloffs))
    out[45] = float(np.std(rolloffs))
    out[46] = float(np.mean(zcrs))
    out[47] = float(np.std(zcrs))

    gc.collect()
    return out
