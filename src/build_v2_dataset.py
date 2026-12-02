"""
Build the Model v2 dataset (data/processed/features_v2.npz) using dsp_reference.py:
  - 6 mosquito vector classes from the full Wingbeats archive (default 4,000/class = 24,000)
  - 7th "Background" class (4,000 samples) from real INMP441 recordings + synthetic room noise
  - Optional noise/gain augmentation applied strictly to training splits during training
"""

import argparse
import glob
import io
import os
import random
import sys
import time
import zipfile
import numpy as np
import soundfile as sf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import dsp_reference
from features import DEFAULT_ARCHIVE, SPECIES_CLASSES, get_feature_names

V2_CLASSES = list(SPECIES_CLASSES) + ["Background"]
SR = 8000
CLIP_LEN = 5000  # 0.625 s


def _pink_noise(rng, n):
    """Approximate 1/f pink noise via frequency-domain shaping."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 20.0))
    y = np.fft.irfft(spec * scale, n=n)
    std = np.std(y)
    return y / std if std > 1e-9 else y


def _brown_noise(rng, n):
    """Low-frequency room/fan rumble (1/f^2)."""
    white = rng.standard_normal(n)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, d=1.0 / SR)
    scale = 1.0 / np.maximum(freqs, 20.0)
    y = np.fft.irfft(spec * scale, n=n)
    std = np.std(y)
    return y / std if std > 1e-9 else y


def load_real_background_pool(bg_dir):
    """Load any real INMP441 .wav files in data/background/."""
    pool = []
    for path in sorted(glob.glob(os.path.join(bg_dir, "*.wav"))):
        audio, sr = sf.read(path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != SR:
            continue
        audio = audio - np.mean(audio)
        if len(audio) >= CLIP_LEN:
            pool.append(audio.astype(np.float64))
            print(f"Loaded real background: {os.path.basename(path)} ({len(audio)/SR:.1f}s)")
    return pool


def make_background_clip(rng, real_pool):
    """Generate one 0.625 s background / non-mosquito clip."""
    r = rng.random()
    # 45%: real INMP441 room audio slices with random gain & optional ambient mix
    if real_pool and r < 0.45:
        src = real_pool[int(rng.integers(0, len(real_pool)))]
        start = int(rng.integers(0, len(src) - CLIP_LEN + 1))
        clip = src[start : start + CLIP_LEN].copy()
        gain = 10.0 ** rng.uniform(-0.8, 0.8)  # 0.16x to 6.3x
        clip = clip * gain
        if rng.random() < 0.4:
            clip = clip + _pink_noise(rng, CLIP_LEN) * rng.uniform(0.001, 0.03)
        return np.clip(clip, -1.0, 1.0)

    # 20%: pink / brown room & fan rumble
    if r < 0.65:
        noise = _pink_noise(rng, CLIP_LEN) if rng.random() < 0.5 else _brown_noise(rng, CLIP_LEN)
        amp = 10.0 ** rng.uniform(-3.0, -0.7)
        return np.clip(noise * amp, -1.0, 1.0)

    # 15%: mains hum (50/60 Hz + harmonics) + noise floor
    if r < 0.80:
        t = np.arange(CLIP_LEN) / float(SR)
        f0 = 50.0 if rng.random() < 0.5 else 60.0
        hum = (
            np.sin(2.0 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))
            + 0.4 * np.sin(2.0 * np.pi * 2 * f0 * t + rng.uniform(0, 2 * np.pi))
            + 0.2 * np.sin(2.0 * np.pi * 3 * f0 * t + rng.uniform(0, 2 * np.pi))
        )
        amp = 10.0 ** rng.uniform(-2.5, -1.0)
        return np.clip(hum * amp + _pink_noise(rng, CLIP_LEN) * amp * 0.5, -1.0, 1.0)

    # 10%: white noise / mic floor / near-silence
    if r < 0.90:
        amp = 10.0 ** rng.uniform(-4.5, -1.2)
        return np.clip(rng.standard_normal(CLIP_LEN) * amp, -1.0, 1.0)

    # 10%: transient clicks / taps / non-harmonic bursts
    clip = _pink_noise(rng, CLIP_LEN) * rng.uniform(0.001, 0.02)
    n_clicks = int(rng.integers(1, 5))
    for _ in range(n_clicks):
        pos = int(rng.integers(0, CLIP_LEN - 80))
        decay = np.exp(-np.arange(80) / rng.uniform(5.0, 25.0))
        clip[pos : pos + 80] += rng.standard_normal(80) * decay * rng.uniform(0.05, 0.4)
    return np.clip(clip, -1.0, 1.0)


def extract_v2_dataset(archive_path, bg_dir, samples_per_class=4000, aug_prob=0.25, seed=42):
    random.seed(seed)
    rng = np.random.default_rng(seed)

    real_bg_pool = load_real_background_pool(bg_dir)
    features_list = []
    labels_list = []

    t0 = time.time()
    with zipfile.ZipFile(archive_path, "r") as z:
        all_wavs = [n for n in z.namelist() if n.endswith(".wav")]

        for label_idx, sp in enumerate(SPECIES_CLASSES):
            matching = [n for n in all_wavs if f"/{sp}/" in n]
            k = min(samples_per_class, len(matching))
            selected = random.sample(matching, k)
            t_sp = time.time()

            for i, item in enumerate(selected):
                try:
                    audio, sr = sf.read(io.BytesIO(z.read(item)))
                    if audio.ndim > 1:
                        audio = np.mean(audio, axis=1)

                    # Reserve last 30% as clean unaugmented clips for val/test;
                    # lightly augment a portion of the first 70% with real mic noise + gain
                    if i < int(0.7 * k) and rng.random() < aug_prob:
                        audio = audio * rng.uniform(0.35, 1.8)
                        if real_bg_pool and rng.random() < 0.6:
                            src = real_bg_pool[int(rng.integers(0, len(real_bg_pool)))]
                            st = int(rng.integers(0, max(1, len(src) - len(audio) + 1)))
                            bg = src[st : st + len(audio)]
                            if len(bg) == len(audio):
                                audio = audio + bg * rng.uniform(0.05, 0.35)
                        else:
                            audio = audio + _pink_noise(rng, len(audio)) * rng.uniform(0.001, 0.015)
                        audio = np.clip(audio, -1.0, 1.0)

                    feat = dsp_reference.extract_features(audio, sr=sr)
                    features_list.append(feat)
                    labels_list.append(label_idx)
                except Exception:
                    continue

            print(f"  [{label_idx}] {sp:<20}: {k:,} clips ({time.time() - t_sp:.1f}s)", flush=True)

    # 7th class: Background / No Mosquito
    bg_label = len(SPECIES_CLASSES)
    t_bg = time.time()
    for _ in range(samples_per_class):
        bg_clip = make_background_clip(rng, real_bg_pool)
        feat = dsp_reference.extract_features(bg_clip, sr=SR)
        features_list.append(feat)
        labels_list.append(bg_label)
    print(f"  [{bg_label}] {'Background':<20}: {samples_per_class:,} clips ({time.time() - t_bg:.1f}s)", flush=True)

    X = np.array(features_list, dtype=np.float32)
    y = np.array(labels_list, dtype=np.int64)
    print(f"Total extracted: {X.shape[0]:,} clips x {X.shape[1]} features in {time.time() - t0:.1f}s")
    return X, y


def main():
    parser = argparse.ArgumentParser(description="Build Model v2 dataset with 7th Background class")
    parser.add_argument("--archive", type=str, default=DEFAULT_ARCHIVE)
    parser.add_argument("--bg-dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "background"))
    parser.add_argument("--samples-per-class", type=int, default=4000)
    parser.add_argument("--out", type=str, default=os.path.join(PROJECT_ROOT, "data", "processed", "features_v2.npz"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    X, y = extract_v2_dataset(
        archive_path=args.archive,
        bg_dir=args.bg_dir,
        samples_per_class=args.samples_per_class,
        seed=args.seed,
    )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out,
        X=X,
        y=y,
        feature_names=get_feature_names(),
        classes=V2_CLASSES,
    )
    print(f"Saved {args.out} ({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
