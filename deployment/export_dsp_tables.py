import io
import os
import random
import struct
import sys
import zipfile
import numpy as np
import soundfile as sf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import dsp_reference
import features


def pack_sparse_mel(mel_fb: np.ndarray):
    """Pack (128, 257) Mel filterbank into (start_bin, count) + flat non-zero weights."""
    starts = []
    counts = []
    weights = []
    for row in mel_fb:
        nz = np.nonzero(row)[0]
        if len(nz) == 0:
            starts.append(0)
            counts.append(0)
        else:
            s = int(nz[0])
            e = int(nz[-1]) + 1
            starts.append(s)
            counts.append(e - s)
            weights.append(row[s:e].astype(np.float32))
    flat_weights = np.concatenate(weights).astype("<f4")
    return starts, counts, flat_weights


def export_tables(out_bin: str):
    window = dsp_reference.hann_window().astype("<f4")
    freqs = dsp_reference.fft_frequencies().astype("<f4")
    dct = dsp_reference.dct_matrix().astype("<f4")
    mel_fb = dsp_reference.mel_filterbank()

    starts, counts, mel_weights = pack_sparse_mel(mel_fb)

    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(window.tobytes())
        f.write(freqs.tobytes())
        f.write(dct.ravel().tobytes())
        for s, c in zip(starts, counts):
            f.write(struct.pack("<HH", s, c))
        f.write(struct.pack("<I", len(mel_weights)))
        f.write(mel_weights.tobytes())

    size_bytes = os.path.getsize(out_bin)
    print(f"Wrote {out_bin} ({size_bytes:,} bytes, {len(mel_weights)} non-zero Mel weights)")


def export_sample_wav(out_wav: str, out_ref_bin: str):
    """Extract Sample #0 (Ae. aegypti) from the archive as 16-bit PCM WAV + PC reference features."""
    archive = features.DEFAULT_ARCHIVE
    if not os.path.exists(archive):
        print(f"Archive not found at {archive}; skipping sample WAV export.")
        return

    random.seed(42)
    np.random.seed(42)
    with zipfile.ZipFile(archive, "r") as z:
        all_wavs = [n for n in z.namelist() if n.endswith(".wav")]
        matching = [n for n in all_wavs if f"/{features.SPECIES_CLASSES[0]}/" in n]
        first_clip = random.sample(matching, min(400, len(matching)))[0]
        audio, sr = sf.read(io.BytesIO(z.read(first_clip)))
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

    sf.write(out_wav, audio, sr, subtype="PCM_16")
    # Re-read the exact PCM_16 audio that the ESP32 will read
    pcm_audio, _ = sf.read(out_wav)
    ref_feat = dsp_reference.extract_features(pcm_audio, sr=sr).astype("<f4")
    with open(out_ref_bin, "wb") as f:
        f.write(ref_feat.tobytes())

    print(f"Wrote {out_wav} ({os.path.getsize(out_wav):,} bytes, {len(pcm_audio)} samples)")
    print(f"Wrote {out_ref_bin} ({os.path.getsize(out_ref_bin)} bytes, 48 reference features)")


def main():
    out_dir = os.path.join(PROJECT_ROOT, "firmware", "micropython")
    export_tables(os.path.join(out_dir, "dsp_tables.bin"))
    export_sample_wav(
        os.path.join(out_dir, "test_clip.wav"),
        os.path.join(out_dir, "test_clip_ref.bin"),
    )


if __name__ == "__main__":
    main()
