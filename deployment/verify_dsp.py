import io
import json
import os
import random
import sys
import zipfile
import numpy as np
import soundfile as sf
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import dsp_reference
import features
from model import VectorNet


def main():
    archive = features.DEFAULT_ARCHIVE
    saved = np.load(os.path.join(PROJECT_ROOT, "data", "processed", "features.npz"), allow_pickle=True)
    X_saved = saved["X"]
    names = list(saved["feature_names"])

    with open(os.path.join(PROJECT_ROOT, "models", "scaler_params.json"), "r", encoding="utf-8") as f:
        scaler = json.load(f)
    mean = np.array(scaler["mean"], dtype=np.float32)
    scale = np.array(scaler["scale"], dtype=np.float32)

    ckpt = torch.load(os.path.join(PROJECT_ROOT, "models", "baseline_model.pth"), map_location="cpu")
    model = VectorNet(in_features=ckpt.get("in_features", 48), num_classes=ckpt.get("num_classes", 6))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    random.seed(42)
    np.random.seed(42)

    X_ref = []
    with zipfile.ZipFile(archive, "r") as z:
        all_wavs = [n for n in z.namelist() if n.endswith(".wav")]
        for sp in features.SPECIES_CLASSES:
            matching = [n for n in all_wavs if f"/{sp}/" in n]
            selected = random.sample(matching, min(400, len(matching)))
            for item in selected:
                audio, sr = sf.read(io.BytesIO(z.read(item)))
                if audio.ndim > 1:
                    audio = np.mean(audio, axis=1)
                X_ref.append(dsp_reference.extract_features(audio, sr=sr).astype(np.float32))

    X_ref = np.array(X_ref, dtype=np.float32)
    diffs = np.abs(X_ref - X_saved)
    worst_feat = int(np.argmax(diffs.max(axis=0)))

    with torch.no_grad():
        logits_saved = model(torch.tensor((X_saved - mean) / scale)).numpy()
        logits_ref = model(torch.tensor((X_ref - mean) / scale)).numpy()

    preds_saved = np.argmax(logits_saved, axis=1)
    preds_ref = np.argmax(logits_ref, axis=1)
    parity = int(np.sum(preds_saved == preds_ref))
    max_logit_diff = float(np.max(np.abs(logits_saved - logits_ref)))

    print(f"Verified {len(X_ref)} clips against features.npz:")
    print(f"  Max feature abs diff : {diffs.max():.6f} ({names[worst_feat]})")
    print(f"  Max logit abs diff   : {max_logit_diff:.2e}")
    print(f"  VectorNet parity     : {parity}/{len(X_ref)} ({100.0 * parity / len(X_ref):.2f}%)")
    assert parity == len(X_ref), "Prediction parity mismatch!"


if __name__ == "__main__":
    main()
