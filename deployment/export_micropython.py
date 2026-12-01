import json
import os
import sys
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from model import VectorNet


def fold_linear_bn(linear: torch.nn.Linear, bn: torch.nn.BatchNorm1d):
    """Fold BatchNorm1d statistics into Linear weight and bias."""
    w = linear.weight.detach().cpu().numpy().astype(np.float32)
    b = linear.bias.detach().cpu().numpy().astype(np.float32)
    gamma = bn.weight.detach().cpu().numpy().astype(np.float32)
    beta = bn.bias.detach().cpu().numpy().astype(np.float32)
    mean = bn.running_mean.detach().cpu().numpy().astype(np.float32)
    var = bn.running_var.detach().cpu().numpy().astype(np.float32)

    scale = gamma / np.sqrt(var + bn.eps)
    w_folded = (w * scale[:, None]).astype(np.float32)
    b_folded = ((b - mean) * scale + beta).astype(np.float32)
    return w_folded, b_folded


def main():
    ckpt_path = os.path.join(PROJECT_ROOT, "models", "baseline_model.pth")
    scaler_path = os.path.join(PROJECT_ROOT, "models", "scaler_params.json")
    features_path = os.path.join(PROJECT_ROOT, "data", "processed", "features.npz")
    out_bin = os.path.join(PROJECT_ROOT, "firmware", "micropython", "vectornet_weights.bin")

    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = VectorNet(
        in_features=ckpt.get("in_features", 48),
        num_classes=ckpt.get("num_classes", 6),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    w1, b1 = fold_linear_bn(model.net[0], model.net[1])
    w2, b2 = fold_linear_bn(model.net[4], model.net[5])
    w3 = model.net[8].weight.detach().cpu().numpy().astype(np.float32)
    b3 = model.net[8].bias.detach().cpu().numpy().astype(np.float32)

    with open(scaler_path, "r", encoding="utf-8") as f:
        scaler = json.load(f)
    scaler_mean = np.array(scaler["mean"], dtype=np.float32)
    scaler_scale = np.array(scaler["scale"], dtype=np.float32)

    dataset = np.load(features_path, allow_pickle=True)
    ref_raw = dataset["X"][0].astype(np.float32)
    ref_norm = (ref_raw - scaler_mean) / scaler_scale

    with torch.no_grad():
        torch_logits = model(torch.tensor(ref_norm).unsqueeze(0)).numpy()[0].astype(np.float32)

    h1 = np.maximum(0.0, w1 @ ref_norm + b1)
    h2 = np.maximum(0.0, w2 @ h1 + b2)
    folded_logits = (w3 @ h2 + b3).astype(np.float32)

    max_diff = float(np.max(np.abs(torch_logits - folded_logits)))
    print(f"PyTorch: {np.round(torch_logits, 5)}")
    print(f"Folded : {np.round(folded_logits, 5)}")
    print(f"Max abs diff: {max_diff:.2e}")
    assert np.allclose(torch_logits, folded_logits, atol=1e-5), "Folded weights mismatch"

    arrays = [
        scaler_mean,
        scaler_scale,
        w1.ravel(),
        b1,
        w2.ravel(),
        b2,
        w3.ravel(),
        b3,
        ref_raw,
        torch_logits,
    ]

    os.makedirs(os.path.dirname(out_bin), exist_ok=True)
    with open(out_bin, "wb") as f:
        for arr in arrays:
            f.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())

    size_bytes = os.path.getsize(out_bin)
    print(f"Wrote {out_bin} ({size_bytes:,} bytes)")


if __name__ == "__main__":
    main()
