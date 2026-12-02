"""
Export VectorNet v2 with per-channel INT8 weight quantization for ESP32 ulab.
Shrinks 48 -> 128 -> 96 -> 7 from ~78 KB (float32) down to ~22 KB (int8)
with near-zero accuracy loss, using native ulab np.dot(int8, float32).
"""

import argparse
import json
import os
import struct
import sys
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from model import VectorNet


def fold_linear_bn(linear: torch.nn.Linear, bn: torch.nn.BatchNorm1d):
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


def quantize_per_row_int8(w: np.ndarray):
    """Symmetric per-output-channel int8 quantization."""
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def main():
    parser = argparse.ArgumentParser(description="Export INT8-quantized VectorNet weights for MicroPython ulab")
    parser.add_argument("--ckpt", type=str, default=os.path.join(PROJECT_ROOT, "models", "v2_model.pth"))
    parser.add_argument("--scaler", type=str, default=os.path.join(PROJECT_ROOT, "models", "v2_scaler_params.json"))
    parser.add_argument("--features", type=str, default=os.path.join(PROJECT_ROOT, "data", "processed", "features_v2.npz"))
    parser.add_argument(
        "--out",
        type=str,
        default=os.path.join(PROJECT_ROOT, "firmware", "micropython", "vectornet_weights.bin"),
    )
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    in_features = ckpt.get("in_features", 48)
    num_classes = ckpt.get("num_classes", 7)
    hidden_dims = tuple(ckpt.get("hidden_dims", (128, 96)))

    model = VectorNet(in_features=in_features, num_classes=num_classes, hidden_dims=hidden_dims)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    w1, b1 = fold_linear_bn(model.net[0], model.net[1])
    w2, b2 = fold_linear_bn(model.net[4], model.net[5])
    w3 = model.net[8].weight.detach().cpu().numpy().astype(np.float32)
    b3 = model.net[8].bias.detach().cpu().numpy().astype(np.float32)

    q1, s1 = quantize_per_row_int8(w1)
    q2, s2 = quantize_per_row_int8(w2)
    q3, s3 = quantize_per_row_int8(w3)

    with open(args.scaler, "r", encoding="utf-8") as f:
        scaler = json.load(f)
    scaler_mean = np.array(scaler["mean"], dtype=np.float32)
    scaler_scale = np.array(scaler["scale"], dtype=np.float32)

    # Verify INT8 parity across 1,000 samples from features_v2.npz
    dataset = np.load(args.features, allow_pickle=True)
    X_sample = dataset["X"][::28].astype(np.float32)
    X_norm = (X_sample - scaler_mean) / scaler_scale

    with torch.no_grad():
        fp32_logits = model(torch.tensor(X_norm)).numpy()

    h1 = np.maximum(0.0, (X_norm @ q1.astype(np.float32).T) * s1 + b1)
    h2 = np.maximum(0.0, (h1 @ q2.astype(np.float32).T) * s2 + b2)
    int8_logits = (h2 @ q3.astype(np.float32).T) * s3 + b3

    parity = float(np.mean(np.argmax(fp32_logits, axis=1) == np.argmax(int8_logits, axis=1)))
    max_diff = float(np.max(np.abs(fp32_logits - int8_logits)))
    print(f"Architecture    : {in_features} -> {hidden_dims[0]} -> {hidden_dims[1]} -> {num_classes} (INT8 weights)")
    print(f"FP32 vs INT8 parity ({len(X_sample)} samples): {parity * 100:.2f}% | max logit diff: {max_diff:.4f}")

    # Binary format: magic b'VNQ8' + <IIII (in_f, h1, h2, n_cls)
    # Followed by mean, scale, (q1, s1, b1), (q2, s2, b2), (q3, s3, b3)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"VNQ8")
        f.write(struct.pack("<IIII", in_features, hidden_dims[0], hidden_dims[1], num_classes))
        f.write(np.ascontiguousarray(scaler_mean, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(scaler_scale, dtype="<f4").tobytes())
        for q, s, b in ((q1, s1, b1), (q2, s2, b2), (q3, s3, b3)):
            f.write(np.ascontiguousarray(q, dtype=np.int8).tobytes())
            f.write(np.ascontiguousarray(s, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())

    size_bytes = os.path.getsize(args.out)
    print(f"Wrote {args.out} ({size_bytes:,} bytes)")


if __name__ == "__main__":
    main()
