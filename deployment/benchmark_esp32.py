import argparse
import json
import os
import sys
import time
import numpy as np
import serial
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from model import VectorNet


def wait_for_ready(ser: serial.Serial, timeout_s: float = 4.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        line = ser.readline().decode("utf-8", errors="replace").strip()
        if line == "READY":
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Benchmark VectorNet on ESP32 over USB serial")
    parser.add_argument("--port", type=str, default="COM10")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--samples-per-class", type=int, default=5)
    parser.add_argument(
        "--held-out-test",
        action="store_true",
        help="Evaluate on the 360-sample stratified test split (seed=42)",
    )
    parser.add_argument("--save-report", type=str, default="")
    args = parser.parse_args()

    ckpt = torch.load(os.path.join(PROJECT_ROOT, "models", "baseline_model.pth"), map_location="cpu")
    model = VectorNet(in_features=ckpt.get("in_features", 48), num_classes=ckpt.get("num_classes", 6))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    with open(os.path.join(PROJECT_ROOT, "models", "scaler_params.json"), "r", encoding="utf-8") as f:
        scaler = json.load(f)
    mean = np.array(scaler["mean"], dtype=np.float32)
    scale = np.array(scaler["scale"], dtype=np.float32)

    with open(os.path.join(PROJECT_ROOT, "models", "label_map.json"), "r", encoding="utf-8") as f:
        label_map = json.load(f)
    species_names = [label_map[str(i)] for i in range(6)]

    data = np.load(os.path.join(PROJECT_ROOT, "data", "processed", "features.npz"), allow_pickle=True)
    X_all = data["X"].astype(np.float32)
    y_all = data["y"].astype(int)

    if args.held_out_test:
        _, X_temp, _, y_temp = train_test_split(X_all, y_all, test_size=0.30, random_state=42, stratify=y_all)
        _, X_eval, _, y_eval = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
        split_label = f"held-out test split ({len(y_eval)} samples, 60 per class)"
    else:
        indices = []
        for cls_id in range(6):
            indices.extend(np.where(y_all == cls_id)[0][: args.samples_per_class].tolist())
        X_eval = X_all[indices]
        y_eval = y_all[indices]
        split_label = f"{len(y_eval)} samples ({args.samples_per_class} per class)"

    print(f"Loaded {split_label}", flush=True)
    print(f"Connecting to {args.port} at {args.baud} baud...", flush=True)

    torch_preds, esp_preds, true_labels = [], [], []
    latencies_us, max_diffs = [], []
    t_start = time.time()

    with serial.Serial(args.port, args.baud, timeout=2.0) as ser:
        if not wait_for_ready(ser, timeout_s=4.0):
            ser.reset_input_buffer()

        verbose = not args.held_out_test
        if verbose:
            header = f"{'Idx':>4} | {'True':<20} | {'PyTorch':<20} | {'ESP32':<20} | {'MaxDiff':>9} | {'Latency':>9}"
            print(header, flush=True)
            print("-" * len(header), flush=True)

        total_n = len(y_eval)
        for i in range(total_n):
            raw_vec = X_eval[i]
            true_cls = int(y_eval[i])

            norm_vec = (raw_vec - mean) / scale
            with torch.no_grad():
                torch_logits = model(torch.tensor(norm_vec).unsqueeze(0)).numpy()[0]
            torch_cls = int(np.argmax(torch_logits))

            payload = ",".join(f"{float(v):.6f}" for v in raw_vec) + "\n"
            ser.write(payload.encode("utf-8"))

            resp = ""
            for _ in range(5):
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if line.startswith("PRED,") or line.startswith("ERR,"):
                    resp = line
                    break

            if not resp.startswith("PRED,"):
                print(f"Sample {i}: unexpected response {resp!r}", flush=True)
                return

            parts = resp.split(",")
            esp_cls = int(parts[1])
            latency_us = int(parts[2])
            esp_logits = np.array([float(x) for x in parts[3:]], dtype=np.float32)

            max_diff = float(np.max(np.abs(torch_logits - esp_logits)))
            torch_preds.append(torch_cls)
            esp_preds.append(esp_cls)
            true_labels.append(true_cls)
            latencies_us.append(latency_us)
            max_diffs.append(max_diff)

            if verbose:
                print(
                    f"{i:4d} | {species_names[true_cls]:<20} | "
                    f"{species_names[torch_cls]:<20} | {species_names[esp_cls]:<20} | "
                    f"{max_diff:9.6f} | {latency_us:6d} us",
                    flush=True,
                )
            elif (i + 1) % 30 == 0 or (i + 1) == total_n:
                elapsed = time.time() - t_start
                parity = sum(p == e for p, e in zip(torch_preds, esp_preds))
                acc = sum(e == t for e, t in zip(esp_preds, true_labels)) / (i + 1)
                print(
                    f"Progress: {i + 1:3d}/{total_n} ({elapsed:5.1f}s) | "
                    f"Parity: {parity}/{i + 1} | Acc: {100.0 * acc:.2f}% | MaxDiff: {max(max_diffs):.6f}",
                    flush=True,
                )

    total = len(esp_preds)
    if total == 0:
        return

    parity_matches = sum(p == e for p, e in zip(torch_preds, esp_preds))
    torch_acc = sum(p == t for p, t in zip(torch_preds, true_labels)) / total
    esp_acc = sum(e == t for e, t in zip(esp_preds, true_labels)) / total
    cls_report = classification_report(true_labels, esp_preds, target_names=species_names, digits=4)

    summary = "\n".join([
        "ESP32 Hardware Benchmark",
        "=" * 60,
        f"Split              : {split_label}",
        f"Samples            : {total}",
        f"PyTorch Parity     : {parity_matches}/{total} ({100.0 * parity_matches / total:.2f}%)",
        f"Max Logit Diff     : {max(max_diffs):.6f}",
        f"PyTorch Accuracy   : {100.0 * torch_acc:.2f}%",
        f"ESP32 Accuracy     : {100.0 * esp_acc:.2f}%",
        f"Inference Latency  : avg {np.mean(latencies_us) / 1000.0:.2f} ms "
        f"(min {min(latencies_us) / 1000.0:.2f} ms, max {max(latencies_us) / 1000.0:.2f} ms)",
        "",
        cls_report,
    ])
    print("\n" + summary, flush=True)

    if args.save_report:
        out_path = os.path.join(PROJECT_ROOT, args.save_report)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(summary)
        print(f"Saved report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
