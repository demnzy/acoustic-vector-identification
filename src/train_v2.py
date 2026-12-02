"""
Train VectorNet v2 on data/processed/features_v2.npz (28,000 clips, 7 classes).
Uses strict clean/unaugmented validation & test splits (last 30% of each class).
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from dataset import WingbeatDataset
from model import VectorNet


def split_per_class_clean(X, y, train_frac=0.70, val_frac=0.15):
    """
    Split each class sequentially so the first 70% (which includes augmented clips)
    goes strictly to train, and the final 30% (100% clean unaugmented) goes to val/test.
    """
    tr_idx, va_idx, te_idx = [], [], []
    for cls_id in np.unique(y):
        idx = np.where(y == cls_id)[0]
        n = len(idx)
        n_tr = int(n * train_frac)
        n_va = int(n * val_frac)
        tr_idx.append(idx[:n_tr])
        va_idx.append(idx[n_tr : n_tr + n_va])
        te_idx.append(idx[n_tr + n_va :])
    return np.concatenate(tr_idx), np.concatenate(va_idx), np.concatenate(te_idx)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        optimizer.zero_grad()
        out = model(X_b)
        loss = criterion(out, y_b)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_b)
        correct += (out.argmax(dim=1) == y_b).sum().item()
        total += len(y_b)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X_b, y_b in loader:
        X_b, y_b = X_b.to(device), y_b.to(device)
        out = model(X_b)
        loss = criterion(out, y_b)
        preds = out.argmax(dim=1)
        total_loss += loss.item() * len(y_b)
        correct += (preds == y_b).sum().item()
        total += len(y_b)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y_b.cpu().numpy())
    return (
        total_loss / total,
        correct / total,
        np.concatenate(all_labels),
        np.concatenate(all_preds),
    )


def main():
    parser = argparse.ArgumentParser(description="Train VectorNet v2 (7 classes)")
    parser.add_argument("--data", type=str, default=os.path.join(PROJECT_ROOT, "data", "processed", "features_v2.npz"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(args.data, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    classes = [str(c) for c in data["classes"]]
    in_features = X.shape[1]
    num_classes = len(classes)

    tr_idx, va_idx, te_idx = split_per_class_clean(X, y)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr_idx])
    X_va = scaler.transform(X[va_idx])
    X_te = scaler.transform(X[te_idx])

    train_loader = DataLoader(WingbeatDataset(X_tr, y[tr_idx]), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(WingbeatDataset(X_va, y[va_idx]), batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(WingbeatDataset(X_te, y[te_idx]), batch_size=args.batch_size, shuffle=False)

    hidden_dims = (128, 96)
    model = VectorNet(
        in_features=in_features,
        num_classes=num_classes,
        hidden_dims=hidden_dims,
        dropout=args.dropout,
    ).to(device)
    print(f"VectorNet v2 ({in_features} -> {hidden_dims[0]} -> {hidden_dims[1]} -> {num_classes}): {model.num_parameters():,} params")
    print(f"Splits: train={len(tr_idx):,}, val={len(va_idx):,}, test={len(te_idx):,} | device={device}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    save_ckpt = os.path.join(PROJECT_ROOT, "models", "v2_model.pth")
    best_val_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        va_loss, va_acc, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        tag = ""
        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_acc": va_acc,
                    "in_features": in_features,
                    "num_classes": num_classes,
                    "hidden_dims": hidden_dims,
                },
                save_ckpt,
            )
            tag = " [best]"
        if epoch == 1 or epoch % 10 == 0 or tag:
            print(f"Epoch {epoch:02d}/{args.epochs} | train_acc={tr_acc*100:5.2f}% | val_acc={va_acc*100:5.2f}%{tag}", flush=True)

    # Save v2 scaler & label map
    with open(os.path.join(PROJECT_ROOT, "models", "v2_scaler_params.json"), "w", encoding="utf-8") as f:
        json.dump({"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}, f, indent=2)
    with open(os.path.join(PROJECT_ROOT, "models", "v2_label_map.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): c for i, c in enumerate(classes)}, f, indent=2)

    # Evaluate best checkpoint on held-out test split
    best_ckpt = torch.load(save_ckpt, map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    _, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)

    # Also compute 6-species mosquito-only accuracy for direct comparison vs v1 (74.17%)
    mosq_mask = y_true < 6
    mosq_acc = float(np.mean(y_pred[mosq_mask] == y_true[mosq_mask]))
    bg_mask = y_true == 6
    bg_acc = float(np.mean(y_pred[bg_mask] == y_true[bg_mask]))

    report = classification_report(y_true, y_pred, target_names=classes, digits=4)
    summary = "\n".join([
        "VectorNet v2 Classification Report (28,000-clip dataset, 7 classes)",
        "=" * 68,
        f"Architecture            : 48 -> {hidden_dims[0]} -> {hidden_dims[1]} -> {num_classes} ({model.num_parameters():,} params)",
        f"Overall 7-Class Test Acc: {test_acc * 100:.2f}% (N={len(y_true):,})",
        f"6-Species Mosquito Acc  : {mosq_acc * 100:.2f}% (vs v1 baseline: 74.17%)",
        f"Background Rejection Acc: {bg_acc * 100:.2f}%",
        "",
        report,
    ])
    print("\n" + summary)

    report_path = os.path.join(PROJECT_ROOT, "reports", "v2_classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"Saved report -> {report_path}")


if __name__ == "__main__":
    main()
