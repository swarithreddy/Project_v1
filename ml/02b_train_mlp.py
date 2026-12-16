"""
Phase 6 (Option B): PyTorch Tabular MLP Comparison on Protocol A & Protocol B.
Uses QuantileTransformer + clipping + LayerNorm to stay robust under domain-disjoint
covariate shifts, with zero train/val/test leakage.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

from shared.version import get_version_metadata

DATA_PATH = Path("data/processed/dataset_splits.npz")
META_PATH = Path("ml/artifacts/metadata.json")
MODEL_OUT = Path("ml/artifacts/model/tabular_mlp.pt")
REPORT_OUT = Path("ml/artifacts/mlp_comparison.json")


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(fpr, 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


class TabularPhishMLP(nn.Module):
    def __init__(self, input_dim: int = 90, dropout: float = 0.25) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_and_eval_protocol(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    epochs: int = 60,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 10,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Leakage-free outlier-robust preprocessing fit strictly on train split
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = QuantileTransformer(n_quantiles=500, output_distribution="normal", random_state=seed)

    X_tr = np.clip(scaler.fit_transform(imputer.fit_transform(X[tr_idx])), -6.0, 6.0).astype(np.float32)
    X_va = np.clip(scaler.transform(imputer.transform(X[va_idx])), -6.0, 6.0).astype(np.float32)
    X_te = np.clip(scaler.transform(imputer.transform(X[te_idx])), -6.0, 6.0).astype(np.float32)

    y_tr = y[tr_idx].astype(np.float32)
    y_va = y[va_idx].astype(np.float32)
    y_te = y[te_idx].astype(np.int32)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    model = TabularPhishMLP(input_dim=X_tr.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4)

    best_val_loss = float("inf")
    best_state = None
    best_epoch = 0
    wait = 0

    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_va_t)
            val_loss = float(criterion(val_logits, y_va_t).item())

        scheduler.step(val_loss)
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_va_t)).cpu().numpy()
        test_probs = torch.sigmoid(model(torch.from_numpy(X_te).to(device))).cpu().numpy()

    val_metrics = compute_metrics(y[va_idx], val_probs)
    test_metrics = compute_metrics(y_te, test_probs)

    print(f"\n=== {name} (best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f}, device={device}) ===")
    for split_label, m in [("Validation", val_metrics), ("Held-Out Test", test_metrics)]:
        print(
            f"  {split_label:14s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} "
            f"| F1={m['f1']:.4f} | ROC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f} | FPR={m['fpr']:.4f}"
        )

    result = {
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "validation": val_metrics,
        "test": test_metrics,
    }
    checkpoint = {
        "state_dict": best_state,
        "input_dim": int(X_tr.shape[1]),
    }
    return result, checkpoint


def main() -> None:
    data = np.load(DATA_PATH)
    X = data["X_aligned"]
    y = data["y"]

    res_a, ckpt_a = train_and_eval_protocol(
        "Protocol A: Campaign-Grouped (PyTorch MLP 90d)",
        X, y, data["train_a"], data["val_a"], data["test_a"],
    )
    res_b, _ = train_and_eval_protocol(
        "Protocol B: Domain-Disjoint (PyTorch MLP 90d)",
        X, y, data["train_b"], data["val_b"], data["test_b"],
    )

    torch.save(ckpt_a, MODEL_OUT)

    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        print("\n=== Validation Comparison: PyTorch MLP vs Saved Tree Models ===")
        for proto_key, proto_label, mlp_val in [
            ("protocol_a_aligned_90d", "Protocol A (Campaign-Grouped)", res_a["validation"]),
            ("protocol_b_aligned_90d", "Protocol B (Domain-Disjoint)", res_b["validation"]),
        ]:
            print(f"\n[{proto_label}]")
            print(f"{'Model':22s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'PR-AUC':6s} | {'FPR':6s}")
            print("-" * 74)
            rows = dict(meta["validation_results"][proto_key])
            rows["pytorch_mlp"] = mlp_val
            for mname, m in rows.items():
                print(
                    f"{mname:22s} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
                    f"| {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f}"
                )

    report = {
        "versions": get_version_metadata(),
        "architecture": "TabularPhishMLP(90 -> 128 -> 64 -> 1, LayerNorm, SiLU, Dropout=0.25, QuantileTransformer)",
        "protocol_a": res_a,
        "protocol_b": res_b,
    }
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved PyTorch checkpoint to {MODEL_OUT}")
    print(f"Saved comparison report to {REPORT_OUT}")


if __name__ == "__main__":
    main()
