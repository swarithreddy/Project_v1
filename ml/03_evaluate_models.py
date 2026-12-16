"""
Phase 3C: Final Held-Out Test Evaluation (Protocol A & Protocol B).
Evaluates the calibrated production candidate using validation-tuned thresholds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from shared.version import get_version_metadata

DATA_PATH = Path("data/processed/dataset_splits.npz")
MODEL_PATH = Path("ml/artifacts/model/production_candidate.pkl")
CAL_PATH = Path("ml/artifacts/calibrator/calibrator.pkl")
CAL_REPORT = Path("ml/artifacts/calibration_report.json")
OUT_PATH = Path("ml/artifacts/final_test_evaluation.json")


def evaluate_split(name: str, y_true: np.ndarray, probs: np.ndarray, threshold: float, bands: dict[str, float]) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    low_cnt = int(np.sum(probs < bands["low_risk_max"]))
    high_cnt = int(np.sum(probs >= bands["high_risk_min"]))
    review_cnt = int(len(probs) - low_cnt - high_cnt)

    m = {
        "samples": int(len(y_true)),
        "threshold_used": threshold,
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "fpr": round(fpr, 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 5),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "risk_band_distribution": {"low": low_cnt, "review": review_cnt, "high": high_cnt},
    }
    print(
        f"{name:32s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | Rec={m['recall']:.4f} "
        f"| F1={m['f1']:.4f} | PR-AUC={m['pr_auc']:.4f} | FPR={m['fpr']:.4f} | Brier={m['brier_score']:.5f}"
    )
    print(f"   Confusion: {m['confusion_matrix']} | Bands: {m['risk_band_distribution']}")
    return m


def main() -> None:
    data = np.load(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    calibrator = joblib.load(CAL_PATH)
    cal_meta = json.loads(CAL_REPORT.read_text(encoding="utf-8"))

    threshold = float(cal_meta["thresholds"]["optimal_f1_threshold"])
    bands = cal_meta["thresholds"]["risk_bands"]

    print("=== Final Held-Out Test Evaluation (Calibrated Production Model) ===")
    results = {}
    for label, idx_key in [("Test A (Campaign-Grouped)", "test_a"), ("Test B (Domain-Disjoint)", "test_b")]:
        X_te = data["X_aligned"][data[idx_key]]
        y_te = data["y"][data[idx_key]]
        raw_p = model.predict_proba(X_te)[:, 1]
        cal_p = calibrator.predict_proba(raw_p)
        results[idx_key] = evaluate_split(label, y_te, cal_p, threshold, bands)

    report = {
        "versions": get_version_metadata(),
        "threshold": threshold,
        "risk_bands": bands,
        "test_results": results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved final held-out evaluation to {OUT_PATH}")


if __name__ == "__main__":
    main()
