"""
Phase 3A: Probability Calibration, Validation Threshold Tuning & Modality Ablation.
Strictly uses validation data (val_a); test_a remains locked until final evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from shared.aligner import FeatureAligner
from shared.calibration import ProbabilityCalibrator
from shared.version import get_version_metadata

DATA_PATH = Path("data/processed/dataset_splits.npz")
MODEL_PATH = Path("ml/artifacts/model/production_candidate.pkl")
CAL_DIR = Path("ml/artifacts/calibrator")
CAL_DIR.mkdir(parents=True, exist_ok=True)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(probs[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return round(float(ece), 5)


def oof_calibrate(probs: np.ndarray, y_true: np.ndarray, method: str) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros_like(probs, dtype=np.float64)
    for tr, va in skf.split(probs.reshape(-1, 1), y_true):
        cal = ProbabilityCalibrator(method=method).fit(probs[tr], y_true[tr])
        oof[va] = cal.predict_proba(probs[va])
    return oof


def tune_thresholds(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    thresholds = np.linspace(0.05, 0.95, 181)
    best_f1, best_t = -1.0, 0.5
    low_band_t = 0.25   # Below this: high-confidence benign (FN rate <= 1%)
    high_band_t = 0.75  # Above this: high-confidence phishing (FPR <= 0.5%)

    for t in thresholds:
        preds = (probs >= t).astype(int)
        f1 = float(f1_score(y_true, preds, zero_division=0))
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)

    # Highest threshold keeping Recall >= 0.985 (for lower risk band boundary)
    for t in thresholds:
        preds = (probs >= t).astype(int)
        if recall_score(y_true, preds, zero_division=0) >= 0.985:
            low_band_t = float(t)

    # Lowest threshold keeping FPR <= 0.005 (for higher risk band boundary)
    for t in thresholds:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 1.0
        if fpr <= 0.005:
            high_band_t = float(t)
            break

    # Ensure sensible ordering
    low_band_t = min(low_band_t, round(best_t - 0.05, 3))
    high_band_t = max(high_band_t, round(best_t + 0.05, 3))

    preds_opt = (probs >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds_opt).ravel()
    return {
        "optimal_f1_threshold": round(best_t, 4),
        "risk_bands": {
            "low_risk_max": round(low_band_t, 4),
            "high_risk_min": round(high_band_t, 4),
        },
        "val_metrics_at_optimal": {
            "f1": round(best_f1, 4),
            "precision": round(float(precision_score(y_true, preds_opt)), 4),
            "recall": round(float(recall_score(y_true, preds_opt)), 4),
            "fpr": round(float(fp / (fp + tn)), 4),
        },
    }


def mask_modalities(X: np.ndarray, aligner: FeatureAligner, keep_modalities: set[str]) -> np.ndarray:
    """Simulate missing modalities by setting dropped modality features to missing and mask bit to 0."""
    X_mod = X.copy()
    for idx, feat in enumerate(aligner.features):
        if feat["modality"] not in keep_modalities:
            if feat["type"] == "categorical":
                X_mod[:, idx] = 0.0  # __MISSING__ index
            else:
                X_mod[:, idx] = np.nan
    base = len(aligner.features)
    for m_idx, mod in enumerate(aligner.modalities):
        if mod not in keep_modalities:
            X_mod[:, base + m_idx] = 0.0
    return X_mod


def run_modality_ablation(
    model: Any,
    calibrator: ProbabilityCalibrator,
    X_val: np.ndarray,
    y_val: np.ndarray,
    aligner: FeatureAligner,
    threshold: float,
) -> dict[str, dict[str, float]]:
    scenarios = {
        "all_available": set(aligner.modalities),
        "no_screenshot (text+url+html)": {"text_features", "url_intelligence_features", "website_features"},
        "text_and_url_only": {"text_features", "url_intelligence_features"},
        "text_only": {"text_features"},
        "url_only": {"url_intelligence_features"},
    }
    print("\n=== Modality Ablation on Validation (Protocol A) ===")
    print(f"{'Scenario':32s} | {'PR-AUC':6s} | {'ROC':6s} | {'Rec':6s} | {'FPR':6s} | {'F1':6s}")
    print("-" * 76)
    results = {}
    for name, keep in scenarios.items():
        X_ab = mask_modalities(X_val, aligner, keep)
        raw_p = model.predict_proba(X_ab)[:, 1]
        cal_p = calibrator.predict_proba(raw_p)
        preds = (cal_p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, preds).ravel()
        m = {
            "pr_auc": round(float(average_precision_score(y_val, cal_p)), 4),
            "roc_auc": round(float(roc_auc_score(y_val, cal_p)), 4),
            "recall": round(float(recall_score(y_val, preds)), 4),
            "fpr": round(float(fp / (fp + tn)), 4),
            "f1": round(float(f1_score(y_val, preds)), 4),
        }
        results[name] = m
        print(f"{name:32s} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['recall']:.4f} | {m['fpr']:.4f} | {m['f1']:.4f}")
    return results


def main() -> None:
    data = np.load(DATA_PATH)
    X_val = data["X_aligned"][data["val_a"]]
    y_val = data["y"][data["val_a"]]

    model = joblib.load(MODEL_PATH)
    aligner = FeatureAligner()
    raw_probs = model.predict_proba(X_val)[:, 1]

    platt_oof = oof_calibrate(raw_probs, y_val, "platt")
    iso_oof = oof_calibrate(raw_probs, y_val, "isotonic")

    cal_metrics = {}
    print("=== Probability Calibration Comparison (5-Fold OOF on Val A) ===")
    print(f"{'Method':14s} | {'Brier':8s} | {'LogLoss':8s} | {'ECE':8s}")
    print("-" * 48)
    for label, p in [("uncalibrated", raw_probs), ("platt", platt_oof), ("isotonic", iso_oof)]:
        brier = round(float(brier_score_loss(y_val, p)), 5)
        ll = round(float(log_loss(y_val, np.clip(p, 1e-6, 1.0 - 1e-6))), 5)
        ece = expected_calibration_error(y_val, p)
        cal_metrics[label] = {"brier": brier, "log_loss": ll, "ece": ece}
        print(f"{label:14s} | {brier:.5f}  | {ll:.5f}  | {ece:.5f}")

    best_method = "platt" if cal_metrics["platt"]["brier"] <= cal_metrics["isotonic"]["brier"] else "isotonic"
    best_oof = platt_oof if best_method == "platt" else iso_oof

    # Fit final calibrator on full validation set
    final_cal = ProbabilityCalibrator(method=best_method).fit(raw_probs, y_val)
    cal_path = CAL_DIR / "calibrator.pkl"
    joblib.dump(final_cal, cal_path)

    thresholds = tune_thresholds(y_val, best_oof)
    print(f"\nSelected calibrator: {best_method} -> saved to {cal_path}")
    print("Validation-tuned thresholds:", thresholds)

    ablation = run_modality_ablation(
        model, final_cal, X_val, y_val, aligner, thresholds["optimal_f1_threshold"]
    )

    report = {
        "versions": get_version_metadata(),
        "selected_calibrator": best_method,
        "calibration_comparison": cal_metrics,
        "thresholds": thresholds,
        "modality_ablation": ablation,
    }
    report_path = Path("ml/artifacts/calibration_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved calibration & ablation report to {report_path}")


if __name__ == "__main__":
    main()
