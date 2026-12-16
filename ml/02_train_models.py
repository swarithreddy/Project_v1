"""
Phase 2B: Train & Compare Baseline and Production Candidate Models.
Evaluates strictly on VALIDATION splits (test sets remain locked).
Compares Logistic Regression, Random Forest, XGBoost, and LightGBM on
Protocol A (Campaign-Grouped), Protocol B (Domain-Disjoint), and 228d benchmark.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from shared.aligner import FeatureAligner
from shared.version import get_version_metadata

DATA_PATH = Path("data/processed/dataset_splits.npz")
ARTIFACT_DIR = Path("ml/artifacts/model")
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)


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


def build_models(seed: int = 42) -> dict[str, Any]:
    return {
        "logistic_regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)),
        ]),
        "xgboost": xgb.XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        ),
    }


def run_protocol(
    protocol_name: str,
    X: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    print(f"\n=== {protocol_name} (Train={len(tr_idx)}, Val={len(va_idx)}, Dims={X.shape[1]}) ===")
    print(f"{'Model':22s} | {'Acc':6s} | {'Prec':6s} | {'Rec':6s} | {'F1':6s} | {'ROC':6s} | {'PR-AUC':6s} | {'FPR':6s}")
    print("-" * 82)

    results: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Any] = {}
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]

    for name, model in build_models().items():
        model.fit(X_tr, y_tr)
        probs = model.predict_proba(X_va)[:, 1]
        m = compute_metrics(y_va, probs)
        results[name] = m
        fitted[name] = model
        print(
            f"{name:22s} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
            f"| {m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f}"
        )
    return results, fitted


def main() -> None:
    data = np.load(DATA_PATH)
    X_aligned = data["X_aligned"]
    X_228d = data["X_228d"]
    y = data["y"]

    res_a, fitted_a = run_protocol("Protocol A: Campaign-Grouped (Aligned 90d)", X_aligned, y, data["train_a"], data["val_a"])
    res_b, _ = run_protocol("Protocol B: Domain-Disjoint (Aligned 90d)", X_aligned, y, data["train_b"], data["val_b"])

    # Benchmark: LightGBM on author's precomputed 228d .npy (Protocol A)
    print("\n=== Benchmark: LightGBM on Precomputed 228d .npy (Protocol A) ===")
    bench_lgb = build_models()["lightgbm"]
    bench_lgb.fit(X_228d[data["train_a"]], y[data["train_a"]])
    bench_probs = bench_lgb.predict_proba(X_228d[data["val_a"]])[:, 1]
    res_228d = compute_metrics(y[data["val_a"]], bench_probs)
    print(
        f"{'lightgbm_228d_bench':22s} | {res_228d['accuracy']:.4f} | {res_228d['precision']:.4f} | {res_228d['recall']:.4f} "
        f"| {res_228d['f1']:.4f} | {res_228d['roc_auc']:.4f} | {res_228d['pr_auc']:.4f} | {res_228d['fpr']:.4f}"
    )

    # Select production candidate (compare LightGBM vs XGBoost on Protocol A PR-AUC)
    candidate_name = "lightgbm" if res_a["lightgbm"]["pr_auc"] >= res_a["xgboost"]["pr_auc"] else "xgboost"
    best_model = fitted_a[candidate_name]

    aligner = FeatureAligner()
    model_path = ARTIFACT_DIR / "production_candidate.pkl"
    joblib.dump(best_model, model_path)

    metadata = {
        "versions": get_version_metadata(),
        "selected_candidate": candidate_name,
        "feature_count": len(aligner.output_columns),
        "output_columns": aligner.output_columns,
        "validation_results": {
            "protocol_a_aligned_90d": res_a,
            "protocol_b_aligned_90d": res_b,
            "protocol_a_benchmark_228d": res_228d,
        },
    }
    meta_path = Path("ml/artifacts/metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved production candidate ({candidate_name}) to {model_path}")
    print(f"Saved validation metrics & metadata to {meta_path}")


if __name__ == "__main__":
    main()
