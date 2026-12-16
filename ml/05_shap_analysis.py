"""Phase 3B: Global SHAP importance & local evidence-backed explanation verification."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import shap

from shared.aligner import FeatureAligner
from shared.explanations import format_evidence_explanations, humanize_feature

DATA_PATH = Path("data/processed/dataset_splits.npz")
MODEL_PATH = Path("ml/artifacts/model/production_candidate.pkl")
OUT_PATH = Path("ml/artifacts/shap_summary.json")


def extract_positive_shap(raw_shap: np.ndarray | list) -> np.ndarray:
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1])
    else:
        arr = np.asarray(raw_shap)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    return arr


def main() -> None:
    data = np.load(DATA_PATH)
    X_val = data["X_aligned"][data["val_a"]]
    y_val = data["y"][data["val_a"]]

    model = joblib.load(MODEL_PATH)
    aligner = FeatureAligner()
    cat_paths = set(aligner.cat_maps.keys())

    explainer = shap.TreeExplainer(model)
    shap_vals = extract_positive_shap(explainer.shap_values(X_val))

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    ranked_idx = np.argsort(mean_abs)[::-1]

    top_global = []
    print("=== Top 15 Global SHAP Features (Validation A) ===")
    for rank, idx in enumerate(ranked_idx[:15], start=1):
        col = aligner.output_columns[idx]
        imp = round(float(mean_abs[idx]), 5)
        top_global.append({
            "rank": rank,
            "feature": col,
            "mean_abs_shap": imp,
            "label": humanize_feature(col, 1.0),
        })
        print(f"{rank:2d}. {col:62s} | mean|SHAP|={imp:.5f}")

    # Verify local evidence-backed explanations on one phishing validation sample
    phish_idx = int(np.where(y_val == 1)[0][0])
    local_exp = format_evidence_explanations(
        X_val[phish_idx], shap_vals[phish_idx], aligner.output_columns, cat_paths, top_k=5
    )
    print("\n=== Sample Local Evidence-Backed Explanation (Phishing Row) ===")
    for item in local_exp:
        print(f"  [{item['impact']:14s}] {item['shap_value']:+.4f} | {item['explanation']} ({item['feature']})")

    summary = {"top_global_features": top_global, "sample_local_explanation": local_exp}
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved SHAP summary to {OUT_PATH}")


if __name__ == "__main__":
    main()
