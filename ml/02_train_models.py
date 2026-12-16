"""
Phase 2B: Train & Compare Baseline and Production Candidate Models.
Evaluates strictly on VALIDATION splits (test sets remain locked).
Trains the final production XGBoost model with live-feature-dropout augmentation
on train_a so sparse live deterministic inference matches offline accuracy.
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

# Exact features produced by backend/extractors/{text,url_osint,html,screenshot}.py
LIVE_EXTRACTABLE_FEATURES = {
    "text_features.subject.urgency_level",
    "text_features.subject.contains_threatening_language",
    "text_features.subject.contains_seductive_language",
    "text_features.subject.contains_emergency_action_request",
    "text_features.sender.email_address_anomalies",
    "text_features.sender.impersonation_type",
    "text_features.sender.domain_similarity_to_known_brands",
    "text_features.content.word_count",
    "text_features.content.url_count",
    "text_features.content.suspicious_keywords",
    "text_features.content.urgency_words_count",
    "text_features.content.contains_personal_information_request",
    "text_features.content.contains_abnormal_financial_request",
    "text_features.content.text_complexity",
    "text_features.content.language",
    "text_features.content.contains_obfuscated_text",
    "text_features.content.requests_otp_or_mfa",
    "text_features.content.contains_phishing_call_to_action",
    "url_intelligence_features.basic.domain_length",
    "url_intelligence_features.basic.dot_count",
    "url_intelligence_features.basic.contains_ip_address",
    "url_intelligence_features.basic.contains_at_symbol",
    "url_intelligence_features.basic.contains_hyphen",
    "url_intelligence_features.basic.path_length",
    "url_intelligence_features.basic.subdomains_count",
    "url_intelligence_features.basic.tld",
    "url_intelligence_features.basic.query_params_count",
    "url_intelligence_features.basic.has_suspicious_query_params",
    "url_intelligence_features.basic.suspicious_query_params",
    "url_intelligence_features.reputation_and_risk.domain_age_days",
    "url_intelligence_features.reputation_and_risk.whois_hidden",
    "url_intelligence_features.reputation_and_risk.contains_suspicious_keywords",
    "url_intelligence_features.reputation_and_risk.ssl_https",
    "url_intelligence_features.reputation_and_risk.ssl_certificate_status",
    "url_intelligence_features.reputation_and_risk.redirect_count",
    "website_features.structure.form_count",
    "website_features.structure.external_link_count",
    "website_features.structure.script_count",
    "website_features.structure.iframe_count",
    "website_features.structure.input_form_count",
    "website_features.structure.hidden_inputs_count",
    "website_features.structure.contains_iframe",
    "website_features.structure.meta_redirect",
    "website_features.content.title_url_relevance",
    "website_features.content.contains_hidden_elements",
    "website_features.content.privacy_policy_valid",
    "website_features.security.uses_https",
    "website_features.security.ssl_certificate_status",
    "image_features.layout.contains_login_form",
    "image_features.layout.contains_bank_card_input",
    "image_features.layout.form_present",
    "image_features.layout.login_form_detected",
    "image_features.layout.element_complexity",
    "image_features.visual_similarity.suspicious_ui_layout",
    "image_features.risk_elements.suspicious_links",
    "image_features.risk_elements.contains_suspicious_popup",
    "image_features.risk_elements.suspicious_visual_elements",
    "image_features.risk_elements.visual_phishing_risk",
    "image_features.risk_elements.image_text_keywords",
}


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


def make_sparse_view(X: np.ndarray, aligner: FeatureAligner, allowed_modalities: set[str]) -> np.ndarray:
    """Mask out non-live-extractable features and dropped modalities to simulate live serving."""
    X_sp = X.copy()
    for idx, feat in enumerate(aligner.features):
        keep = (feat["path"] in LIVE_EXTRACTABLE_FEATURES) and (feat["modality"] in allowed_modalities)
        if not keep:
            X_sp[:, idx] = 0.0 if feat["type"] == "categorical" else np.nan
    base = len(aligner.features)
    for m_idx, mod in enumerate(aligner.modalities):
        if mod not in allowed_modalities:
            X_sp[:, base + m_idx] = 0.0
    return X_sp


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

    res_a, _ = run_protocol("Protocol A: Campaign-Grouped (Aligned 90d)", X_aligned, y, data["train_a"], data["val_a"])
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

    # Train live-hardened production XGBoost with sparse-feature-dropout views of train_a
    aligner = FeatureAligner()
    X_tr_dense = X_aligned[data["train_a"]]
    y_tr_dense = y[data["train_a"]]

    X_tr_live_all = make_sparse_view(X_tr_dense, aligner, set(aligner.modalities))
    X_tr_live_1100 = make_sparse_view(X_tr_dense, aligner, {"text_features", "url_intelligence_features"})
    X_tr_live_1000 = make_sparse_view(X_tr_dense, aligner, {"text_features"})

    X_tr_aug = np.vstack([X_tr_dense, X_tr_live_all, X_tr_live_1100, X_tr_live_1000])
    y_tr_aug = np.concatenate([y_tr_dense, y_tr_dense, y_tr_dense, y_tr_dense])

    prod_model = build_models()["xgboost"]
    prod_model.fit(X_tr_aug, y_tr_aug)

    val_dense_m = compute_metrics(y[data["val_a"]], prod_model.predict_proba(X_aligned[data["val_a"]])[:, 1])
    X_va_1100 = make_sparse_view(X_aligned[data["val_a"]], aligner, {"text_features", "url_intelligence_features"})
    val_sparse_m = compute_metrics(y[data["val_a"]], prod_model.predict_proba(X_va_1100)[:, 1])

    print("\n=== Production XGBoost (Live-Feature-Dropout Augmented) on Validation A ===")
    print(f"  Dense  (all 86 feats) | Acc={val_dense_m['accuracy']:.4f} | Rec={val_dense_m['recall']:.4f} | PR-AUC={val_dense_m['pr_auc']:.4f} | FPR={val_dense_m['fpr']:.4f}")
    print(f"  Sparse (live 1100)    | Acc={val_sparse_m['accuracy']:.4f} | Rec={val_sparse_m['recall']:.4f} | PR-AUC={val_sparse_m['pr_auc']:.4f} | FPR={val_sparse_m['fpr']:.4f}")

    model_path = ARTIFACT_DIR / "production_candidate.pkl"
    joblib.dump(prod_model, model_path)

    metadata = {
        "versions": get_version_metadata(),
        "selected_candidate": "xgboost_live_dropout_augmented",
        "feature_count": len(aligner.output_columns),
        "output_columns": aligner.output_columns,
        "validation_results": {
            "protocol_a_aligned_90d": res_a,
            "protocol_b_aligned_90d": res_b,
            "protocol_a_benchmark_228d": res_228d,
            "production_augmented_val_a_dense": val_dense_m,
            "production_augmented_val_a_sparse_1100": val_sparse_m,
        },
    }
    meta_path = Path("ml/artifacts/metadata.json")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved live-hardened production XGBoost to {model_path}")


if __name__ == "__main__":
    main()
