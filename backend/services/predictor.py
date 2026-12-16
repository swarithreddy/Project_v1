"""Core prediction orchestrator combining deterministic extractors, Playwright visual capture, FeatureAligner, XGBoost, and SHAP."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap

from backend.extractors.html import fetch_and_extract_html
from backend.extractors.screenshot import capture_and_extract_visual_features
from backend.extractors.text import extract_text_features
from backend.extractors.url_osint import extract_url_osint_features
from shared.aligner import FeatureAligner
from shared.explanations import format_evidence_explanations
from shared.version import get_version_metadata

MODEL_PATH = Path("ml/artifacts/model/production_candidate.pkl")
CAL_PATH = Path("ml/artifacts/calibrator/calibrator.pkl")
CAL_REPORT = Path("ml/artifacts/calibration_report.json")


def _extract_positive_shap_row(raw_shap: Any) -> np.ndarray:
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[-1])
    else:
        arr = np.asarray(raw_shap)
        if arr.ndim == 3:
            arr = arr[:, :, -1]
    return arr[0] if arr.ndim == 2 else arr


class PhishingPredictor:
    def __init__(self) -> None:
        self.aligner = FeatureAligner()
        self.cat_paths = set(self.aligner.cat_maps.keys())
        self.model = joblib.load(MODEL_PATH)
        self.calibrator = joblib.load(CAL_PATH)
        self.explainer = shap.TreeExplainer(self.model)

        cal_meta = json.loads(CAL_REPORT.read_text(encoding="utf-8"))
        self.threshold: float = float(cal_meta["thresholds"]["optimal_f1_threshold"])
        self.risk_bands: dict[str, float] = cal_meta["thresholds"]["risk_bands"]

    def _classify_band(self, prob: float) -> tuple[str, str]:
        if prob < self.risk_bands["low_risk_max"]:
            risk_band = "low"
        elif prob >= self.risk_bands["high_risk_min"]:
            risk_band = "high"
        else:
            risk_band = "review"
        classification = "phishing" if prob >= self.threshold else "legitimate"
        return classification, risk_band

    @staticmethod
    def _assess_confidence(mask: dict[str, int], prob: float, errors: dict[str, str], risk_bands: dict[str, float]) -> dict[str, Any]:
        active_count = sum(mask.values())
        notes: list[str] = []
        if mask.get("text_features", 0) == 0 and mask.get("url_intelligence_features", 0) == 1:
            notes.append("URL-only analysis has higher false-positive rate; include email text for stronger confidence.")
        if active_count <= 1:
            tier = "low"
            notes.append("Only one modality available.")
        elif active_count == 2:
            tier = "moderate"
        else:
            tier = "high"

        if errors:
            notes.append(f"{len(errors)} extraction step(s) failed or were blocked.")
        if risk_bands["low_risk_max"] <= prob < risk_bands["high_risk_min"]:
            notes.append("Probability falls in the review uncertainty band.")

        return {"confidence_tier": tier, "active_modalities": active_count, "notes": notes}

    def analyze(
        self,
        subject: str = "",
        body: str = "",
        sender: str = "",
        url: str = "",
        enable_network: bool = True,
        enable_visual: bool = False,
    ) -> dict[str, Any]:
        extraction_errors: dict[str, str] = {}

        # 1. Text extraction
        text_feats, body_urls = extract_text_features(subject=subject, body=body, sender=sender)

        # Resolve target URL (explicit URL takes priority over first URL found in body)
        target_url = url.strip() if url and url.strip() else (body_urls[0] if body_urls else "")

        # 2. URL lexical + optional OSINT extraction
        url_feats: dict[str, Any] = {}
        if target_url:
            url_feats, url_errs = extract_url_osint_features(target_url, enable_network_osint=enable_network)
            extraction_errors.update(url_errs)

        # 3. Optional SSRF-protected HTML extraction
        web_feats: dict[str, Any] = {}
        if target_url and enable_network:
            web_feats, redirect_count, html_errs = fetch_and_extract_html(target_url)
            extraction_errors.update(html_errs)
            if redirect_count is not None and url_feats:
                url_feats.setdefault("reputation_and_risk", {})["redirect_count"] = redirect_count

        # 4. Optional SSRF-protected Playwright visual/layout extraction (4th modality)
        image_feats: dict[str, Any] = {}
        if target_url and enable_visual:
            image_feats, vis_errs = capture_and_extract_visual_features(target_url)
            extraction_errors.update(vis_errs)

        record = {
            "text_features": text_feats,
            "url_intelligence_features": url_feats,
            "image_features": image_feats,
            "website_features": web_feats,
        }

        # 5. Shared Feature Alignment
        vec, align_meta = self.aligner.transform_one(record, extraction_errors=extraction_errors)

        # Fallback: never guess when zero modalities were extracted
        if align_meta["modality_mask_bits"] == "0000":
            return {
                "classification": "insufficient_evidence",
                "risk_band": "insufficient_evidence",
                "calibrated_probability": None,
                "raw_probability": None,
                "threshold": self.threshold,
                "confidence": {
                    "confidence_tier": "none",
                    "active_modalities": 0,
                    "notes": ["No valid email text or URL could be extracted."],
                },
                "coverage": align_meta,
                "explanations": [],
                "target_url": target_url or None,
                "versions": get_version_metadata(),
            }

        # 6. Calibrated ML Inference + Evidence-Backed SHAP
        raw_prob = float(self.model.predict_proba(vec.reshape(1, -1))[0, 1])
        cal_prob = float(self.calibrator.predict_proba(np.array([raw_prob]))[0])
        classification, risk_band = self._classify_band(cal_prob)

        shap_row = _extract_positive_shap_row(self.explainer.shap_values(vec.reshape(1, -1)))
        explanations = format_evidence_explanations(
            vec, shap_row, self.aligner.output_columns, self.cat_paths, top_k=5
        )

        return {
            "classification": classification,
            "risk_band": risk_band,
            "calibrated_probability": round(cal_prob, 4),
            "raw_probability": round(raw_prob, 4),
            "threshold": self.threshold,
            "risk_bands_config": self.risk_bands,
            "confidence": self._assess_confidence(align_meta["modality_mask"], cal_prob, extraction_errors, self.risk_bands),
            "coverage": align_meta,
            "explanations": explanations,
            "target_url": target_url or None,
            "versions": get_version_metadata(),
        }

