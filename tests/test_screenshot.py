"""Tests verifying Playwright visual feature mapping, SSRF blocking, and 4-modality (1111) alignment."""

import unittest
from pathlib import Path

import joblib
import numpy as np

from backend.extractors.html import parse_html_features
from backend.extractors.screenshot import (
    build_image_features_from_dom_snapshot,
    capture_and_extract_visual_features,
)
from backend.extractors.text import extract_text_features
from backend.extractors.url_osint import extract_url_osint_features
from shared.aligner import FeatureAligner


class TestScreenshotExtractor(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = FeatureAligner()
        self.model = joblib.load(Path("ml/artifacts/model/production_candidate.pkl"))
        self.calibrator = joblib.load(Path("ml/artifacts/calibrator/calibrator.pkl"))

    def test_ssrf_blocks_loopback_and_metadata_in_visual_capture(self) -> None:
        for bad_url in ["http://127.0.0.1/admin", "http://169.254.169.254/latest/meta-data/"]:
            feats, errs = capture_and_extract_visual_features(bad_url)
            self.assertEqual(feats, {})
            self.assertIn("screenshot_ssrf", errs)

    def test_full_four_modality_1111_alignment_and_inference(self) -> None:
        text_feats, urls = extract_text_features(
            subject="URGENT: Verify your account now",
            sender="alert@paypa1-verify.xyz",
            body="Click here to verify: http://secure-login.example-test.xyz/auth",
        )
        url_feats, _ = extract_url_osint_features(urls[0], enable_network_osint=False)
        web_feats = parse_html_features(
            "<html><head><title>Sign In</title></head><body><form><input type='password'/></form></body></html>",
            urls[0],
            uses_https=False,
        )
        img_feats = build_image_features_from_dom_snapshot(
            {
                "visible_forms": 1,
                "password_inputs": 1,
                "card_inputs": 1,
                "suspicious_links": 3,
                "popup_overlays": 1,
                "total_elements": 120,
                "visible_text": "Urgent: Sign in to verify your account and update payment credit card CVV.",
            }
        )

        self.assertTrue(img_feats["layout"]["contains_login_form"])
        self.assertTrue(img_feats["layout"]["contains_bank_card_input"])
        self.assertTrue(img_feats["visual_similarity"]["suspicious_ui_layout"])

        record = {
            "text_features": text_feats,
            "url_intelligence_features": url_feats,
            "image_features": img_feats,
            "website_features": web_feats,
        }
        vec, meta = self.aligner.transform_one(record)
        self.assertEqual(vec.shape, (90,))
        self.assertEqual(meta["modality_mask_bits"], "1111")

        raw_p = float(self.model.predict_proba(vec.reshape(1, -1))[0, 1])
        cal_p = float(self.calibrator.predict_proba(np.array([raw_p]))[0])
        self.assertTrue(0.0 <= cal_p <= 1.0)


if __name__ == "__main__":
    unittest.main()
