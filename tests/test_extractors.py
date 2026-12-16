"""Integration tests verifying deterministic extractors align with FeatureAligner and the calibrated model."""

import unittest
from pathlib import Path

import joblib
import numpy as np

from backend.extractors.html import parse_html_features
from backend.extractors.text import extract_text_features
from backend.extractors.url_osint import extract_url_osint_features
from shared.aligner import FeatureAligner


class TestDeterministicExtractors(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = FeatureAligner()
        self.model = joblib.load(Path("ml/artifacts/model/production_candidate.pkl"))
        self.calibrator = joblib.load(Path("ml/artifacts/calibrator/calibrator.pkl"))

    def test_end_to_end_extraction_alignment_and_inference(self) -> None:
        subject = "URGENT: Your account has been suspended - Action Required"
        body = (
            "Dear customer, click here immediately to verify your account and enter your OTP code: "
            "http://secure-paypal-verify-login.example-test.xyz/auth?redirect=login&token=123"
        )
        sender = "security-alert@paypa1-support-2026.xyz"

        text_feats, urls = extract_text_features(subject=subject, body=body, sender=sender)
        self.assertEqual(len(urls), 1)
        self.assertEqual(text_feats["content"]["language"], "English")
        self.assertTrue(text_feats["content"]["requests_otp_or_mfa"])

        url_feats, url_errs = extract_url_osint_features(urls[0], enable_network_osint=False)
        self.assertEqual(url_errs, {})
        self.assertTrue(url_feats["basic"]["contains_hyphen"])
        self.assertTrue(url_feats["basic"]["has_suspicious_query_params"])

        sample_html = (
            "<html><head><title>Login</title></head>"
            "<body><form><input type='hidden' name='csrf' value='1'/><input type='password'/></form>"
            "<a href='http://evil.example/steal'>Continue</a></body></html>"
        )
        web_feats = parse_html_features(sample_html, urls[0], uses_https=False)
        self.assertEqual(web_feats["structure"]["form_count"], 1)
        self.assertEqual(web_feats["structure"]["hidden_inputs_count"], 1)

        record = {
            "text_features": text_feats,
            "url_intelligence_features": url_feats,
            "image_features": {},
            "website_features": web_feats,
        }
        vec, meta = self.aligner.transform_one(record)
        self.assertEqual(vec.shape, (90,))
        self.assertEqual(meta["modality_mask_bits"], "1101")

        raw_p = float(self.model.predict_proba(vec.reshape(1, -1))[0, 1])
        cal_p = float(self.calibrator.predict_proba(np.array([raw_p]))[0])
        self.assertTrue(0.0 <= cal_p <= 1.0)


if __name__ == "__main__":
    unittest.main()
