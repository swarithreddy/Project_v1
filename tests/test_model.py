"""Tests verifying the saved production candidate model integrates cleanly with FeatureAligner."""

import unittest
from pathlib import Path

import joblib
import numpy as np

from shared.aligner import FeatureAligner


class TestProductionModel(unittest.TestCase):
    def setUp(self) -> None:
        self.model_path = Path("ml/artifacts/model/production_candidate.pkl")
        self.assertTrue(self.model_path.exists(), "Run ml/02_train_models.py first")
        self.model = joblib.load(self.model_path)
        self.aligner = FeatureAligner()

    def test_predict_proba_on_partial_modalities(self) -> None:
        sample = {
            "text_features": {
                "subject": {"urgency_level": "High", "contains_threatening_language": True},
                "content": {"word_count": 85, "url_count": 2, "requests_otp_or_mfa": True},
            },
            "url_intelligence_features": {
                "basic": {"domain_length": 32, "dot_count": 4, "contains_hyphen": True},
            },
        }
        vec, _ = self.aligner.transform_one(sample)
        probs = self.model.predict_proba(vec.reshape(1, -1))
        self.assertEqual(probs.shape, (1, 2))
        self.assertTrue(0.0 <= float(probs[0, 1]) <= 1.0)
        self.assertAlmostEqual(float(np.sum(probs[0])), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
