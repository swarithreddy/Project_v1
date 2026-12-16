"""Tests verifying three-tier missingness: modality mask, feature NaN, and extraction errors."""

import unittest

import numpy as np

from shared.aligner import FeatureAligner


class TestMissingModalities(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = FeatureAligner()

    def test_partial_url_modality_preserves_lexical_features(self) -> None:
        # URL string parsed, but DNS/WHOIS failed -> URL modality is still available (1)
        record = {
            "text_features": {"content": {"word_count": 50}},
            "url_intelligence_features": {
                "basic": {"domain_length": 24, "dot_count": 3},
                "reputation_and_risk": {"domain_age_days": None},
            },
            "image_features": {},
            "website_features": {},
        }
        errors = {"whois": "RDAP lookup timeout"}
        vec, meta = self.aligner.transform_one(record, extraction_errors=errors)

        self.assertEqual(meta["modality_mask_bits"], "1100")
        self.assertEqual(meta["extraction_errors"], errors)

        # Verify domain_length is preserved while domain_age_days remains NaN (not 0)
        idx_len = self.aligner.output_columns.index("url_intelligence_features.basic.domain_length")
        idx_age = self.aligner.output_columns.index("url_intelligence_features.reputation_and_risk.domain_age_days")
        self.assertEqual(vec[idx_len], 24.0)
        self.assertTrue(np.isnan(vec[idx_age]))


if __name__ == "__main__":
    unittest.main()
