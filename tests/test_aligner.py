"""Tests verifying deterministic FeatureAligner output shape, ordering, and types."""

import unittest

import numpy as np

from shared.aligner import FeatureAligner


class TestFeatureAligner(unittest.TestCase):
    def setUp(self) -> None:
        self.aligner = FeatureAligner()

    def test_output_dimensions(self) -> None:
        # 86 atomic features + 4 modality mask bits = 90 columns
        self.assertEqual(len(self.aligner.output_columns), 90)
        vec, meta = self.aligner.transform_one({})
        self.assertEqual(vec.shape, (90,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertEqual(meta["modality_mask_bits"], "0000")

    def test_deterministic_repeated_transform(self) -> None:
        sample = {
            "text_features": {
                "subject": {"urgency_level": "High", "contains_threatening_language": True},
                "content": {"word_count": 120, "suspicious_keywords": ["verify", "urgent"]},
            }
        }
        v1, _ = self.aligner.transform_one(sample)
        v2, _ = self.aligner.transform_one(sample)
        np.testing.assert_array_equal(np.nan_to_num(v1, nan=-999.0), np.nan_to_num(v2, nan=-999.0))


if __name__ == "__main__":
    unittest.main()
