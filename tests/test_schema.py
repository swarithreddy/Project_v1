"""Automated tests verifying the PhishMMF feature schema contract."""

import json
import unittest
from pathlib import Path

from shared.version import VERSIONS


class TestFeatureSchema(unittest.TestCase):
    def setUp(self) -> None:
        self.schema_path = Path("shared/feature_schema.json")
        self.assertTrue(self.schema_path.exists(), "shared/feature_schema.json must exist")
        self.schema = json.loads(self.schema_path.read_text(encoding="utf-8"))

    def test_version_alignment(self) -> None:
        self.assertEqual(self.schema["schema_version"], VERSIONS["feature_schema_version"])
        self.assertEqual(self.schema["dataset_version"], VERSIONS["dataset_version"])

    def test_modality_mask_contract(self) -> None:
        expected = [
            "text_features",
            "url_intelligence_features",
            "image_features",
            "website_features",
        ]
        self.assertEqual(self.schema["modality_mask_order"], expected)

    def test_feature_uniqueness_and_count(self) -> None:
        features = self.schema["features"]
        self.assertEqual(len(features), self.schema["atomic_feature_count"])
        self.assertGreaterEqual(len(features), 85)
        paths = [f["path"] for f in features]
        self.assertEqual(len(paths), len(set(paths)), "Duplicate feature paths found")


if __name__ == "__main__":
    unittest.main()
