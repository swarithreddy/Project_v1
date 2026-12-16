"""
Shared FeatureAligner (Stage 1 Training & Stage 2 Live Inference).
Converts PhishMMF nested modality dicts into deterministic float32 vectors
plus an explicit 4-bit modality availability mask.
Preserves NaN for missing individual features (never silently coerces to 0).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SCHEMA_PATH = Path("shared/feature_schema.json")
MISSING_CAT = "__MISSING__"
OTHER_CAT = "__OTHER__"


class FeatureAligner:
    def __init__(self, schema_path: Path | str = DEFAULT_SCHEMA_PATH) -> None:
        self.schema_path = Path(schema_path)
        self.schema = json.loads(self.schema_path.read_text(encoding="utf-8"))
        self.schema_version: str = self.schema["schema_version"]
        self.modalities: list[str] = self.schema["modality_mask_order"]
        self.features: list[dict[str, Any]] = self.schema["features"]

        # Deterministic categorical vocabularies from schema top_categories
        self.cat_maps: dict[str, dict[str, int]] = {}
        self.feature_names: list[str] = []

        for feat in self.features:
            path = feat["path"]
            self.feature_names.append(path)
            if feat["type"] == "categorical":
                top_cats = feat["stats"].get("top_categories", [])
                vocab = {MISSING_CAT: 0, OTHER_CAT: 1}
                for idx, cat in enumerate(top_cats, start=2):
                    if cat not in vocab:
                        vocab[cat] = idx
                self.cat_maps[path] = vocab

        # Append explicit 4-bit modality availability mask columns
        self.mask_names = [f"mask.{m}" for m in self.modalities]
        self.output_columns: list[str] = self.feature_names + self.mask_names

    @staticmethod
    def _flatten(record: dict[str, Any], modalities: list[str]) -> dict[str, Any]:
        flat: dict[str, Any] = {}
        for mod in modalities:
            mod_dict = record.get(mod)
            if not isinstance(mod_dict, dict):
                continue
            for group, fields in mod_dict.items():
                if not isinstance(fields, dict):
                    continue
                for fname, val in fields.items():
                    flat[f"{mod}.{group}.{fname}"] = val
        return flat

    def _compute_modality_mask(self, record: dict[str, Any]) -> list[float]:
        mask = []
        for mod in self.modalities:
            mod_dict = record.get(mod)
            has_data = isinstance(mod_dict, dict) and any(
                isinstance(g, dict) and any(v is not None for v in g.values())
                for g in mod_dict.values()
            )
            mask.append(1.0 if has_data else 0.0)
        return mask

    def transform_one(
        self,
        record: dict[str, Any],
        extraction_errors: dict[str, str] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Transform one nested record into (1D float32 vector, alignment metadata)."""
        flat = self._flatten(record, self.modalities)
        mask = self._compute_modality_mask(record)

        values: list[float] = []
        present_feature_count = 0

        for feat in self.features:
            path = feat["path"]
            ftype = feat["type"]
            raw_val = flat.get(path, None)

            if raw_val is None:
                if ftype == "categorical":
                    values.append(float(self.cat_maps[path][MISSING_CAT]))
                else:
                    values.append(np.nan)
                continue

            present_feature_count += 1

            if ftype == "bool":
                if isinstance(raw_val, bool):
                    values.append(1.0 if raw_val else 0.0)
                elif str(raw_val).lower() in ("true", "1", "yes"):
                    values.append(1.0)
                elif str(raw_val).lower() in ("false", "0", "no"):
                    values.append(0.0)
                else:
                    values.append(np.nan)
            elif ftype == "numeric":
                try:
                    values.append(float(raw_val))
                except (TypeError, ValueError):
                    values.append(np.nan)
            elif ftype == "list_len":
                if isinstance(raw_val, list):
                    values.append(float(len(raw_val)))
                else:
                    values.append(np.nan)
            elif ftype == "categorical":
                vocab = self.cat_maps[path]
                key = str(raw_val)
                values.append(float(vocab.get(key, vocab[OTHER_CAT])))
            else:
                values.append(np.nan)

        vector = np.array(values + mask, dtype=np.float32)
        meta = {
            "schema_version": self.schema_version,
            "modality_mask": {m: int(bit) for m, bit in zip(self.modalities, mask)},
            "modality_mask_bits": "".join(str(int(bit)) for bit in mask),
            "present_features": present_feature_count,
            "total_features": len(self.features),
            "extraction_errors": extraction_errors or {},
        }
        return vector, meta

    def transform_batch(self, records: list[dict[str, Any]]) -> np.ndarray:
        """Transform a list of nested records into a 2D float32 matrix (N, 90)."""
        n = len(records)
        out = np.empty((n, len(self.output_columns)), dtype=np.float32)
        for i, rec in enumerate(records):
            vec, _ = self.transform_one(rec)
            out[i] = vec
        return out
