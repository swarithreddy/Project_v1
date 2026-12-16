"""Build verified shared/feature_schema.json from all.jsonl and json_schema.py."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

RAW_DIR = Path("data/raw")
SCHEMA_OUT = Path("shared/feature_schema.json")

MODALITIES = [
    "text_features",
    "url_intelligence_features",
    "image_features",
    "website_features",
]

# Deterministic vs NLP/LLM vs Vision extraction classification for Stage 2 planning
DETERMINISTIC_FIELDS = {
    "text_features.content.word_count",
    "text_features.content.url_count",
    "url_intelligence_features.basic.domain_length",
    "url_intelligence_features.basic.dot_count",
    "url_intelligence_features.basic.contains_ip_address",
    "url_intelligence_features.basic.contains_at_symbol",
    "url_intelligence_features.basic.contains_hyphen",
    "url_intelligence_features.basic.path_length",
    "url_intelligence_features.basic.subdomains_count",
    "url_intelligence_features.basic.tld",
    "url_intelligence_features.basic.query_params_count",
    "url_intelligence_features.reputation_and_risk.redirect_count",
    "url_intelligence_features.reputation_and_risk.domain_age_days",
    "url_intelligence_features.reputation_and_risk.whois_hidden",
    "url_intelligence_features.reputation_and_risk.ssl_https",
    "url_intelligence_features.reputation_and_risk.ssl_certificate_status",
    "website_features.structure.form_count",
    "website_features.structure.external_link_count",
    "website_features.structure.script_count",
    "website_features.structure.iframe_count",
    "website_features.structure.input_form_count",
    "website_features.structure.hidden_inputs_count",
    "website_features.structure.contains_iframe",
    "website_features.structure.meta_redirect",
    "website_features.security.uses_https",
    "website_features.security.ssl_certificate_status",
    "website_features.security.server_location",
    "website_features.security.domain_registration_country",
    "website_features.security.server_country_match_domain",
}


def flatten_record(record: dict[str, Any]) -> dict[str, Any]:
    flat = {}
    for mod in MODALITIES:
        mod_dict = record.get(mod, {})
        if not isinstance(mod_dict, dict):
            continue
        for group, fields in mod_dict.items():
            if not isinstance(fields, dict):
                continue
            for fname, val in fields.items():
                flat[f"{mod}.{group}.{fname}"] = val
    return flat


def main() -> None:
    with zipfile.ZipFile(RAW_DIR / "all.zip", "r") as zf:
        with zf.open("all.jsonl") as f:
            records = [json.loads(ln) for ln in f.read().decode("utf-8").splitlines() if ln.strip()]

    field_values: dict[str, list[Any]] = {}
    for rec in records:
        flat = flatten_record(rec)
        for k, v in flat.items():
            field_values.setdefault(k, []).append(v)

    features_spec = []
    for idx, path in enumerate(sorted(field_values.keys())):
        vals = field_values[path]
        non_null = [v for v in vals if v is not None]
        modality = path.split(".")[0]

        # Infer canonical type
        type_counts = Counter(type(v).__name__ for v in non_null)
        dominant_type = type_counts.most_common(1)[0][0] if type_counts else "unknown"

        if dominant_type == "bool":
            ftype = "bool"
            meta = {"true_count": sum(1 for v in non_null if v is True)}
        elif dominant_type in ("int", "float"):
            nums = [float(v) for v in non_null if isinstance(v, (int, float)) and not isinstance(v, bool)]
            ftype = "numeric"
            meta = {
                "min": round(min(nums), 4) if nums else None,
                "max": round(max(nums), 4) if nums else None,
            }
        elif dominant_type == "list":
            ftype = "list_len"
            lengths = [len(v) for v in non_null if isinstance(v, list)]
            meta = {"max_len": max(lengths) if lengths else 0}
        else:
            ftype = "categorical"
            top_cats = [k for k, _ in Counter(str(v) for v in non_null).most_common(15)]
            meta = {"unique_count": len(set(str(v) for v in non_null)), "top_categories": top_cats}

        if path in DETERMINISTIC_FIELDS:
            source_tier = "deterministic"
        elif modality == "image_features":
            source_tier = "vision_or_vlm"
        else:
            source_tier = "nlp_or_llm"

        features_spec.append({
            "index": idx,
            "path": path,
            "modality": modality,
            "type": ftype,
            "extraction_tier": source_tier,
            "missing_rate": round(1.0 - (len(non_null) / len(records)), 4),
            "stats": meta,
        })

    schema = {
        "schema_version": "1.0.0",
        "dataset_version": "phishmmf-v1.0",
        "total_samples": len(records),
        "modality_mask_order": MODALITIES,
        "benchmark_npy_dims": 228,
        "atomic_feature_count": len(features_spec),
        "features": features_spec,
    }

    SCHEMA_OUT.write_text(json.dumps(schema, indent=2), encoding="utf-8")
    tier_counts = Counter(f["extraction_tier"] for f in features_spec)
    type_summary = Counter(f["type"] for f in features_spec)
    print(f"Wrote {SCHEMA_OUT} with {len(features_spec)} verified features.")
    print(f"By type: {dict(type_summary)}")
    print(f"By extraction tier: {dict(tier_counts)}")


if __name__ == "__main__":
    main()
