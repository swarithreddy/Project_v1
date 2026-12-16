"""Central version registry attached to every training artifact and live prediction."""

VERSIONS = {
    "dataset_version": "phishmmf-v1.0",
    "feature_schema_version": "1.0.0",
    "extractor_version": "1.1.0-multimodal-playwright",
    "model_version": "1.0.0-baseline",
    "calibrator_version": "1.0.0",
}


def get_version_metadata() -> dict[str, str]:
    return dict(VERSIONS)
