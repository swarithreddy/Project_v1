"""Central version registry attached to every training artifact and live prediction."""

VERSIONS = {
    "dataset_version": "phishmmf-v1.0",
    "feature_schema_version": "1.0.0",
    "extractor_version": "0.0.0-not-implemented",
    "model_version": "0.0.0-untrained",
    "calibrator_version": "0.0.0-uncalibrated",
}


def get_version_metadata() -> dict[str, str]:
    return dict(VERSIONS)
