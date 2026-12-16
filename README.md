# PhishMMF AI Phishing Detector

End-to-end multimodal phishing detection system built on the **PhishMMF** dataset using a shared `FeatureAligner` contract, leakage-resistant evaluation, isotonic probability calibration, evidence-backed SHAP explanations, and an SSRF-protected FastAPI + Light/Dark Dashboard.

## Architecture
- **Shared Contract (`shared/`):** `feature_schema.json` (86 verified atomic features + 4-bit modality mask = 90d), `aligner.py`, `preprocessing.py`, `calibration.py`, `explanations.py`, and `version.py`.
- **Offline ML Pipeline (`ml/`):** Dataset audit, deduplication, Campaign-Grouped (Protocol A) & Domain-Disjoint (Protocol B) splits, baseline vs. XGBoost/LightGBM comparison, isotonic calibration, validation-tuned risk bands, modality ablation, and SHAP analysis.
- **Live Backend (`backend/`):** SSRF-protected URL/HTML fetcher (`security/ssrf.py`), deterministic Text/URL OSINT/HTML extractors (`extractors/`), calibrated prediction + SHAP service (`services/predictor.py`), SQLite history store (`db/history.py`), and FastAPI gateway (`app/main.py`).
- **Frontend (`frontend/index.html`):** Light/Dark dashboard displaying calibrated risk bands, modality coverage badges, SHAP drivers, coverage warnings, and analysis history.

## Held-Out Test Performance (Calibrated XGBoost)
| Protocol | Samples | Accuracy | Precision | Recall | F1 | PR-AUC | FPR | Brier |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Test A (Campaign-Grouped)** | 1,656 | 97.64% | 99.26% | 96.08% | 97.65% | 0.9887 | 0.74% | 0.02171 |
| **Test B (Domain-Disjoint)** | 2,396 | 99.12% | 99.39% | 98.49% | 98.94% | 0.9973 | 0.43% | 0.00832 |

**Validation-Tuned Risk Bands:** Low (`< 0.25`) · Review (`0.25 - 0.78`) · High (`>= 0.78`) · Optimal F1 Threshold (`0.335`).

## Quick Start (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run Stage 1 ML pipeline (requires PhishMMF files in data/raw/)
python -m ml.02_prepare_splits
python -m ml.02_train_models
python -m ml.04_calibration
python -m ml.05_shap_analysis
python -m ml.03_evaluate_models

# 2. Run all 16 automated tests
python -m unittest discover -s tests -v

# 3. Launch live API & Dashboard at http://127.0.0.1:8000
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Docker Deployment
```powershell
docker compose up --build
```
