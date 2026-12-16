# PhishMMF AI Phishing Detector

End-to-end multimodal phishing detection system built on the **PhishMMF** dataset using a shared `FeatureAligner` contract, leakage-resistant evaluation, isotonic probability calibration, evidence-backed SHAP explanations, and an SSRF-protected FastAPI + Light/Dark Dashboard.

## Architecture
- **Shared Contract (`shared/`):** `feature_schema.json` (86 verified atomic features + 4-bit modality mask = 90d), `aligner.py`, `preprocessing.py`, `calibration.py`, `explanations.py`, and `version.py`.
- **Offline ML Pipeline (`ml/`):** Dataset audit, deduplication, Campaign-Grouped (Protocol A) & Domain-Disjoint (Protocol B) splits, 5-model comparison (Logistic Regression, Random Forest, XGBoost, LightGBM, PyTorch Tabular MLP), isotonic calibration, validation-tuned risk bands, modality ablation, and SHAP analysis.
- **Live Backend (`backend/`):** SSRF-protected URL/HTML fetcher (`security/ssrf.py`), deterministic Text/URL OSINT/HTML extractors (`extractors/`), calibrated prediction + SHAP service (`services/predictor.py`), SQLite history store (`db/history.py`), and FastAPI gateway (`app/main.py`).
- **Frontend (`frontend/index.html`):** Light/Dark dashboard displaying calibrated risk bands, modality coverage badges, SHAP drivers, coverage warnings, and analysis history.

## Validation Benchmark (Aligned 90d Features)
| Model | Val A Acc | Val A PR-AUC | Val A FPR | Val B Acc | Val B PR-AUC | Val B FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 94.92% | 0.9842 | 3.56% | 97.32% | 0.9938 | 4.89% |
| Random Forest | 97.34% | 0.9926 | 1.23% | 96.66% | 0.9974 | 1.25% |
| **XGBoost (Production)** | **97.82%** | **0.9923** | **0.98%** | **96.72%** | **0.9952** | **0.80%** |
| LightGBM | 97.89% | 0.9908 | 0.86% | 96.77% | 0.9947 | 0.80% |
| PyTorch Tabular MLP | 97.16% | 0.9886 | 1.11% | 95.86% | 0.9898 | 1.93% |

## Held-Out Test Performance (Calibrated XGBoost vs. PyTorch MLP)
| Model & Protocol | Samples | Accuracy | Precision | Recall | F1 | PR-AUC | FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost — Test A (Campaign-Grouped)** | 1,656 | 97.64% | 99.26% | 96.08% | 97.65% | 0.9887 | 0.74% |
| **XGBoost — Test B (Domain-Disjoint)** | 2,396 | 99.12% | 99.39% | 98.49% | 98.94% | 0.9973 | 0.43% |
| PyTorch MLP — Test A (Campaign-Grouped) | 1,656 | 97.58% | 99.51% | 95.72% | 97.58% | 0.9931 | 0.49% |
| PyTorch MLP — Test B (Domain-Disjoint) | 2,396 | 72.08% | 60.32% | 95.57% | 73.96% | 0.7531 | 44.58% |

- **Key Finding:** While the hardened PyTorch MLP matches XGBoost on unseen campaigns (Test A), XGBoost dominates under domain-disjoint covariate shift (Test B) due to native `NaN` routing and split invariance.
- **Calibration & Thresholds:** Isotonic Regression (`ECE: 0.01487 -> 0.00695`); Low (`< 0.25`) · Review (`0.25 - 0.78`) · High (`>= 0.78`) · Optimal F1 Threshold (`0.335`).

## Quick Start (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run Stage 1 ML pipeline (requires PhishMMF files in data/raw/)
python -m ml.02_prepare_splits
python -m ml.02_train_models
python -m ml.02b_train_mlp
python -m ml.04_calibration
python -m ml.05_shap_analysis
python -m ml.03_evaluate_models

# 2. Run all 17 automated tests
python -m unittest discover -s tests -v

# 3. Launch live API & Dashboard at http://127.0.0.1:8000
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Docker Deployment
```powershell
docker compose up --build
```
