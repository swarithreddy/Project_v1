# PhishMMF AI Phishing Detector

End-to-end multimodal phishing detection system built on the **PhishMMF** dataset using a shared `FeatureAligner` contract, leakage-resistant evaluation, live-feature-dropout augmentation, isotonic probability calibration, evidence-backed SHAP explanations, and an SSRF-protected FastAPI + Light/Dark Dashboard.

## Architecture
- **Shared Contract (`shared/`):** `feature_schema.json` (86 verified atomic features + 4-bit modality mask = 90d), `aligner.py`, `preprocessing.py`, `calibration.py`, `explanations.py`, and `version.py`.
- **Offline ML Pipeline (`ml/`):** Dataset audit, deduplication, canonical label normalization (`1 = phishing, 0 = legitimate`), Campaign-Grouped (Protocol A) & Domain-Disjoint (Protocol B) splits, 5-model benchmark (LogReg, RF, XGBoost, LightGBM, PyTorch Tabular MLP), live-feature-dropout training, isotonic calibration, modality ablation, and SHAP analysis.
- **Live Backend (`backend/`):** SSRF-protected URL/HTML/Playwright fetchers (`security/ssrf.py`), deterministic Text, URL OSINT, HTML DOM, and Playwright Visual extractors (`extractors/`), calibrated prediction + SHAP service (`services/predictor.py`), SQLite history store (`db/history.py`), and FastAPI gateway (`app/main.py`).
- **Frontend (`frontend/index.html`):** Light/Dark dashboard displaying calibrated risk bands, 4-modality coverage badges, SHAP drivers, coverage warnings, and analysis history.

## Validation Benchmark (Aligned 90d Features, Normalized Labels)
| Model | Val A Acc | Val A Rec | Val A PR-AUC | Val A FPR | Val B Acc | Val B PR-AUC | Val B FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 94.92% | 96.44% | 0.9577 | 6.54% | 97.32% | 0.9954 | 0.91% |
| Random Forest | 97.28% | 98.89% | 0.9858 | 4.28% | 96.77% | 0.9963 | 5.00% |
| **XGBoost (Baseline)** | **97.82%** | **99.02%** | **0.9856** | **3.33%** | **96.72%** | **0.9926** | **5.27%** |
| LightGBM | 97.89% | 99.14% | 0.9835 | 3.33% | 96.77% | 0.9900 | 5.18% |
| PyTorch Tabular MLP | 97.16% | 99.14% | 0.9849 | 4.76% | 95.91% | 0.9871 | 5.45% |
| **XGBoost (Live-Dropout Production)** | **97.95%** | **99.26%** | **0.9870** | **3.33%** | — | — | — |

- **Live Sparse Validation (`1100` Text + URL only):** `97.46%` Acc · `98.28%` Recall · `0.9861` PR-AUC · `3.33%` FPR.

## Held-Out Test Performance (Calibrated Live-Dropout XGBoost vs. PyTorch MLP)
| Model & Protocol | Samples | Accuracy | Precision | Recall | F1 | PR-AUC | FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost — Test A (Campaign-Grouped)** | 1,656 | 97.64% | 95.75% | 99.63% | 97.65% | 0.9863 | 4.28% |
| **XGBoost — Test B (Domain-Disjoint)** | 2,396 | 99.00% | 98.52% | 99.79% | 99.15% | 0.9987 | 2.11% |
| PyTorch MLP — Test A (Campaign-Grouped) | 1,656 | 97.64% | 95.75% | 99.63% | 97.65% | 0.9845 | 4.28% |
| PyTorch MLP — Test B (Domain-Disjoint) | 2,396 | 62.98% | 93.42% | 39.51% | 55.54% | 0.8250 | 3.92% |

- **Calibration & Thresholds:** Isotonic Regression (`ECE: 0.01543 -> 0.00314`, `Brier: 0.01887`); Low (`< 0.19`) · Review (`0.19 - 0.75`) · High (`>= 0.75`) · Optimal F1 Threshold (`0.24`).
- **Key Finding:** Training with live-feature-dropout views prevents sparse-serving skew (`url_only` F1 `0.7842 -> 0.9213`) while keeping held-out false negatives at 3 on both Test A and Test B.

## Quick Start (Local)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
playwright install chromium

# 1. Run ML pipeline (requires PhishMMF files in data/raw/)
python -m ml.02_prepare_splits
python -m ml.02_train_models
python -m ml.02b_train_mlp
python -m ml.04_calibration
python -m ml.05_shap_analysis
python -m ml.03_evaluate_models

# 2. Run all 20 automated tests
python -m unittest discover -s tests -v

# 3. Launch live API & Dashboard at http://127.0.0.1:8000
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

## Docker Deployment
```powershell
docker compose up --build
```
