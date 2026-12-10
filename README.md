<div align="center">
  <img src="./static/images/logo.svg" alt="FraudSense AI Banner" width="800" />

  <br />

  ![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![Flask](https://img.shields.io/badge/Flask-3.0+-000000?style=for-the-badge&logo=flask&logoColor=white)
  ![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
  ![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-148F2B?style=for-the-badge&logo=xgboost&logoColor=white)
  ![Machine Learning](https://img.shields.io/badge/Machine_Learning-FF4F8B?style=for-the-badge)
  ![License](https://img.shields.io/badge/License-MIT-blue?style=for-the-badge)
</div>

<br />

## Overview

**FraudSense AI** is an enterprise-grade Credit Card Fraud Detection and MLOps platform. It combines production-ready machine learning architecture, SHAP-based Explainable AI, and a modern SaaS dashboard for real-time transaction monitoring. Designed for senior AI/ML and fintech engineering interviews, it demonstrates best practices in:

- Leakage prevention: Scalers fit only on training data, SMOTE inside CV folds.
- Three-way stratified splits (70/15/15): Validation for threshold tuning, untouched test for final evaluation.
- Metric selection for imbalanced data: Precision-Recall AUC (PR-AUC), F2-score, specificity, Brier score.
- Validation-only threshold calibration: No test-set snooping.

---

## Features

- **Production MLOps Pipeline**: End-to-end Python pipeline with leakage-safe scaling, stratified CV, and model comparison via PR-AUC and F2.
- **Dual-Model Ensemble**: Predict with Logistic Regression, Random Forest, XGBoost, LightGBM, and CatBoost (optional).
- **SHAP Explainability**: Genuine feature attribution without fabricated PCA-to-frontend mappings.
- **Risk Level Classification**: Graduated risk scoring (LOW/MEDIUM/HIGH/CRITICAL) on 0–100 scale.
- **Database & Audit Trail**: SQLite (default) / PostgreSQL support for prediction logging via SQLAlchemy.
- **Monitoring**: Evidently AI data drift reports (graceful fallback when unavailable).
- **Containerized Deployment**: Docker & docker-compose for production-ready infrastructure.
- **RESTful API**: `/health`, `/ready`, `/model_status`, `/predict`, `/predict/batch`, `/explain`.
- **Professional UI**: Responsive dark-mode dashboard with preset transaction scenarios.
- **Comprehensive Tests**: Pytest suite covering preprocessing, model, evaluation, and inference modules.

---

## Machine Learning Pipeline

### Architecture

1. **Dataset Validation**: Contract validation (30 columns: Time, V1–V28, Amount, Class).
2. **Leakage-Safe Split**: Stratified 70/15/15 split into train/val/test.
3. **Scaler Fitting**: StandardScaler fitted on `X_train` only (`Time` and `Amount`). Transform applied to all splits.
4. **Resampling**: SMOTE applied **only** on `X_train` for cross-validation and training.
5. **Cross-Validation**: Stratified K-fold with SMOTE inside pipeline (imblearn Pipeline).
6. **Threshold Optimization**: F2-optimized threshold selected on **validation** data.
7. **Final Test**: Champion model evaluated **once** on untouched test set.

### Technology Stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3.11+, Flask 3.0, Joblib, JSON |
| ML Core | scikit-learn 1.4, XGBoost 2.0, LightGBM 4.0 (optional), CatBoost 1.2 (optional) |
| Explainability | SHAP 0.45+ |
| Data Drift | Evidently 0.4+ |
| Database | SQLAlchemy, SQLite/PostgreSQL |
| Monitoring | MLflow 2.12+ (optional) |
| Frontend | Vanilla JS (ES6), HTML5, CSS3 (Dark Theme) |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Dashboard UI |
| GET | `/health` | Liveness probe |
| GET | `/ready` | Readiness probe |
| GET | `/model_status` | Model/scaler/metadata status |
| POST | `/predict` | Single transaction prediction |
| POST | `/api/v1/predict` | REST v1 single prediction |
| POST | `/api/v1/predict/batch` | Batch prediction (array of transactions) |
| POST | `/api/v1/explain` | SHAP feature attribution |

---

## Quick Start (Docker)

```bash
docker compose up -d
# API available at http://localhost:5000
# MLflow UI (if enabled) at http://localhost:5001
```

---

## Local Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/DRohithSubrahmanyaSai/Credit_Card_Fraud_Detection_System.git
   cd Credit_Card_Fraud_Detection_System
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download dataset** (required for training):
   ```bash
   # Place creditcard.csv in the data/ directory
   # Source: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
   ```

5. **Run the training pipeline:**
   ```bash
   python main.py
   ```

6. **Start the Flask server:**
   ```bash
   python app.py
   ```

7. **Access the dashboard:**
   Open `http://127.0.0.1:5000` in your browser.

---

## Running Tests

```bash
pytest tests/ -v --tb=short
```

---

## Folder Structure

```
├── data/                     # Dataset directory (creditcard.csv not in Git)
│   └── README.md             # Dataset documentation
├── outputs/                  # Generated artifacts
│   ├── plots/                # EDA plots and confusion matrices
│   ├── models/               # Trained models, scalers, metadata
│   ├── reports/              # ML evaluation reports
│   └── fraud_detection.db    # SQLite audit log (created on first prediction)
├── src/                      # Machine learning core modules
│   ├── __init__.py
│   ├── data_loader.py        # CSV loading with contract validation
│   ├── eda.py                # Exploratory Data Analysis generator
│   ├── inference.py          # Production inference pipeline
│   ├── model.py              # Model trainers and CV utilities
│   ├── monitoring.py       # Evidently drift detection
│   ├── preprocessing.py      # Leakage-safe preprocessing
│   ├── tracking.py           # MLflow experiment logger
│   └── db.py                 # SQLAlchemy audit log
├── templates/                # Flask HTML templates
│   └── index.html
├── static/                   # CSS, JS, and images
│   ├── css/
│   ├── js/
│   └── images/
├── tests/                    # Pytest suite
│   ├── conftest.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   ├── test_evaluate.py
│   └── test_inference.py
├── app.py                    # Flask application entrypoint
├── main.py                   # End-to-end training pipeline
├── Dockerfile                # Production container
├── docker-compose.yml        # Multi-service orchestration
├── requirements.txt          # Python dependencies
└── README.md
```

---

## Docker Deployment

```bash
# Build and start services
docker compose up -d

# View logs
docker compose logs -f fraud-api

# Stop services
docker compose down
```

### Services

| Service | Port | Description |
|---------|------|-------------|
| fraud-api | 5000 | Flask inference API |
| mlflow | 5001 | Model tracking UI (optional) |

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `FLASK_ENV` | `production` | Flask environment |
| `PORT` | `5000` | API port |
| `DATABASE_URL` | `sqlite:///outputs/fraud_detection.db` | SQLAlchemy connection URL |
| `MLFLOW_TRACKING_URI` | (empty) | MLflow tracking endpoint |
| `MLFLOW_BACKEND_STORAGE_URI` | `sqlite:///mlflow.db` | MLflow backend |

---

## CI/CD

GitHub Actions pipeline is configured in `.github/workflows/ci.yml`.

- **Python linting**: flake8, black formatter
- **Test suite**: pytest with coverage reporting
- **Docker build**: Multi-stage production image

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- Dataset: [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by Ulissi Martins
- Inspired by production MLOps patterns from the MLOps community.