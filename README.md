# 🤖 AI Workforce Risk Analyzer

A machine learning system that predicts AI automation impact on jobs and provides reskilling recommendations.

## 📋 Table of Contents
- [Overview](#-overview)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [API Documentation](#-api-documentation)
- [Model Training](#-model-training)

## 🌍 Overview

The **AI Workforce Risk Analyzer** predicts how susceptible jobs are to AI automation by analyzing job descriptions, skills, education, and industry trends. The system classifies jobs into **Low**, **Moderate**, or **High** AI impact categories.

### Key Features
- **AI Impact Prediction** using ensemble machine learning
- **Skill Gap Analysis** and reskilling recommendations
"""
# AI Workforce Risk Analyzer

A full-stack project that predicts AI automation impact on jobs and provides tools for analysis and reskilling recommendations.

## Table of contents
- [Overview](#overview)
- [Project structure](#project-structure)
- [Quick start (Windows / PowerShell)](#quick-start-windows--powershell)
- [Frontend (development)](#frontend-development)
- [Backend (development)](#backend-development)
- [Training models / scripts](#training-models--scripts)
- [Data & models](#data--models)
- [API examples](#api-examples)
- [Contributing](#contributing)
- [License](#license)

## Overview

This repository contains an end-to-end pipeline for analyzing how jobs may be impacted by AI. It includes:
- A React + Vite dashboard (`ai-impact-dashboard/`) for visualization.
- A Python backend (API) in `backend/` to serve predictions and run training utilities.
- Data processing, feature engineering, and model training scripts in `scripts/`.
- Processed datasets in `data/processed/` and trained model artifacts in `models/`.

The system trains several classifiers (Random Forest, HistGradientBoosting, XGBoost, LightGBM) and ensemble variants using job titles, skills, education, and embedding-based features.

## Project structure (high level)

```
ML - Project/
├── ai-impact-dashboard/       # React frontend (Vite)
├── backend/                   # Python backend and backend training utilities
│   └── app.py
├── data/
│   ├── raw/                   # Raw source datasets
│   └── processed/             # Cleaned datasets, features, embeddings
├── models/                    # Saved model artifacts (.joblib, .npy)
├── scripts/                   # ETL, feature engineering, training scripts
└── README.md
```

## Quick start (Windows / PowerShell)

1. Open PowerShell and change to the repo root:

```powershell
cd "C:\ML - Project"
```

2. Create and activate a virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install Python dependencies. If a `requirements.txt` exists use it; otherwise install the common packages used in this repo:

```powershell
# If requirements.txt is present
pip install -r requirements.txt

# Otherwise (install core packages used by scripts)
pip install fastapi uvicorn scikit-learn pandas numpy joblib matplotlib seaborn xgboost lightgbm sentence-transformers
```

4. Start the backend server (development):

```powershell
# run with uvicorn
uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

5. Run the frontend (separate terminal):

```powershell
cd "C:\ML - Project\ai-impact-dashboard"
# set the backend url for Vite dev server (PowerShell)
$env:VITE_API_URL = "http://127.0.0.1:8000"

npm install
npm run dev
```

Frontend dev server default: http://localhost:5173
Backend API docs (FastAPI): http://127.0.0.1:8000/docs

## Frontend (development)
- Code lives in `ai-impact-dashboard/src/`.
- `api.js` illustrates how the frontend communicates with the backend.
- Start with `npm install` then `npm run dev`.

## Backend (development)
- Main API file: `backend/app.py`.
- The backend serves model predictions and any data endpoints used by the dashboard.
- Start with the `uvicorn` command above.

## Training models / scripts
Training and data-prep scripts are under `scripts/`. Key scripts:
- `scripts/build_embeddings_features.py` — create embedding-based features and save to `data/processed/embeddings_features/`.
- `scripts/train_models_embeddings.py` — trains RandomForest, HistGradientBoosting, XGBoost, LightGBM and an ensemble; saves models to `models/`.
- `scripts/train_models_with_titles.py` — trains models using title-aware features.
- `backend/train_weighted_embeddings.py` — CV-based training using embeddings and candidate models (LogisticRegression, LinearSVC, LightGBM).
- `scripts/update_data.py` — utility to correct skill lists for selected job titles and write an updated CSV to `data/processed/updated_whole_dataset.csv`.

Run training scripts from the project root (virtualenv active):

```powershell
& ".\.venv\Scripts\python.exe" "c:/ML - Project/scripts/train_models_embeddings.py"
```

(Or simply: `python scripts/train_models_embeddings.py` if `.venv` is active.)

## Data & models
- Primary processed datasets live in `data/processed/` (e.g. `final_dataset.csv`, `master_final.csv`).
- Embedding and feature artifacts in `data/processed/embeddings_features/` and `data/processed/features/`.
- Trained models and transformers are saved to `models/` as `.joblib` files (e.g., `all_models_embeddings.joblib`, `embeddings_weighted.joblib`).

If you run training, expect new artifacts in the `models/` folder.

## API examples
- Single prediction (POST /predict)

Request body example:

```json
{
  "job_title": "Data Analyst",
  "skills": "Python, SQL, Excel, Data Visualization",
  "education": "Bachelor's Degree",
  "industry": "Technology"
}
```

Response (example):

```json
{
  "impact_level": "Moderate",
  "risk_score": 58.3,
  "probabilities": { "Low": 0.21, "Moderate": 0.63, "High": 0.16 },
  "suggestions": ["Develop expertise in AI collaboration tools", "Focus on strategic decision-making"]
}
```

Use the running FastAPI docs at `/docs` to explore routes and payloads.