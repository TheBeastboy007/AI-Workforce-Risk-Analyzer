# backend/app.py
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import joblib
from pydantic import BaseModel
from typing import List
from pathlib import Path

app = FastAPI(title="AI Job Impact Predictor API")

# Allow frontend React app to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load assets
BASE_DIR = Path(__file__).resolve().parent.parent
PREFERRED_MODEL = BASE_DIR / "models" / "embeddings_weighted.joblib"
FALLBACK_MODEL = BASE_DIR / "models" / "rf_embeddings.joblib"
ENCODER_PATH = BASE_DIR / "data" / "processed" / "embeddings_features" / "text_encoder.joblib"

model_path = PREFERRED_MODEL if PREFERRED_MODEL.exists() else FALLBACK_MODEL
model = joblib.load(str(model_path))
encoder = joblib.load(str(ENCODER_PATH))

label_map = {0: "Low", 1: "Moderate", 2: "High"}
inv_label_map = {v: k for k, v in label_map.items()}

# Request schema
class JobRequest(BaseModel):
    job_title: str
    skills: str = ""
    education: str = ""

class BatchJobRequest(BaseModel):
    items: List[JobRequest]

@app.get("/")
def root():
    return {"message": "AI Job Impact API running"}

@app.post("/predict")
def predict(data: JobRequest):
    text = f"{data.job_title}. Skills: {data.skills}. Education: {data.education}"
    emb = encoder.encode([text])
    if isinstance(emb, list):
        emb = np.asarray(emb)
    # Match model's expected input size
    target_dim = getattr(model, "n_features_in_", emb.shape[1])
    if emb.shape[1] == target_dim:
        X_sample = emb
    elif emb.shape[1] > target_dim:
        X_sample = emb[:, :target_dim]
    else:
        X_sample = np.zeros((1, target_dim))
        X_sample[:, :emb.shape[1]] = emb
    pred = model.predict(X_sample)[0]
    result = label_map.get(pred, "Unknown")
    proba = None
    try:
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(X_sample)[0]
            # ensure length 3
            if len(p) == 3:
                proba = {label_map[i]: float(p[i]) for i in range(3)}
    except Exception:
        proba = None

    suggestions = []
    if result == "High":
        suggestions = ["Focus on analytical reasoning", "Strengthen stakeholder communication", "Adopt AI workflow tools"]
    elif result == "Moderate":
        suggestions = ["Upskill in data literacy", "Automate repetitive tasks", "Build cross-functional collaboration"]
    else:
        suggestions = ["Maintain domain depth", "Mentor and lead teams", "Explore AI augmentation use-cases"]

    return {"impact_level": result, "probabilities": proba, "suggestions": suggestions}

@app.post("/predict_batch")
def predict_batch(payload: BatchJobRequest):
    outputs = []
    for item in payload.items:
        outputs.append(predict(item))
    return {"results": outputs}