"""
CareerPath AI — FastAPI Backend
Run: uvicorn main:app --reload --port 8000
"""

import json
import os
import sys

# FIX: removed unused `from fastapi.staticfiles import StaticFiles`
# FIX: moved all stdlib imports to top — no more `import json, os` buried inside a function
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import joblib
import numpy as np

# ─────────────────────────────────────────────
# Load ML artifacts
# ─────────────────────────────────────────────
BASE = os.path.dirname(__file__)

# FIX: graceful startup failure with a clear user-facing message + sys.exit(1)
# instead of raise RuntimeError which spits out a cryptic traceback.
try:
    model   = joblib.load(os.path.join(BASE, 'model.pkl'))
    scaler  = joblib.load(os.path.join(BASE, 'scaler.pkl'))
    le      = joblib.load(os.path.join(BASE, 'label_encoder.pkl'))
    print("✓ Model, scaler, label_encoder loaded.")
except FileNotFoundError as e:
    print(f"\n❌  Missing ML artifact: {e}")
    print("    Run  python train_models.py  first, then restart the server.\n")
    sys.exit(1)

# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────
app = FastAPI(
    title="CareerPath AI",
    description="Student Career Prediction using RIASEC + Academic + Skills",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # NOTE: replace with your domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend (index.html must be in same folder)
if os.path.exists(os.path.join(BASE, 'index.html')):
    @app.get("/", response_class=FileResponse)
    def serve_frontend():
        return os.path.join(BASE, 'index.html')

# FIX: favicon route — prevents noisy 404s in server logs
@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    path = os.path.join(BASE, 'favicon.ico')
    if os.path.exists(path):
        return FileResponse(path)
    raise HTTPException(status_code=404)

# ─────────────────────────────────────────────
# Input Schema — matches dataset columns exactly
# ─────────────────────────────────────────────
class StudentData(BaseModel):
    math_score:           float = Field(..., ge=0, le=100, example=85)
    science_score:        float = Field(..., ge=0, le=100, example=80)
    programming_skills:   float = Field(..., ge=0, le=10,  example=7)
    communication_skills: float = Field(..., ge=0, le=10,  example=6)
    logical_ability:      float = Field(..., ge=0, le=10,  example=8)
    realistic:            float = Field(..., ge=0, le=10,  example=3)
    investigative:        float = Field(..., ge=0, le=10,  example=8)
    artistic:             float = Field(..., ge=0, le=10,  example=2)
    social:               float = Field(..., ge=0, le=10,  example=5)
    enterprising:         float = Field(..., ge=0, le=10,  example=4)
    conventional:         float = Field(..., ge=0, le=10,  example=6)

# ─────────────────────────────────────────────
# Career descriptions
# ─────────────────────────────────────────────
CAREER_INFO = {
    "Software Engineer": {
        "description": "Design and build software systems. Strong fit for logical thinkers with programming skills.",
        "skills_needed": ["Programming", "Problem Solving", "Systems Design"],
        "avg_salary": "PKR 80,000 – 250,000/month"
    },
    "Data Scientist": {
        "description": "Extract insights from data using statistics and machine learning techniques.",
        "skills_needed": ["Statistics", "Python/R", "Machine Learning"],
        "avg_salary": "PKR 100,000 – 300,000/month"
    },
    "Teacher": {
        "description": "Educate and inspire students. Ideal for social, communicative individuals.",
        "skills_needed": ["Communication", "Patience", "Subject Knowledge"],
        "avg_salary": "PKR 40,000 – 120,000/month"
    },
    "Doctor": {
        "description": "Diagnose and treat patients. Requires high science scores and investigative traits.",
        "skills_needed": ["Science", "Empathy", "Critical Thinking"],
        "avg_salary": "PKR 80,000 – 400,000/month"
    },
    "Accountant": {
        "description": "Manage financial records with precision. Suits conventional, detail-oriented people.",
        "skills_needed": ["Mathematics", "Attention to Detail", "Finance"],
        "avg_salary": "PKR 50,000 – 150,000/month"
    },
    "Entrepreneur": {
        "description": "Build ventures from scratch. Enterprising, risk-tolerant, and communication-strong.",
        "skills_needed": ["Leadership", "Communication", "Risk Management"],
        "avg_salary": "Variable — unlimited upside"
    },
}

# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────
@app.post("/predict")
def predict(data: StudentData):
    """Main prediction endpoint."""
    features = np.array([[
        data.math_score,
        data.science_score,
        data.programming_skills,
        data.communication_skills,
        data.logical_ability,
        data.realistic,
        data.investigative,
        data.artistic,
        data.social,
        data.enterprising,
        data.conventional,
    ]])

    scaled   = scaler.transform(features)
    pred_idx = model.predict(scaled)[0]
    proba    = model.predict_proba(scaled)[0]

    career     = le.inverse_transform([pred_idx])[0]
    confidence = round(float(np.max(proba)) * 100, 2)

    # Top 3 careers with probabilities
    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [
        {"career": le.inverse_transform([i])[0], "probability": round(float(proba[i]) * 100, 2)}
        for i in top3_idx
    ]

    info = CAREER_INFO.get(career, {})

    return {
        "career":        career,
        "confidence":    confidence,
        "description":   info.get("description", ""),
        "skills_needed": info.get("skills_needed", []),
        "avg_salary":    info.get("avg_salary", ""),
        "top3":          top3,
        "model_used":    type(model).__name__,
    }


@app.get("/health")
def health():
    """Health check."""
    return {
        "status":  "ok",
        "model":   type(model).__name__,
        "classes": le.classes_.tolist()
    }


@app.get("/model-info")
def model_info():
    """Return model comparison results if available."""
    path = os.path.join(BASE, 'model_results.json')
    if not os.path.exists(path):
        return {"message": "Run train_models.py to generate results."}
    # FIX: handle malformed JSON gracefully — was an unhandled 500 before
    try:
        with open(path) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=500,
            detail=f"model_results.json is malformed ({e}). Re-run train_models.py."
        )