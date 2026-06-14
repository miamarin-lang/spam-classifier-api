"""
API de clasificación de mensajes spam/ham.

Endpoints:
    GET  /health   -> chequeo de estado
    POST /predict  -> {"text": "..."} -> {"label": "spam"|"ham", "spam_probability": float}
    GET  /metrics  -> contador simple de predicciones realizadas
"""
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "spam_classifier.joblib"

app = FastAPI(
    title="Spam Classifier API",
    description="Clasifica un mensaje de texto como 'spam' o 'ham' (no spam).",
    version="1.0.0",
)

# Estado simple en memoria para /metrics
_state = {"predictions_count": 0}

# Carga del modelo al iniciar la app
try:
    _pipeline = joblib.load(MODEL_PATH)
except FileNotFoundError as exc:
    raise RuntimeError(
        f"No se encontró el modelo en {MODEL_PATH}. "
        "Ejecuta primero: python train/train_model.py"
    ) from exc


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, examples=["¡Ganaste un iPhone GRATIS! Reclama aquí"])


class PredictResponse(BaseModel):
    label: str
    spam_probability: float


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="El campo 'text' no puede estar vacío")

    label = _pipeline.predict([text])[0]

    # Probabilidad de la clase "spam"
    proba = _pipeline.predict_proba([text])[0]
    classes = list(_pipeline.classes_)
    spam_index = classes.index("spam")
    spam_probability = float(proba[spam_index])

    _state["predictions_count"] += 1

    return PredictResponse(label=label, spam_probability=round(spam_probability, 4))


@app.get("/metrics")
def metrics():
    return {"predictions_count": _state["predictions_count"]}
