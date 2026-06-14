from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_spam():
    response = client.post(
        "/predict",
        json={"text": "¡FELICIDADES! Ganaste un iPhone 16. Reclama AHORA en bit.ly/abc123"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "spam"
    assert 0.0 <= body["spam_probability"] <= 1.0


def test_predict_ham():
    response = client.post(
        "/predict",
        json={"text": "Hola, ¿podemos reunirnos mañana para revisar el reporte mensual?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "ham"


def test_predict_empty_text():
    response = client.post("/predict", json={"text": "   "})
    assert response.status_code == 400


def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "predictions_count" in response.json()
