# Spam Classifier API

API que recibe un mensaje de texto y responde si es **spam** o **ham** (no spam),
junto con la probabilidad de que sea spam.

- Modelo: TF-IDF + Regresión Logística (`scikit-learn`), entrenado sobre un dataset
  de ejemplos (incluido en `data/spam_dataset.csv`, generado con `data/generar_dataset.py`).
- API: FastAPI + Uvicorn.
- No requiere ninguna API key.

## Cómo construir la imagen

```bash
docker build -t spam-classifier-api .
```

## Cómo correrla

```bash
docker run --rm -p 8000:8000 spam-classifier-api
```

La API queda disponible en `http://localhost:8000`.
Documentación interactiva (Swagger) en `http://localhost:8000/docs`.

## Ejemplo de entrada → respuesta

**Entrada** (mensaje spam):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "¡FELICIDADES! Ganaste un iPhone 16 GRATIS, reclama ahora en bit.ly/premio"}'
```

**Respuesta:**

```json
{"label": "spam", "spam_probability": 0.8885}
```

**Otro ejemplo** (mensaje normal):

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Hola, ¿podemos reunirnos mañana para revisar el reporte mensual?"}'
```

**Respuesta:**

```json
{"label": "ham", "spam_probability": 0.2528}
```

## Otros endpoints

- `GET /health` -> `{"status": "ok"}` (chequeo de estado)
- `GET /metrics` -> `{"predictions_count": N}` (contador simple de predicciones)

## Estructura del proyecto

```
.
├── app/
│   └── main.py            # API FastAPI
├── model/
│   └── spam_classifier.joblib  # modelo entrenado (incluido en la imagen)
├── data/
│   ├── generar_dataset.py # genera el dataset sintético
│   └── spam_dataset.csv   # dataset de entrenamiento
├── train/
│   └── train_model.py     # script de entrenamiento
├── tests/
│   └── test_api.py        # tests con pytest
├── Dockerfile
├── pyproject.toml
└── uv.lock
```

## Desarrollo local (sin Docker)

Requiere [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python train/train_model.py   # (opcional, ya viene un modelo entrenado)
uv run uvicorn app.main:app --reload
```

## Tests

```bash
uv run pytest -q
```

## Lint

```bash
uv run ruff check .
```

## CI / CD (GitHub Actions)

El workflow en `.github/workflows/ci.yml` corre lint + tests en cada push/PR, y
si el push es a `main`, construye y publica la imagen en GHCR
(`ghcr.io/<tu-usuario>/spam-classifier-api:latest` y `:<sha>`).

> Nota: por defecto los paquetes en GHCR se publican como **privados**. Si vas a
> compartir la imagen por GHCR, ve a GitHub → tu perfil → Packages → el paquete →
> Package settings, y cambia la visibilidad a **Public** (o agrega al evaluador
> como colaborador).
