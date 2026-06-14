FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Instala uv (gestor de paquetes rápido)
RUN pip install --no-cache-dir uv

# 1) Copiamos solo los archivos de dependencias primero
#    -> esta capa se cachea y no se reconstruye si solo cambia el código
COPY pyproject.toml uv.lock ./

# 2) Instalamos dependencias de producción (sin dev: pandas, pytest, ruff)
RUN uv sync --frozen --no-dev --no-install-project

# 3) Copiamos el código de la app y el modelo ya entrenado
COPY app/ ./app/
COPY model/ ./model/

# 4) Instalamos el proyecto en sí
RUN uv sync --frozen --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
