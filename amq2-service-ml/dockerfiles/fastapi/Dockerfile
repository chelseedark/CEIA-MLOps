# Imagen de la API de inferencia NYPD (nypd_api).
#
# Base: misma imagen que el contenedor mlflow donde se entrenó el modelo
# (Python 3.12.16), fijada por digest para que no cambie con el tiempo.
FROM python:3.12.16-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Reintentos y timeout de las llamadas HTTP de MLflow. Los valores por
# defecto (7 reintentos, 120 s) hacen que una carga con MLflow caído tarde
# varios minutos; con estos, falla en segundos. Se pueden sobrescribir con
# `docker run -e` o en Docker Compose.
ENV MLFLOW_HTTP_REQUEST_MAX_RETRIES=2 \
    MLFLOW_HTTP_REQUEST_TIMEOUT=10

# curl solo se usa para chequeos de salud desde Docker Compose.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencias primero, para aprovechar la caché de capas.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Solo el código propio de la API; no se copia el ejemplo del docente.
COPY nypd_api/ ./nypd_api/

# Usuario sin privilegios: el modelo se deserializa con cloudpickle.
RUN useradd --create-home --uid 10001 api
USER api

EXPOSE 8800

CMD ["uvicorn", "nypd_api.main:app", "--host", "0.0.0.0", "--port", "8800"]
