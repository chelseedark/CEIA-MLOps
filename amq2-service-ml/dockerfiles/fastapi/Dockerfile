# Imagen de la API de predicción NYPD.
#
# Tiene dos etapas finales:
# - produccion (la última, la que construye Docker Compose por defecto): solo
#   las dependencias de ejecución.
# - test: la misma imagen más pytest y httpx, para correr tests/ con
#   exactamente las mismas versiones que usa la API (ver "Pruebas" en el
#   README).

# Python 3.12.16, el mismo del contenedor mlflow donde se entrena el modelo,
# fijado por digest para que la base no cambie con el tiempo.
FROM python:3.12.16-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# curl queda disponible para diagnóstico desde dentro del contenedor.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencias primero, para aprovechar la caché de capas.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Solo el código propio de la API.
COPY app.py model_service.py schemas.py ./

# Usuario sin privilegios: el modelo se deserializa con cloudpickle.
RUN useradd --create-home --uid 10001 api
USER api

EXPOSE 8800

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8800"]


FROM base AS test

USER root
COPY requirements-dev.txt .
RUN pip install -r requirements-dev.txt
USER api


FROM base AS produccion
