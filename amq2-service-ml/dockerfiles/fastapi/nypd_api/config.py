"""Configuración de la API leída desde variables de entorno.

- MODEL_URI: URI MLflow del Logged Model a servir, por ejemplo
  `models:/m-59bdc18c7d7641ad8922a123c86d0109`. Es propia de cada
  instalación (el ID lo genera MLflow al entrenar), por eso no tiene valor
  por defecto. Sin ella la API arranca pero no puede predecir.
- MLFLOW_TRACKING_URI: servidor de tracking. Entre contenedores Docker es
  `http://mlflow:5000` (valor por defecto); `localhost:5001` solo funciona
  desde la computadora anfitriona.

El acceso a los artefactos en MinIO usa las variables estándar de MLflow y
boto3: MLFLOW_S3_ENDPOINT_URL, AWS_ACCESS_KEY_ID y AWS_SECRET_ACCESS_KEY.
"""
import os
from dataclasses import dataclass
from typing import Optional

TRACKING_URI_POR_DEFECTO = "http://mlflow:5000"


@dataclass(frozen=True)
class Configuracion:
    model_uri: Optional[str]
    tracking_uri: str

    @classmethod
    def desde_entorno(cls) -> "Configuracion":
        model_uri = os.getenv("MODEL_URI", "").strip() or None
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "").strip() or TRACKING_URI_POR_DEFECTO
        return cls(model_uri=model_uri, tracking_uri=tracking_uri)
