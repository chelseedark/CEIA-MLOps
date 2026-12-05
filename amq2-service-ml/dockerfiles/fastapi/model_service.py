"""Carga del modelo registrado en MLflow y preparación de los registros.

El modelo se resuelve siempre por el alias configurado y nunca por un run o
identificador fijo. La preparación de cada registro aplica la misma limpieza
determinística que el entrenamiento y descarta con error los casos que el
modelo nunca vio.
"""
import os
import threading

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from nypd_features import limpieza_deterministica
from train_nypd import PREDICTORES, CRITICAS, TARGET

NOMBRE = os.getenv("NYPD_MODEL_NAME", "nypd_law_cat_random_forest")
ALIAS = os.getenv("NYPD_MODEL_ALIAS", "champion")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

CRITICAS_SIN_TARGET = [c for c in CRITICAS if c != TARGET]

# En el CSV estas columnas son numéricas y pandas las lee como float, así que
# el modelo aprendió sus categorías con el formato "34.0" o "73629.0". Un valor
# como "34" sería para el modelo una categoría que nunca vio.
CODIGOS_NUMERICOS = ("HOUSING_PSA", "TRANSIT_DISTRICT")

EXPLICACION_NAN = {
    "LATITUDE": "latitud ausente o igual a cero",
    "LONGITUDE": "longitud ausente o igual a cero",
    "CMPLNT_FR_MONTH": "fecha del hecho inválida",
    "CMPLNT_FR_DOW": "fecha del hecho inválida",
    "CMPLNT_FR_HOUR": "hora del hecho inválida",
    "DEMORA_REPORTE_DIAS": "fecha del hecho posterior a la de reporte o inválida",
}


class EstadoModelo:
    """Guarda el modelo cargado y sus metadatos, protegido por un candado."""

    def __init__(self):
        self._lock = threading.Lock()
        self.modelo = None
        self.version = None
        self.run_id = None
        self.hiperparametros = {}
        self.metricas = {}
        self.metadatos = {}

    def esta_cargado(self):
        """Indica si hay un modelo disponible para predecir."""
        with self._lock:
            return self.modelo is not None

    def cargar(self):
        """Resuelve el alias y carga desde MLflow la versión a la que apunta.

        La versión se resuelve primero y después se carga ese número de
        versión, para que la versión informada sea siempre la cargada aunque
        el alias cambie entre una llamada y otra.
        """
        mlflow.set_tracking_uri(TRACKING_URI)
        client = MlflowClient()
        version = client.get_model_version_by_alias(NOMBRE, ALIAS)
        modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}/{version.version}")
        etiquetas = dict(version.tags or {})
        run_id = version.run_id or etiquetas.get("train_run_id")
        hiperparametros = {}
        if run_id:
            try:
                hiperparametros = dict(mlflow.get_run(run_id).data.params)
            except Exception:
                hiperparametros = {}
        with self._lock:
            self.modelo = modelo
            self.version = str(version.version)
            self.run_id = run_id
            self.hiperparametros = hiperparametros
            self.metricas, self.metadatos = separar_etiquetas(etiquetas)
        return self.version

    def predecir(self, registros):
        """Devuelve clases, probabilidades y la versión para un lote."""
        with self._lock:
            modelo = self.modelo
            version = self.version
        if modelo is None:
            raise RuntimeError("No hay modelo cargado en la API.")
        df = preparar(registros)
        clases = list(modelo.classes_)
        probas = modelo.predict_proba(df)
        preds = modelo.predict(df)
        return preds, probas, clases, version


def separar_etiquetas(etiquetas):
    """Separa las etiquetas de la versión en métricas numéricas y metadatos."""
    metricas, metadatos = {}, {}
    for clave, valor in etiquetas.items():
        if clave.startswith(("cv_", "test_")):
            try:
                metricas[clave] = float(valor)
                continue
            except (TypeError, ValueError):
                pass
        metadatos[clave] = str(valor)
    return metricas, metadatos


def normalizar_codigo(valor):
    """Lleva un código numérico al formato con que lo vio el modelo ("34.0")."""
    if valor is None:
        return None
    if isinstance(valor, float) and pd.isna(valor):
        return None
    try:
        return str(float(valor))
    except (TypeError, ValueError):
        texto = str(valor).strip()
        return texto or None


def preparar(registros):
    """Prepara registros crudos como lo hace el entrenamiento y valida campos."""
    df = pd.DataFrame(registros)
    for col in CODIGOS_NUMERICOS:
        if col in df.columns:
            df[col] = df[col].map(normalizar_codigo).astype("object")
    for col in PREDICTORES:
        if col not in df.columns:
            df[col] = None
    df = limpieza_deterministica(df)
    faltantes = [c for c in CRITICAS_SIN_TARGET if df[c].isna().any()]
    if faltantes:
        motivos = "; ".join(
            f"{c}: {EXPLICACION_NAN.get(c, 'valor inválido')}" for c in faltantes
        )
        raise ValueError(f"Registro inválido ({motivos}).")
    return df[PREDICTORES].copy()
