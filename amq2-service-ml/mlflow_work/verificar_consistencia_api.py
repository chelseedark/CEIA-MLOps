"""Comprueba que la API prepara los datos igual que el entrenamiento.

Toma filas del conjunto de test reservado (mismo split y misma semilla que
train_nypd.py), las envía a /predict/batch con los campos crudos tal como
vienen en el CSV y compara la respuesta con lo que predice el mismo modelo
sobre esas filas preparadas por obtener_datos(). Si la API transformara algún
campo de otra manera, las predicciones o las probabilidades dejarían de
coincidir.

Se ejecuta dentro del worker de Airflow, que tiene el dataset, las librerías y
acceso a la API por la red de Docker. No entrena ni registra nada en MLflow.
"""
import json
import math
import os
import sys
import urllib.request

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.model_selection import train_test_split

from train_nypd import DATASET, SEMILLA, TRACKING_URI, obtener_datos

API = os.getenv("NYPD_API_URL", "http://fastapi:8800")
NOMBRE = os.getenv("NYPD_MODEL_NAME", "nypd_law_cat_random_forest")
ALIAS = os.getenv("NYPD_MODEL_ALIAS", "champion")
CANTIDAD = int(os.getenv("NYPD_N_CONSISTENCIA", "200"))
TOLERANCIA = 1e-9

# Campos que recibe la API, con los mismos nombres que en el CSV.
CAMPOS_CRUDOS = [
    "CMPLNT_FR_DT", "CMPLNT_FR_TM", "RPT_DT", "LATITUDE", "LONGITUDE",
    "CRM_ATPT_CPTD_CD", "LOC_OF_OCCUR_DESC", "PREM_TYP_DESC", "HADEVELOPT",
    "STATION_NAME", "PARKS_NM", "HOUSING_PSA", "TRANSIT_DISTRICT", "JURIS_DESC",
]


def a_json(valor):
    """Convierte un valor de pandas a uno serializable, con NaN como null."""
    if valor is None:
        return None
    if isinstance(valor, float) and math.isnan(valor):
        return None
    if hasattr(valor, "item"):
        valor = valor.item()
        if isinstance(valor, float) and math.isnan(valor):
            return None
    return valor


def filas_de_prueba():
    """Devuelve las filas preparadas y crudas de una muestra del test reservado."""
    x, y = obtener_datos()
    _, x_test, _, _ = train_test_split(
        x, y, test_size=0.2, random_state=SEMILLA, stratify=y
    )
    muestra = x_test.sample(n=min(CANTIDAD, len(x_test)), random_state=SEMILLA)

    # Misma lectura que obtener_datos(), sin limpieza, para conservar los
    # valores crudos. El índice de pandas es el mismo en ambas lecturas.
    crudo = pd.read_csv(DATASET, na_values=["(null)", ""], low_memory=False)
    crudo.columns = [str(c).strip().upper() for c in crudo.columns]
    crudo = crudo.loc[muestra.index, CAMPOS_CRUDOS]
    registros = [
        {campo: a_json(valor) for campo, valor in fila.items()}
        for fila in crudo.to_dict(orient="records")
    ]
    return muestra, registros


def pedir_api(registros):
    """Envía los registros a /predict/batch y devuelve la respuesta."""
    cuerpo = json.dumps(registros).encode()
    req = urllib.request.Request(
        f"{API}/predict/batch", data=cuerpo, method="POST",
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as respuesta:
        return json.loads(respuesta.read().decode())


def main():
    """Compara la predicción de la API con la del modelo sobre las mismas filas."""
    mlflow.set_tracking_uri(TRACKING_URI)
    version = MlflowClient().get_model_version_by_alias(NOMBRE, ALIAS)
    modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}/{version.version}")
    print(f"Modelo {NOMBRE} versión {version.version} ({ALIAS})", flush=True)

    preparadas, registros = filas_de_prueba()
    clases = [str(c) for c in modelo.classes_]
    pred_local = modelo.predict(preparadas)
    proba_local = modelo.predict_proba(preparadas)

    respuesta = pedir_api(registros)["predictions"]
    versiones_api = {r["model_version"] for r in respuesta}
    if versiones_api != {str(version.version)}:
        print(f"ERROR: la API usó la versión {versiones_api}, no la "
              f"{version.version}.", flush=True)
        return 1

    coinciden = 0
    max_dif = 0.0
    for i, r in enumerate(respuesta):
        dif = max(
            abs(r["probabilities"][c] - float(proba_local[i][j]))
            for j, c in enumerate(clases)
        )
        max_dif = max(max_dif, dif)
        if r["predicted_class"] == str(pred_local[i]) and dif <= TOLERANCIA:
            coinciden += 1

    total = len(respuesta)
    print(f"Coincidencias: {coinciden}/{total}", flush=True)
    print(f"Diferencia máxima de probabilidad: {max_dif:.3e}", flush=True)
    if coinciden != total:
        print("ERROR: la API no reproduce las predicciones del modelo.", flush=True)
        return 1
    print("CONSISTENCIA OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
