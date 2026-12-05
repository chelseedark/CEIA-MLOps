"""Pruebas unitarias de la API de predicción NYPD.

Usan un modelo falso inyectado, sin depender de MLflow, para verificar el
comportamiento de los endpoints y de la preparación de los datos.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
from model_service import normalizar_codigo, preparar, separar_etiquetas
from train_nypd import PREDICTORES, CLASES


class ModeloFalso:
    """Modelo que no requiere MLflow y devuelve siempre la primera clase."""

    classes_ = np.array(CLASES)

    def predict(self, X):
        return np.array([CLASES[0]] * len(X))

    def predict_proba(self, X):
        n = len(X)
        return np.array([[1.0, 0.0, 0.0]] * n)


REGISTRO_VALIDO = {
    "CMPLNT_FR_DT": "03/02/2026",
    "CMPLNT_FR_TM": "00:08:00",
    "RPT_DT": "03/02/2026",
    "LATITUDE": 40.526814,
    "LONGITUDE": -74.177565,
    "CRM_ATPT_CPTD_CD": "COMPLETED",
    "LOC_OF_OCCUR_DESC": "FRONT OF",
    "PREM_TYP_DESC": "RESIDENCE-HOUSE",
    "JURIS_DESC": "N.Y. POLICE DEPT",
}


@pytest.fixture
def sin_modelo():
    """Deja el estado global de la API sin modelo cargado."""
    app_module.estado.modelo = None
    app_module.estado.version = None
    yield


@pytest.fixture
def con_modelo():
    """Inyecta un modelo falso en el estado global de la API."""
    app_module.estado.modelo = ModeloFalso()
    app_module.estado.version = "1"
    app_module.estado.run_id = "run_prueba"
    yield
    app_module.estado.modelo = None


def test_salud_sin_modelo(sin_modelo):
    cliente = TestClient(app_module.app)
    respuesta = cliente.get("/health")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"status": "ok", "model_loaded": False}


def test_503_sin_modelo(sin_modelo):
    cliente = TestClient(app_module.app)
    respuesta = cliente.post("/predict", json=REGISTRO_VALIDO)
    assert respuesta.status_code == 503


def test_200_con_modelo(con_modelo):
    cliente = TestClient(app_module.app)
    respuesta = cliente.post("/predict", json=REGISTRO_VALIDO)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["predicted_class"] == CLASES[0]
    assert set(cuerpo["probabilities"].keys()) == set(CLASES)
    assert abs(sum(cuerpo["probabilities"].values()) - 1.0) < 1e-9
    assert cuerpo["model_name"] == "nypd_law_cat_random_forest"
    assert cuerpo["model_version"] == "1"


def test_422_fechas_invertidas(con_modelo):
    cliente = TestClient(app_module.app)
    registro = dict(REGISTRO_VALIDO, RPT_DT="02/02/2026")
    respuesta = cliente.post("/predict", json=registro)
    assert respuesta.status_code == 422


def test_422_campos_obligatorios(sin_modelo):
    cliente = TestClient(app_module.app)
    registro = {k: v for k, v in REGISTRO_VALIDO.items() if k != "LATITUDE"}
    respuesta = cliente.post("/predict", json=registro)
    assert respuesta.status_code == 422


def test_preparacion_produce_15_predictores_en_orden():
    df = preparar([REGISTRO_VALIDO])
    assert len(PREDICTORES) == 15
    assert list(df.columns) == PREDICTORES


def test_batch_con_modelo(con_modelo):
    cliente = TestClient(app_module.app)
    respuesta = cliente.post("/predict/batch", json=[REGISTRO_VALIDO] * 3)
    assert respuesta.status_code == 200
    assert len(respuesta.json()["predictions"]) == 3


def test_batch_supera_limite(con_modelo):
    cliente = TestClient(app_module.app)
    respuesta = cliente.post("/predict/batch", json=[REGISTRO_VALIDO] * 1001)
    assert respuesta.status_code == 422


@pytest.mark.parametrize("valor", [34, 34.0, "34", "34.0", " 34 "])
def test_codigos_numericos_toman_formato_de_entrenamiento(valor):
    assert normalizar_codigo(valor) == "34.0"


def test_codigos_ausentes_quedan_como_faltantes():
    assert normalizar_codigo(None) is None
    assert normalizar_codigo(float("nan")) is None


def test_preparacion_iguala_formatos_de_codigos():
    variantes = [
        dict(REGISTRO_VALIDO, TRANSIT_DISTRICT=v, HOUSING_PSA=h)
        for v, h in [(34, 73629), ("34", "73629"), (34.0, 73629.0)]
    ]
    df = preparar(variantes)
    assert set(df["TRANSIT_DISTRICT"]) == {"34.0"}
    assert set(df["HOUSING_PSA"]) == {"73629.0"}


def test_codigo_numerico_por_api(con_modelo):
    cliente = TestClient(app_module.app)
    registro = dict(REGISTRO_VALIDO, TRANSIT_DISTRICT=34, HOUSING_PSA="73629")
    respuesta = cliente.post("/predict", json=registro)
    assert respuesta.status_code == 200


def test_separar_etiquetas():
    metricas, metadatos = separar_etiquetas({
        "cv_f1_macro": "0.451180",
        "test_f1_macro": "0.460111",
        "train_run_id": "abc",
        "dataset_sha256": "3B4C",
    })
    assert metricas == {"cv_f1_macro": 0.45118, "test_f1_macro": 0.460111}
    assert metadatos == {"train_run_id": "abc", "dataset_sha256": "3B4C"}
