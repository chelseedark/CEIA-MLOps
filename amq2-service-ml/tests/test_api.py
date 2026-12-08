"""Pruebas unitarias de la API de predicción NYPD.

Usan un modelo falso inyectado, sin depender de MLflow, para verificar el
comportamiento de los endpoints y de la preparación de los datos.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app as app_module
from model_service import (
    RegistrosInvalidos,
    normalizar_codigo,
    preparar,
    separar_etiquetas,
)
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
    app_module.estado.error = None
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
    assert respuesta.json() == {
        "status": "ok",
        "model_loaded": False,
        "model_loading": False,
        "model_version": None,
        "model_error": None,
    }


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


# --- Regresiones de validación (adaptadas de feature/fastapi) ----------------

def test_batch_vacio_da_422(con_modelo):
    cliente = TestClient(app_module.app)
    respuesta = cliente.post("/predict/batch", json=[])
    assert respuesta.status_code == 422
    assert "al menos un registro" in respuesta.json()["detail"]


def test_batch_vacio_da_422_aun_sin_modelo(sin_modelo):
    cliente = TestClient(app_module.app)
    assert cliente.post("/predict/batch", json=[]).status_code == 422


def test_lista_vacia_no_es_valida():
    with pytest.raises(ValueError):
        preparar([])


@pytest.mark.parametrize("valor", ["", "  ", "(null)", None])
def test_codigos_vacios_o_null_textual_quedan_como_faltantes(valor):
    assert normalizar_codigo(valor) is None


@pytest.mark.parametrize("valor", ["abc", "34a", "inf", float("inf")])
def test_codigo_no_numerico_se_rechaza(valor):
    with pytest.raises(ValueError):
        normalizar_codigo(valor)


def test_codigo_numerico_no_numerico_se_rechaza_con_indice_y_campo():
    with pytest.raises(RegistrosInvalidos) as exc:
        preparar([dict(REGISTRO_VALIDO, HOUSING_PSA="abc")])
    errores = exc.value.errores
    assert [e.indice for e in errores] == [0]
    assert errores[0].campos == ["HOUSING_PSA"]
    assert "HOUSING_PSA" in errores[0].motivo


def test_codigo_no_numerico_por_api_da_422(con_modelo):
    cliente = TestClient(app_module.app)
    registro = dict(REGISTRO_VALIDO, TRANSIT_DISTRICT="abc")
    respuesta = cliente.post("/predict", json=registro)
    assert respuesta.status_code == 422
    cuerpo = respuesta.json()
    assert isinstance(cuerpo["detail"], str)
    assert cuerpo["errores"] == [{
        "indice": 0,
        "campos": ["TRANSIT_DISTRICT"],
        "motivo": cuerpo["errores"][0]["motivo"],
    }]


def test_lote_mixto_informa_solo_el_registro_invalido():
    registros = [
        REGISTRO_VALIDO,
        dict(REGISTRO_VALIDO, CMPLNT_FR_TM="24:00:00"),
        REGISTRO_VALIDO,
    ]
    with pytest.raises(RegistrosInvalidos) as exc:
        preparar(registros)
    errores = exc.value.errores
    assert [e.indice for e in errores] == [1]
    assert errores[0].campos == ["CMPLNT_FR_HOUR"]


def test_batch_mixto_por_api_informa_indice_y_campos(con_modelo):
    cliente = TestClient(app_module.app)
    registros = [
        REGISTRO_VALIDO,
        dict(REGISTRO_VALIDO, TRANSIT_DISTRICT="abc"),
        REGISTRO_VALIDO,
        dict(REGISTRO_VALIDO, RPT_DT="02/02/2026"),
    ]
    respuesta = cliente.post("/predict/batch", json=registros)
    assert respuesta.status_code == 422
    errores = respuesta.json()["errores"]
    assert [e["indice"] for e in errores] == [1, 3]
    assert errores[0]["campos"] == ["TRANSIT_DISTRICT"]
    assert errores[1]["campos"] == [
        "CMPLNT_FR_MONTH", "CMPLNT_FR_DOW", "DEMORA_REPORTE_DIAS",
    ]


def test_errores_del_mismo_registro_se_agrupan():
    registro = dict(REGISTRO_VALIDO, HOUSING_PSA="abc", CMPLNT_FR_TM="24:00:00")
    with pytest.raises(RegistrosInvalidos) as exc:
        preparar([registro])
    errores = exc.value.errores
    assert len(errores) == 1
    assert errores[0].campos == ["HOUSING_PSA", "CMPLNT_FR_HOUR"]


@pytest.mark.parametrize(
    "cambios, campos",
    [
        ({"LATITUDE": 0}, ["LATITUDE", "LONGITUDE"]),
        ({"CMPLNT_FR_DT": "no-es-fecha"},
         ["CMPLNT_FR_MONTH", "CMPLNT_FR_DOW", "DEMORA_REPORTE_DIAS"]),
        ({"CMPLNT_FR_DT": "03/20/2026"},
         ["CMPLNT_FR_MONTH", "CMPLNT_FR_DOW", "DEMORA_REPORTE_DIAS"]),
        ({"CMPLNT_FR_TM": "24:00:00"}, ["CMPLNT_FR_HOUR"]),
        ({"RPT_DT": "no-es-fecha"}, ["DEMORA_REPORTE_DIAS"]),
    ],
    ids=["coordenada_cero", "fecha_ilegible", "hecho_posterior_al_reporte",
         "hora_24", "reporte_ilegible"],
)
def test_registro_con_criticas_faltantes_se_rechaza(cambios, campos):
    with pytest.raises(RegistrosInvalidos) as exc:
        preparar([dict(REGISTRO_VALIDO, **cambios)])
    errores = exc.value.errores
    assert len(errores) == 1
    assert errores[0].indice == 0
    assert errores[0].campos == campos


def test_separar_etiquetas():
    metricas, metadatos = separar_etiquetas({
        "cv_f1_macro": "0.451180",
        "test_f1_macro": "0.460111",
        "train_run_id": "abc",
        "dataset_sha256": "3B4C",
    })
    assert metricas == {"cv_f1_macro": 0.45118, "test_f1_macro": 0.460111}
    assert metadatos == {"train_run_id": "abc", "dataset_sha256": "3B4C"}
