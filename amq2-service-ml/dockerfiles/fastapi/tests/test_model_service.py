"""Pruebas de nypd_api.model_service y nypd_api.config.

Las pruebas unitarias usan un pipeline falso solo para los casos que el
modelo real no puede provocar (errores de inferencia, orden de clases
distinto); la limpieza es siempre la real. Las pruebas de integración usan
el Logged Model indicado por MODEL_URI y se omiten si no está definida.
"""
import hashlib
import threading

import numpy as np
import pytest

from nypd_api.config import Configuracion
from nypd_api.model_service import (CLASES, ErrorInferencia,
                                    ModeloNoDisponible, ServicioModelo,
                                    cargar_desde_mlflow)
from nypd_api.preprocessing import RegistrosInvalidos, preparar_registros
from nypd_api.schemas import RegistroNYPD

from conftest import MLFLOW_WORK, TRACKING_URI_PRUEBAS
from dobles import PipelineFalso, cargador_falso

REGISTRO = {
    "CMPLNT_NUM": 321141941,
    "CMPLNT_FR_DT": "03/14/2026", "CMPLNT_FR_TM": "21:30:00", "RPT_DT": "03/16/2026",
    "LATITUDE": 40.8075, "LONGITUDE": -73.9453,
    "CRM_ATPT_CPTD_CD": "COMPLETED", "LOC_OF_OCCUR_DESC": "INSIDE",
    "PREM_TYP_DESC": "TRANSIT - NYC SUBWAY", "JURIS_DESC": "N.Y. TRANSIT POLICE",
    "STATION_NAME": "125 STREET", "TRANSIT_DISTRICT": 32,
}


def registros(n=1, **cambios):
    return [RegistroNYPD.model_validate({**REGISTRO, **cambios}) for _ in range(n)]


def servicio_falso(limpieza, clases=("FELONY", "MISDEMEANOR", "VIOLATION"),
                   proba=(0.2, 0.5, 0.3), **kwargs):
    return ServicioModelo("models:/m-falso", "http://mlflow:5000",
                          cargador=cargador_falso(PipelineFalso(clases, proba, **kwargs), limpieza))


# ============================================================
# Configuración
# ============================================================

def test_configuracion_lee_variables_de_entorno(monkeypatch):
    monkeypatch.setenv("MODEL_URI", "  models:/m-123  ")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://otro:5000")
    conf = Configuracion.desde_entorno()
    assert conf.model_uri == "models:/m-123"
    assert conf.tracking_uri == "http://otro:5000"


def test_configuracion_sin_model_uri_y_tracking_por_defecto(monkeypatch):
    monkeypatch.setenv("MODEL_URI", "   ")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    conf = Configuracion.desde_entorno()
    assert conf.model_uri is None
    assert conf.tracking_uri == "http://mlflow:5000"


# ============================================================
# Carga y errores de carga (sin MLflow)
# ============================================================

def test_sin_model_uri_el_servicio_no_esta_disponible(limpieza):
    servicio = ServicioModelo(None, "http://mlflow:5000")
    with pytest.raises(ModeloNoDisponible, match="MODEL_URI"):
        servicio.predecir(registros())
    assert servicio.estado()["cargado"] is False
    assert "MODEL_URI" in servicio.estado()["error"]


def test_error_de_carga_se_informa_como_modelo_no_disponible(limpieza):
    def cargar(model_uri, tracking_uri):
        raise ModeloNoDisponible("No se pudo cargar models:/m-x: servidor caído")

    servicio = ServicioModelo("models:/m-x", "http://mlflow:5000", cargador=cargar)
    with pytest.raises(ModeloNoDisponible, match="servidor caído"):
        servicio.predecir(registros())
    assert "servidor caído" in servicio.estado()["error"]


def test_tras_un_error_de_carga_se_reintenta_en_la_siguiente_solicitud(limpieza):
    intentos = []
    exitoso = cargador_falso(PipelineFalso(CLASES, (0.2, 0.5, 0.3)), limpieza)

    def cargar(model_uri, tracking_uri):
        intentos.append(1)
        if len(intentos) == 1:
            raise ModeloNoDisponible("falla transitoria")
        return exitoso(model_uri, tracking_uri)

    servicio = ServicioModelo("models:/m-x", "http://mlflow:5000", cargador=cargar)
    with pytest.raises(ModeloNoDisponible):
        servicio.predecir(registros())
    assert len(servicio.predecir(registros())) == 1
    assert len(intentos) == 2
    assert servicio.estado()["cargado"] is True
    assert servicio.estado()["error"] is None


def test_el_modelo_se_carga_una_sola_vez_y_se_reutiliza(limpieza):
    llamadas = []
    servicio = ServicioModelo("models:/m-x", "http://mlflow:5000",
                              cargador=cargador_falso(PipelineFalso(CLASES, (0.2, 0.5, 0.3)),
                                                      limpieza, llamadas))
    for _ in range(3):
        servicio.predecir(registros())
    servicio.cargar()
    assert llamadas == ["models:/m-x"]


def test_solicitudes_concurrentes_cargan_el_modelo_una_sola_vez(limpieza):
    llamadas = []
    servicio = ServicioModelo("models:/m-x", "http://mlflow:5000",
                              cargador=cargador_falso(PipelineFalso(CLASES, (0.2, 0.5, 0.3)),
                                                      limpieza, llamadas, demora=0.2))
    hilos = [threading.Thread(target=servicio.predecir, args=(registros(),)) for _ in range(5)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()
    assert llamadas == ["models:/m-x"]


def test_estado_indica_cuando_el_modelo_se_esta_cargando(limpieza):
    liberar = threading.Event()
    servicio = ServicioModelo("models:/m-x", "http://mlflow:5000",
                              cargador=cargador_falso(PipelineFalso(CLASES, (0.2, 0.5, 0.3)),
                                                      limpieza, liberar=liberar))
    hilo = threading.Thread(target=servicio.cargar)
    hilo.start()
    try:
        for _ in range(100):
            if servicio.estado()["cargando"]:
                break
            threading.Event().wait(0.01)
        assert servicio.estado()["cargando"] is True
        assert servicio.estado()["cargado"] is False
    finally:
        liberar.set()
        hilo.join()
    assert servicio.estado()["cargando"] is False
    assert servicio.estado()["cargado"] is True


def test_modelo_con_clases_inesperadas_no_se_acepta(limpieza):
    servicio = servicio_falso(limpieza, clases=("FELONY", "MISDEMEANOR", "OTRA"))
    with pytest.raises(ModeloNoDisponible, match="clases"):
        servicio.cargar()
    assert servicio.estado()["cargado"] is False


def test_tracking_inaccesible_da_modelo_no_disponible(monkeypatch):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    # set_tracking_uri() reescribe esta variable; monkeypatch la restaura al final.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", TRACKING_URI_PRUEBAS)
    with pytest.raises(ModeloNoDisponible, match="m-inaccesible.*127.0.0.1:9.*Connection refused"):
        cargar_desde_mlflow("models:/m-inaccesible", "http://127.0.0.1:9")


# ============================================================
# Inferencia (sin MLflow)
# ============================================================

def test_probabilidades_se_asocian_por_classes_y_no_por_posicion(limpieza):
    # Orden deliberadamente no alfabético.
    servicio = servicio_falso(limpieza, clases=("VIOLATION", "FELONY", "MISDEMEANOR"),
                              proba=(0.1, 0.6, 0.3))
    p = servicio.predecir(registros())[0]
    assert p.probabilidades.VIOLATION == 0.1
    assert p.probabilidades.FELONY == 0.6
    assert p.probabilidades.MISDEMEANOR == 0.3
    assert p.prediccion == "FELONY"


def test_resultado_conserva_indice_y_cmplnt_num_como_texto(limpieza):
    servicio = servicio_falso(limpieza)
    resultado = servicio.predecir(registros(2) + registros(1, CMPLNT_NUM=None))
    assert [p.indice for p in resultado] == [0, 1, 2]
    assert resultado[0].CMPLNT_NUM == "321141941"
    assert resultado[2].CMPLNT_NUM is None


def test_registros_invalidos_se_propagan_sin_inferir(limpieza):
    servicio = servicio_falso(limpieza, falla=AssertionError("no debía inferir"))
    with pytest.raises(RegistrosInvalidos):
        servicio.predecir(registros(1, CMPLNT_FR_TM="24:00:00"))


def test_falla_de_inferencia_se_informa_como_error_de_inferencia(limpieza):
    servicio = servicio_falso(limpieza, falla=ValueError("matriz inválida"))
    with pytest.raises(ErrorInferencia, match="matriz inválida"):
        servicio.predecir(registros())


def test_predict_inconsistente_con_predict_proba_es_error(limpieza):
    servicio = servicio_falso(limpieza, predict_inconsistente=True)
    with pytest.raises(ErrorInferencia, match="predict"):
        servicio.predecir(registros())


# ============================================================
# Integración con el Logged Model real (MODEL_URI)
# ============================================================

@pytest.fixture(scope="module")
def servicio_real(model_uri, tracking_uri):
    servicio = ServicioModelo(model_uri, tracking_uri)
    servicio.cargar()
    return servicio


def test_carga_real_toma_la_limpieza_de_los_artefactos(servicio_real):
    modelo = servicio_real.modelo
    assert list(modelo.pipeline.named_steps) == ["prep", "model"]
    assert modelo.archivo_codigo.endswith("/code/nypd_features.py")
    assert modelo.limpieza.__module__ == "nypd_features"
    assert modelo.limpieza.__globals__["__file__"] == modelo.archivo_codigo


def test_carga_real_versiones_iguales_al_modelo(servicio_real):
    assert servicio_real.modelo.versiones_distintas == {}


def test_codigo_del_modelo_coincide_con_mlflow_work(servicio_real):
    repo = (MLFLOW_WORK / "nypd_features.py").read_bytes()
    assert servicio_real.modelo.sha256_codigo == hashlib.sha256(repo).hexdigest(), (
        "La copia de nypd_features.py del modelo difiere de mlflow_work/: "
        "avisar a Celeste y Christian antes de usar este modelo."
    )


def test_modelo_inexistente_da_modelo_no_disponible(tracking_uri):
    # Exige la respuesta del servidor real, no un error de conexión.
    with pytest.raises(ModeloNoDisponible, match="RESOURCE_DOES_NOT_EXIST.*m-noexiste"):
        cargar_desde_mlflow("models:/m-noexiste", tracking_uri)


def test_prediccion_real_de_un_registro(servicio_real):
    p = servicio_real.predecir(registros())[0]
    probas = p.probabilidades.model_dump()
    assert sum(probas.values()) == pytest.approx(1.0)
    assert p.prediccion == max(probas, key=probas.get)


def test_probabilidades_del_servicio_iguales_a_predict_proba(servicio_real):
    modelo = servicio_real.modelo
    x = preparar_registros(registros(), modelo.limpieza)
    crudo = modelo.pipeline.predict_proba(x)[0]
    p = servicio_real.predecir(registros())[0]
    for i, clase in enumerate(modelo.pipeline.classes_):
        assert getattr(p.probabilidades, clase) == float(crudo[i])


@pytest.mark.equivalencia
def test_predict_proba_identico_con_datos_del_entrenamiento_y_de_la_api(servicio_real, referencia):
    pipeline = servicio_real.modelo.pipeline
    x_ref = referencia["x"]
    x_api = preparar_registros(referencia["aceptados"], servicio_real.modelo.limpieza)
    assert np.array_equal(pipeline.predict_proba(x_api), pipeline.predict_proba(x_ref))
    assert np.array_equal(pipeline.predict(x_api), pipeline.predict(x_ref))


@pytest.mark.equivalencia
def test_servicio_reproduce_predict_proba_del_entrenamiento(servicio_real, referencia):
    pipeline = servicio_real.modelo.pipeline
    posiciones = np.linspace(0, len(referencia["x"]) - 1, 1000).astype(int)
    esperado = pipeline.predict_proba(referencia["x"].iloc[posiciones])
    resultado = servicio_real.predecir([referencia["aceptados"][p] for p in posiciones])
    obtenido = np.array([[getattr(r.probabilidades, c) for c in pipeline.classes_]
                         for r in resultado])
    assert np.array_equal(obtenido, esperado)
