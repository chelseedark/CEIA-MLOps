"""Pruebas HTTP de nypd_api.main con TestClient.

Cada respuesta se valida contra el esquema Pydantic que la API declara en
OpenAPI. Las pruebas unitarias inyectan un ServicioModelo con un cargador
falso; las de integración usan el Logged Model de MODEL_URI.
"""
import inspect
import threading
import time

import anyio
import anyio.to_thread
import pytest
from fastapi.testclient import TestClient

from nypd_api.main import create_app
from nypd_api.model_service import CLASES, ServicioModelo
from nypd_api.preprocessing import preparar_registros
from nypd_api.schemas import (ErrorPrediccion, ErrorServicio, HealthResponse,
                              InfoAPI, PredictRequest, PredictResponse,
                              RegistroNYPD)

from dobles import PipelineFalso, cargador_falso, cargador_que_falla

REGISTRO = {
    "CMPLNT_NUM": "321141941",
    "CMPLNT_FR_DT": "03/14/2026", "CMPLNT_FR_TM": "21:30:00", "RPT_DT": "03/16/2026",
    "LATITUDE": 40.8075, "LONGITUDE": -73.9453,
    "CRM_ATPT_CPTD_CD": "COMPLETED", "LOC_OF_OCCUR_DESC": "INSIDE",
    "PREM_TYP_DESC": "TRANSIT - NYC SUBWAY", "JURIS_DESC": "N.Y. TRANSIT POLICE",
    "STATION_NAME": "125 STREET", "TRANSIT_DISTRICT": 32,
}
EJEMPLO_SWAGGER = PredictRequest.model_config["json_schema_extra"]["examples"][0]


def servicio_con(limpieza, pipeline=None, llamadas=None, liberar=None, model_uri="models:/m-falso"):
    pipeline = pipeline or PipelineFalso(CLASES, (0.2, 0.5, 0.3))
    return ServicioModelo(model_uri, "http://mlflow:5000",
                          cargador=cargador_falso(pipeline, limpieza, llamadas, liberar=liberar))


def esperar_carga(servicio, segundos=5):
    limite = time.monotonic() + segundos
    while servicio.estado()["cargando"] and time.monotonic() < limite:
        time.sleep(0.01)


@pytest.fixture
def cliente(limpieza):
    servicio = servicio_con(limpieza)
    with TestClient(create_app(servicio)) as c:
        esperar_carga(servicio)
        yield c


# ============================================================
# GET /
# ============================================================

def test_raiz_describe_la_api(cliente):
    r = cliente.get("/")
    assert r.status_code == 200
    info = InfoAPI.model_validate(r.json())
    assert {"/predict", "/health", "/docs"} <= set(info.rutas)
    assert info.documentacion == "/docs"


def test_docs_de_swagger_disponible(cliente):
    r = cliente.get("/docs")
    assert r.status_code == 200
    assert "swagger" in r.text.lower()


# ============================================================
# GET /health
# ============================================================

def test_health_sin_model_uri_servidor_ok_y_modelo_no_disponible():
    servicio = ServicioModelo(None, "http://mlflow:5000")
    with TestClient(create_app(servicio)) as c:
        esperar_carga(servicio)
        r = c.get("/health")
    assert r.status_code == 200
    salud = HealthResponse.model_validate(r.json())
    assert salud.servidor == "ok"
    assert salud.estado == "degradado"
    assert salud.modelo.disponible is False
    assert "MODEL_URI" in salud.modelo.error


def test_health_con_modelo_cargado(cliente):
    salud = HealthResponse.model_validate(cliente.get("/health").json())
    assert salud.servidor == "ok"
    assert salud.estado == "ok"
    assert salud.modelo.disponible is True
    assert salud.modelo.model_uri == "models:/m-falso"
    assert sorted(salud.modelo.clases) == sorted(CLASES)


def test_health_responde_mientras_el_modelo_se_carga(limpieza):
    liberar = threading.Event()
    servicio = servicio_con(limpieza, liberar=liberar)
    try:
        with TestClient(create_app(servicio)) as c:
            salud = HealthResponse.model_validate(c.get("/health").json())
            assert salud.servidor == "ok"
            assert salud.modelo.cargando is True
            assert salud.modelo.disponible is False
            liberar.set()
            esperar_carga(servicio)
            assert c.get("/health").json()["modelo"]["disponible"] is True
    finally:
        liberar.set()


# ============================================================
# POST /predict
# ============================================================

def test_predict_devuelve_predict_response(cliente):
    r = cliente.post("/predict", json={"registros": [REGISTRO, REGISTRO]})
    assert r.status_code == 200
    respuesta = PredictResponse.model_validate(r.json())
    assert respuesta.model_uri == "models:/m-falso"
    assert [p.indice for p in respuesta.predicciones] == [0, 1]
    assert respuesta.predicciones[0].prediccion == "MISDEMEANOR"
    assert respuesta.predicciones[0].CMPLNT_NUM == "321141941"


def test_predict_acepta_el_ejemplo_documentado_en_swagger(cliente):
    r = cliente.post("/predict", json=EJEMPLO_SWAGGER)
    assert r.status_code == 200
    assert len(PredictResponse.model_validate(r.json()).predicciones) == 2


def test_predict_esquema_invalido_da_422_con_formato_de_error_propio(cliente):
    sin_rpt = {k: v for k, v in REGISTRO.items() if k != "RPT_DT"}
    r = cliente.post("/predict", json={"registros": [REGISTRO, sin_rpt]})
    assert r.status_code == 422
    error = ErrorPrediccion.model_validate(r.json())
    assert [(e.indice, e.campos) for e in error.errores] == [(1, ["RPT_DT"])]


def test_predict_lista_vacia_da_422_sin_indice(cliente):
    r = cliente.post("/predict", json={"registros": []})
    assert r.status_code == 422
    error = ErrorPrediccion.model_validate(r.json())
    assert error.errores[0].indice is None
    assert error.errores[0].campos == ["registros"]


def test_predict_json_malformado_da_422(cliente):
    r = cliente.post("/predict", content=b"{no es json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422
    ErrorPrediccion.model_validate(r.json())


def test_predict_registro_que_no_pasa_la_limpieza_da_422(cliente):
    r = cliente.post("/predict", json={"registros": [{**REGISTRO, "CMPLNT_FR_TM": "24:00:00"}]})
    assert r.status_code == 422
    error = ErrorPrediccion.model_validate(r.json())
    assert error.errores[0].indice == 0
    assert error.errores[0].campos == ["CMPLNT_FR_HOUR"]


def test_predict_sin_modelo_da_503():
    with TestClient(create_app(ServicioModelo(None, "http://mlflow:5000"))) as c:
        r = c.post("/predict", json={"registros": [REGISTRO]})
    assert r.status_code == 503
    assert "MODEL_URI" in ErrorServicio.model_validate(r.json()).detail


def test_predict_falla_de_inferencia_da_500_sin_exponer_detalles(limpieza):
    pipeline = PipelineFalso(CLASES, (0.2, 0.5, 0.3), falla=ValueError("matriz inválida interna"))
    servicio = servicio_con(limpieza, pipeline=pipeline)
    with TestClient(create_app(servicio)) as c:
        esperar_carga(servicio)
        r = c.post("/predict", json={"registros": [REGISTRO]})
    assert r.status_code == 500
    detalle = ErrorServicio.model_validate(r.json()).detail
    assert "matriz inválida interna" not in detalle


def test_predict_responde_503_rapido_durante_la_pausa_sin_nueva_carga():
    llamadas = []
    servicio = ServicioModelo("models:/m-x", "http://mlflow:5000",
                              cargador=cargador_que_falla(llamadas))
    with TestClient(create_app(servicio)) as c:
        esperar_carga(servicio)  # la carga inicial falla
        inicio = time.monotonic()
        respuestas = [c.post("/predict", json={"registros": [REGISTRO]}) for _ in range(3)]
        duracion = time.monotonic() - inicio
    assert [r.status_code for r in respuestas] == [503, 503, 503]
    assert all("MLflow caído" in ErrorServicio.model_validate(r.json()).detail for r in respuestas)
    assert llamadas == ["models:/m-x"]
    assert duracion < 2


def test_health_es_asincrona():
    app = create_app(ServicioModelo(None, "http://mlflow:5000"))
    ruta = next(r for r in app.routes if getattr(r, "path", None) == "/health")
    assert inspect.iscoroutinefunction(ruta.endpoint)


def test_health_responde_con_el_pool_de_hilos_ocupado(limpieza):
    liberar = threading.Event()
    servicio = servicio_con(limpieza, liberar=liberar)
    with TestClient(create_app(servicio)) as c:
        async def limitar(tokens):
            anyio.to_thread.current_default_thread_limiter().total_tokens = tokens

        original = c.portal.call(_tokens_actuales)
        c.portal.call(limitar, 1)
        try:
            # /predict ocupa el único hilo esperando la carga en curso.
            bloqueada = threading.Thread(
                target=lambda: c.post("/predict", json={"registros": [REGISTRO]}))
            bloqueada.start()
            time.sleep(0.3)
            resultado = {}
            consulta = threading.Thread(target=lambda: resultado.update(r=c.get("/health")))
            consulta.start()
            consulta.join(timeout=3)
            assert not consulta.is_alive(), "/health quedó bloqueada por el pool de hilos"
            salud = HealthResponse.model_validate(resultado["r"].json())
            assert salud.servidor == "ok"
            assert salud.modelo.cargando is True
        finally:
            liberar.set()
            bloqueada.join(timeout=10)
            c.portal.call(limitar, original)


async def _tokens_actuales():
    return anyio.to_thread.current_default_thread_limiter().total_tokens


def test_el_modelo_se_carga_una_sola_vez_en_el_ciclo_de_vida(limpieza):
    llamadas = []
    servicio = servicio_con(limpieza, llamadas=llamadas)
    with TestClient(create_app(servicio)) as c:
        esperar_carga(servicio)
        for _ in range(3):
            assert c.post("/predict", json={"registros": [REGISTRO]}).status_code == 200
    assert llamadas == ["models:/m-falso"]


# ============================================================
# OpenAPI
# ============================================================

def test_openapi_documenta_rutas_esquemas_y_ejemplos(cliente):
    spec = cliente.get("/openapi.json").json()
    assert {"/", "/health", "/predict"} <= set(spec["paths"])

    predict = spec["paths"]["/predict"]["post"]
    cuerpo = predict["requestBody"]["content"]["application/json"]
    assert cuerpo["schema"]["$ref"].endswith("/PredictRequest")
    assert {"un_registro", "lote_formato_csv", "registro_rechazado"} <= set(cuerpo["examples"])

    respuestas = predict["responses"]
    esperado = {"200": "PredictResponse", "422": "ErrorPrediccion",
                "503": "ErrorServicio", "500": "ErrorServicio"}
    for codigo, esquema in esperado.items():
        ref = respuestas[codigo]["content"]["application/json"]["schema"]["$ref"]
        assert ref.endswith("/" + esquema), codigo
    assert "HTTPValidationError" not in spec["components"]["schemas"]

    registro = spec["components"]["schemas"]["RegistroNYPD"]
    assert set(registro["required"]) == {"CMPLNT_FR_DT", "CMPLNT_FR_TM", "RPT_DT",
                                         "LATITUDE", "LONGITUDE"}
    assert registro["properties"]["CMPLNT_FR_TM"]["description"]


def test_ejemplos_de_openapi_son_validos(cliente):
    spec = cliente.get("/openapi.json").json()
    ejemplos = spec["paths"]["/predict"]["post"]["requestBody"]["content"]["application/json"]["examples"]
    for nombre, ejemplo in ejemplos.items():
        PredictRequest.model_validate(ejemplo["value"])


# ============================================================
# Integración con el Logged Model real
# ============================================================

@pytest.fixture(scope="module")
def cliente_real(model_uri, tracking_uri):
    servicio = ServicioModelo(model_uri, tracking_uri)
    with TestClient(create_app(servicio)) as c:
        esperar_carga(servicio, segundos=60)
        yield c, servicio


def test_health_real_modelo_disponible(cliente_real):
    c, servicio = cliente_real
    salud = HealthResponse.model_validate(c.get("/health").json())
    assert salud.estado == "ok"
    assert salud.modelo.disponible is True
    assert salud.modelo.versiones_distintas == {}
    assert salud.modelo.sha256_codigo == servicio.modelo.sha256_codigo


def test_predict_http_real_igual_a_predict_proba(cliente_real):
    c, servicio = cliente_real
    r = c.post("/predict", json={"registros": [REGISTRO]})
    assert r.status_code == 200
    respuesta = PredictResponse.model_validate(r.json())
    assert respuesta.model_uri == servicio.model_uri

    modelo = servicio.modelo
    x = preparar_registros([RegistroNYPD.model_validate(REGISTRO)], modelo.limpieza)
    esperado = modelo.pipeline.predict_proba(x)[0]
    obtenido = respuesta.predicciones[0].probabilidades
    for i, clase in enumerate(modelo.pipeline.classes_):
        assert getattr(obtenido, clase) == float(esperado[i])
