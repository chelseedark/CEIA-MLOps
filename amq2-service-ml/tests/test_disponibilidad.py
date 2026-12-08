"""Pruebas de disponibilidad de la API: carga en segundo plano, reintentos,
concurrencia, recargas fallidas y límites del cliente de MLflow.

Adaptadas de las pruebas de ServicioModelo de la rama feature/fastapi. Usan
un cargador falso en lugar de MLflow, salvo la última, que usa el cliente real
contra un puerto cerrado para medir cuánto tarda en fallar.
"""
import os
import threading
import time

import anyio
import pytest
from fastapi.testclient import TestClient

import app as app_module
import model_service
from model_service import EstadoModelo, PAUSA_TRAS_FALLO
from test_api import REGISTRO_VALIDO, ModeloFalso


def datos_modelo(version="1"):
    return {
        "modelo": ModeloFalso(),
        "version": version,
        "run_id": f"run_{version}",
        "hiperparametros": {},
        "metricas": {},
        "metadatos": {},
    }


class CargadorFalso:
    """Simula la carga desde MLflow: puede fallar, demorarse o bloquearse."""

    def __init__(self, resultados=None, liberar=None, demora=0.0):
        # resultados: lista de versiones (str) o excepciones, una por intento;
        # el último se repite.
        self.resultados = list(resultados or ["1"])
        self.liberar = liberar
        self.demora = demora
        self.llamadas = 0
        self.en_curso = 0
        self.max_en_curso = 0
        self._lock = threading.Lock()

    def __call__(self):
        with self._lock:
            self.llamadas += 1
            self.en_curso += 1
            self.max_en_curso = max(self.max_en_curso, self.en_curso)
            indice = min(self.llamadas, len(self.resultados)) - 1
        try:
            if self.liberar is not None:
                assert self.liberar.wait(10), "la prueba no liberó la carga"
            if self.demora:
                time.sleep(self.demora)
            resultado = self.resultados[indice]
            if isinstance(resultado, Exception):
                raise resultado
            return datos_modelo(resultado)
        finally:
            with self._lock:
                self.en_curso -= 1


def esperar(condicion, timeout=5.0):
    limite = time.monotonic() + timeout
    while time.monotonic() < limite:
        if condicion():
            return True
        time.sleep(0.01)
    return condicion()


@pytest.fixture
def usar_estado(monkeypatch):
    """Reemplaza el estado global de la API por uno con cargador falso."""
    creados = []

    def crear(cargador, pausa_tras_fallo=PAUSA_TRAS_FALLO):
        estado = EstadoModelo(cargador=cargador, pausa_tras_fallo=pausa_tras_fallo)
        monkeypatch.setattr(app_module, "estado", estado)
        creados.append(estado)
        return estado

    yield crear
    for estado in creados:
        estado.detener()


# --- Arranque no bloqueante ---------------------------------------------------

def test_el_arranque_no_espera_la_carga_del_modelo(usar_estado):
    liberar = threading.Event()
    estado = usar_estado(CargadorFalso(liberar=liberar))
    try:
        inicio = time.monotonic()
        with TestClient(app_module.app) as cliente:
            assert time.monotonic() - inicio < 2
            salud = cliente.get("/health").json()
            assert salud["status"] == "ok"
            assert salud["model_loaded"] is False
            assert esperar(lambda: cliente.get("/health").json()["model_loading"])
            assert cliente.post("/predict", json=REGISTRO_VALIDO).status_code == 503
            liberar.set()
            assert esperar(estado.esta_cargado)
            salud = cliente.get("/health").json()
            assert salud["model_loaded"] is True
            assert salud["model_loading"] is False
            assert salud["model_version"] == "1"
            assert cliente.post("/predict", json=REGISTRO_VALIDO).status_code == 200
    finally:
        liberar.set()


def test_estado_indica_cuando_el_modelo_se_esta_cargando():
    liberar = threading.Event()
    estado = EstadoModelo(cargador=CargadorFalso(liberar=liberar))
    hilo = threading.Thread(target=estado.cargar)
    hilo.start()
    try:
        assert esperar(lambda: estado.resumen()["model_loading"])
        assert estado.resumen()["model_loaded"] is False
    finally:
        liberar.set()
        hilo.join()
    assert estado.resumen()["model_loading"] is False
    assert estado.resumen()["model_loaded"] is True


# --- Recuperación automática --------------------------------------------------

def test_tras_un_error_de_carga_se_reintenta_pasada_la_pausa():
    cargador = CargadorFalso([ConnectionError("MLflow caído"), "1"])
    estado = EstadoModelo(cargador=cargador, pausa_tras_fallo=0.05)
    estado.iniciar_carga_en_segundo_plano()
    try:
        assert esperar(estado.esta_cargado)
    finally:
        estado.detener()
    assert cargador.llamadas == 2
    assert estado.resumen()["model_error"] is None


def test_durante_la_pausa_no_se_reintenta_la_carga():
    cargador = CargadorFalso([ConnectionError("MLflow caído")])
    estado = EstadoModelo(cargador=cargador, pausa_tras_fallo=60)
    hilo = estado.iniciar_carga_en_segundo_plano()
    try:
        assert esperar(lambda: estado.error is not None)
        time.sleep(0.3)
        assert cargador.llamadas == 1
        assert "MLflow caído" in estado.resumen()["model_error"]
        assert hilo.is_alive()
    finally:
        estado.detener()
    hilo.join(timeout=2)
    assert not hilo.is_alive()


def test_la_pausa_dura_30_segundos_por_defecto():
    assert PAUSA_TRAS_FALLO == 30
    assert EstadoModelo().pausa_tras_fallo == 30


def test_una_vez_cargado_el_hilo_de_carga_termina():
    cargador = CargadorFalso(["1"])
    estado = EstadoModelo(cargador=cargador, pausa_tras_fallo=0.01)
    hilo = estado.iniciar_carga_en_segundo_plano()
    hilo.join(timeout=2)
    assert not hilo.is_alive()
    assert cargador.llamadas == 1


# --- Concurrencia ---------------------------------------------------------------

def test_cargas_concurrentes_nunca_se_superponen():
    cargador = CargadorFalso(["1"], demora=0.1)
    estado = EstadoModelo(cargador=cargador)
    hilos = [threading.Thread(target=estado.cargar) for _ in range(5)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(timeout=10)
    assert cargador.max_en_curso == 1
    assert cargador.llamadas == 5


def test_reintento_en_segundo_plano_no_repite_una_carga_ya_hecha():
    liberar = threading.Event()
    cargador = CargadorFalso(["2"], liberar=liberar)
    estado = EstadoModelo(cargador=cargador, pausa_tras_fallo=0.01)
    # Una recarga explícita toma el candado de carga antes que el hilo.
    recarga = threading.Thread(target=estado.cargar)
    recarga.start()
    assert esperar(lambda: cargador.llamadas == 1)
    hilo = estado.iniciar_carga_en_segundo_plano()
    liberar.set()
    recarga.join(timeout=5)
    hilo.join(timeout=5)
    assert cargador.llamadas == 1
    assert estado.version == "2"


# --- Recarga: el modelo anterior se conserva ------------------------------------

def test_recarga_fallida_conserva_el_modelo_anterior(usar_estado):
    usar_estado(CargadorFalso(["1", RuntimeError("MLflow caído")]))
    app_module.estado.cargar()
    cliente = TestClient(app_module.app)
    respuesta = cliente.post("/model/reload")
    assert respuesta.status_code == 503
    assert "MLflow caído" in respuesta.json()["detail"]
    prediccion = cliente.post("/predict", json=REGISTRO_VALIDO)
    assert prediccion.status_code == 200
    assert prediccion.json()["model_version"] == "1"
    salud = cliente.get("/health").json()
    assert salud["model_loaded"] is True
    assert salud["model_version"] == "1"
    assert "MLflow caído" in salud["model_error"]


def test_durante_una_recarga_se_sigue_sirviendo_el_modelo_anterior(usar_estado):
    liberar = threading.Event()
    cargador = CargadorFalso(["1", "2"], liberar=liberar)
    usar_estado(cargador)
    liberar.set()
    app_module.estado.cargar()
    liberar.clear()
    cliente = TestClient(app_module.app)
    resultado = {}
    recarga = threading.Thread(
        target=lambda: resultado.update(r=cliente.post("/model/reload"))
    )
    recarga.start()
    try:
        assert esperar(lambda: cargador.llamadas == 2)
        prediccion = cliente.post("/predict", json=REGISTRO_VALIDO)
        assert prediccion.status_code == 200
        assert prediccion.json()["model_version"] == "1"
        assert cliente.get("/health").json()["model_loading"] is True
        assert "r" not in resultado  # el reload no respondió antes de terminar
    finally:
        liberar.set()
        recarga.join(timeout=5)
    assert resultado["r"].status_code == 200
    assert resultado["r"].json() == {
        "status": "ok",
        "model_name": "nypd_law_cat_random_forest",
        "model_alias": "champion",
        "model_version": "2",
    }
    prediccion = cliente.post("/predict", json=REGISTRO_VALIDO)
    assert prediccion.json()["model_version"] == "2"


def test_health_responde_con_el_pool_de_hilos_ocupado(usar_estado):
    liberar = threading.Event()
    usar_estado(CargadorFalso(["1"], liberar=liberar))
    with TestClient(app_module.app) as cliente:
        async def tokens_actuales():
            return anyio.to_thread.current_default_thread_limiter().total_tokens

        async def limitar(tokens):
            anyio.to_thread.current_default_thread_limiter().total_tokens = tokens

        original = cliente.portal.call(tokens_actuales)
        cliente.portal.call(limitar, 1)
        try:
            # /model/reload ocupa el único hilo esperando la carga en curso.
            bloqueada = threading.Thread(target=lambda: cliente.post("/model/reload"))
            bloqueada.start()
            time.sleep(0.3)
            resultado = {}
            consulta = threading.Thread(
                target=lambda: resultado.update(r=cliente.get("/health"))
            )
            consulta.start()
            consulta.join(timeout=3)
            assert not consulta.is_alive(), "/health quedó bloqueada por el pool de hilos"
            assert resultado["r"].json()["model_loading"] is True
        finally:
            liberar.set()
            bloqueada.join(timeout=10)
            cliente.portal.call(limitar, original)


# --- Límites del cliente de MLflow ---------------------------------------------

def test_el_servicio_acota_reintentos_y_timeout_de_mlflow():
    assert os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] == "2"
    assert os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] == "10"


def test_con_los_limites_un_mlflow_caido_falla_rapido(monkeypatch):
    monkeypatch.setattr(model_service, "TRACKING_URI", "http://127.0.0.1:9")
    inicio = time.monotonic()
    with pytest.raises(Exception):
        model_service.cargar_desde_mlflow()
    assert time.monotonic() - inicio < 20
