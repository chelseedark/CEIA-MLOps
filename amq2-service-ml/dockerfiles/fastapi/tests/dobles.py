"""Dobles de prueba compartidos (solo para tests).

Se usan únicamente para provocar situaciones que el modelo real no produce:
fallas de inferencia, orden de clases distinto o cargas lentas. La limpieza
de los datos es siempre la real.
"""
import threading
import time

import numpy as np

from nypd_api.model_service import ModeloCargado


class PipelineFalso:
    """Devuelve probabilidades fijas en el orden de `classes_` indicado."""

    def __init__(self, clases, proba, falla=None, predict_inconsistente=False):
        self.classes_ = np.array(clases)
        self._proba = np.array(proba, dtype=float)
        self._falla = falla
        self._inconsistente = predict_inconsistente

    def predict_proba(self, x):
        if self._falla:
            raise self._falla
        return np.tile(self._proba, (len(x), 1))

    def predict(self, x):
        idx = np.argmax(self._proba)
        if self._inconsistente:
            idx = (idx + 1) % len(self.classes_)
        return np.array([self.classes_[idx]] * len(x))


class RelojFalso:
    """Reloj monotónico controlable para probar la pausa tras un fallo."""

    def __init__(self, inicio=1000.0):
        self.t = inicio

    def __call__(self):
        return self.t

    def avanzar(self, segundos):
        self.t += segundos


def cargador_que_falla(llamadas=None, demora=0.0, error=None):
    """Cargador que siempre falla, como con MLflow caído."""
    from nypd_api.model_service import ModeloNoDisponible

    def cargar(model_uri, tracking_uri):
        if llamadas is not None:
            llamadas.append(model_uri)
        time.sleep(demora)
        raise error or ModeloNoDisponible(f"No se pudo cargar el modelo {model_uri}: MLflow caído")
    return cargar


def cargador_falso(pipeline, limpieza, llamadas=None, demora=0.0, liberar: threading.Event = None):
    """Cargador con la firma de `cargar_desde_mlflow`.

    `llamadas` registra cada invocación; `demora` o `liberar` permiten
    simular una carga lenta.
    """
    def cargar(model_uri, tracking_uri):
        if llamadas is not None:
            llamadas.append(model_uri)
        if liberar is not None:
            liberar.wait(timeout=10)
        time.sleep(demora)
        return ModeloCargado(pipeline=pipeline, limpieza=limpieza, model_uri=model_uri,
                             archivo_codigo="falso.py", sha256_codigo="0" * 64,
                             versiones_distintas={})
    return cargar
