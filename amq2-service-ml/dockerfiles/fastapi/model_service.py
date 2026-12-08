"""Carga del modelo registrado en MLflow y preparación de los registros.

El modelo se resuelve siempre por el alias configurado y nunca por un run o
identificador fijo. La preparación de cada registro aplica la misma limpieza
determinística que el entrenamiento y descarta con error los casos que el
modelo nunca vio.
"""
import logging
import math
import os
import threading

# Límites del cliente HTTP de MLflow. Con los valores por defecto (7
# reintentos, 120 s de timeout) una carga contra un MLflow caído tarda varios
# minutos; con estos falla en segundos. MLflow los lee en cada llamada, y se
# pueden sobrescribir desde el entorno del contenedor.
os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "2")
os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from nypd_features import limpieza_deterministica
from schemas import ErrorRegistro
from train_nypd import PREDICTORES, CRITICAS, TARGET

NOMBRE = os.getenv("NYPD_MODEL_NAME", "nypd_law_cat_random_forest")
ALIAS = os.getenv("NYPD_MODEL_ALIAS", "champion")
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")

CRITICAS_SIN_TARGET = [c for c in CRITICAS if c != TARGET]

# Segundos entre reintentos de la carga en segundo plano tras un fallo.
PAUSA_TRAS_FALLO = 30

logger = logging.getLogger("uvicorn.error")

# En el CSV estas columnas son numéricas y pandas las lee como float, así que
# el modelo aprendió sus categorías con el formato "34.0" o "73629.0". Un valor
# como "34" sería para el modelo una categoría que nunca vio.
CODIGOS_NUMERICOS = ("HOUSING_PSA", "TRANSIT_DISTRICT")

# Textos que el entrenamiento lee como faltantes (na_values de train_nypd.py).
VALORES_NULOS_CSV = ("", "(null)")

EXPLICACION_NAN = {
    "LATITUDE": "latitud ausente o igual a cero",
    "LONGITUDE": "longitud ausente o igual a cero",
    "CMPLNT_FR_MONTH": "fecha del hecho inválida",
    "CMPLNT_FR_DOW": "fecha del hecho inválida",
    "CMPLNT_FR_HOUR": "hora del hecho inválida",
    "DEMORA_REPORTE_DIAS": "fecha del hecho posterior a la de reporte o inválida",
}


def cargar_desde_mlflow():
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
    metricas, metadatos = separar_etiquetas(etiquetas)
    return {
        "modelo": modelo,
        "version": str(version.version),
        "run_id": run_id,
        "hiperparametros": hiperparametros,
        "metricas": metricas,
        "metadatos": metadatos,
    }


class EstadoModelo:
    """Guarda el modelo cargado y sus metadatos, protegido por un candado.

    Hay dos candados: `_lock` protege los datos del modelo y solo se toma un
    instante, para leerlos o reemplazarlos; `_lock_carga` asegura que haya una
    sola carga a la vez. La carga ocurre fuera de `_lock`, así que el modelo
    anterior sigue sirviendo predicciones mientras se carga uno nuevo, y si la
    carga falla, no se toca.
    """

    def __init__(self, cargador=cargar_desde_mlflow,
                 pausa_tras_fallo=PAUSA_TRAS_FALLO):
        self._lock = threading.Lock()
        self._lock_carga = threading.Lock()
        self._cargador = cargador
        self.pausa_tras_fallo = pausa_tras_fallo
        self._detener = threading.Event()
        self._hilo = None
        self.cargando = False
        self.error = None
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

    def cargar(self, solo_si_falta=False):
        """Carga la versión vigente del alias y reemplaza la actual.

        Espera a que termine cualquier otra carga en curso. Con
        `solo_si_falta=True` no vuelve a cargar si, mientras esperaba, otra
        carga ya dejó un modelo disponible. Si la carga falla, el modelo
        anterior se conserva, el error queda en `self.error` y se relanza.
        """
        with self._lock_carga:
            if solo_si_falta and self.esta_cargado():
                return self.version
            self.cargando = True
            try:
                datos = self._cargador()
                with self._lock:
                    self.modelo = datos["modelo"]
                    self.version = datos["version"]
                    self.run_id = datos["run_id"]
                    self.hiperparametros = datos["hiperparametros"]
                    self.metricas = datos["metricas"]
                    self.metadatos = datos["metadatos"]
                    self.error = None
            except Exception as exc:
                self.error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self.cargando = False
            return datos["version"]

    def iniciar_carga_en_segundo_plano(self):
        """Carga el modelo sin bloquear el arranque de la API.

        Si la carga falla (por ejemplo, MLflow todavía no responde o no hay
        versión con el alias), se reintenta cada `pausa_tras_fallo` segundos
        hasta lograrlo. Una vez cargado, el hilo termina: los cambios de
        versión posteriores llegan por /model/reload.
        """
        if self._hilo is not None and self._hilo.is_alive():
            return self._hilo
        self._detener.clear()
        self._hilo = threading.Thread(
            target=self._cargar_hasta_lograrlo, name="carga-modelo", daemon=True
        )
        self._hilo.start()
        return self._hilo

    def detener(self):
        """Corta los reintentos en segundo plano (al apagar la API)."""
        self._detener.set()

    def _cargar_hasta_lograrlo(self):
        while not self._detener.is_set() and not self.esta_cargado():
            try:
                version = self.cargar(solo_si_falta=True)
                logger.info("Modelo %s@%s versión %s cargado.", NOMBRE, ALIAS, version)
            except Exception as exc:
                logger.warning(
                    "No se pudo cargar el modelo: %s. Próximo intento en %s s.",
                    exc, self.pausa_tras_fallo,
                )
                self._detener.wait(self.pausa_tras_fallo)

    def resumen(self):
        """Estado de carga y disponibilidad del modelo, para /health."""
        with self._lock:
            cargado = self.modelo is not None
            version = self.version if cargado else None
        return {
            "model_loaded": cargado,
            "model_loading": self.cargando,
            "model_version": version,
            "model_error": self.error,
        }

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


class RegistrosInvalidos(ValueError):
    """Uno o más registros no pueden prepararse para el modelo.

    Hereda de ValueError para que el manejo previo (422) siga valiendo; además
    guarda en `errores` el detalle de cada registro rechazado.
    """

    def __init__(self, errores):
        self.errores = errores
        resumen = "; ".join(f"registro {e.indice}: {e.motivo}" for e in errores)
        super().__init__(f"{len(errores)} registro(s) inválido(s). {resumen}")


def normalizar_codigo(valor):
    """Lleva un código numérico al formato con que lo vio el modelo ("34.0").

    Los valores vacíos o "(null)" cuentan como faltantes, igual que en la
    lectura del CSV del entrenamiento. Un valor que no es numérico se rechaza
    con ValueError: el modelo nunca vio esa categoría.
    """
    if valor is None:
        return None
    texto = valor.strip() if isinstance(valor, str) else valor
    if texto in VALORES_NULOS_CSV:
        return None
    try:
        numero = float(texto)
    except (TypeError, ValueError):
        numero = math.inf  # marca de inválido
    if math.isnan(numero):
        return None
    if math.isinf(numero):
        raise ValueError(
            f"debe ser un código numérico (por ejemplo 34); se recibió {valor!r}."
        )
    return str(numero)


def _agregar_error(errores, indice, campos, motivo):
    """Acumula los problemas de un mismo registro en un único ErrorRegistro."""
    if indice in errores:
        previo = errores[indice]
        errores[indice] = ErrorRegistro(
            indice=indice,
            campos=previo.campos + campos,
            motivo=f"{previo.motivo}; {motivo}",
        )
    else:
        errores[indice] = ErrorRegistro(indice=indice, campos=campos, motivo=motivo)


def preparar(registros):
    """Prepara registros crudos como lo hace el entrenamiento y valida campos.

    Si algún registro no puede prepararse, lanza RegistrosInvalidos con el
    índice, los campos y el motivo de cada registro rechazado.
    """
    if not registros:
        raise ValueError("Se requiere al menos un registro.")
    df = pd.DataFrame(registros)
    errores = {}
    for col in CODIGOS_NUMERICOS:
        if col not in df.columns:
            continue
        normalizados = []
        for i, valor in enumerate(df[col]):
            try:
                normalizados.append(normalizar_codigo(valor))
            except ValueError as exc:
                _agregar_error(errores, i, [col], f"{col} {exc}")
                normalizados.append(None)
        df[col] = pd.Series(normalizados, index=df.index, dtype="object")
    for col in PREDICTORES:
        if col not in df.columns:
            df[col] = None
    df = limpieza_deterministica(df)
    faltantes = df[CRITICAS_SIN_TARGET].isna()
    for i in np.flatnonzero(faltantes.any(axis=1).to_numpy()):
        campos = [c for c in CRITICAS_SIN_TARGET if faltantes.iloc[i][c]]
        motivo = "; ".join(
            f"{c}: {EXPLICACION_NAN.get(c, 'valor inválido')}" for c in campos
        )
        _agregar_error(errores, int(i), campos, motivo)
    if errores:
        raise RegistrosInvalidos([errores[i] for i in sorted(errores)])
    return df[PREDICTORES].copy()
