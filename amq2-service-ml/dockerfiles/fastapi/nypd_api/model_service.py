"""Carga del Logged Model de MLflow e inferencia.

`cargar_desde_mlflow()` descarga los artefactos del modelo indicado por
MODEL_URI a una carpeta local y lo carga desde ahí. Conocer esa carpeta
permite verificar que `limpieza_deterministica` provenga de la copia de
`nypd_features.py` incluida en los artefactos (`code/`), es decir, del
mismo código con el que se entrenó ese modelo, y comparar las versiones de
su `requirements.txt` con las instaladas.

`ServicioModelo` carga el modelo una sola vez, de forma perezosa y segura
entre hilos, y lo reutiliza en todas las solicitudes. Si la carga falla, el
error queda registrado y se reintenta en la siguiente solicitud.

Errores:
- `ModeloNoDisponible`: falta MODEL_URI o no se pudo cargar/validar el
  modelo (la API responderá 503).
- `RegistrosInvalidos` (de preprocessing): algún registro no puede
  prepararse (422). Se propaga sin cambios.
- `ErrorInferencia`: falla inesperada al ejecutar el pipeline (500).

Seguridad: el modelo se serializó con cloudpickle; cargar solo modelos de
fuentes confiables.
"""
import hashlib
import logging
import sys
import tempfile
import threading
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Optional, Sequence, get_args

import numpy as np

from nypd_api.config import Configuracion
from nypd_api.preprocessing import Limpieza, preparar_registros
from nypd_api.schemas import (ClaseLegal, PrediccionRegistro,
                              ProbabilidadesClase, RegistroNYPD)

logger = logging.getLogger(__name__)

CLASES: tuple[str, ...] = get_args(ClaseLegal)
ETAPAS_ESPERADAS = ["prep", "model"]
FUNCION_LIMPIEZA = "limpieza_deterministica"

# Nombre en requirements.txt del modelo → paquete instalado equivalente.
_EQUIVALENTES = {"mlflow": ("mlflow", "mlflow-skinny")}


class ModeloNoDisponible(RuntimeError):
    """El modelo no está configurado, no pudo cargarse o no cumple el contrato."""


class ErrorInferencia(RuntimeError):
    """Falla inesperada al ejecutar el pipeline sobre datos ya preparados."""


@dataclass(frozen=True)
class ModeloCargado:
    pipeline: object
    limpieza: Limpieza
    model_uri: str
    archivo_codigo: str
    sha256_codigo: str
    versiones_distintas: dict[str, tuple[str, Optional[str]]]


Cargador = Callable[[str, str], ModeloCargado]


# ============================================================
# Carga desde MLflow
# ============================================================

def cargar_desde_mlflow(model_uri: str, tracking_uri: str) -> ModeloCargado:
    """Descarga, carga y verifica el Logged Model. Lanza `ModeloNoDisponible`."""
    try:
        import mlflow
        import mlflow.sklearn

        # La URI se fija en cada carga y también como registry URI: MLflow
        # guarda ambas como estado global del proceso y una carga anterior
        # contra otro servidor no debe influir en esta.
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_registry_uri(tracking_uri)
        destino = tempfile.mkdtemp(prefix="nypd_model_")
        local = Path(mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri, dst_path=destino, tracking_uri=tracking_uri
        ))
        codigo = local / "code"

        # Si un módulo con el mismo nombre ya estaba importado (otra copia o
        # una carga anterior), el unpickler lo reutilizaría. Se descarta para
        # que la clase del pipeline se resuelva desde los artefactos.
        for archivo in codigo.glob("*.py"):
            sys.modules.pop(archivo.stem, None)

        pipeline = mlflow.sklearn.load_model(str(local))
    except ModeloNoDisponible:
        raise
    except Exception as exc:  # noqa: BLE001 - se informa cualquier causa de falla
        raise ModeloNoDisponible(
            f"No se pudo cargar el modelo {model_uri} desde {tracking_uri}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    limpieza, archivo = _limpieza_de_los_artefactos(pipeline, codigo, model_uri)
    distintas = _versiones_distintas(local / "requirements.txt")
    if distintas:
        logger.warning("Versiones distintas a las del modelo %s: %s", model_uri, distintas)
    return ModeloCargado(
        pipeline=pipeline,
        limpieza=limpieza,
        model_uri=model_uri,
        archivo_codigo=str(archivo),
        sha256_codigo=hashlib.sha256(archivo.read_bytes()).hexdigest(),
        versiones_distintas=distintas,
    )


def _limpieza_de_los_artefactos(pipeline, codigo: Path, model_uri: str):
    etapas = list(getattr(pipeline, "named_steps", {}))
    if etapas != ETAPAS_ESPERADAS:
        raise ModeloNoDisponible(
            f"El modelo {model_uri} no tiene las etapas {ETAPAS_ESPERADAS} (tiene {etapas})."
        )
    modulo = sys.modules.get(type(pipeline.named_steps["prep"]).__module__)
    archivo = Path(getattr(modulo, "__file__", "") or "")
    if not archivo.is_file() or archivo.resolve().parent != codigo.resolve():
        raise ModeloNoDisponible(
            f"El transformador del modelo {model_uri} no proviene de los artefactos "
            f"({codigo}), sino de {archivo or 'un módulo desconocido'}."
        )
    limpieza = getattr(modulo, FUNCION_LIMPIEZA, None)
    if not callable(limpieza):
        raise ModeloNoDisponible(
            f"{archivo.name} del modelo {model_uri} no define {FUNCION_LIMPIEZA}()."
        )
    return limpieza, archivo


def _versiones_distintas(requirements: Path) -> dict[str, tuple[str, Optional[str]]]:
    distintas = {}
    if not requirements.is_file():
        return distintas
    for linea in requirements.read_text().splitlines():
        linea = linea.split("#")[0].strip()
        if "==" not in linea:
            continue
        nombre, requerida = (p.strip() for p in linea.split("==", 1))
        instalada = None
        for candidato in _EQUIVALENTES.get(nombre.lower(), (nombre,)):
            try:
                instalada = version(candidato)
                break
            except PackageNotFoundError:
                continue
        if instalada != requerida:
            distintas[nombre] = (requerida, instalada)
    return distintas


# ============================================================
# Servicio
# ============================================================

class ServicioModelo:
    """Mantiene el modelo cargado y ejecuta la inferencia."""

    def __init__(self, model_uri: Optional[str], tracking_uri: str,
                 cargador: Cargador = cargar_desde_mlflow):
        self.model_uri = model_uri
        self.tracking_uri = tracking_uri
        self._cargador = cargador
        self._modelo: Optional[ModeloCargado] = None
        self._error: Optional[str] = None
        self._lock = threading.Lock()
        self._carga_en_curso = False

    @classmethod
    def desde_entorno(cls) -> "ServicioModelo":
        conf = Configuracion.desde_entorno()
        return cls(conf.model_uri, conf.tracking_uri)

    @property
    def modelo(self) -> Optional[ModeloCargado]:
        return self._modelo

    def cargar(self) -> ModeloCargado:
        """Carga el modelo si todavía no está cargado. Lanza `ModeloNoDisponible`."""
        if self._modelo is not None:
            return self._modelo
        with self._lock:
            if self._modelo is not None:
                return self._modelo
            try:
                if not self.model_uri:
                    raise ModeloNoDisponible(
                        "El modelo no está cargado: MODEL_URI no está configurada."
                    )
                modelo = self._cargador(self.model_uri, self.tracking_uri)
                _validar_clases(modelo)
            except ModeloNoDisponible as exc:
                self._error = str(exc)
                logger.error("%s", exc)
                raise
            self._modelo, self._error = modelo, None
            logger.info("Modelo %s cargado (código %s, sha256 %s).",
                        modelo.model_uri, modelo.archivo_codigo, modelo.sha256_codigo[:12])
            return modelo

    def iniciar_carga_en_segundo_plano(self) -> threading.Thread:
        """Inicia la carga sin bloquear el arranque del servidor.

        Mientras dura, `estado()["cargando"]` es True. Si falla, el error
        queda registrado y la carga se reintenta en la próxima solicitud.
        """
        self._carga_en_curso = True

        def tarea():
            try:
                self.cargar()
            except ModeloNoDisponible:
                pass  # ya registrado en self._error y en el log
            finally:
                self._carga_en_curso = False

        hilo = threading.Thread(target=tarea, name="carga-modelo", daemon=True)
        hilo.start()
        return hilo

    def estado(self) -> dict:
        """Resumen para /health."""
        m = self._modelo
        return {
            "model_uri": self.model_uri,
            "tracking_uri": self.tracking_uri,
            "cargado": m is not None,
            "cargando": m is None and (self._carga_en_curso or self._lock.locked()),
            "error": self._error,
            "clases": list(m.pipeline.classes_) if m else None,
            "sha256_codigo": m.sha256_codigo if m else None,
            "versiones_distintas": m.versiones_distintas if m else None,
        }

    def predecir(self, registros: Sequence[RegistroNYPD]) -> list[PrediccionRegistro]:
        """Prepara los registros y devuelve clase y probabilidades por registro."""
        modelo = self.cargar()
        x = preparar_registros(registros, modelo.limpieza)  # RegistrosInvalidos se propaga
        try:
            probas = np.asarray(modelo.pipeline.predict_proba(x))
            etiquetas = np.asarray(modelo.pipeline.predict(x))
        except Exception as exc:  # noqa: BLE001
            raise ErrorInferencia(
                f"Falló la inferencia del modelo {modelo.model_uri}: {type(exc).__name__}: {exc}"
            ) from exc

        clases = [str(c) for c in modelo.pipeline.classes_]
        if probas.shape != (len(registros), len(clases)):
            raise ErrorInferencia(
                f"predict_proba devolvió forma {probas.shape}; se esperaba "
                f"({len(registros)}, {len(clases)})."
            )
        mayor = [clases[i] for i in np.argmax(probas, axis=1)]
        if [str(e) for e in etiquetas] != mayor:
            raise ErrorInferencia("predict no coincide con la clase de mayor predict_proba.")

        columna = {c: i for i, c in enumerate(clases)}
        return [
            PrediccionRegistro(
                indice=i,
                CMPLNT_NUM=None if r.CMPLNT_NUM is None else str(r.CMPLNT_NUM),
                prediccion=mayor[i],
                probabilidades=ProbabilidadesClase(
                    **{c: float(probas[i, columna[c]]) for c in CLASES}
                ),
            )
            for i, r in enumerate(registros)
        ]


def _validar_clases(modelo: ModeloCargado):
    clases = [str(c) for c in getattr(modelo.pipeline, "classes_", [])]
    if sorted(clases) != sorted(CLASES):
        raise ModeloNoDisponible(
            f"El modelo {modelo.model_uri} tiene clases {clases}; se esperaban {list(CLASES)}."
        )
