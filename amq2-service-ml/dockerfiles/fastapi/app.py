"""API REST que sirve el modelo NYPD de clasificación de denuncias.

La aplicación intenta cargar el modelo registrado en MLflow al arrancar. Si el
modelo todavía no existe, la API levanta igual y responde 503 en los puntos de
predicción hasta que se recargue con el endpoint de administración.
"""
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from schemas import (
    RegistroNYPD,
    RespuestaModelo,
    RespuestaPredict,
    RespuestaPredictBatch,
)
from model_service import ALIAS, NOMBRE, EstadoModelo, RegistrosInvalidos

logger = logging.getLogger("uvicorn.error")

estado = EstadoModelo()

DESCRIPCION = """
Servicio que expone el modelo de clasificación de denuncias del NYPD
entrenado en el trabajo práctico de Aprendizaje de Máquina I.

El modelo predice la categoría legal con la que el NYPD registró una denuncia
(VIOLATION, MISDEMEANOR o FELONY) a partir del contexto del hecho: fecha,
hora, ubicación y tipo de lugar. La categoría predicha reproduce la
clasificación que figura en el registro policial y no constituye una decisión
judicial ni una medición de la gravedad real del hecho.

Sobre el conjunto de prueba reservado, el modelo alcanzó un F1 macro de
0,4601, una balanced accuracy de 0,4920 y un accuracy de 0,4775. El conjunto
de prueba no participó de la búsqueda de hiperparámetros y se usó una única
vez para reportar esos valores.

Los campos de entrada usan los nombres de columna del dataset de origen. Las
fechas se envían en formato MM/DD/YYYY o ISO 8601 y la hora en HH:MM:SS. Los
campos opcionales pueden omitirse o enviarse como null.

El endpoint de recarga del modelo no pide autenticación. Alcanza para este
entorno de práctica, donde la API corre en una red local, pero no debería
exponerse así en un despliegue real.
"""

ETIQUETAS = [
    {"name": "prediccion", "description": "Predicción sobre registros de denuncias."},
    {
        "name": "administracion",
        "description": "Consulta y recarga del modelo que sirve la API.",
    },
    {"name": "estado", "description": "Estado general del servicio."},
]


@asynccontextmanager
async def lifespan(_app):
    """Carga el modelo al arrancar y tolera que todavía no exista."""
    try:
        version = estado.cargar()
        logger.info("Modelo %s@%s versión %s cargado.", NOMBRE, ALIAS, version)
    except Exception as exc:
        logger.warning("La API arrancó sin modelo: %s", exc)
    yield


app = FastAPI(
    title="API de predicción de categoría legal NYPD",
    description=DESCRIPCION,
    version="1.0.0",
    lifespan=lifespan,
    openapi_tags=ETIQUETAS,
)


def _respuesta(prediccion, probabilidad, clases, version):
    """Arma la respuesta de una predicción con clases y probabilidades."""
    return RespuestaPredict(
        predicted_class=str(prediccion),
        probabilities={str(c): float(p) for c, p in zip(clases, probabilidad)},
        model_name=NOMBRE,
        model_version=version,
    )


def _registros_invalidos(exc):
    """Respuesta 422 con el resumen en `detail` y el detalle por registro.

    `detail` sigue siendo un texto, como en el resto de los 422 de la API;
    `errores` agrega el índice, los campos y el motivo de cada rechazo.
    """
    return JSONResponse(
        status_code=422,
        content={
            "detail": str(exc),
            "errores": [e.model_dump() for e in exc.errores],
        },
    )


@app.get("/", tags=["estado"])
def raiz():
    """Nombre del servicio, versión y enlace a la documentación OpenAPI."""
    return {
        "servicio": "API de predicción de categoría legal NYPD",
        "version": app.version,
        "documentacion": "/docs",
    }


@app.get("/health", tags=["estado"])
def salud():
    """Estado del servicio y disponibilidad del modelo."""
    return {"status": "ok", "model_loaded": estado.esta_cargado()}


@app.get("/model", response_model=RespuestaModelo, tags=["administracion"])
def describir_modelo():
    """Metadatos del modelo cargado: versión, run, hiperparámetros y métricas."""
    if not estado.esta_cargado():
        raise HTTPException(
            status_code=503,
            detail="No hay modelo cargado. Ejecutar el DAG de entrenamiento o "
            "esperar a que exista una versión con el alias champion.",
        )
    return RespuestaModelo(
        name=NOMBRE,
        alias=ALIAS,
        version=estado.version,
        training_run_id=estado.run_id or "",
        hyperparameters=estado.hiperparametros,
        metrics=estado.metricas,
        metadata=estado.metadatos,
    )


@app.post("/predict", response_model=RespuestaPredict, tags=["prediccion"])
def predecir(registro: RegistroNYPD):
    """Predice la categoría legal de una única denuncia."""
    if not estado.esta_cargado():
        raise HTTPException(status_code=503, detail="No hay modelo cargado.")
    try:
        preds, probas, clases, version = estado.predecir([registro.model_dump()])
    except RegistrosInvalidos as exc:
        return _registros_invalidos(exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return _respuesta(preds[0], probas[0], clases, version)


@app.post("/predict/batch", response_model=RespuestaPredictBatch, tags=["prediccion"])
def predecir_lote(registros: list[RegistroNYPD]):
    """Predice la categoría legal de un lote de denuncias."""
    if not registros:
        raise HTTPException(
            status_code=422,
            detail="El lote debe tener al menos un registro.",
        )
    if len(registros) > 1000:
        raise HTTPException(
            status_code=422,
            detail="El lote supera el máximo de 1000 registros por petición.",
        )
    if not estado.esta_cargado():
        raise HTTPException(status_code=503, detail="No hay modelo cargado.")
    try:
        preds, probas, clases, version = estado.predecir(
            [r.model_dump() for r in registros]
        )
    except RegistrosInvalidos as exc:
        return _registros_invalidos(exc)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return RespuestaPredictBatch(
        predictions=[
            _respuesta(p, pr, clases, version) for p, pr in zip(preds, probas)
        ]
    )


@app.post("/model/reload", tags=["administracion"])
def recargar_modelo():
    """Resuelve de nuevo el alias y carga la versión vigente del modelo.

    No pide autenticación: lo usa el DAG de entrenamiento desde la red interna
    de Docker después de publicar una versión nueva.
    """
    try:
        version = estado.cargar()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"No se pudo cargar el modelo: {exc}",
        )
    return {
        "status": "ok",
        "model_name": NOMBRE,
        "model_alias": ALIAS,
        "model_version": version,
    }
