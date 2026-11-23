"""Aplicación FastAPI del clasificador de categorías legales NYPD.

Punto de entrada: `uvicorn nypd_api.main:app`.

Ciclo de vida: al iniciar se crea un único `ServicioModelo` (configurado con
MODEL_URI y MLFLOW_TRACKING_URI) y se lanza la carga del Logged Model en
segundo plano, de modo que el servidor responde a /health mientras el modelo
se descarga. El modelo se carga una sola vez y se reutiliza en todas las
solicitudes; si la carga falla, se reintenta en la siguiente predicción.

Códigos de /predict:
- 200: predicciones.
- 422: la solicitud no cumple el esquema, o algún registro no pasa la
  limpieza determinística del entrenamiento (formato `ErrorPrediccion`).
- 503: el modelo no está disponible (formato `ErrorServicio`).
- 500: falla inesperada del pipeline (formato `ErrorServicio`, sin detalles
  internos; el detalle queda en el log).
"""
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Optional

from fastapi import Body, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from nypd_api import __version__
from nypd_api.model_service import ErrorInferencia, ModeloNoDisponible, ServicioModelo
from nypd_api.preprocessing import RegistrosInvalidos
from nypd_api.schemas import (ErrorPrediccion, ErrorRegistro, ErrorServicio,
                              EstadoModelo, HealthResponse, InfoAPI,
                              PredictRequest, PredictResponse, RegistroNYPD)

logger = logging.getLogger("nypd_api")

DESCRIPCION = """
Clasifica denuncias de NYPD Complaint Data en su categoría legal
(**FELONY**, **MISDEMEANOR** o **VIOLATION**, campo `LAW_CAT_CD`).

El modelo es el pipeline Random Forest del TP de Aprendizaje de Máquina I,
registrado en MLflow como *Logged Model*. `/predict` recibe registros con los
**campos originales del CSV** y aplica la misma limpieza determinística del
entrenamiento (`limpieza_deterministica`, tomada de los artefactos del
modelo) antes de predecir.

Limitaciones: el modelo se entrenó con reportes de enero a junio de 2026 y
su F1 macro en test fue 0,46. Las predicciones pueden ser incorrectas y no
reemplazan un análisis jurídico.
"""

_REGISTRO_EJEMPLO = RegistroNYPD.model_config["json_schema_extra"]["examples"][0]

EJEMPLOS_PREDICT = {
    "un_registro": {
        "summary": "Un registro",
        "description": "Denuncia en una estación de subte, con los campos que usa el modelo.",
        "value": {"registros": [_REGISTRO_EJEMPLO]},
    },
    "lote_formato_csv": {
        "summary": "Lote con valores del CSV",
        "description": (
            'Dos registros; el segundo usa los nombres Latitude/Longitude, coma '
            'decimal y los valores "(null)" y "" tal como aparecen en el CSV.'
        ),
        "value": PredictRequest.model_config["json_schema_extra"]["examples"][0],
    },
    "registro_rechazado": {
        "summary": "Registro que se rechaza (422)",
        "description": "La hora 24:00:00 no es interpretable y CMPLNT_FR_HOUR queda vacía.",
        "value": {"registros": [{**_REGISTRO_EJEMPLO, "CMPLNT_FR_TM": "24:00:00"}]},
    },
}

RESPUESTAS_PREDICT = {
    422: {
        "model": ErrorPrediccion,
        "description": (
            "La solicitud no cumple el esquema, o algún registro no puede "
            "prepararse con la limpieza del entrenamiento. Se rechaza la "
            "solicitud completa."
        ),
        "content": {"application/json": {"examples": {
            "esquema": {
                "summary": "Falta un campo obligatorio",
                "value": {"detail": "La solicitud no cumple el esquema de entrada de /predict.",
                          "errores": [{"indice": 0, "campos": ["RPT_DT"],
                                       "motivo": "RPT_DT: Field required"}]},
            },
            "limpieza": {
                "summary": "No pasa la limpieza determinística",
                "value": ErrorPrediccion.model_config["json_schema_extra"]["examples"][0],
            },
        }}},
    },
    503: {
        "model": ErrorServicio,
        "description": "El modelo no está disponible (MODEL_URI ausente o falla de carga).",
    },
    500: {
        "model": ErrorServicio,
        "description": "Falla inesperada al ejecutar el modelo.",
        "content": {"application/json": {"example": {
            "detail": "Falló la inferencia del modelo. Consultar el log del servicio."
        }}},
    },
}


def create_app(servicio: Optional[ServicioModelo] = None) -> FastAPI:
    """Crea la aplicación. `servicio` permite inyectar uno en las pruebas."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        s = servicio or ServicioModelo.desde_entorno()
        app.state.servicio = s
        logger.info("Iniciando API; MODEL_URI=%s, tracking=%s", s.model_uri, s.tracking_uri)
        s.iniciar_carga_en_segundo_plano()
        yield

    app = FastAPI(
        title="API de clasificación legal NYPD",
        version=__version__,
        description=DESCRIPCION,
        lifespan=lifespan,
        openapi_tags=[
            {"name": "predicción", "description": "Inferencia con el modelo servido desde MLflow."},
            {"name": "servicio", "description": "Información y estado de la API."},
        ],
    )
    _registrar_manejadores(app)
    _registrar_rutas(app)
    return app


# ============================================================
# Rutas
# ============================================================

def _registrar_rutas(app: FastAPI):

    @app.get("/", response_model=InfoAPI, tags=["servicio"], summary="Información de la API")
    def raiz() -> InfoAPI:
        return InfoAPI(
            nombre=app.title,
            version=app.version,
            descripcion="Predice LAW_CAT_CD (FELONY, MISDEMEANOR o VIOLATION) "
                        "a partir de registros NYPD originales.",
            documentacion="/docs",
            rutas=["/", "/health", "/predict", "/docs", "/redoc", "/openapi.json"],
        )

    @app.get(
        "/health", response_model=HealthResponse, tags=["servicio"],
        summary="Estado del servidor y del modelo",
        description=(
            "Responde 200 siempre que el servidor funcione. `modelo.disponible` "
            "indica si puede predecir; si no, `estado` es \"degradado\" y "
            "`modelo.error` explica el motivo."
        ),
    )
    async def health(request: Request) -> HealthResponse:
        # Asíncrona: no usa el pool de hilos de las rutas síncronas, así que
        # responde aunque /predict los tenga ocupados. estado() no bloquea.
        e = request.app.state.servicio.estado()
        modelo = EstadoModelo(
            disponible=e["cargado"], cargando=e["cargando"], model_uri=e["model_uri"],
            tracking_uri=e["tracking_uri"], error=e["error"], clases=e["clases"],
            sha256_codigo=e["sha256_codigo"], versiones_distintas=e["versiones_distintas"],
        )
        return HealthResponse(servidor="ok", estado="ok" if modelo.disponible else "degradado",
                              modelo=modelo)

    @app.post(
        "/predict", response_model=PredictResponse, tags=["predicción"],
        summary="Predecir la categoría legal de denuncias NYPD",
        description=(
            "Recibe entre 1 y 1000 registros con los campos originales del CSV. "
            "Devuelve, en el mismo orden, la clase predicha y la probabilidad de "
            "cada clase. Si algún registro es inválido, se rechaza la solicitud completa."
        ),
        responses=RESPUESTAS_PREDICT,
    )
    def predecir(
        request: Request,
        solicitud: Annotated[PredictRequest, Body(openapi_examples=EJEMPLOS_PREDICT)],
    ) -> PredictResponse:
        # Función síncrona: FastAPI la ejecuta en un hilo aparte y la
        # inferencia (CPU) no bloquea el bucle de eventos.
        servicio: ServicioModelo = request.app.state.servicio
        predicciones = servicio.predecir(solicitud.registros)
        return PredictResponse(model_uri=servicio.model_uri, predicciones=predicciones)


# ============================================================
# Manejo de errores
# ============================================================

def _registrar_manejadores(app: FastAPI):

    @app.exception_handler(RequestValidationError)
    async def esquema_invalido(request: Request, exc: RequestValidationError):
        cuerpo = ErrorPrediccion(
            detail="La solicitud no cumple el esquema de entrada de /predict.",
            errores=_errores_de_validacion(exc.errors()),
        )
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                            content=cuerpo.model_dump())

    @app.exception_handler(RegistrosInvalidos)
    async def registros_invalidos(request: Request, exc: RegistrosInvalidos):
        cuerpo = ErrorPrediccion(detail=str(exc), errores=exc.errores)
        return JSONResponse(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                            content=cuerpo.model_dump())

    @app.exception_handler(ModeloNoDisponible)
    async def modelo_no_disponible(request: Request, exc: ModeloNoDisponible):
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                            content=ErrorServicio(detail=str(exc)).model_dump())

    @app.exception_handler(ErrorInferencia)
    async def error_inferencia(request: Request, exc: ErrorInferencia):
        logger.error("Error de inferencia: %s", exc, exc_info=exc)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorServicio(
                detail="Falló la inferencia del modelo. Consultar el log del servicio."
            ).model_dump(),
        )


def _errores_de_validacion(errores: list[dict]) -> list[ErrorRegistro]:
    """Convierte los errores de Pydantic/FastAPI al formato ErrorRegistro.

    Ubicaciones típicas: ("body", "registros", 1, "RPT_DT") → registro 1,
    campo RPT_DT; ("body", "registros") → error de la lista; ("body", 7) →
    JSON mal formado. Los errores de un mismo campo (por ejemplo, las
    alternativas de un Union) se agrupan.
    """
    agrupados: dict[tuple, list[str]] = {}
    for e in errores:
        loc = list(e.get("loc", []))[1:]  # sin "body"
        if len(loc) >= 2 and loc[0] == "registros" and isinstance(loc[1], int):
            indice = loc[1]
            campo = str(loc[2]) if len(loc) > 2 else None
        else:
            indice = None
            nombres = [str(x) for x in loc if isinstance(x, str)]
            campo = nombres[-1] if nombres else None
        mensaje = e.get("msg", "valor inválido")
        motivos = agrupados.setdefault((indice, campo), [])
        if mensaje not in motivos:
            motivos.append(mensaje)
    return [
        ErrorRegistro(indice=indice, campos=[campo] if campo else [],
                      motivo=f"{campo + ': ' if campo else ''}{'; '.join(motivos)}")
        for (indice, campo), motivos in agrupados.items()
    ]


if not logging.getLogger().handlers:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = create_app()
