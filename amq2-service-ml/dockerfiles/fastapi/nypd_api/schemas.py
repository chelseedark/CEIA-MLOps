"""Esquemas Pydantic de entrada y salida del endpoint /predict.

La API recibe registros originales del dataset NYPD Complaint Data (los
mismos campos y formatos del CSV) y no las 15 variables preparadas. La
limpieza determinística del entrenamiento (`limpieza_deterministica` de
`nypd_features.py`) se aplica después, en el preprocesamiento.

Criterio de validación: Pydantic controla presencia y tipo de los campos.
No restringe valores de categorías ni formatos que la limpieza del
entrenamiento interpreta por su cuenta, para no rechazar registros que el
modelo sí acepta. Los registros que tras la limpieza quedan con variables
críticas faltantes se rechazan en el preprocesamiento, igual que en
`train_nypd.py` (`dropna(subset=CRITICAS)`).

Referencia del contrato: amq2-service-ml/mlflow_work/CONTRATO_INFERENCIA.md.
"""
from typing import Literal, Optional, Union

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

MAX_REGISTROS_POR_SOLICITUD = 1000

ClaseLegal = Literal["FELONY", "MISDEMEANOR", "VIOLATION"]

_NOTA_NULO = (
    " Opcional: si falta o es null se trata como en el entrenamiento. "
    'Los valores "" y "(null)" del CSV equivalen a null.'
)


# ============================================================
# ENTRADA
# ============================================================

class RegistroNYPD(BaseModel):
    """Denuncia NYPD con los campos originales del CSV que usa el modelo.

    Se aceptan campos adicionales del CSV (por ejemplo, una fila completa),
    pero se ignoran. En particular, LAW_CAT_CD, OFNS_DESC, PD_CD y KY_CD no
    intervienen en la predicción.
    """

    model_config = ConfigDict(
        extra="ignore",
        str_strip_whitespace=False,
        json_schema_extra={
            "examples": [
                {
                    "CMPLNT_NUM": "321141941",
                    "CMPLNT_FR_DT": "03/14/2026",
                    "CMPLNT_FR_TM": "21:30:00",
                    "RPT_DT": "03/16/2026",
                    "LATITUDE": 40.8075,
                    "LONGITUDE": -73.9453,
                    "CRM_ATPT_CPTD_CD": "COMPLETED",
                    "LOC_OF_OCCUR_DESC": "INSIDE",
                    "PREM_TYP_DESC": "TRANSIT - NYC SUBWAY",
                    "JURIS_DESC": "N.Y. TRANSIT POLICE",
                    "HADEVELOPT": None,
                    "STATION_NAME": "125 STREET",
                    "PARKS_NM": None,
                    "HOUSING_PSA": None,
                    "TRANSIT_DISTRICT": 32,
                }
            ]
        },
    )

    # --- Identificación (no se usa para predecir) --------------------------
    CMPLNT_NUM: Optional[Union[str, int]] = Field(
        default=None,
        description=(
            "Identificador de la denuncia. Opcional y no interviene en la "
            "predicción; si se envía, se devuelve en la respuesta para "
            "correlacionar resultados."
        ),
        examples=["321141941"],
    )

    # --- Campos obligatorios ------------------------------------------------
    CMPLNT_FR_DT: str = Field(
        ...,
        min_length=1,
        description=(
            "Fecha de ocurrencia del hecho, formato del CSV MM/DD/YYYY "
            "(también se interpreta ISO YYYY-MM-DD). Con fechas ambiguas se "
            "toma el mes primero. Se usa para derivar mes, día de la semana "
            "y demora de reporte. Se rechaza si no puede interpretarse, si "
            "es posterior a RPT_DT o si es 01/01/1970."
        ),
        examples=["03/14/2026"],
    )
    CMPLNT_FR_TM: str = Field(
        ...,
        pattern=r"^\d{2}:\d{2}:\d{2}$",
        description=(
            "Hora de ocurrencia en formato HH:MM:SS (00:00:00 a 23:59:59), "
            "como en el CSV. Se usa para derivar la hora del hecho. "
            "Valores como 24:00:00 no son interpretables y el registro "
            "se rechaza."
        ),
        examples=["21:30:00"],
    )
    RPT_DT: str = Field(
        ...,
        min_length=1,
        description=(
            "Fecha de reporte de la denuncia, mismo formato que "
            "CMPLNT_FR_DT. Junto con ella determina DEMORA_REPORTE_DIAS. "
            "El modelo se entrenó con reportes del 01/01/2026 al 30/06/2026."
        ),
        examples=["03/16/2026"],
    )
    LATITUDE: Union[float, str] = Field(
        ...,
        validation_alias=AliasChoices("LATITUDE", "Latitude"),
        description=(
            "Latitud del hecho. Número, o texto con punto o coma decimal. "
            "El valor 0 se considera ubicación inválida y el registro se "
            "rechaza. Acepta también el nombre de columna del CSV, Latitude."
        ),
        examples=[40.8075],
    )
    LONGITUDE: Union[float, str] = Field(
        ...,
        validation_alias=AliasChoices("LONGITUDE", "Longitude"),
        description=(
            "Longitud del hecho, mismas reglas que LATITUDE. Acepta también "
            "el nombre de columna del CSV, Longitude."
        ),
        examples=[-73.9453],
    )

    # --- Campos opcionales: estado y ubicación -----------------------------
    CRM_ATPT_CPTD_CD: Optional[str] = Field(
        default=None,
        description=(
            "Estado del hecho: COMPLETED o ATTEMPTED (no distingue "
            "mayúsculas). Si falta o tiene otro valor, se usa el valor más "
            "frecuente aprendido en entrenamiento." + _NOTA_NULO
        ),
        examples=["COMPLETED"],
    )
    LOC_OF_OCCUR_DESC: Optional[str] = Field(
        default=None,
        description=(
            "Ubicación respecto del establecimiento, por ejemplo INSIDE, "
            "FRONT OF, OPPOSITE OF, OUTSIDE o REAR OF. Si falta se codifica "
            "como NO_ESPECIFICADO." + _NOTA_NULO
        ),
        examples=["INSIDE"],
    )
    PREM_TYP_DESC: Optional[str] = Field(
        default=None,
        description=(
            "Tipo de establecimiento, por ejemplo STREET, "
            "RESIDENCE - APT. HOUSE o TRANSIT - NYC SUBWAY. El modelo "
            "conserva las 20 categorías más frecuentes y agrupa el resto "
            "como OTRO. Si falta se codifica como NO_ESPECIFICADO."
            + _NOTA_NULO
        ),
        examples=["TRANSIT - NYC SUBWAY"],
    )
    JURIS_DESC: Optional[str] = Field(
        default=None,
        description=(
            "Jurisdicción responsable, por ejemplo N.Y. POLICE DEPT, "
            "N.Y. TRANSIT POLICE o N.Y. HOUSING POLICE. Si falta se codifica "
            "como NO_ESPECIFICADO." + _NOTA_NULO
        ),
        examples=["N.Y. TRANSIT POLICE"],
    )

    # --- Campos opcionales estructurales (null = no aplica) ----------------
    HADEVELOPT: Optional[str] = Field(
        default=None,
        description=(
            "Desarrollo de vivienda pública donde ocurrió el hecho. "
            "Null indica que no aplica (NO_APLICA)." + _NOTA_NULO
        ),
        examples=[None],
    )
    STATION_NAME: Optional[str] = Field(
        default=None,
        description=(
            "Estación de transporte, por ejemplo 125 STREET. Null indica "
            "que no aplica (NO_APLICA)." + _NOTA_NULO
        ),
        examples=["125 STREET"],
    )
    PARKS_NM: Optional[str] = Field(
        default=None,
        description=(
            "Parque donde ocurrió el hecho, por ejemplo CENTRAL PARK. Null "
            "indica que no aplica (NO_APLICA)." + _NOTA_NULO
        ),
        examples=[None],
    )
    HOUSING_PSA: Optional[Union[int, float, str]] = Field(
        default=None,
        description=(
            "Código numérico del área de servicio policial de vivienda, "
            "por ejemplo 1251. Se acepta como número o texto y se normaliza "
            "al formato aprendido en entrenamiento. Null indica que no "
            "aplica (NO_APLICA)." + _NOTA_NULO
        ),
        examples=[None],
    )
    TRANSIT_DISTRICT: Optional[Union[int, float, str]] = Field(
        default=None,
        description=(
            "Código numérico del distrito de tránsito, por ejemplo 32. Se "
            "acepta como número o texto y se normaliza al formato aprendido "
            "en entrenamiento. Null indica que no aplica (NO_APLICA)."
            + _NOTA_NULO
        ),
        examples=[32],
    )


class PredictRequest(BaseModel):
    """Cuerpo de POST /predict: uno o más registros NYPD originales."""

    registros: list[RegistroNYPD] = Field(
        ...,
        min_length=1,
        max_length=MAX_REGISTROS_POR_SOLICITUD,
        description=(
            f"Entre 1 y {MAX_REGISTROS_POR_SOLICITUD} denuncias. Si algún "
            "registro no puede prepararse, se rechaza la solicitud completa "
            "con el detalle de cada registro inválido."
        ),
    )

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "registros": [
                        RegistroNYPD.model_config["json_schema_extra"]["examples"][0],
                        {
                            "CMPLNT_FR_DT": "05/02/2026",
                            "CMPLNT_FR_TM": "14:05:00",
                            "RPT_DT": "05/02/2026",
                            "Latitude": "40,6782",
                            "Longitude": "-73,9442",
                            "CRM_ATPT_CPTD_CD": "ATTEMPTED",
                            "LOC_OF_OCCUR_DESC": "FRONT OF",
                            "PREM_TYP_DESC": "STREET",
                            "JURIS_DESC": "N.Y. POLICE DEPT",
                            "HADEVELOPT": "(null)",
                            "HOUSING_PSA": "",
                        },
                    ]
                }
            ]
        }
    )


# ============================================================
# SALIDA
# ============================================================

class ProbabilidadesClase(BaseModel):
    """Probabilidad estimada por el Random Forest para cada categoría legal."""

    FELONY: float = Field(..., ge=0, le=1, description="Probabilidad de FELONY (delito grave).")
    MISDEMEANOR: float = Field(..., ge=0, le=1, description="Probabilidad de MISDEMEANOR (delito menor).")
    VIOLATION: float = Field(..., ge=0, le=1, description="Probabilidad de VIOLATION (infracción).")


class PrediccionRegistro(BaseModel):
    """Resultado para un registro, en el mismo orden de la solicitud."""

    indice: int = Field(..., ge=0, description="Posición del registro en la lista enviada (desde 0).")
    CMPLNT_NUM: Optional[str] = Field(
        default=None, description="Identificador recibido en la solicitud, si se envió."
    )
    prediccion: ClaseLegal = Field(
        ..., description="Categoría legal predicha (LAW_CAT_CD): la de mayor probabilidad."
    )
    probabilidades: ProbabilidadesClase


class PredictResponse(BaseModel):
    """Respuesta de POST /predict."""

    model_uri: str = Field(
        ...,
        description="URI MLflow del modelo que generó las predicciones (variable MODEL_URI).",
        examples=["models:/m-59bdc18c7d7641ad8922a123c86d0109"],
    )
    predicciones: list[PrediccionRegistro]

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "examples": [
                {
                    "model_uri": "models:/m-59bdc18c7d7641ad8922a123c86d0109",
                    "predicciones": [
                        {
                            "indice": 0,
                            "CMPLNT_NUM": "321141941",
                            "prediccion": "MISDEMEANOR",
                            "probabilidades": {
                                "FELONY": 0.31,
                                "MISDEMEANOR": 0.47,
                                "VIOLATION": 0.22,
                            },
                        },
                        {
                            "indice": 1,
                            "CMPLNT_NUM": None,
                            "prediccion": "FELONY",
                            "probabilidades": {
                                "FELONY": 0.44,
                                "MISDEMEANOR": 0.35,
                                "VIOLATION": 0.21,
                            },
                        },
                    ],
                }
            ]
        },
    )


# ============================================================
# ERRORES
# ============================================================

class ErrorRegistro(BaseModel):
    """Motivo por el que un registro (o la solicitud) no puede procesarse."""

    indice: Optional[int] = Field(
        ...,
        ge=0,
        description=(
            "Posición del registro rechazado en la solicitud. Es null cuando el "
            "error no corresponde a un registro (por ejemplo, JSON mal formado "
            "o lista vacía)."
        ),
    )
    campos: list[str] = Field(
        ...,
        description=(
            "Campos involucrados: el campo de entrada inválido o, si el registro "
            "no pasó la limpieza determinística, las variables críticas que "
            "quedaron sin valor (por ejemplo, DEMORA_REPORTE_DIAS o CMPLNT_FR_HOUR)."
        ),
    )
    motivo: str = Field(..., description="Explicación legible del rechazo.")


class ErrorPrediccion(BaseModel):
    """Respuesta 422: la solicitud no cumple el esquema o algún registro no pasa la limpieza."""

    detail: str = Field(..., description="Resumen del error.")
    errores: list[ErrorRegistro]

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "detail": "1 registro(s) no pueden prepararse para el modelo.",
                    "errores": [
                        {
                            "indice": 0,
                            "campos": ["CMPLNT_FR_HOUR"],
                            "motivo": "CMPLNT_FR_TM no es una hora válida HH:MM:SS (00 a 23).",
                        }
                    ],
                }
            ]
        }
    )


class ErrorServicio(BaseModel):
    """Respuesta 503 (modelo no disponible) o 500 (falla de inferencia)."""

    detail: str = Field(
        ...,
        description="Motivo por el que el servicio no puede predecir.",
        examples=["El modelo no está cargado: MODEL_URI no está configurada."],
    )


# ============================================================
# INFORMACIÓN Y SALUD DEL SERVICIO
# ============================================================

class InfoAPI(BaseModel):
    """Respuesta de GET /: descripción básica de la API."""

    nombre: str = Field(..., description="Nombre del servicio.")
    version: str = Field(..., description="Versión de la API.")
    descripcion: str = Field(..., description="Qué predice el servicio.")
    documentacion: str = Field(..., description="Ruta de la documentación interactiva (Swagger UI).")
    rutas: list[str] = Field(..., description="Rutas disponibles.")


class EstadoModelo(BaseModel):
    """Disponibilidad del modelo, independiente de que el servidor responda."""

    model_config = ConfigDict(protected_namespaces=())

    disponible: bool = Field(..., description="El modelo está cargado y listo para predecir.")
    cargando: bool = Field(..., description="La carga del modelo está en curso.")
    model_uri: Optional[str] = Field(..., description="Valor de MODEL_URI (null si no está configurada).")
    tracking_uri: str = Field(..., description="Servidor de tracking de MLflow utilizado.")
    error: Optional[str] = Field(..., description="Último error de carga, si lo hubo.")
    clases: Optional[list[ClaseLegal]] = Field(
        ..., description="Clases del modelo en el orden de classes_ (null si no está cargado)."
    )
    sha256_codigo: Optional[str] = Field(
        ...,
        description=(
            "SHA-256 de nypd_features.py incluido en los artefactos del modelo, "
            "de donde proviene la limpieza determinística."
        ),
    )
    versiones_distintas: Optional[dict[str, tuple[str, Optional[str]]]] = Field(
        ...,
        description=(
            "Paquetes cuya versión instalada difiere del requirements.txt del "
            "modelo: {paquete: [requerida, instalada]}. Vacío si coinciden."
        ),
    )


class HealthResponse(BaseModel):
    """Respuesta de GET /health.

    `servidor` indica que la API responde; `modelo.disponible` indica si
    puede predecir. La respuesta es 200 mientras el servidor funcione,
    aunque el modelo no esté disponible (estado "degradado").
    """

    servidor: Literal["ok"] = Field(..., description="La API está en funcionamiento.")
    estado: Literal["ok", "degradado"] = Field(
        ..., description='"ok" si el modelo está disponible; "degradado" si no puede predecir.'
    )
    modelo: EstadoModelo

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "servidor": "ok",
                    "estado": "ok",
                    "modelo": {
                        "disponible": True,
                        "cargando": False,
                        "model_uri": "models:/m-59bdc18c7d7641ad8922a123c86d0109",
                        "tracking_uri": "http://mlflow:5000",
                        "error": None,
                        "clases": ["FELONY", "MISDEMEANOR", "VIOLATION"],
                        "sha256_codigo": "<sha256 de nypd_features.py del modelo>",
                        "versiones_distintas": {},
                    },
                }
            ]
        }
    )
