"""Esquemas de entrada y salida de la API de predicción del modelo NYPD.

Los nombres de los campos reproducen las columnas del dataset de origen, en
mayúscula, para que la preparación interna sea idéntica a la del entrenamiento.
"""
from typing import Optional, Union

from pydantic import BaseModel, Field


class RegistroNYPD(BaseModel):
    """Registro crudo de una denuncia, con los campos que consume el modelo."""

    CMPLNT_FR_DT: str = Field(
        description="Fecha del hecho. Se acepta MM/DD/YYYY o un formato ISO 8601.",
        examples=["03/02/2026"],
    )
    CMPLNT_FR_TM: str = Field(
        description="Hora del hecho en formato HH:MM:SS.",
        examples=["00:08:00"],
    )
    RPT_DT: str = Field(
        description="Fecha en que se reportó la denuncia, en el mismo formato "
        "que CMPLNT_FR_DT.",
        examples=["03/02/2026"],
    )
    LATITUDE: float = Field(
        description="Latitud de la ubicación del hecho.",
        examples=[40.526814],
    )
    LONGITUDE: float = Field(
        description="Longitud de la ubicación del hecho.",
        examples=[-74.177565],
    )
    CRM_ATPT_CPTD_CD: Optional[str] = Field(
        default=None,
        description="Indica si el delito fue completado (COMPLETED) o "
        "intentado (ATTEMPTED).",
        examples=["COMPLETED"],
    )
    LOC_OF_OCCUR_DESC: Optional[str] = Field(
        default=None,
        description="Posición del lugar donde ocurrió el hecho respecto del "
        "domicilio, como FRONT OF o INSIDE.",
        examples=["FRONT OF"],
    )
    PREM_TYP_DESC: Optional[str] = Field(
        default=None,
        description="Descripción del tipo de lugar donde ocurrió el hecho.",
        examples=["RESIDENCE-HOUSE"],
    )
    HADEVELOPT: Optional[str] = Field(
        default=None,
        description="Nombre del desarrollo de vivienda pública, si aplica.",
        examples=["MARLBORO"],
    )
    STATION_NAME: Optional[str] = Field(
        default=None,
        description="Nombre de la estación de tránsito, si aplica.",
        examples=["STILLWELL AVENUE-CONEY ISLAND"],
    )
    PARKS_NM: Optional[str] = Field(
        default=None,
        description="Nombre del parque, si aplica.",
        examples=["BILL BROWN PLAYGROUND"],
    )
    HOUSING_PSA: Optional[Union[int, float, str]] = Field(
        default=None,
        description="Código numérico del sector de policía de vivienda. Se "
        "acepta como número o como texto (73629, 73629.0 o \"73629\"); la API "
        "lo lleva al mismo formato que se usó en el entrenamiento.",
        examples=[73629],
    )
    TRANSIT_DISTRICT: Optional[Union[int, float, str]] = Field(
        default=None,
        description="Código numérico del distrito de tránsito. Se acepta como "
        "número o como texto (34, 34.0 o \"34\"); la API lo lleva al mismo "
        "formato que se usó en el entrenamiento.",
        examples=[34],
    )
    JURIS_DESC: Optional[str] = Field(
        default=None,
        description="Descripción de la jurisdicción policial.",
        examples=["N.Y. POLICE DEPT"],
    )


class RespuestaPredict(BaseModel):
    """Resultado de una predicción sobre un único registro."""

    predicted_class: str = Field(
        description="Categoría legal predicha por el modelo."
    )
    probabilities: dict[str, float] = Field(
        description="Probabilidad estimada para cada categoría, en el orden "
        "de las clases del modelo."
    )
    model_name: str = Field(description="Nombre del modelo registrado en MLflow.")
    model_version: str = Field(
        description="Versión del modelo usada para la predicción."
    )


class RespuestaPredictBatch(BaseModel):
    """Resultado de una predicción sobre un lote de registros."""

    predictions: list[RespuestaPredict] = Field(
        description="Predicciones en el mismo orden en que se enviaron los "
        "registros."
    )


class ErrorRegistro(BaseModel):
    """Motivo por el que un registro de la solicitud no puede procesarse."""

    indice: int = Field(
        ge=0,
        description="Posición del registro rechazado en la solicitud (desde 0).",
    )
    campos: list[str] = Field(
        description="Campos involucrados: el campo de entrada inválido o, si el "
        "registro no pasó la limpieza determinística, las variables críticas "
        "que quedaron sin valor (por ejemplo, DEMORA_REPORTE_DIAS o "
        "CMPLNT_FR_HOUR)."
    )
    motivo: str = Field(description="Explicación legible del rechazo.")


class RespuestaModelo(BaseModel):
    """Descripción del modelo que la API tiene cargado."""

    name: str = Field(description="Nombre del modelo registrado en MLflow.")
    alias: str = Field(description="Alias que la API usa para elegir la versión.")
    version: str = Field(description="Versión del modelo cargada.")
    training_run_id: str = Field(description="Run de MLflow que entrenó el modelo.")
    hyperparameters: dict = Field(
        description="Parámetros registrados en el run de entrenamiento."
    )
    metrics: dict[str, float] = Field(
        description="Métricas de validación cruzada (cv_) y de test (test_) "
        "guardadas con la versión."
    )
    metadata: dict[str, str] = Field(
        description="Otros datos de la versión: runs de entrenamiento y "
        "evaluación y huella del dataset."
    )
