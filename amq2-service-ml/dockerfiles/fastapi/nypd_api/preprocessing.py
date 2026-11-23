"""Preparación de registros NYPD originales para el pipeline de MLflow.

Convierte los registros validados por Pydantic en el DataFrame de 15
columnas que espera el pipeline `prep` + `model`, aplicando la misma
secuencia que `train_nypd.obtener_datos()`:

1. los valores "" y "(null)" del CSV se tratan como faltantes
   (`read_csv(..., na_values=["(null)", ""])`);
2. HOUSING_PSA y TRANSIT_DISTRICT se convierten a número, como los leía
   `read_csv`, para que el transformer produzca las mismas claves de texto
   ("1251.0") que aprendió en entrenamiento;
3. se ejecuta `limpieza_deterministica` sin modificarla;
4. se descartan, informando el motivo, los registros con variables críticas
   faltantes (`dropna(subset=CRITICAS)`);
5. se devuelven los 15 PREDICTORES en el orden y con los tipos de
   entrenamiento.

`limpieza_deterministica` no se importa aquí: se recibe como parámetro. En
producción proviene de la copia de `nypd_features.py` incluida en los
artefactos del modelo cargado, de modo que siempre se usa el código con el
que ese modelo fue entrenado.

No se aplica el filtro de período de RPT_DT del entrenamiento (01/01/2026 al
30/06/2026): definía la población de entrenamiento, no la limpieza.
"""
import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from nypd_api.schemas import ErrorRegistro, RegistroNYPD

Limpieza = Callable[[pd.DataFrame], pd.DataFrame]

# Copia de PREDICTORES de mlflow_work/train_nypd.py (mismo orden). Una
# prueba verifica que ambas listas coincidan.
PREDICTORES = [
    "LATITUDE", "LONGITUDE", "DEMORA_REPORTE_DIAS",
    "CMPLNT_FR_MONTH", "CMPLNT_FR_DOW", "CMPLNT_FR_HOUR",
    "CRM_ATPT_CPTD_CD", "LOC_OF_OCCUR_DESC", "PREM_TYP_DESC",
    "HADEVELOPT", "STATION_NAME", "PARKS_NM",
    "HOUSING_PSA", "TRANSIT_DISTRICT", "JURIS_DESC",
]

# CRITICAS de train_nypd.py sin el target LAW_CAT_CD (mismo orden).
CRITICAS = ["LATITUDE", "LONGITUDE", "CMPLNT_FR_MONTH",
            "CMPLNT_FR_DOW", "CMPLNT_FR_HOUR", "DEMORA_REPORTE_DIAS"]

NUMERICAS = [c for c in PREDICTORES if c in CRITICAS]

# Tipos que produce train_nypd.obtener_datos() sobre el CSV completo
# (pandas 3.1.1). Dependen de los datos: mes, día y demora quedan float64
# porque hubo fechas anuladas; la hora queda int32 porque ninguna fue
# inválida; los categóricos son el tipo str de pandas 3. En un lote chico
# pandas inferiría otros tipos (int, object), por eso se fijan.
# Verificado por tests/test_equivalencia_entrenamiento.py.
TIPOS_ENTRENAMIENTO = {
    "LATITUDE": "float64",
    "LONGITUDE": "float64",
    "DEMORA_REPORTE_DIAS": "float64",
    "CMPLNT_FR_MONTH": "float64",
    "CMPLNT_FR_DOW": "float64",
    "CMPLNT_FR_HOUR": "int32",
    "CRM_ATPT_CPTD_CD": "str",
    "LOC_OF_OCCUR_DESC": "str",
    "PREM_TYP_DESC": "str",
    "HADEVELOPT": "str",
    "STATION_NAME": "str",
    "PARKS_NM": "str",
    "HOUSING_PSA": "float64",
    "TRANSIT_DISTRICT": "float64",
    "JURIS_DESC": "str",
}

CODIGOS_NUMERICOS = ["HOUSING_PSA", "TRANSIT_DISTRICT"]

COLUMNAS_CRUDAS = [
    "CMPLNT_FR_DT", "CMPLNT_FR_TM", "RPT_DT", "LATITUDE", "LONGITUDE",
    "CRM_ATPT_CPTD_CD", "LOC_OF_OCCUR_DESC", "PREM_TYP_DESC", "JURIS_DESC",
    "HADEVELOPT", "STATION_NAME", "PARKS_NM", *CODIGOS_NUMERICOS,
]

VALORES_NULOS_CSV = ("", "(null)")

_FECHA_EPOCH = pd.Timestamp("1970-01-01")


class RegistrosInvalidos(ValueError):
    """Uno o más registros no pueden prepararse para el modelo."""

    def __init__(self, errores: list[ErrorRegistro]):
        self.errores = errores
        super().__init__(f"{len(errores)} registro(s) no pueden prepararse para el modelo.")


def preparar_registros(registros: Sequence[RegistroNYPD], limpieza: Limpieza) -> pd.DataFrame:
    """Devuelve el DataFrame de PREDICTORES listo para `pipeline.predict`.

    El índice va de 0 a n-1, en el mismo orden de `registros`. Si algún
    registro no puede prepararse, lanza `RegistrosInvalidos` con el detalle
    de todos los registros rechazados.
    """
    if not registros:
        raise ValueError("Se requiere al menos un registro.")

    crudos = pd.DataFrame(
        [_a_fila_cruda(r) for r in registros], columns=COLUMNAS_CRUDAS
    )
    errores: dict[int, ErrorRegistro] = {}
    for col in CODIGOS_NUMERICOS:
        crudos[col] = [_codigo_a_numero(v, col, i, errores) for i, v in enumerate(crudos[col])]
        crudos[col] = crudos[col].astype("float64")

    limpio = limpieza(crudos)

    faltantes = limpio[CRITICAS].isna()
    for i in np.flatnonzero(faltantes.any(axis=1).to_numpy()):
        campos = [c for c in CRITICAS if faltantes.iloc[i][c]]
        _agregar_error(errores, int(i), campos, _motivo(crudos.iloc[i], limpio.iloc[i], campos))

    if errores:
        raise RegistrosInvalidos([errores[i] for i in sorted(errores)])

    # Sin faltantes en CRITICAS, la conversión de la hora a int32 es segura.
    return limpio[PREDICTORES].astype(TIPOS_ENTRENAMIENTO).reset_index(drop=True)


# ----------------------------------------------------------------------------

def _a_fila_cruda(registro: RegistroNYPD) -> dict:
    datos = registro.model_dump()
    return {
        col: None if isinstance(datos[col], str) and datos[col] in VALORES_NULOS_CSV else datos[col]
        for col in COLUMNAS_CRUDAS
    }


def _codigo_a_numero(valor, col: str, indice: int, errores: dict[int, ErrorRegistro]) -> float:
    if valor is None:
        return math.nan
    try:
        numero = float(valor)
    except (TypeError, ValueError):
        numero = math.inf  # marca de inválido
    if math.isinf(numero):
        _agregar_error(errores, indice, [col],
                       f"{col} debe ser un código numérico (por ejemplo 1251); se recibió {valor!r}.")
        return math.nan
    return numero


def _agregar_error(errores: dict[int, ErrorRegistro], indice: int, campos: list[str], motivo: str):
    if indice in errores:
        previo = errores[indice]
        errores[indice] = ErrorRegistro(indice=indice, campos=previo.campos + campos,
                                        motivo=f"{previo.motivo} {motivo}")
    else:
        errores[indice] = ErrorRegistro(indice=indice, campos=campos, motivo=motivo)


def _motivo(crudo: pd.Series, limpio: pd.Series, campos: list[str]) -> str:
    """Explicación legible. Solo diagnostica: la decisión ya la tomó la limpieza."""
    partes = []
    coords = [c for c in ("LATITUDE", "LONGITUDE") if c in campos]
    if coords:
        partes.append(f"{' y '.join(coords)}: coordenada ausente, no numérica o igual a 0 "
                      "(la limpieza la considera ubicación inválida).")
    if "CMPLNT_FR_HOUR" in campos:
        partes.append("CMPLNT_FR_TM no es una hora válida HH:MM:SS (00 a 23).")
    if pd.isna(limpio["RPT_DT"]):
        partes.append("RPT_DT no es una fecha interpretable.")
    elif "CMPLNT_FR_MONTH" in campos or "DEMORA_REPORTE_DIAS" in campos:
        partes.append(_motivo_fecha_hecho(crudo["CMPLNT_FR_DT"], limpio["RPT_DT"]))
    return " ".join(partes)


def _motivo_fecha_hecho(valor, rpt_dt: pd.Timestamp) -> str:
    fecha = pd.to_datetime(pd.Series([valor]), format="mixed", errors="coerce").iloc[0]
    if pd.isna(fecha):
        return "CMPLNT_FR_DT no es una fecha interpretable."
    if fecha == _FECHA_EPOCH:
        return "CMPLNT_FR_DT es 01/01/1970, valor que la limpieza trata como fecha nula."
    if fecha.year < 1900:
        return "CMPLNT_FR_DT tiene un año imposible que no puede corregirse de forma plausible."
    if fecha > rpt_dt:
        return "CMPLNT_FR_DT es posterior a RPT_DT."
    return "CMPLNT_FR_DT no pudo usarse tras la limpieza determinística."
