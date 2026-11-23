"""Pruebas unitarias de nypd_api.preprocessing."""
import math

import pandas as pd
import pytest

from nypd_api.preprocessing import (CRITICAS, PREDICTORES, TIPOS_ENTRENAMIENTO,
                                    RegistrosInvalidos, preparar_registros)
from nypd_api.schemas import RegistroNYPD

NUMERICAS = ["LATITUDE", "LONGITUDE", "DEMORA_REPORTE_DIAS",
             "CMPLNT_FR_MONTH", "CMPLNT_FR_DOW", "CMPLNT_FR_HOUR"]
COLUMNAS_FECHA = ["CMPLNT_FR_MONTH", "CMPLNT_FR_DOW", "DEMORA_REPORTE_DIAS"]

BASE = {
    "CMPLNT_NUM": "321141941",
    "CMPLNT_FR_DT": "03/14/2026",  # sábado
    "CMPLNT_FR_TM": "21:30:00",
    "RPT_DT": "03/16/2026",
    "LATITUDE": 40.8075,
    "LONGITUDE": -73.9453,
    "CRM_ATPT_CPTD_CD": "COMPLETED",
    "LOC_OF_OCCUR_DESC": "INSIDE",
    "PREM_TYP_DESC": "TRANSIT - NYC SUBWAY",
    "JURIS_DESC": "N.Y. TRANSIT POLICE",
    "STATION_NAME": "125 STREET",
    "TRANSIT_DISTRICT": 32,
}


def registro(**cambios):
    return RegistroNYPD.model_validate({**BASE, **cambios})


def errores_de(registros, limpieza):
    with pytest.raises(RegistrosInvalidos) as exc:
        preparar_registros(registros, limpieza)
    return exc.value.errores


# --- Contrato con el entrenamiento --------------------------------------------

def test_tipos_definidos_para_los_15_predictores():
    assert list(TIPOS_ENTRENAMIENTO) == PREDICTORES


def test_constantes_coinciden_con_train_nypd(constantes_entrenamiento):
    assert PREDICTORES == constantes_entrenamiento["PREDICTORES"]
    criticas_sin_target = [c for c in constantes_entrenamiento["CRITICAS"]
                           if c != constantes_entrenamiento["TARGET"]]
    assert CRITICAS == criticas_sin_target


# --- Un único registro ----------------------------------------------------------

def test_registro_unico_devuelve_las_15_columnas_en_orden(limpieza):
    x = preparar_registros([registro()], limpieza)
    assert list(x.columns) == PREDICTORES
    assert len(x) == 1
    assert list(x.index) == [0]


def test_registro_unico_calcula_variables_derivadas(limpieza):
    fila = preparar_registros([registro()], limpieza).iloc[0]
    assert fila["DEMORA_REPORTE_DIAS"] == 2
    assert fila["CMPLNT_FR_MONTH"] == 3
    assert fila["CMPLNT_FR_DOW"] == 5  # pandas: lunes = 0
    assert fila["CMPLNT_FR_HOUR"] == 21
    assert fila["LATITUDE"] == pytest.approx(40.8075)
    assert fila["PREM_TYP_DESC"] == "TRANSIT - NYC SUBWAY"


REGISTRO_MINIMO = {k: BASE[k] for k in ("CMPLNT_FR_DT", "CMPLNT_FR_TM", "RPT_DT",
                                        "LATITUDE", "LONGITUDE")}


def test_tipos_coinciden_con_entrenamiento_en_un_registro(limpieza):
    # Con un solo registro, pandas infiere int32/int64 y object; los tipos
    # deben ser los de train_nypd.obtener_datos() sobre el CSV completo.
    x = preparar_registros([registro()], limpieza)
    assert dict(x.dtypes) == TIPOS_ENTRENAMIENTO


def test_tipos_coinciden_con_entrenamiento_con_opcionales_nulos(limpieza):
    x = preparar_registros([RegistroNYPD.model_validate(REGISTRO_MINIMO)], limpieza)
    assert dict(x.dtypes) == TIPOS_ENTRENAMIENTO


def test_registro_con_opcionales_nulos_es_aceptado(limpieza):
    fila = preparar_registros([RegistroNYPD.model_validate(REGISTRO_MINIMO)], limpieza).iloc[0]
    opcionales = [c for c in PREDICTORES if c not in NUMERICAS]
    assert all(pd.isna(fila[c]) for c in opcionales)


# --- Lotes ----------------------------------------------------------------------

def test_lote_conserva_el_orden_de_los_registros(limpieza):
    horas = ["01:00:00", "13:00:00", "22:00:00"]
    x = preparar_registros([registro(CMPLNT_FR_TM=h) for h in horas], limpieza)
    assert x["CMPLNT_FR_HOUR"].tolist() == [1, 13, 22]
    assert list(x.index) == [0, 1, 2]


def test_lote_mixto_informa_solo_el_registro_invalido(limpieza):
    errores = errores_de([registro(), registro(CMPLNT_FR_TM="24:00:00"), registro()], limpieza)
    assert [e.indice for e in errores] == [1]
    assert errores[0].campos == ["CMPLNT_FR_HOUR"]


# --- Normalizaciones del formato CSV -------------------------------------------

@pytest.mark.parametrize("valor", ["", "(null)"])
def test_vacio_y_null_textual_equivalen_a_faltante(limpieza, valor):
    fila = preparar_registros(
        [registro(PREM_TYP_DESC=valor, HADEVELOPT=valor, CRM_ATPT_CPTD_CD=valor)], limpieza
    ).iloc[0]
    assert pd.isna(fila["PREM_TYP_DESC"])
    assert pd.isna(fila["HADEVELOPT"])
    assert pd.isna(fila["CRM_ATPT_CPTD_CD"])


@pytest.mark.parametrize("valor", [1251, "1251", 1251.0, "1251.0"])
def test_codigos_numericos_se_normalizan_como_en_el_csv(limpieza, valor):
    fila = preparar_registros([registro(HOUSING_PSA=valor, TRANSIT_DISTRICT=valor)], limpieza).iloc[0]
    # El transformer los convierte a texto: debe quedar "1251.0", la clave aprendida.
    assert str(fila["HOUSING_PSA"]) == "1251.0"
    assert str(fila["TRANSIT_DISTRICT"]) == "1251.0"


@pytest.mark.parametrize("valor", ["", "(null)", None])
def test_codigos_numericos_faltantes_quedan_como_nan(limpieza, valor):
    fila = preparar_registros([registro(HOUSING_PSA=valor)], limpieza).iloc[0]
    assert pd.isna(fila["HOUSING_PSA"])


def test_codigo_numerico_no_numerico_se_rechaza(limpieza):
    errores = errores_de([registro(HOUSING_PSA="abc")], limpieza)
    assert errores[0].campos == ["HOUSING_PSA"]
    assert "HOUSING_PSA" in errores[0].motivo


def test_coordenadas_con_coma_decimal_y_nombres_del_csv(limpieza):
    datos = {k: v for k, v in BASE.items() if k not in ("LATITUDE", "LONGITUDE")}
    r = RegistroNYPD.model_validate({**datos, "Latitude": "40,6782", "Longitude": "-73,9442"})
    fila = preparar_registros([r], limpieza).iloc[0]
    assert fila["LATITUDE"] == pytest.approx(40.6782)
    assert fila["LONGITUDE"] == pytest.approx(-73.9442)


def test_anio_imposible_corregible_se_corrige_como_en_entrenamiento(limpieza):
    fila = preparar_registros([registro(CMPLNT_FR_DT="03/14/1026")], limpieza).iloc[0]
    assert fila["DEMORA_REPORTE_DIAS"] == 2
    assert fila["CMPLNT_FR_MONTH"] == 3


# --- Rechazos por variables críticas -------------------------------------------

@pytest.mark.parametrize(
    "cambios, campos, texto",
    [
        ({"LATITUDE": 0}, ["LATITUDE", "LONGITUDE"], "0"),
        ({"LONGITUDE": "no-numero"}, ["LONGITUDE"], "LONGITUDE"),
        ({"CMPLNT_FR_DT": "no-es-fecha"}, COLUMNAS_FECHA, "CMPLNT_FR_DT"),
        ({"CMPLNT_FR_DT": "03/20/2026"}, COLUMNAS_FECHA, "posterior"),
        ({"CMPLNT_FR_DT": "01/01/1970"}, COLUMNAS_FECHA, "1970"),
        ({"CMPLNT_FR_TM": "24:00:00"}, ["CMPLNT_FR_HOUR"], "CMPLNT_FR_TM"),
        ({"RPT_DT": "no-es-fecha"}, ["DEMORA_REPORTE_DIAS"], "RPT_DT"),
    ],
    ids=["coordenada_cero", "longitud_no_numerica", "fecha_ilegible",
         "hecho_posterior_al_reporte", "fecha_epoch", "hora_24", "reporte_ilegible"],
)
def test_registro_con_criticas_faltantes_se_rechaza(limpieza, cambios, campos, texto):
    errores = errores_de([registro(**cambios)], limpieza)
    assert len(errores) == 1
    assert errores[0].indice == 0
    assert errores[0].campos == campos
    assert texto in errores[0].motivo


def test_no_modifica_los_registros_recibidos(limpieza):
    r = registro(HOUSING_PSA="1251", PREM_TYP_DESC="(null)")
    antes = r.model_dump()
    preparar_registros([r], limpieza)
    assert r.model_dump() == antes


def test_lista_vacia_no_es_valida(limpieza):
    with pytest.raises(ValueError):
        preparar_registros([], limpieza)


def test_resultado_no_tiene_nan_en_criticas(limpieza):
    x = preparar_registros([registro(), registro(CMPLNT_FR_DT="03/14/1026")], limpieza)
    assert not x[CRITICAS].isna().any().any()
    assert all(not math.isnan(v) for v in x["DEMORA_REPORTE_DIAS"])
