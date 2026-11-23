"""Equivalencia entre el preprocesamiento de la API y el de train_nypd.py.

Referencia: `train_nypd.obtener_datos()` ejecutado tal cual sobre el CSV
real (fixture `referencia` en conftest.py). Lado API: las mismas filas del
CSV leídas como texto, validadas con `RegistroNYPD` y preparadas con
`preparar_registros`. Se comparan las 15 columnas con igualdad exacta,
incluyendo tipos, faltantes y orden de filas.

No se entrena, no se predice y no se calcula ninguna métrica.
"""
import numpy as np
import pandas as pd
import pytest

from nypd_api.preprocessing import RegistrosInvalidos, preparar_registros

pytestmark = pytest.mark.equivalencia

MUESTRA_INDIVIDUAL = 400


def test_conteos_coinciden_con_lo_documentado(referencia):
    assert len(referencia["candidatos"]) == 279_513
    assert len(referencia["x"]) == 279_503


def test_rechaza_exactamente_las_filas_que_descarto_el_entrenamiento(referencia, limpieza):
    with pytest.raises(RegistrosInvalidos) as exc:
        preparar_registros(referencia["registros"], limpieza)
    rechazados = {referencia["candidatos"][e.indice] for e in exc.value.errores}
    descartados = set(referencia["candidatos"].difference(referencia["x"].index))
    assert rechazados == descartados


def test_lote_completo_identico_al_entrenamiento(referencia, limpieza):
    x_api = preparar_registros(referencia["aceptados"], limpieza)
    x_ref = referencia["x"].reset_index(drop=True)
    pd.testing.assert_frame_equal(x_api, x_ref, check_exact=True)


def test_registros_individuales_identicos_al_entrenamiento(referencia, limpieza):
    x_ref = referencia["x"]
    posiciones = np.linspace(0, len(x_ref) - 1, MUESTRA_INDIVIDUAL).astype(int)
    filas = [preparar_registros([referencia["aceptados"][p]], limpieza) for p in posiciones]
    x_api = pd.concat(filas, ignore_index=True)
    pd.testing.assert_frame_equal(x_api, x_ref.iloc[posiciones].reset_index(drop=True),
                                  check_exact=True)
