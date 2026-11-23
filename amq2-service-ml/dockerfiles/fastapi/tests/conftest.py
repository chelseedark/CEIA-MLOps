"""Fixtures compartidas de las pruebas de nypd_api.

Las pruebas usan el código de Celeste y Christian en modo de solo lectura:
`mlflow_work/` se monta en el contenedor de pruebas (por defecto en
/ref/mlflow_work) y de ahí se toma `limpieza_deterministica`, la misma
función que viaja en los artefactos del modelo. Si el directorio no está
disponible, las pruebas que lo necesitan se saltean.
"""
import ast
import importlib
import os
import sys
from pathlib import Path

import pytest

MLFLOW_WORK = Path(os.getenv("NYPD_FEATURES_DIR", "/ref/mlflow_work"))
# Se captura al importar: mlflow.set_tracking_uri() reescribe la variable de
# entorno MLFLOW_TRACKING_URI del proceso, y una prueba que apunte a otro
# servidor no debe cambiar la URI de las pruebas siguientes.
TRACKING_URI_PRUEBAS = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
CSV_NYPD = Path(os.getenv("NYPD_CSV", "/ref/datasets/NYPD_Complaint_Data_Current_2026_Q2.csv"))


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "equivalencia: compara con el procedimiento de train_nypd.py sobre el CSV real",
    )


def _requiere_mlflow_work():
    if not (MLFLOW_WORK / "nypd_features.py").is_file():
        pytest.skip(f"No está disponible mlflow_work en {MLFLOW_WORK}")
    if str(MLFLOW_WORK) not in sys.path:
        sys.path.insert(0, str(MLFLOW_WORK))


@pytest.fixture(scope="session")
def limpieza():
    """`limpieza_deterministica` de mlflow_work/nypd_features.py."""
    _requiere_mlflow_work()
    return importlib.import_module("nypd_features").limpieza_deterministica


@pytest.fixture(scope="session")
def constantes_entrenamiento():
    """PREDICTORES, CRITICAS y TARGET leídos de train_nypd.py sin importarlo."""
    _requiere_mlflow_work()
    arbol = ast.parse((MLFLOW_WORK / "train_nypd.py").read_text(encoding="utf-8"))
    valores = {}
    for nodo in arbol.body:
        if isinstance(nodo, ast.Assign) and len(nodo.targets) == 1:
            nombre = getattr(nodo.targets[0], "id", None)
            if nombre == "TARGET":
                valores["TARGET"] = ast.literal_eval(nodo.value)
            elif nombre in ("PREDICTORES", "CRITICAS"):
                valores[nombre] = [
                    valores["TARGET"] if isinstance(e, ast.Name) and e.id == "TARGET"
                    else ast.literal_eval(e)
                    for e in nodo.value.elts
                ]
    return valores


@pytest.fixture(scope="session")
def csv_nypd():
    if not CSV_NYPD.is_file():
        pytest.skip(f"No está disponible el CSV en {CSV_NYPD}")
    return CSV_NYPD


@pytest.fixture(scope="session")
def referencia(csv_nypd, limpieza):
    """Datos preparados por `train_nypd.obtener_datos()` y los mismos registros crudos.

    Ejecuta la función de entrenamiento sin modificarla. Un espía temporal
    sobre `limpieza_deterministica` captura qué filas entraron a la limpieza
    (después del filtro de período y clases, antes de `dropna`). Del lado de
    la API, esas filas se leen como texto, como llegarían en JSON.
    """
    import pandas as pd

    from nypd_api.schemas import RegistroNYPD

    os.environ["NYPD_CSV"] = str(csv_nypd)
    train_nypd = importlib.import_module("train_nypd")
    original = train_nypd.limpieza_deterministica
    capturado = {}

    def espia(df):
        capturado["indice"] = df.index.copy()
        return original(df)

    train_nypd.limpieza_deterministica = espia
    try:
        x_ref, _ = train_nypd.obtener_datos()
    finally:
        train_nypd.limpieza_deterministica = original

    crudo = pd.read_csv(csv_nypd, dtype=str, keep_default_na=False)
    candidatos = capturado["indice"]
    registros = [RegistroNYPD.model_validate(r) for r in crudo.loc[candidatos].to_dict("records")]
    aceptados = [r for r, idx in zip(registros, candidatos) if idx in x_ref.index]
    return {"x": x_ref, "candidatos": candidatos, "registros": registros, "aceptados": aceptados}


@pytest.fixture(scope="session")
def model_uri():
    uri = os.getenv("MODEL_URI", "").strip()
    if not uri:
        pytest.skip("MODEL_URI no está definida: se omiten las pruebas con MLflow")
    return uri


@pytest.fixture(scope="session")
def tracking_uri():
    return TRACKING_URI_PRUEBAS
