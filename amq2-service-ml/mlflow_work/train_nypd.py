"""Búsqueda reproducible Random Forest NYPD registrada en MLflow.

La muestra de ajuste se extrae solo de train; test no interviene en la búsqueda.
Se permite una corrida inicial o ampliada mediante variables de entorno.
"""
import os
import time
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from nypd_features import limpieza_deterministica, NYPDFeatureTransformer

DATASET = Path(os.getenv("NYPD_DATASET", "/workspace/datasets/NYPD_Complaint_Data_Current_2026_Q2.zip"))
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENTO = "NYPD-RandomForest-entrenamiento"
SEMILLA = 42
MUESTRA_CV = int(os.getenv("NYPD_SAMPLE_SIZE", "6000"))
N_ITER = int(os.getenv("NYPD_N_ITER", "2"))
N_FOLDS = int(os.getenv("NYPD_CV_FOLDS", "2"))
if MUESTRA_CV < 100 or N_ITER < 1 or N_FOLDS < 2:
    raise ValueError("Configuración de muestra, iteraciones o folds no válida")
CLASES = ["VIOLATION", "MISDEMEANOR", "FELONY"]
TARGET = "LAW_CAT_CD"
PREDICTORES = [
    "LATITUDE", "LONGITUDE", "DEMORA_REPORTE_DIAS",
    "CMPLNT_FR_MONTH", "CMPLNT_FR_DOW", "CMPLNT_FR_HOUR",
    "CRM_ATPT_CPTD_CD", "LOC_OF_OCCUR_DESC", "PREM_TYP_DESC",
    "HADEVELOPT", "STATION_NAME", "PARKS_NM",
    "HOUSING_PSA", "TRANSIT_DISTRICT", "JURIS_DESC",
]
CRITICAS = [TARGET, "LATITUDE", "LONGITUDE", "CMPLNT_FR_MONTH",
            "CMPLNT_FR_DOW", "CMPLNT_FR_HOUR", "DEMORA_REPORTE_DIAS"]


def obtener_datos():
    """Lee el snapshot, aplica la limpieza y devuelve predictores y target.

    Aplica el mismo filtro temporal y la misma limpieza que la notebook del
    TP de Aprendizaje de Máquina I, sin modificar la lógica de modelado.
    """
    if not DATASET.exists():
        raise FileNotFoundError(f"Falta el dataset: {DATASET}")
    print("Leyendo dataset...", flush=True)
    df = pd.read_csv(DATASET, na_values=["(null)", ""], low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    df["RPT_DT"] = pd.to_datetime(df["RPT_DT"], format="mixed", errors="coerce")
    df = df.loc[(df["RPT_DT"] >= "2026-01-01") & (df["RPT_DT"] < "2026-07-01")].copy()
    df[TARGET] = df[TARGET].astype(str).str.strip().str.upper()
    df = df.loc[df[TARGET].isin(CLASES)].copy()
    print(f"Filas del período: {len(df)}", flush=True)
    df = limpieza_deterministica(df)
    df = df.dropna(subset=CRITICAS)
    print(f"Filas para modelado: {len(df)}", flush=True)
    faltantes = [c for c in PREDICTORES if c not in df.columns]
    if faltantes:
        raise ValueError(f"Faltan predictores: {faltantes}")
    return df[PREDICTORES].copy(), df[TARGET].copy()


def ejecutar():
    """Ejecuta la búsqueda de hiperparámetros y registra el resultado en MLflow.

    El conjunto de test se reserva con el mismo split estratificado 80/20 y no
    interviene en la búsqueda, que se ajusta solo sobre una muestra de train.
    """
    x, y = obtener_datos()
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEMILLA, stratify=y
    )
    # Muestra exclusivamente de train; test permanece separado.
    n_train = min(MUESTRA_CV, len(x_train))
    x_dev, _, y_dev, _ = train_test_split(
        x_train, y_train, train_size=n_train, random_state=SEMILLA, stratify=y_train
    ) if len(x_train) > n_train else (x_train, None, y_train, None)

    pipeline = Pipeline([
        ("prep", NYPDFeatureTransformer()),
        ("model", RandomForestClassifier(
            random_state=SEMILLA, class_weight="balanced_subsample",
            n_jobs=1, max_features="sqrt"
        )),
    ])
    search = RandomizedSearchCV(
        pipeline,
        param_distributions={
            "model__n_estimators": [80, 120, 160],
            "model__max_depth": [12, 18, None],
            "model__min_samples_leaf": [2, 5],
            "model__max_features": ["sqrt", 0.5],
        },
        n_iter=N_ITER,
        scoring={"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy"},
        refit="f1_macro",
        cv=StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEMILLA),
        random_state=SEMILLA, n_jobs=1, verbose=1, error_score="raise",
    )
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENTO)
    nombre_run = f"random_forest_cv{N_FOLDS}_n{len(x_dev)}_iter{N_ITER}"
    with mlflow.start_run(run_name=nombre_run) as run:
        etiquetas = {
            "proyecto": "NYPD 2026 Q2",
            "tipo": "entrenamiento_real",
            "alcance": "busqueda_configurable",
            "validacion": "CV estratificada",
        }
        sha = os.getenv("NYPD_DATA_SHA256", "").strip()
        if sha:
            etiquetas["dataset_sha256"] = sha
        mlflow.set_tags(etiquetas)
        mlflow.log_params({
            "seed": SEMILLA, "train_total": len(x_train), "test_reservado": len(x_test),
            "muestra_cv": len(x_dev), "cv_folds": N_FOLDS, "n_iter": N_ITER,
            "modelo": "RandomForestClassifier", "target": TARGET,
        })
        inicio = time.perf_counter()
        search.fit(x_dev, y_dev)
        tiempo = time.perf_counter() - inicio
        mlflow.log_metric("cv_f1_macro", float(search.best_score_))
        idx = search.best_index_
        mlflow.log_metric(
            "cv_balanced_accuracy",
            float(search.cv_results_["mean_test_balanced_accuracy"][idx])
        )
        mlflow.log_metric("duracion_segundos", tiempo)
        mlflow.log_params({k.replace("model__", ""): str(v)
                           for k, v in search.best_params_.items()})
        for i, params in enumerate(search.cv_results_["params"]):
            with mlflow.start_run(run_name=f"candidato_{i+1}", nested=True):
                mlflow.log_params({k.replace("model__", ""): str(v)
                                   for k, v in params.items()})
                mlflow.log_metric("cv_f1_macro",
                                  float(search.cv_results_["mean_test_f1_macro"][i]))
                mlflow.log_metric("cv_balanced_accuracy",
                                  float(search.cv_results_["mean_test_balanced_accuracy"][i]))
        mlflow.log_text(
            f"Búsqueda con {len(x_dev)} observaciones de train, {N_ITER} candidatos "
            f"y {N_FOLDS} folds. Test se reservó sin consultar. "
            "La clase y la limpieza provienen de la notebook del TP I. "
            "Estas métricas son de validación cruzada, no de test.",
            "metodologia.txt"
        )
        # skops no puede serializar este pipeline con el transformador
        # personalizado del TP I. cloudpickle conserva esa clase.
        # Cargar únicamente modelos generados por fuentes confiables.
        mlflow.sklearn.log_model(
            search.best_estimator_,
            name="pipeline_random_forest",
            serialization_format="cloudpickle",
            code_paths=[str(Path(__file__).with_name("nypd_features.py"))],
        )
        print(f"Run ID: {run.info.run_id}", flush=True)
        print(f"Mejor CV F1 macro: {search.best_score_:.4f}", flush=True)
        print(f"Parámetros: {search.best_params_}", flush=True)
        print("Modelo y métricas registrados en MLflow.", flush=True)


if __name__ == "__main__":
    ejecutar()
