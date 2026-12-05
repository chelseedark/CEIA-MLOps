"""Evaluación de test del modelo guardado por la búsqueda de hiperparámetros NYPD.

El conjunto test es exactamente el mismo split estratificado que en train_nypd.py.
No se ajustan hiperparámetros ni se entrena durante esta evaluación.
El modelo se identifica mediante el run de entrenamiento, no con un ID supuesto.
"""
import os

import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from train_nypd import obtener_datos, SEMILLA, CLASES, EXPERIMENTO, TRACKING_URI

RUN_ENTRENAMIENTO = os.getenv("NYPD_TRAIN_RUN_ID", "").strip()


def resolver_modelo():
    """Busca el Logged Model de entrenamiento y devuelve su identificador."""
    if not RUN_ENTRENAMIENTO:
        raise RuntimeError(
            "Falta NYPD_TRAIN_RUN_ID. La evaluación necesita el run de "
            "entrenamiento del que salió el modelo."
        )
    experimento = mlflow.get_experiment_by_name(EXPERIMENTO)
    if experimento is None:
        raise RuntimeError(f"No existe el experimento {EXPERIMENTO}")
    modelos = mlflow.search_logged_models(
        experiment_ids=[experimento.experiment_id],
        filter_string=f"source_run_id='{RUN_ENTRENAMIENTO}'",
        output_format="list",
    )
    modelos = [m for m in modelos if m.name == "pipeline_random_forest"]
    if len(modelos) != 1:
        raise RuntimeError(
            f"Se esperaba un único modelo para el run {RUN_ENTRENAMIENTO}; "
            f"se encontraron {len(modelos)}."
        )
    return modelos[0].model_id


def main():
    """Carga el modelo del run indicado y lo evalúa sobre el conjunto de test."""
    mlflow.set_tracking_uri(TRACKING_URI)

    model_id = resolver_modelo()
    print(f"Model ID: {model_id}", flush=True)
    modelo = mlflow.sklearn.load_model(f"models:/{model_id}")

    x, y = obtener_datos()
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEMILLA, stratify=y
    )
    print(f"Evaluando {len(x_test)} observaciones de test...", flush=True)
    pred = modelo.predict(x_test)

    metricas = {
        "test_f1_macro": float(f1_score(y_test, pred, labels=CLASES, average="macro")),
        "test_balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "test_accuracy": float(accuracy_score(y_test, pred)),
    }
    reporte = classification_report(
        y_test, pred, labels=CLASES, output_dict=True, zero_division=0
    )
    matriz = confusion_matrix(y_test, pred, labels=CLASES)

    mlflow.set_experiment(EXPERIMENTO)
    nombre_run = f"evaluacion_test_{RUN_ENTRENAMIENTO[:8]}"
    with mlflow.start_run(run_name=nombre_run) as run:
        mlflow.set_tags({
            "tipo": "evaluacion_test",
            "proyecto": "NYPD 2026 Q2",
            "run_entrenamiento": RUN_ENTRENAMIENTO,
            "model_id_evaluado": model_id,
            "nota": "Evaluacion sin volver a entrenar ni ajustar parametros",
        })
        mlflow.log_params({
            "seed": SEMILLA,
            "test_size": len(x_test),
            "modelo_origen": model_id,
            "clases": ",".join(CLASES),
        })
        mlflow.log_metrics(metricas)
        mlflow.log_dict(reporte, "classification_report_test.json")
        mlflow.log_dict(
            {"labels": CLASES, "matrix": matriz.tolist()},
            "confusion_matrix_test.json",
        )
        mlflow.log_metrics(metricas, model_id=model_id)
        print(f"Eval Run ID: {run.info.run_id}", flush=True)
        for k, v in metricas.items():
            print(f"{k}: {v:.5f}", flush=True)
        print("Matriz de confusión (filas=reales, columnas=predichas):", flush=True)
        print("Orden:", CLASES, flush=True)
        print(matriz, flush=True)


if __name__ == "__main__":
    main()
