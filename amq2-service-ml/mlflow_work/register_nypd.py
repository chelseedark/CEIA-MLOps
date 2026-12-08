"""Registro en el Model Registry y política de alias del modelo NYPD.

Toma el Logged Model generado por train_nypd.py, lo registra como una versión
del modelo registrado y decide el alias según la política de promoción: si no
existe champion la versión nueva pasa a champion; si existe queda como
challenger, salvo que el DAG se haya disparado pidiendo promoverla.
"""
import os

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.exceptions import MlflowException

from train_nypd import EXPERIMENTO, TRACKING_URI
from champion_policy import evaluar_promocion

RUN_ENTRENAMIENTO = os.getenv("NYPD_TRAIN_RUN_ID", "").strip()
RUN_EVALUACION = os.getenv("NYPD_EVAL_RUN_ID", "").strip()
NOMBRE_MODELO = os.getenv("NYPD_MODEL_NAME", "").strip()
PROMOVER = os.getenv("NYPD_PROMOVER", "false").strip().lower() == "true"
SHA = os.getenv("NYPD_DATA_SHA256", "").strip()

ALIAS_CHAMPION = "champion"
ALIAS_CHALLENGER = "challenger"


def buscar_modelo():
    """Devuelve el identificador del Logged Model del run de entrenamiento."""
    if not RUN_ENTRENAMIENTO:
        raise RuntimeError("Falta NYPD_TRAIN_RUN_ID para registrar el modelo.")
    if not NOMBRE_MODELO:
        raise RuntimeError("Falta NYPD_MODEL_NAME para registrar el modelo.")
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


def etiquetar_version(client, version, cv_f1):
    """Asocia a la versión los metadatos del run, las métricas y la huella."""
    etiquetas = {
        "train_run_id": RUN_ENTRENAMIENTO,
        "cv_f1_macro": f"{cv_f1:.6f}",
    }
    if RUN_EVALUACION:
        etiquetas["eval_run_id"] = RUN_EVALUACION
        metricas_eval = mlflow.get_run(RUN_EVALUACION).data.metrics
        for clave in ("test_f1_macro", "test_balanced_accuracy", "test_accuracy"):
            if clave in metricas_eval:
                etiquetas[clave] = f"{metricas_eval[clave]:.6f}"
    if SHA:
        etiquetas["dataset_sha256"] = SHA
    for clave, valor in etiquetas.items():
        client.set_model_version_tag(NOMBRE_MODELO, version, clave, valor)


def main():
    """Registra el modelo y aplica la política de alias champion/challenger."""
    mlflow.set_tracking_uri(TRACKING_URI)
    client = MlflowClient()

    model_id = buscar_modelo()

    # Se controla antes de registrar para no dejar una versión sin métrica.
    metricas_train = mlflow.get_run(RUN_ENTRENAMIENTO).data.metrics
    if "cv_f1_macro" not in metricas_train:
        raise RuntimeError(
            f"El run {RUN_ENTRENAMIENTO} no tiene la métrica cv_f1_macro; "
            "no se registra un modelo sin su resultado de validación cruzada."
        )
    cv_f1 = float(metricas_train["cv_f1_macro"])

    version = mlflow.register_model(f"models:/{model_id}", NOMBRE_MODELO)
    n_version = str(version.version)
    etiquetar_version(client, n_version, cv_f1)

    try:
        champion_actual = client.get_model_version_by_alias(
            NOMBRE_MODELO, ALIAS_CHAMPION
        )
        existe_champion = True
    except MlflowException:
        champion_actual = None
        existe_champion = False

    if not existe_champion:
        client.set_registered_model_alias(NOMBRE_MODELO, ALIAS_CHAMPION, n_version)
        alias = ALIAS_CHAMPION
        descripcion = (
            f"Primera versión publicada. Run de entrenamiento {RUN_ENTRENAMIENTO}."
        )
    elif PROMOVER:
        # El champion puede haberse registrado manualmente sin tags de métricas.
        # Se consulta el run de origen, fuente autoritativa para CV y procedencia.
        if not champion_actual.run_id:
            permitido, motivo = False, "Champion sin run de origen"
        else:
            run_vigente = mlflow.get_run(champion_actual.run_id)
            run_nuevo = mlflow.get_run(RUN_ENTRENAMIENTO)
            permitido, motivo = evaluar_promocion(
                cv_f1,
                run_vigente.data.metrics.get("cv_f1_macro"),
                run_nuevo.data.params,
                run_vigente.data.params,
                run_nuevo.data.tags.get("dataset_sha256") or SHA,
                run_vigente.data.tags.get("dataset_sha256") or
                (champion_actual.tags or {}).get("dataset_sha256"),
            )
        print("Política de promoción:", motivo, flush=True)
        if permitido:
            client.set_registered_model_alias(NOMBRE_MODELO, ALIAS_CHAMPION, n_version)
            alias = ALIAS_CHAMPION
            descripcion = (
                f"Promovida tras comparación de CV con champion. "
                f"Run de entrenamiento {RUN_ENTRENAMIENTO}. {motivo}."
            )
        else:
            client.set_registered_model_alias(NOMBRE_MODELO, ALIAS_CHALLENGER, n_version)
            alias = ALIAS_CHALLENGER
            descripcion = (
                f"Promoción solicitada pero bloqueada: {motivo}. "
                f"Se conserva champion. Run {RUN_ENTRENAMIENTO}."
            )
    else:
        client.set_registered_model_alias(NOMBRE_MODELO, ALIAS_CHALLENGER, n_version)
        alias = ALIAS_CHALLENGER
        descripcion = (
            f"Versión candidata sin promover. Run de entrenamiento "
            f"{RUN_ENTRENAMIENTO}."
        )

    client.update_model_version(NOMBRE_MODELO, n_version, description=descripcion)
    print(f"Model version: {n_version}", flush=True)
    print(f"Alias: {alias}", flush=True)


if __name__ == "__main__":
    main()
