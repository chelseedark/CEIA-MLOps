"""DAG de validación del snapshot NYPD y del modelo publicado en MLflow.

Requisito mínimo de Airflow del TP. No reentrena, no evalúa el test y no
modifica el modelo registrado. Comprueba la integridad del snapshot y que
exista una versión del modelo con el alias champion cuyo run de origen haya
terminado correctamente.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys

from airflow.sdk import dag, task

WORK_DIR = Path("/workspace/mlflow_work")


def _ejecutar_script(script: str, env: dict[str, str]) -> str:
    """Ejecuta un script con el Python del worker y propaga errores a Airflow."""
    path = WORK_DIR / script
    if not path.is_file():
        raise FileNotFoundError(f"Falta el script en el worker: {path}")
    salida: list[str] = []
    proc = subprocess.Popen(
        [sys.executable, "-u", str(path)],
        cwd=str(WORK_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        text = line.rstrip("\n")
        print(text, flush=True)
        salida.append(text)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"{script} terminó con código de error {rc}")
    return "\n".join(salida)


@dag(
    dag_id="nypd_validacion_mlflow",
    description="Auditoría del snapshot y de la disponibilidad del modelo NYPD",
    schedule=None,
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    tags=["CEIA", "NYPD", "MLflow", "validacion"],
    doc_md="""
## Qué hace este DAG

Verifica que el snapshot comprimido siga siendo el documentado (huella,
esquema, filas y etiquetas) y que exista una versión del modelo con el alias
champion cuyo run de entrenamiento terminó correctamente. No entrena ni
modifica nada.
""",
)
def nypd_validacion_mlflow():
    @task(
        doc_md="Comprueba la integridad del snapshot comprimido con validar_snapshot.py.",
    )
    def verificar_snapshot() -> dict:
        """Valida el snapshot sin descomprimirlo a disco."""
        env = os.environ.copy()
        env["NYPD_WORK_DIR"] = str(WORK_DIR)
        _ejecutar_script("validar_snapshot.py", env)
        return {"snapshot": "ok"}

    @task(
        doc_md="Verifica que exista champion y que su run de origen haya terminado.",
    )
    def verificar_modelo() -> dict:
        """Comprueba la versión champion y el estado de su run de entrenamiento."""
        import mlflow
        from mlflow.exceptions import MlflowException
        from mlflow.tracking import MlflowClient

        uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        nombre = os.getenv("NYPD_MODEL_NAME", "nypd_law_cat_random_forest")
        mlflow.set_tracking_uri(uri)
        client = MlflowClient()

        try:
            version = client.get_model_version_by_alias(nombre, "champion")
        except MlflowException:
            raise RuntimeError(
                "No existe una versión con el alias champion. Correr primero "
                "el DAG nypd_pipeline_entrenamiento para publicar un modelo."
            )

        run_id = version.run_id
        if not run_id:
            raise RuntimeError("La versión champion no tiene un run de origen.")
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED":
            raise RuntimeError(
                f"El run {run_id} del champion no terminó correctamente: "
                f"{run.info.status}"
            )

        resultado = {
            "tracking_uri": uri,
            "modelo": nombre,
            "version": str(version.version),
            "run_id": run_id,
            "estado_run": run.info.status,
        }
        print("MLflow validado:", resultado, flush=True)
        return resultado

    @task(doc_md="Imprime el resumen de la validación.")
    def cierre(snapshot: dict, modelo: dict) -> None:
        print("VALIDACION NYPD COMPLETADA SIN ENTRENAMIENTO")
        print("Snapshot:", snapshot)
        print("Modelo:", modelo)

    cierre(verificar_snapshot(), verificar_modelo())


nypd_validacion_mlflow()
