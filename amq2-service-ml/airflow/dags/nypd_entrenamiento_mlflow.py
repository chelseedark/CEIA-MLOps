"""DAG opcional de entrenamiento NYPD: orquesta preflight y búsqueda en MLflow.

Cumple una extensión del mínimo del TP MLOps. No reemplaza al DAG de
validación ya probado. Solo se dispara manualmente con confirmación explícita.
No evalúa test; train_nypd.py reserva el test y busca parámetros con CV.

El entrenamiento corre en airflow-worker (CeleryExecutor), que debe tener
los scripts, el CSV y las dependencias de scikit-learn/MLflow.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import re
import subprocess
import sys

from airflow.sdk import dag, get_current_context, task

WORK_DIR = Path("/workspace/mlflow_work")
RUN_RE = re.compile(r"^Run ID:\s*([a-f0-9]{32})\s*$")


def _ejecutar_script(script: str, env: dict[str, str]) -> str:
    """Ejecuta un script con Python del worker y propaga errores a Airflow."""
    path = WORK_DIR / script
    if not path.is_file():
        raise FileNotFoundError(f"Falta el script en el worker: {path}")
    salida: list[str] = []
    # CWD explícito: permite importar nypd_features desde train_nypd.py.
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
    dag_id="nypd_entrenamiento_mlflow",
    description="Preflight y entrenamiento controlado de Random Forest registrado en MLflow",
    schedule=None,
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    tags=["CEIA", "NYPD", "MLflow", "entrenamiento"],
)
def nypd_entrenamiento_mlflow():
    @task
    def verificar_precondiciones() -> dict[str, int]:
        """Verifica entorno, datos y autorización; no crea runs."""
        ctx = get_current_context()
        conf = (ctx["dag_run"].conf or {}) if ctx.get("dag_run") else {}
        if conf.get("confirmar_entrenamiento") is not True:
            raise ValueError(
                "Para generar un nuevo modelo, ejecutar manualmente con "
                "DAG Run config: {\"confirmar_entrenamiento\": true}. "
                "El DAG no entrena sin autorización explícita."
            )
        # Presupuesto computacional reducido por defecto.
        sample, iterations, folds = (
            int(conf.get("sample_size", 6000)),
            int(conf.get("n_iter", 2)),
            int(conf.get("cv_folds", 2)),
        )
        if not (100 <= sample <= 25000 and 1 <= iterations <= 4 and 2 <= folds <= 3):
            raise ValueError(
                "Parámetros fuera del presupuesto permitido: "
                "sample_size=100..25000, n_iter=1..4, cv_folds=2..3."
            )
        print("Configuración de búsqueda:", sample, iterations, folds)
        env = os.environ.copy()
        env["NYPD_WORK_DIR"] = str(WORK_DIR)
        _ejecutar_script("preflight_airflow.py", env)
        return {"sample_size": sample, "n_iter": iterations, "cv_folds": folds}

    @task
    def entrenar_y_registrar(config: dict[str, int]) -> str:
        """Inicia un run nuevo en MLflow sin modificar el modelo anterior."""
        env = os.environ.copy()
        env.update({
            "NYPD_WORK_DIR": str(WORK_DIR),
            "NYPD_SAMPLE_SIZE": str(config["sample_size"]),
            "NYPD_N_ITER": str(config["n_iter"]),
            "NYPD_CV_FOLDS": str(config["cv_folds"]),
        })
        # El cliente dentro de la red Docker debe usar el nombre del servicio.
        if env.get("MLFLOW_TRACKING_URI") != "http://mlflow:5000":
            raise RuntimeError("MLFLOW_TRACKING_URI del worker debe ser http://mlflow:5000")
        if not env.get("MLFLOW_S3_ENDPOINT_URL"):
            raise RuntimeError("MLFLOW_S3_ENDPOINT_URL no está configurada")
        output = _ejecutar_script("train_nypd.py", env)
        matches = [m.group(1) for line in output.splitlines() if (m := RUN_RE.match(line))]
        if len(matches) != 1:
            raise RuntimeError("No se pudo identificar un único Run ID en la salida")
        print("Nuevo Run ID de entrenamiento:", matches[0])
        return matches[0]

    @task
    def comprobar_run(training_run_id: str) -> None:
        """Comprueba la finalización y la presencia de métricas del nuevo run."""
        import mlflow

        mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
        run = mlflow.get_run(training_run_id)
        if run.info.status != "FINISHED":
            raise RuntimeError(f"Run {training_run_id} no finalizó correctamente")
        metrics = run.data.metrics
        for key in ("cv_f1_macro", "cv_balanced_accuracy"):
            if key not in metrics:
                raise RuntimeError(f"Falta métrica esperada: {key}")
        print("ENTRENAMIENTO ORQUESTADO Y REGISTRADO EN MLFLOW")
        print("Nuevo run:", training_run_id)
        print("F1 macro CV:", metrics["cv_f1_macro"])
        print("Balanced accuracy CV:", metrics["cv_balanced_accuracy"])
        print("Los modelos y runs anteriores no se han sustituido.")

    comprobar_run(entrenar_y_registrar(verificar_precondiciones()))


nypd_entrenamiento_mlflow()
