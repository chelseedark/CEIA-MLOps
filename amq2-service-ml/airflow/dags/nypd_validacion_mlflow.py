"""DAG de validación reproducible del snapshot NYPD y del modelo en MLflow.

Requisito mínimo de Airflow del TP: una tarea de validación/ETL orquestada.
No reentrena, no evalúa el test y no modifica el modelo registrado.

Probado conceptualmente para Airflow 3 / CeleryExecutor; validar en Docker
antes de marcar como ejecutado.
"""
from __future__ import annotations

from datetime import datetime
import csv
import hashlib
import os
from pathlib import Path

from airflow.sdk import dag, task

EXPECTED_COLUMNS = {
    "RPT_DT", "CMPLNT_FR_DT", "CMPLNT_FR_TM", "LAW_CAT_CD",
    "LATITUDE", "LONGITUDE",
}
EXPECTED_LABELS = {"VIOLATION", "MISDEMEANOR", "FELONY"}
DEFAULT_CSV = "/workspace/datasets/NYPD_Complaint_Data_Current_2026_Q2.csv"
DEFAULT_SHA256 = "3B4C4B6773BDC8F6C9909C2CCEC5319C012CEE658F62A06B5871B9089B6592DF"
DEFAULT_RUN_ID = "996968d1706c42c29c8217cf9965d965"
DEFAULT_MODEL_ID = "m-ac43771116e3439ea0ad758bf04e64d5"


@dag(
    dag_id="nypd_validacion_mlflow",
    description="Auditoría de snapshot y disponibilidad del Logged Model NYPD",
    schedule=None,  # Solo ejecución manual: evita consumir recursos sin control.
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    tags=["CEIA", "NYPD", "MLflow", "validacion"],
)
def nypd_validacion_mlflow():
    @task
    def verificar_snapshot() -> dict:
        archivo = Path(os.getenv("NYPD_CSV", DEFAULT_CSV))
        if not archivo.is_file():
            raise FileNotFoundError(
                f"CSV no encontrado en el worker: {archivo}. "
                "Revisar el montaje del override Airflow."
            )
        sha = hashlib.sha256()
        with archivo.open("rb") as f:
            for bloque in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(bloque)
        actual = sha.hexdigest().upper()
        esperado = os.getenv("NYPD_DATA_SHA256", DEFAULT_SHA256).upper()
        if actual != esperado:
            raise ValueError(
                f"SHA-256 diferente del snapshot documentado: {actual} "
                f"(esperado {esperado}). No continuar con datos distintos."
            )

        # La lectura CSV solo cuenta registros y valida esquema/etiquetas.
        # No ejecuta preprocesamiento ni utiliza el conjunto de test.
        with archivo.open("r", encoding="utf-8-sig", newline="") as f:
            lector = csv.DictReader(f)
            columnas = {c.strip().upper() for c in (lector.fieldnames or [])}
            faltantes = EXPECTED_COLUMNS - columnas
            if faltantes:
                raise ValueError(f"Columnas esenciales ausentes: {sorted(faltantes)}")
            target_col = next(c for c in lector.fieldnames if c.strip().upper() == "LAW_CAT_CD")
            total, etiquetas = 0, {}
            for fila in lector:
                total += 1
                k = (fila.get(target_col) or "").strip().upper()
                etiquetas[k] = etiquetas.get(k, 0) + 1

        if total != 279513:
            raise ValueError(
                f"El snapshot contiene {total} registros; la copia "
                "documentada contenía 279513."
            )
        inesperadas = set(etiquetas) - EXPECTED_LABELS
        if inesperadas:
            raise ValueError(f"Valores LAW_CAT_CD inesperados: {sorted(inesperadas)}")
        resultado = {
            "archivo": archivo.name,
            "filas": total,
            "sha256": actual,
            "categorias": etiquetas,
        }
        print("Snapshot validado:", resultado)
        return resultado

    @task
    def verificar_modelo() -> dict:
        import mlflow

        uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        run_id = os.getenv("NYPD_TRAIN_RUN_ID", DEFAULT_RUN_ID)
        model_id = os.getenv("NYPD_MODEL_ID", DEFAULT_MODEL_ID)
        mlflow.set_tracking_uri(uri)

        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED":
            raise RuntimeError(
                f"Run {run_id} no está terminado: {run.info.status}"
            )
        modelo = mlflow.get_logged_model(model_id)
        if modelo.source_run_id != run_id:
            raise RuntimeError(
                f"El Logged Model {model_id} no pertenece al run {run_id}"
            )
        resultado = {
            "tracking_uri": uri,
            "run_id": run_id,
            "model_id": model_id,
            "estado_run": run.info.status,
        }
        print("MLflow validado:", resultado)
        return resultado

    @task
    def cierre(snapshot: dict, modelo: dict) -> None:
        print("VALIDACION NYPD COMPLETADA SIN ENTRENAMIENTO")
        print("Registros:", snapshot["filas"])
        print("SHA-256:", snapshot["sha256"])
        print("Run de MLflow:", modelo["run_id"])
        print("Logged Model:", modelo["model_id"])

    cierre(verificar_snapshot(), verificar_modelo())


nypd_validacion_mlflow()
