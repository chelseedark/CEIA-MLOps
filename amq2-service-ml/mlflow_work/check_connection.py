"""Verificación de extremo a extremo del registro de experimentos en MLflow.

No entrena un modelo ni genera métricas de evaluación ficticias.
"""
import os
from datetime import datetime, timezone
import mlflow

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
EXPERIMENT = "NYPD-MLflow-verificacion"

def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="prueba-conexion") as run:
        mlflow.set_tags({
            "proyecto": "CEIA-MLOps",
            "dataset": "NYPD Complaint Data Current 2026 Q2",
            "tipo": "verificacion_infraestructura",
            "estado": "no_es_entrenamiento",
        })
        mlflow.log_param("origen", "verificacion-conexion")
        mlflow.log_text(
            "Prueba técnica de registro en MLflow; no contiene un modelo entrenado.\n"
            + "UTC: " + datetime.now(timezone.utc).isoformat() + "\n",
            "verificacion.txt",
        )
        print(f"Experimento: {EXPERIMENT}")
        print(f"Tracking URI: {TRACKING_URI}")
        print(f"Run ID: {run.info.run_id}")
        print("Artefacto verificacion.txt registrado.")

if __name__ == "__main__":
    main()
