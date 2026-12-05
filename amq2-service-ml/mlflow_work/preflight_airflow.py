"""Preflight sin entrenamiento para la integración de MLflow con Airflow.

Ejecutar dentro del contenedor de MLflow o del worker de Airflow. No inicia
runs, no entrena modelos ni modifica el dataset.
"""
import importlib.util
import os
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

DATASET = Path(os.getenv("NYPD_DATASET", "/workspace/datasets/NYPD_Complaint_Data_Current_2026_Q2.zip"))
SCRIPT_DIR = Path(os.getenv("NYPD_WORK_DIR", "/workspace/mlflow_work"))
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
REQUIRED = ("mlflow", "pandas", "sklearn", "numpy")

def main():
    """Comprueba archivos, dependencias y conectividad con MLflow."""
    failures = []
    for label, path in (
        ("Snapshot (.zip)", DATASET),
        ("Entrenamiento", SCRIPT_DIR / "train_nypd.py"),
        ("Transformador", SCRIPT_DIR / "nypd_features.py"),
        ("Validación", SCRIPT_DIR / "validar_snapshot.py"),
        ("Evaluación", SCRIPT_DIR / "evaluate_nypd.py"),
        ("Registro", SCRIPT_DIR / "register_nypd.py"),
    ):
        exists = path.is_file()
        print(f"{label}: {'OK' if exists else 'FALTA'} ({path})", flush=True)
        if not exists:
            failures.append(label)

    for mod in REQUIRED:
        available = importlib.util.find_spec(mod) is not None
        print(f"Dependencia {mod}: {'OK' if available else 'FALTA'}", flush=True)
        if not available:
            failures.append(mod)

    try:
        with urlopen(TRACKING_URI.rstrip("/") + "/health", timeout=5) as response:
            print(f"MLflow HTTP: {response.status}", flush=True)
            if response.status != 200:
                failures.append("MLflow HTTP")
    except (OSError, URLError) as exc:
        print(f"MLflow HTTP: ERROR ({type(exc).__name__}: {exc})", flush=True)
        failures.append("MLflow HTTP")

    if failures:
        print("Preflight INCOMPLETO:", ", ".join(failures), flush=True)
        return 1
    print("Preflight OK; no se ha ejecutado entrenamiento.", flush=True)
    return 0

if __name__ == "__main__":
    sys.exit(main())
