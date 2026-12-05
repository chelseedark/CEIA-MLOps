#!/usr/bin/env python3
"""Prueba completa del sistema NYPD, desde el DAG hasta la API.

Usa únicamente la librería estándar de Python, así que corre igual en Linux y
en Windows. Espera a que la API responda, dispara el DAG de entrenamiento con
la CLI de Airflow y sigue esa corrida en particular hasta que termina. Después
corre el DAG de validación, consulta la API y comprueba que las predicciones
de la API coinciden con las del modelo sobre filas del conjunto de test.

Con --referencia usa la configuración de la corrida original y compara las
métricas con los valores documentados. Con --sin-entrenar no dispara el DAG de
entrenamiento y trabaja con el modelo que ya esté publicado.

Si el entorno se levantó con otro nombre de proyecto (docker compose -p),
definir COMPOSE_PROJECT_NAME con ese nombre antes de correr el script.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

PROYECTO = Path(__file__).resolve().parent.parent
DAG_ENTRENAMIENTO = "nypd_pipeline_entrenamiento"
DAG_VALIDACION = "nypd_validacion_mlflow"
API = "http://localhost:8800"
EXEC = ["docker", "compose", "exec", "-T"]

CONF_RAPIDA = {
    "confirmar_entrenamiento": True,
    "sample_size": 6000,
    "n_iter": 2,
    "cv_folds": 2,
}
CONF_REFERENCIA = {
    "confirmar_entrenamiento": True,
    "sample_size": 25000,
    "n_iter": 4,
    "cv_folds": 3,
    "promover": True,
}


def ejecutar(comando, timeout=1200):
    """Ejecuta un comando del host y falla si termina con error."""
    proc = subprocess.run(
        comando, cwd=str(PROYECTO), capture_output=True, text=True, timeout=timeout
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Falló {' '.join(comando)} (código {proc.returncode}):\n"
            f"{proc.stderr.strip() or proc.stdout.strip()}"
        )
    return proc.stdout


def pedir(url, data=None, metodo=None):
    """Hace una petición HTTP y devuelve el JSON de la respuesta."""
    cuerpo = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=cuerpo, method=metodo)
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=60) as respuesta:
        return json.loads(respuesta.read().decode())


def esperar_api(segundos=600):
    """Espera a que la API responda en /health."""
    limite = time.time() + segundos
    while time.time() < limite:
        try:
            pedir(f"{API}/health")
            return
        except (urllib.error.URLError, OSError):
            time.sleep(5)
    raise RuntimeError("La API no respondió a tiempo.")


def disparar_dag(dag_id, conf=None):
    """Despausa el DAG, lo dispara con un run_id propio y devuelve ese run_id."""
    marca = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run_id = f"prueba_completa__{marca}"
    ejecutar(EXEC + ["airflow-scheduler", "airflow", "dags", "unpause", dag_id])
    comando = EXEC + [
        "airflow-scheduler", "airflow", "dags", "trigger", dag_id, "-r", run_id,
    ]
    if conf is not None:
        comando += ["-c", json.dumps(conf)]
    ejecutar(comando)
    return run_id


def estado_corrida(dag_id, run_id):
    """Devuelve el estado de una corrida concreta, o None si todavía no aparece."""
    salida = ejecutar(
        EXEC + ["airflow-scheduler", "airflow", "dags", "list-runs", dag_id, "-o", "json"]
    )
    for corrida in json.loads(salida or "[]"):
        if corrida.get("run_id") == run_id:
            return corrida.get("state")
    return None


def esperar_corrida(dag_id, run_id, segundos=7200):
    """Espera a que la corrida termine en success o failed."""
    limite = time.time() + segundos
    estado = None
    while time.time() < limite:
        estado = estado_corrida(dag_id, run_id)
        if estado in ("success", "failed"):
            return estado
        time.sleep(15)
    raise RuntimeError(f"La corrida {run_id} no terminó a tiempo. Último estado: {estado}")


def correr_dag(dag_id, conf=None):
    """Dispara un DAG, espera su resultado y corta la prueba si falla."""
    run_id = disparar_dag(dag_id, conf)
    print(f"{dag_id}: corrida {run_id} disparada, esperando...", flush=True)
    estado = esperar_corrida(dag_id, run_id)
    print(f"{dag_id}: terminó con estado {estado}", flush=True)
    if estado != "success":
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Prueba completa del sistema NYPD.")
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument(
        "--referencia",
        action="store_true",
        help="Corre la configuración de referencia 25000/4/3 y compara métricas.",
    )
    grupo.add_argument(
        "--sin-entrenar",
        action="store_true",
        help="No dispara el entrenamiento; usa el modelo ya publicado.",
    )
    args = parser.parse_args()

    print("Esperando a la API...", flush=True)
    esperar_api()

    if not args.sin_entrenar:
        conf = CONF_REFERENCIA if args.referencia else CONF_RAPIDA
        correr_dag(DAG_ENTRENAMIENTO, conf)
    correr_dag(DAG_VALIDACION)

    salud = pedir(f"{API}/health")
    modelo = pedir(f"{API}/model")
    print("Salud de la API:", salud, flush=True)
    print("Modelo publicado:", modelo["name"], "versión", modelo["version"], flush=True)

    ejemplo = {
        "CMPLNT_FR_DT": "03/02/2026",
        "CMPLNT_FR_TM": "00:08:00",
        "RPT_DT": "03/02/2026",
        "LATITUDE": 40.526814,
        "LONGITUDE": -74.177565,
        "CRM_ATPT_CPTD_CD": "COMPLETED",
        "LOC_OF_OCCUR_DESC": "FRONT OF",
        "PREM_TYP_DESC": "RESIDENCE-HOUSE",
        "JURIS_DESC": "N.Y. POLICE DEPT",
    }
    prediccion = pedir(f"{API}/predict", data=ejemplo)
    print("Predicción de ejemplo:", prediccion, flush=True)

    print("Comparando la API con el modelo sobre filas del test...", flush=True)
    salida = ejecutar(
        EXEC + ["airflow-worker", "python", "-u",
                "/workspace/mlflow_work/verificar_consistencia_api.py"],
        timeout=1800,
    )
    print(salida.strip(), flush=True)

    if args.referencia:
        metricas = modelo.get("metrics", {})
        cv = float(metricas.get("cv_f1_macro", 0.0))
        test = float(metricas.get("test_f1_macro", 0.0))
        ok_cv = abs(cv - 0.451180) <= 1e-6
        ok_test = abs(test - 0.460111) <= 1e-6
        print(f"cv_f1_macro: {cv} (esperado 0.451180) -> {'OK' if ok_cv else 'DIFIERE'}")
        print(f"test_f1_macro: {test} (esperado 0.460111) -> {'OK' if ok_test else 'DIFIERE'}")
        if not (ok_cv and ok_test):
            sys.exit(2)

    print("PRUEBA COMPLETA OK", flush=True)


if __name__ == "__main__":
    main()
