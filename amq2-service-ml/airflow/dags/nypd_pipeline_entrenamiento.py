"""DAG del recorrido completo del modelo NYPD.

Orquesta la validación del snapshot, la búsqueda de hiperparámetros, la
evaluación sobre el conjunto de test reservado, el registro del modelo en el
Model Registry de MLflow y la recarga de la API. Solo se dispara de forma
manual con confirmación explícita. El conjunto de test no interviene en la
selección del modelo ni en la promoción, solo se reporta.
"""
from __future__ import annotations

from datetime import datetime, timedelta
import os
from pathlib import Path
import re
import subprocess
import sys

from airflow.sdk import dag, get_current_context, task

WORK_DIR = Path("/workspace/mlflow_work")
RUN_RE = re.compile(r"^Run ID:\s*([a-f0-9]{32})\s*$")
EVAL_RUN_RE = re.compile(r"^Eval Run ID:\s*([a-f0-9]{32})\s*$")
MODEL_VERSION_RE = re.compile(r"^Model version:\s*(\d+)\s*$")
ALIAS_RE = re.compile(r"^Alias:\s*(\S+)\s*$")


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


# Espera máxima de POST /model/reload. La API responde recién cuando terminó
# la carga y, con MLflow caído, cada llamada de su cliente puede tardar unos
# 36 s (2 reintentos de 10 s más el backoff); si además espera a otra carga en
# curso, el peor caso ronda los 75 s. 120 s cubre ese caso con margen.
TIMEOUT_RECARGA = 120
TIMEOUT_CONSULTA = 30


def _pedir_json(req, timeout: float) -> dict:
    """Hace la petición y devuelve el JSON. Cualquier falla es RuntimeError.

    HTTPError es subclase de URLError, así que se atrapa primero para
    informar el código y el detalle que devolvió la API.
    """
    import json
    import urllib.error
    import urllib.request

    destino = req.full_url if hasattr(req, "full_url") else req
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        detalle = exc.read().decode(errors="replace")[:500]
        raise RuntimeError(f"{destino} respondió HTTP {exc.code}: {detalle}") from exc
    except (urllib.error.URLError, OSError) as exc:  # conexión, DNS o timeout
        raise RuntimeError(f"No se pudo contactar {destino}: {exc}") from exc
    except ValueError as exc:
        raise RuntimeError(f"{destino} no devolvió un JSON válido: {exc}") from exc


def _recargar_y_verificar(url: str, version_esperada: str | None,
                          timeout: float = TIMEOUT_RECARGA) -> str:
    """Recarga la API y, si se indica, comprueba que sirva `version_esperada`.

    Lanza RuntimeError si la recarga falla o si la versión informada por
    /model/reload o por /model no es la esperada.
    """
    import urllib.request

    req = urllib.request.Request(f"{url}/model/reload", data=b"", method="POST")
    recarga = _pedir_json(req, timeout)
    print("API recargada:", recarga, flush=True)
    if version_esperada is None:
        return str(recarga.get("model_version"))
    modelo = _pedir_json(f"{url}/model", min(timeout, TIMEOUT_CONSULTA))
    informada = str(recarga.get("model_version"))
    servida = str(modelo.get("version"))
    if informada != str(version_esperada) or servida != str(version_esperada):
        raise RuntimeError(
            f"La API no quedó sirviendo la versión {version_esperada}: "
            f"/model/reload informó {informada} y /model informa {servida}."
        )
    print(f"La API sirve la versión {servida}, la esperada.", flush=True)
    return servida


def _recargar_api(registro: dict, url: str, timeout: float = TIMEOUT_RECARGA) -> None:
    """Lógica de la tarea recargar_api.

    Con una versión nueva como champion, la publicación no está completa
    hasta que la API la sirve: cualquier falla termina la tarea en failed.
    Con un challenger, la API sigue sirviendo el champion de antes, así que
    la recarga es solo de cortesía y una falla queda como aviso, igual que
    antes de este cambio.
    """
    if not isinstance(registro, dict) or "version" not in registro or "alias" not in registro:
        raise RuntimeError(f"Falta la versión y el alias registrados (se recibió {registro!r}).")
    if registro["alias"] == "champion":
        _recargar_y_verificar(url, registro["version"], timeout)
        return
    try:
        _recargar_y_verificar(url, None, timeout)
    except RuntimeError as exc:
        print(
            f"Aviso: la versión {registro['version']} quedó como {registro['alias']} "
            f"y la API sigue con el champion vigente ({exc}).",
            flush=True,
        )


@dag(
    dag_id="nypd_pipeline_entrenamiento",
    description="Validación, entrenamiento, evaluación, registro y publicación del modelo NYPD",
    schedule=None,
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    tags=["CEIA", "NYPD", "MLflow", "entrenamiento"],
    doc_md="""
## Qué hace este DAG

Corre el recorrido completo del modelo: valida el snapshot comprimido, busca
hiperparámetros con validación cruzada, evalúa una sola vez sobre el conjunto
de test reservado, registra el modelo en MLflow y recarga la API para que
sirva la versión nueva.

El conjunto de test no participa de la búsqueda ni de la decisión de
promoción. La comparación que se muestra al promover usa la métrica de
validación cruzada, nunca la de test.
""",
)
def nypd_pipeline_entrenamiento():
    @task(
        doc_md="Comprueba la autorización, el presupuesto y el entorno antes de tocar MLflow.",
    )
    def verificar_precondiciones() -> dict:
        """Valida la confirmación, el presupuesto y las dependencias del entorno."""
        ctx = get_current_context()
        conf = (ctx["dag_run"].conf or {}) if ctx.get("dag_run") else {}
        if conf.get("confirmar_entrenamiento") is not True:
            raise ValueError(
                "Para generar un nuevo modelo, ejecutar manualmente con "
                "DAG Run config: {\"confirmar_entrenamiento\": true}. "
                "El DAG no entrena sin autorización explícita."
            )
        sample, iterations, folds = (
            int(conf.get("sample_size", 25000)),
            int(conf.get("n_iter", 4)),
            int(conf.get("cv_folds", 3)),
        )
        promover = conf.get("promover") is True
        if not (100 <= sample <= 25000 and 1 <= iterations <= 4 and 2 <= folds <= 3):
            raise ValueError(
                "Parámetros fuera del presupuesto permitido: "
                "sample_size=100..25000, n_iter=1..4, cv_folds=2..3."
            )
        print("Configuración de búsqueda:", sample, iterations, folds)
        env = os.environ.copy()
        env["NYPD_WORK_DIR"] = str(WORK_DIR)
        _ejecutar_script("preflight_airflow.py", env)
        return {
            "sample_size": sample,
            "n_iter": iterations,
            "cv_folds": folds,
            "promover": promover,
        }

    @task(
        doc_md="Valida la huella, el esquema y las etiquetas del snapshot comprimido.",
    )
    def validar_snapshot(config: dict) -> dict:
        """Ejecuta la validación del snapshot y deja pasar la configuración."""
        env = os.environ.copy()
        env["NYPD_WORK_DIR"] = str(WORK_DIR)
        _ejecutar_script("validar_snapshot.py", env)
        return config

    @task(
        retries=0,
        execution_timeout=timedelta(hours=2),
        doc_md="Entrena con la búsqueda de hiperparámetros y registra el Logged Model.",
    )
    def entrenar(config: dict) -> str:
        """Inicia un run nuevo de entrenamiento y devuelve su identificador."""
        env = os.environ.copy()
        env.update({
            "NYPD_WORK_DIR": str(WORK_DIR),
            "NYPD_SAMPLE_SIZE": str(config["sample_size"]),
            "NYPD_N_ITER": str(config["n_iter"]),
            "NYPD_CV_FOLDS": str(config["cv_folds"]),
        })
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

    @task(
        retries=0,
        doc_md="Evalúa el modelo sobre el test reservado, sin reentrenar ni ajustar parámetros.",
    )
    def evaluar_test(training_run_id: str) -> str:
        """Evalúa el modelo del run de entrenamiento y devuelve el run de evaluación."""
        env = os.environ.copy()
        env.update({
            "NYPD_WORK_DIR": str(WORK_DIR),
            "NYPD_TRAIN_RUN_ID": training_run_id,
        })
        output = _ejecutar_script("evaluate_nypd.py", env)
        matches = [
            m.group(1) for line in output.splitlines() if (m := EVAL_RUN_RE.match(line))
        ]
        if len(matches) != 1:
            raise RuntimeError("No se pudo identificar un único Eval Run ID en la salida")
        print("Eval Run ID:", matches[0])
        return matches[0]

    @task(
        retries=0,
        doc_md="Registra el modelo en MLflow y aplica la política de alias champion y challenger.",
    )
    def registrar_modelo(config: dict, training_run_id: str, eval_run_id: str) -> dict:
        """Registra el modelo y devuelve la versión y el alias asignados."""
        env = os.environ.copy()
        env.update({
            "NYPD_WORK_DIR": str(WORK_DIR),
            "NYPD_TRAIN_RUN_ID": training_run_id,
            "NYPD_EVAL_RUN_ID": eval_run_id,
            "NYPD_PROMOVER": "true" if config["promover"] else "false",
        })
        output = _ejecutar_script("register_nypd.py", env)
        versiones = [
            m.group(1) for line in output.splitlines()
            if (m := MODEL_VERSION_RE.match(line))
        ]
        aliases = [
            m.group(1) for line in output.splitlines() if (m := ALIAS_RE.match(line))
        ]
        if len(versiones) != 1 or len(aliases) != 1:
            raise RuntimeError("No se pudieron identificar la versión y el alias")
        print("Model version:", versiones[0], "Alias:", aliases[0])
        return {"version": versiones[0], "alias": aliases[0]}

    @task(
        retries=1,
        retry_delay=timedelta(seconds=30),
        execution_timeout=timedelta(minutes=10),
        doc_md=(
            "Recarga la API. Si la versión nueva es champion, falla si la recarga "
            "no se completa o si la API no queda sirviendo esa versión. Si es "
            "challenger, la recarga es solo un aviso y no falla."
        ),
    )
    def recargar_api(registro: dict) -> None:
        """Pide a la API que vuelva a resolver el alias y cargue la versión vigente."""
        url = os.environ.get("NYPD_API_URL", "http://fastapi:8800")
        _recargar_api(registro, url)

    config = verificar_precondiciones()
    config_validado = validar_snapshot(config)
    run_entrenamiento = entrenar(config_validado)
    run_evaluacion = evaluar_test(run_entrenamiento)
    registro = registrar_modelo(config_validado, run_entrenamiento, run_evaluacion)
    recargar_api(registro)


nypd_pipeline_entrenamiento()
