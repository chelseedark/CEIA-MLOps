"""Pruebas de la tarea recargar_api del DAG nypd_pipeline_entrenamiento.

Simulan la API con un servidor HTTP local, así que no necesitan el stack.
Usan solo unittest porque la imagen de Airflow no incluye pytest. Desde
amq2-service-ml/:

    docker run --rm --entrypoint python -v ./airflow/dags:/opt/airflow/dags:ro \
      -v ./airflow/tests:/opt/airflow/tests:ro -e PYTHONPATH=/opt/airflow/dags \
      extending_airflow -m unittest discover -s /opt/airflow/tests -v
"""
import contextlib
import io
import json
import socket
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import nypd_pipeline_entrenamiento as dag_mod


class ApiFalsa:
    """Servidor que responde /model/reload y /model según la configuración."""

    def __init__(self, reload_status=200, reload_version="2", model_version="2",
                 demora_reload=0.0, cuerpo_reload=None):
        self.reload_status = reload_status
        self.reload_version = reload_version
        self.model_version = model_version
        self.demora_reload = demora_reload
        self.cuerpo_reload = cuerpo_reload
        self.pedidos = []
        api = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _responder(self, status, cuerpo):
                datos = cuerpo if isinstance(cuerpo, bytes) else json.dumps(cuerpo, ensure_ascii=False).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(datos)))
                self.end_headers()
                self.wfile.write(datos)

            def do_POST(self):
                api.pedidos.append(("POST", self.path))
                time.sleep(api.demora_reload)
                if api.cuerpo_reload is not None:
                    return self._responder(api.reload_status, api.cuerpo_reload)
                if api.reload_status != 200:
                    return self._responder(
                        api.reload_status,
                        {"detail": "No se pudo cargar el modelo: MLflow caído"},
                    )
                return self._responder(200, {
                    "status": "ok",
                    "model_name": "nypd_law_cat_random_forest",
                    "model_alias": "champion",
                    "model_version": api.reload_version,
                })

            def do_GET(self):
                api.pedidos.append(("GET", self.path))
                self._responder(200, {"version": api.model_version})

        self.servidor = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.servidor.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.servidor.server_address[1]}"
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()

    def cerrar(self):
        self.servidor.shutdown()
        self.servidor.server_close()


def puerto_cerrado():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


CHAMPION = {"version": "2", "alias": "champion"}
CHALLENGER = {"version": "3", "alias": "challenger"}


class RecargaChampion(unittest.TestCase):
    """Con un champion nuevo, cualquier falla debe terminar la tarea en failed."""

    def usar_api(self, **kwargs):
        api = ApiFalsa(**kwargs)
        self.addCleanup(api.cerrar)
        return api

    def test_recarga_exitosa_con_la_version_esperada(self):
        api = self.usar_api()
        dag_mod._recargar_api(CHAMPION, api.url, timeout=5)
        self.assertEqual(api.pedidos, [("POST", "/model/reload"), ("GET", "/model")])

    def test_error_http_falla(self):
        api = self.usar_api(reload_status=503)
        with self.assertRaisesRegex(RuntimeError, "HTTP 503.*MLflow caído"):
            dag_mod._recargar_api(CHAMPION, api.url, timeout=5)

    def test_error_http_500_falla(self):
        api = self.usar_api(reload_status=500)
        with self.assertRaisesRegex(RuntimeError, "HTTP 500"):
            dag_mod._recargar_api(CHAMPION, api.url, timeout=5)

    def test_api_caida_falla(self):
        with self.assertRaisesRegex(RuntimeError, "No se pudo contactar"):
            dag_mod._recargar_api(CHAMPION, puerto_cerrado(), timeout=5)

    def test_host_inexistente_falla(self):
        with self.assertRaisesRegex(RuntimeError, "No se pudo contactar"):
            dag_mod._recargar_api(CHAMPION, "http://host-inexistente.invalid:8800", timeout=5)

    def test_timeout_falla(self):
        api = self.usar_api(demora_reload=2)
        inicio = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "No se pudo contactar"):
            dag_mod._recargar_api(CHAMPION, api.url, timeout=0.5)
        self.assertLess(time.monotonic() - inicio, 2)

    def test_version_distinta_en_reload_falla(self):
        api = self.usar_api(reload_version="1", model_version="1")
        with self.assertRaisesRegex(RuntimeError, "no quedó sirviendo la versión 2"):
            dag_mod._recargar_api(CHAMPION, api.url, timeout=5)

    def test_version_distinta_en_model_falla(self):
        api = self.usar_api(reload_version="2", model_version="1")
        with self.assertRaisesRegex(RuntimeError, "/model informa 1"):
            dag_mod._recargar_api(CHAMPION, api.url, timeout=5)

    def test_respuesta_que_no_es_json_falla(self):
        api = self.usar_api(cuerpo_reload=b"<html>proxy</html>")
        with self.assertRaisesRegex(RuntimeError, "JSON"):
            dag_mod._recargar_api(CHAMPION, api.url, timeout=5)

    def test_sin_registro_falla(self):
        for registro in (None, {}, {"version": "2"}):
            with self.subTest(registro=registro):
                with self.assertRaises(RuntimeError):
                    dag_mod._recargar_api(registro, "http://no-se-usa", timeout=5)


class RecargaChallenger(unittest.TestCase):
    """Con un challenger se conserva el comportamiento anterior: aviso, sin fallar."""

    def test_challenger_recarga_sin_exigir_su_version(self):
        api = ApiFalsa(reload_version="2", model_version="2")
        self.addCleanup(api.cerrar)
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            dag_mod._recargar_api(CHALLENGER, api.url, timeout=5)
        self.assertEqual(api.pedidos, [("POST", "/model/reload")])
        self.assertNotIn("Aviso", salida.getvalue())

    def test_challenger_con_api_caida_solo_avisa(self):
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            dag_mod._recargar_api(CHALLENGER, puerto_cerrado(), timeout=5)
        self.assertIn("Aviso", salida.getvalue())
        self.assertIn("challenger", salida.getvalue())

    def test_challenger_con_error_http_solo_avisa(self):
        api = ApiFalsa(reload_status=503)
        self.addCleanup(api.cerrar)
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            dag_mod._recargar_api(CHALLENGER, api.url, timeout=5)
        self.assertIn("Aviso", salida.getvalue())


class ConfiguracionDeLaTarea(unittest.TestCase):

    def test_timeout_de_recarga_supera_el_peor_caso_de_la_api(self):
        # Peor caso estimado de /model/reload con MLflow sin responder: unos
        # 75 s (ver TIMEOUT_RECARGA). El DAG no debe cortar antes.
        self.assertGreaterEqual(dag_mod.TIMEOUT_RECARGA, 90)

    def test_el_dag_conserva_sus_tareas_y_dependencias(self):
        dag = dag_mod.nypd_pipeline_entrenamiento()
        self.assertEqual(
            sorted(dag.task_ids),
            sorted(["verificar_precondiciones", "validar_snapshot", "entrenar",
                    "evaluar_test", "registrar_modelo", "recargar_api"]),
        )
        recarga = dag.get_task("recargar_api")
        self.assertEqual(recarga.upstream_task_ids, {"registrar_modelo"})
        self.assertGreater(recarga.execution_timeout.total_seconds(), dag_mod.TIMEOUT_RECARGA)


if __name__ == "__main__":
    unittest.main()
