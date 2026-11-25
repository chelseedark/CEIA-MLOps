# Airflow — primer DAG NYPD de validación

## Alcance

Se agregó el DAG `nypd_validacion_mlflow` para realizar una orquestación
real en Airflow 3 sin repetir entrenamiento: valida la integridad del CSV
local y consulta el run y el Logged Model ya registrados en MLflow.

El README docente acepta como requisito mínimo «un DAG de Apache Airflow;
puede ser cualquier tarea, como entrenamiento o ETL». Este DAG cumple una
función de validación de datos y trazabilidad del modelo. **Todavía falta
ejecutarlo desde Airflow en la computadora local para darlo por probado**.

## Flujo del DAG

```text
verificar_snapshot -----------------------+
    (existencia, SHA256, esquema, filas)   |
                                          +--> cierre
verificar_modelo -------------------------+
    (tracking MLflow, run, Logged Model)
```

No modifica el CSV, no entrena, no genera un run nuevo, no evalúa
el test y no altera la versión del modelo.

## Archivos

- `airflow/dags/nypd_validacion_mlflow.py`: DAG Airflow 3;
- `docker-compose.airflow-nypd.yaml`: volumen y variables **solo del worker**;
- `docker-compose.mlflow-work.yaml`: montajes ya validados de MLflow.

El worker Celery ejecuta tareas, y el procesador de DAGs recibe el archivo
por el volumen que ya existe en el Compose docente. El contenedor Airflow
dispone del cliente `mlflow` según `dockerfiles/airflow/requirements.txt`;
esto se confirmará en la prueba local. No hace falta instalar
`scikit-learn` para este DAG de validación.

## Paso 1: obtener archivos de GitHub

Desde GitHub Desktop, **Fetch origin** y **Pull origin** del branch `main`.
Confirmar que existan:
- `airflow/dags/nypd_validacion_mlflow.py`
- `docker-compose.airflow-nypd.yaml`

## Paso 2: validar Compose, sin levantar ni cambiar servicios

Desde `amq2-service-ml` en PowerShell:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml -f docker-compose.airflow-nypd.yaml --profile all config --quiet
```

Si termina sin errores, se comprueba que las configuraciones son compatibles.
**Esta verificación no implica que el DAG esté probado.**

## Paso 3: activar y verificar los servicios

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml -f docker-compose.airflow-nypd.yaml --profile all up -d
```

No usar `down -v`, que elimina volúmenes persistentes y datos.
El override puede recrear el worker para aplicar el montaje. Al terminar,
comprobar el estado con:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml -f docker-compose.airflow-nypd.yaml --profile all ps
```

## Paso 4: comprobar acceso desde el worker

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml -f docker-compose.airflow-nypd.yaml --profile all exec airflow-worker python -c "import os, mlflow; print('CSV:', os.path.isfile(os.environ['NYPD_CSV'])); print('MLflow:', mlflow.__version__)"
```

Si aparece `CSV: True` y una versión de MLflow, la tarea debería
tener sus prerrequisitos. Esto aún no valida la ejecución.

## Paso 5: ver el DAG en Airflow

Abrir la interfaz en `http://localhost:8080` y buscar
`nypd_validacion_mlflow`. Si no aparece, consultar:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml -f docker-compose.airflow-nypd.yaml --profile all exec airflow-dag-processor airflow dags list-import-errors
```

## Paso 6: ejecutar manualmente (solo después de validar los pasos previos)

Activar el DAG si estuviera pausado y presionar **Trigger DAG** una sola vez.
Verificar tres tareas exitosas y revisar los logs del resumen.
Registrar el identificador del DAG Run y las capturas en la bitácora.

## Limitaciones y continuación

- El DAG comprueba una copia específica del CSV y un modelo concreto;
  si cambian los datos o el modelo se actualizan las variables de entorno.
- No ejecuta `train_nypd.py`, no refita modelos y no promociona un
  Logged Model al Registry.
- La API FastAPI de Juli se integra por separado.
- Si el equipo quiere automatizar **también el entrenamiento**, será
  necesario un segundo DAG o una ampliación explícita con un entorno
  de ejecución que tenga las dependencias de scikit-learn y los archivos
  montados. Evitar ejecutarlo como una prueba de infraestructura.
