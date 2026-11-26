# Airflow: orquestación de entrenamiento NYPD

## Relación con los requisitos del TP

El enunciado mínimo de la cátedra admite un DAG de cualquier tarea,
incluidos ETL y entrenamiento, además de un experimento de búsqueda de
hiperparámetros en MLflow, una API REST y documentación técnica.
El DAG `nypd_validacion_mlflow` ya se ejecutó correctamente (25/11/2026)
y cubre el requisito mínimo de orquestación de una validación de datos.
El nuevo `nypd_entrenamiento_mlflow` amplía el trabajo y permite demostrar
el ciclo Airflow → búsqueda Random Forest → MLflow.

## Qué ejecuta el DAG

```text
verificar_precondiciones
   ├─ exige confirmar_entrenamiento=true en dag_run.conf
   ├─ limita presupuesto de cómputo
   └─ ejecuta preflight_airflow.py sin entrenar
               ↓
entrenar_y_registrar
   └─ ejecuta train_nypd.py con CV y registra un run nuevo en MLflow
               ↓
comprobar_run
   └─ exige estado FINISHED y métricas CV
```

No utiliza el conjunto test para elegir hiperparámetros. El script conserva
el test reservado, pero no lo evalúa. No reemplaza el modelo ya validado
ni cambia MODEL_URI de FastAPI. Cualquier promoción queda para la integración
posterior con Christian y Julián.

## Archivos nuevos

- `airflow/dags/nypd_entrenamiento_mlflow.py` — DAG Airflow 3.
- `docker-compose.airflow-entrenamiento.yaml` — agrega al worker acceso
  de solo lectura a los scripts y la URI interna del tracking.

El worker ya tiene `NYPD_CSV` y los secretos de MinIO heredados de los
otros archivos Compose. Se debe comprobar en el worker la presencia de
`pandas`, `sklearn`, `numpy` y `mlflow`. El acceso previo al CSV y
`mlflow` sí fue demostrado, pero no se ha probado todavía la ejecución
de `train_nypd.py` en ese contenedor.

## Validación inicial, sin nuevo entrenamiento

Desde `amq2-service-ml`:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml -f docker-compose.airflow-nypd.yaml -f docker-compose.airflow-entrenamiento.yaml --profile all config --quiet
```

Si termina sin errores, levantar o recrear los servicios con los mismos
cuatro archivos y `up -d`. La recreación del worker incorpora el montaje
pero NO inicia el DAG (schedule=None).

Para verificar la presencia de scripts y dependencias, sin entrenar:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml -f docker-compose.airflow-nypd.yaml -f docker-compose.airflow-entrenamiento.yaml --profile all exec airflow-worker python -u /workspace/mlflow_work/preflight_airflow.py
```

Solo se debe continuar si el preflight informa `Preflight OK`.
Este paso NO genera runs ni modelos.

## Prueba manual controlada

Buscar `nypd_entrenamiento_mlflow` en la UI de Airflow. Confirmar la
presencia de las tres tareas y ausencia de errores de importación propios.
Para una primera ejecución económica, usar **Trigger DAG con configuración**:

```json
{
  "confirmar_entrenamiento": true,
  "sample_size": 6000,
  "n_iter": 2,
  "cv_folds": 2
}
```

La tarea `verificar_precondiciones` rechazará la ejecución sin
`confirmar_entrenamiento: true`. Esto evita corridas costosas accidentales.

Revisar el estado de las tres tareas. En MLflow localizar el nuevo run,
anotar su Run ID y las métricas `cv_f1_macro` y
`cv_balanced_accuracy`. No compararlas con la corrida de 25.000 casos
como si se hubieran entrenado bajo el mismo presupuesto.

## Evidencia esperada y cierre

- DAG reconocido y tareas importadas.
- Preflight completado dentro de airflow-worker.
- Run nuevo en MLflow, con métricas de CV.
- `comprobar_run` en estado Success y nuevo run terminado.
- Run histórico `996968d1706c42c29c8217cf9965d965` conservado.
- Registro de incidencias y capturas en la bitácora de Airflow.

**No usar `docker compose down -v`.** No alterar automáticamente la
referencia de FastAPI al modelo validado.

Estado al crear este documento: archivos preparados y versionados; no se
afirma aún que el DAG de entrenamiento haya sido ejecutado o validado
en Docker.
