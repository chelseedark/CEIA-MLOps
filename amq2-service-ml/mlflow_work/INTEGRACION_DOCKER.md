# Integración MLflow: datos y scripts reproducibles

Este documento acompaña `docker-compose.mlflow-work.yaml`. El archivo original
`docker-compose.yaml` del docente no se modifica.

## Qué cambia

- Se monta `./mlflow_work` como `/workspace/mlflow_work` (solo lectura).
- Se monta `./datasets` como `/workspace/datasets` (solo lectura).
- La variable `NYPD_CSV` apunta al CSV dentro del montaje.
- El modelo y las métricas siguen en el servidor MLflow actual y los artefactos
  permanecen en MinIO. Los montajes no sustituyen esos servicios.

El CSV debe existir **solo localmente**, en
`amq2-service-ml/datasets/NYPD_Complaint_Data_Current_2026_Q2.csv`.
No subirlo al repositorio (se mantiene ignorado en `.gitignore`).

## Verificación en PowerShell (Windows 11)

Desde la carpeta `amq2-service-ml`, después de actualizar GitHub Desktop:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all config --quiet
```

Si el comando termina sin errores, activar el montaje:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all up -d mlflow
```

Esto puede recrear el contenedor `mlflow` pero no elimina los volúmenes
persistentes de PostgreSQL ni MinIO. **No usar `down -v`.**
Los scripts viejos copiados a `/tmp` dejarán de ser necesarios.

Para confirmar los montajes:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all exec mlflow python -c "import os; print('CSV:', os.path.isfile(os.environ['NYPD_CSV'])); print('Script:', os.path.isfile('/workspace/mlflow_work/train_nypd.py'))"
```

Ambos valores deben ser `True`.

### Entrenar desde el montaje (cuando se decida ejecutar otra corrida)

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all exec -e NYPD_SAMPLE_SIZE=25000 -e NYPD_N_ITER=4 -e NYPD_CV_FOLDS=3 mlflow python -u /workspace/mlflow_work/train_nypd.py
```

Este último comando **inicia un entrenamiento nuevo**: no ejecutarlo solo para
comprobar los montajes. La evaluación de test ya se realizó y sus métricas se
encuentran registradas. No utilizar test para escoger hiperparámetros.

## Interfaces con el resto del equipo

- Para FastAPI (Julián), la URI de tracking **dentro de Docker** es
  `http://mlflow:5000` (no usar `localhost` desde el contenedor FastAPI).
  Debe localizar el modelo del run de entrenamiento
  `996968d1706c42c29c8217cf9965d965` en MLflow.
  La clase `NYPDFeatureTransformer` forma parte del pipeline guardado.
- Para Airflow (Federico), este archivo solo monta los datos y scripts en
  el contenedor `mlflow`. El acceso desde el worker o una tarea orquestada
  debe diseñarse aparte. No asumir que Airflow ve esos archivos.
- El modelo recibe **15 columnas de entrada ya preparadas** (ver
  `PREDICTORES` en `train_nypd.py`); la limpieza determinística previa
  al pipeline debe contemplarse al definir la entrada de la API.
