# API de clasificación legal NYPD (`nypd_api`)

Servicio REST que predice la categoría legal de una denuncia del dataset
NYPD Complaint Data: **FELONY**, **MISDEMEANOR** o **VIOLATION** (campo
`LAW_CAT_CD`). Sirve el pipeline Random Forest del TP de Aprendizaje de
Máquina I que el subequipo de MLflow entrena con
[`mlflow_work/train_nypd.py`](../../mlflow_work/train_nypd.py) y registra
como *Logged Model* en MLflow.

La API recibe registros con los **campos originales del CSV**, les aplica
la misma limpieza determinística que se usó al entrenar y devuelve la clase
predicha junto con la probabilidad de cada clase.

> El modelo tiene capacidad predictiva limitada (F1 macro de test 0,46,
> según la evaluación documentada por el subequipo MLflow).
> Sus predicciones pueden ser incorrectas y no reemplazan un análisis
> jurídico.

## Cómo funciona

```text
JSON con registros NYPD crudos
  → validación Pydantic (schemas.py)
  → "" y "(null)" como faltantes; HOUSING_PSA / TRANSIT_DISTRICT a número
  → limpieza_deterministica()  ← copia de nypd_features.py guardada en el modelo
  → rechazo (422) de registros con variables críticas vacías, como el dropna del entrenamiento
  → 15 predictores con el orden y los tipos del entrenamiento
  → pipeline.predict_proba() / predict()   (NYPDFeatureTransformer + RandomForest)
  → clase y probabilidades asociadas por classes_
```

La función de limpieza no está copiada en este componente: se toma de los
artefactos del modelo que se carga (`code/nypd_features.py`). Así la API
siempre usa el mismo código con el que ese modelo fue entrenado. Al cargar,
el servicio verifica que el transformador del pipeline provenga de esos
artefactos, que el modelo tenga las etapas `prep` y `model` y las tres
clases esperadas, y compara las versiones de su `requirements.txt` con las
instaladas.

El modelo se carga una sola vez, en segundo plano al iniciar el servidor, y
se reutiliza en todas las solicitudes. Si la carga falla (por ejemplo, porque
MLflow todavía no responde), `/health` lo informa y durante 30 segundos
`/predict` responde 503 al instante, sin volver a intentar; pasado ese
tiempo, la siguiente predicción reintenta la carga. Una carga fallida no
deja archivos temporales.

## Estructura

```text
dockerfiles/fastapi/
├── Dockerfile              imagen de ejecución
├── requirements.txt        dependencias de ejecución (versiones fijadas)
├── requirements-dev.txt    + pytest y httpx2, solo para pruebas
├── nypd_api/
│   ├── main.py             app FastAPI: ciclo de vida, rutas y errores
│   ├── schemas.py          modelos Pydantic de entrada y salida
│   ├── preprocessing.py    registros crudos → 15 predictores
│   ├── model_service.py    carga del Logged Model e inferencia
│   └── config.py           variables de entorno
├── tests/                  pruebas unitarias, de equivalencia y HTTP
└── docs/BITACORA_TECNICA.md  decisiones, pruebas y pendientes
```

`app.py` es el ejemplo original del docente: no forma parte de este
componente y la imagen no lo incluye.

## Dependencias

Las versiones están fijadas para coincidir con el `requirements.txt` que
MLflow guardó junto al modelo (Python 3.12.16):

| Paquete | Versión | Uso |
| --- | --- | --- |
| fastapi / uvicorn | 0.165.0 / 0.54.0 | Servicio HTTP |
| pydantic | 2.14.4 | Validación y esquemas |
| mlflow-skinny | 3.16.1 | Cliente de MLflow para cargar el modelo |
| scikit-learn, pandas, numpy, scipy, cloudpickle, pyarrow | 1.9.1, 3.1.1, 2.5.5, 1.18.1, 3.1.3, 25.0.1 | Deserializar y ejecutar el pipeline como en el entrenamiento |
| joblib / threadpoolctl | 1.6.0 / 3.8.0 | Dependencias de scikit-learn que intervienen en la deserialización |
| boto3 | 1.44.9 | Descargar artefactos desde MinIO (API S3) |

Si se reentrena con otras versiones, hay que actualizar `requirements.txt`
con el del nuevo modelo; `/health` muestra cualquier diferencia en
`modelo.versiones_distintas`.

## Configuración

| Variable | Obligatoria | Descripción |
| --- | --- | --- |
| `MODEL_URI` | sí, para predecir | URI del Logged Model, por ejemplo `models:/m-59bdc18c7d7641ad8922a123c86d0109`. El ID lo genera MLflow al entrenar y es distinto en cada instalación: no hay valor por defecto. Sin esta variable la API arranca, pero `/predict` responde 503. |
| `MLFLOW_TRACKING_URI` | no | Servidor de tracking. Por defecto `http://mlflow:5000` (nombre del servicio en la red Docker; `localhost:5001` solo sirve desde la computadora anfitriona). |
| `MLFLOW_HTTP_REQUEST_MAX_RETRIES`, `MLFLOW_HTTP_REQUEST_TIMEOUT` | no | Reintentos y timeout (s) de las llamadas a MLflow. La imagen los fija en `2` y `10` para que una carga con MLflow caído falle en segundos (los valores por defecto de MLflow, 7 y 120, la demoran varios minutos). Se pueden sobrescribir con `-e`. |
| `MLFLOW_S3_ENDPOINT_URL` | sí | Endpoint de MinIO, `http://s3:9000` dentro de Docker. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | sí | Credenciales de MinIO. En el entorno docente son `MINIO_ACCESS_KEY` / `MINIO_SECRET_ACCESS_KEY` del `.env`. |

Para encontrar el `MODEL_URI` propio después de entrenar: en la interfaz de
MLflow (`http://localhost:5001`), abrir el run de
`NYPD-RandomForest-entrenamiento` y copiar el ID del modelo
`pipeline_random_forest` (empieza con `m-`).

## Construir y ejecutar el contenedor

Requisitos: el perfil `mlflow` del entorno docente levantado (PostgreSQL,
MinIO y MLflow) y un modelo entrenado con `train_nypd.py`. Desde
`amq2-service-ml`, en PowerShell:

```powershell
docker build -t nypd-api:dev dockerfiles/fastapi
```

```powershell
docker run -d --name nypd-api-dev --network amq2-service-ml_backend -p 8800:8800 -e MODEL_URI=models:/<ID-del-modelo> -e MLFLOW_TRACKING_URI=http://mlflow:5000 -e MLFLOW_S3_ENDPOINT_URL=http://s3:9000 -e AWS_ACCESS_KEY_ID=minio -e AWS_SECRET_ACCESS_KEY=minio123 nypd-api:dev
```

La red `amq2-service-ml_backend` la crea Docker Compose al levantar el
entorno; es la que permite resolver `mlflow` y `s3` por nombre. Las
credenciales son las de desarrollo del entorno docente.

La API queda en `http://localhost:8800` y la documentación interactiva en
`http://localhost:8800/docs`. Para detenerla:

```powershell
docker rm -f nypd-api-dev
```

La integración de este servicio en `docker-compose.yaml` está pendiente de
acordar con el equipo (ver la bitácora, sección 9).

## Endpoints

### `GET /`

Nombre, versión y rutas disponibles.

### `GET /health`

Responde **200 mientras el servidor funcione**, aunque el modelo no esté
disponible. `estado` vale `ok` si se puede predecir y `degradado` si no;
`modelo.error` explica el motivo.

```json
{
  "servidor": "ok",
  "estado": "ok",
  "modelo": {
    "disponible": true,
    "cargando": false,
    "model_uri": "models:/m-59bdc18c7d7641ad8922a123c86d0109",
    "tracking_uri": "http://mlflow:5000",
    "error": null,
    "clases": ["FELONY", "MISDEMEANOR", "VIOLATION"],
    "sha256_codigo": "289454edeb28f500bec000c1f5d2c74f4d422ec34043247d5d313ca0a82df217",
    "versiones_distintas": {}
  }
}
```

### `POST /predict`

Recibe entre 1 y 1000 registros. Campos obligatorios: `CMPLNT_FR_DT`,
`CMPLNT_FR_TM` (`HH:MM:SS`), `RPT_DT`, `LATITUDE` y `LONGITUDE` (también
`Latitude` / `Longitude`, como en el CSV). Los categóricos son opcionales:
si faltan, se tratan igual que en el entrenamiento. Se aceptan columnas
adicionales del CSV, que se ignoran; por ejemplo, `LAW_CAT_CD` no se usa.

Solicitud:

```json
{
  "registros": [
    {
      "CMPLNT_NUM": "321141941",
      "CMPLNT_FR_DT": "03/14/2026", "CMPLNT_FR_TM": "21:30:00", "RPT_DT": "03/16/2026",
      "LATITUDE": 40.8075, "LONGITUDE": -73.9453,
      "CRM_ATPT_CPTD_CD": "COMPLETED", "LOC_OF_OCCUR_DESC": "INSIDE",
      "PREM_TYP_DESC": "TRANSIT - NYC SUBWAY", "JURIS_DESC": "N.Y. TRANSIT POLICE",
      "STATION_NAME": "125 STREET", "TRANSIT_DISTRICT": 32
    },
    {
      "CMPLNT_FR_DT": "05/02/2026", "CMPLNT_FR_TM": "14:05:00", "RPT_DT": "05/02/2026",
      "Latitude": "40,6782", "Longitude": "-73,9442",
      "CRM_ATPT_CPTD_CD": "ATTEMPTED", "LOC_OF_OCCUR_DESC": "FRONT OF",
      "PREM_TYP_DESC": "STREET", "JURIS_DESC": "N.Y. POLICE DEPT",
      "HADEVELOPT": "(null)", "HOUSING_PSA": ""
    }
  ]
}
```

Respuesta 200 (valores obtenidos con el modelo `m-59bdc18c…`):

```json
{
  "model_uri": "models:/m-59bdc18c7d7641ad8922a123c86d0109",
  "predicciones": [
    {"indice": 0, "CMPLNT_NUM": "321141941", "prediccion": "MISDEMEANOR",
     "probabilidades": {"FELONY": 0.2825, "MISDEMEANOR": 0.4694, "VIOLATION": 0.2481}},
    {"indice": 1, "CMPLNT_NUM": null, "prediccion": "FELONY",
     "probabilidades": {"FELONY": 0.7399, "MISDEMEANOR": 0.1942, "VIOLATION": 0.0659}}
  ]
}
```

(Probabilidades redondeadas aquí; la API devuelve el valor completo.)

Errores:

| Código | Cuándo | Cuerpo |
| --- | --- | --- |
| 422 | La solicitud no cumple el esquema, o algún registro no pasa la limpieza (fecha ilegible o posterior al reporte, hora fuera de `HH:MM:SS`, coordenada 0, etc.). Se rechaza la solicitud completa. | `ErrorPrediccion` |
| 503 | El modelo no está disponible: falta `MODEL_URI` o falló la carga. | `ErrorServicio` |
| 500 | Falla inesperada del pipeline. El detalle queda en el log. | `ErrorServicio` |

Ejemplo de 422 (hora `24:00:00`):

```json
{
  "detail": "1 registro(s) no pueden prepararse para el modelo.",
  "errores": [
    {"indice": 0, "campos": ["CMPLNT_FR_HOUR"],
     "motivo": "CMPLNT_FR_TM no es una hora válida HH:MM:SS (00 a 23)."}
  ]
}
```

Desde PowerShell:

```powershell
Invoke-RestMethod -Method Post http://localhost:8800/predict -ContentType 'application/json' -Body '{"registros":[{"CMPLNT_FR_DT":"03/14/2026","CMPLNT_FR_TM":"21:30:00","RPT_DT":"03/16/2026","LATITUDE":40.8075,"LONGITUDE":-73.9453}]}'
```

## Pruebas

Las pruebas corren en un contenedor descartable de la misma imagen, para
usar exactamente las versiones de la API. Montan en solo lectura este
componente, `mlflow_work/` (de donde se toma la limpieza de referencia) y
`datasets/` (el CSV, para las pruebas de equivalencia). Desde
`amq2-service-ml`, con la imagen construida y el perfil `mlflow` levantado:

```powershell
docker run --rm --network amq2-service-ml_backend -e MODEL_URI=models:/<ID-del-modelo> -e MLFLOW_TRACKING_URI=http://mlflow:5000 -e MLFLOW_S3_ENDPOINT_URL=http://s3:9000 -e AWS_ACCESS_KEY_ID=minio -e AWS_SECRET_ACCESS_KEY=minio123 -v "$PWD\dockerfiles\fastapi:/app:ro" -v "$PWD\mlflow_work:/ref/mlflow_work:ro" -v "$PWD\datasets:/ref/datasets:ro" -w /app --entrypoint sh nypd-api:dev -c "pip install --user -q -r requirements-dev.txt && python -m pytest -p no:cacheprovider -q tests"
```

| Archivo | Qué prueba |
| --- | --- |
| `test_preprocessing.py` | Preparación de registros: un registro, lotes, normalizaciones del CSV, tipos, motivos de rechazo |
| `test_equivalencia_entrenamiento.py` | Sobre el CSV completo, la API produce exactamente las mismas 15 columnas que `train_nypd.obtener_datos()` y rechaza las mismas filas |
| `test_model_service.py` | Carga, verificación y errores del modelo; probabilidades por `classes_`; `predict_proba` idéntico con datos preparados por el entrenamiento y por la API |
| `test_api.py` | Rutas HTTP, códigos 422/503/500, ciclo de vida y contrato OpenAPI |

Sin `MODEL_URI` se omiten las pruebas que necesitan MLflow, y sin el CSV o
`mlflow_work/` las que los requieren. La suite completa (88 pruebas) tarda
unos 3 minutos. Si un modelo se reentrena con otro snapshot, hay que volver
a correr las pruebas de equivalencia (ver la bitácora, sección 8.2).

## Limitaciones conocidas

- La API no aplica el filtro de período del entrenamiento: acepta reportes
  fuera de enero a junio de 2026, población que el modelo no vio.
- El modelo depende de pandas 3: su copia de `nypd_features.py` usa
  `Series.dt.dayofweek`, marcado como obsoleto para pandas 4.
- El modelo se deserializa con cloudpickle: cargar solo modelos de fuentes
  confiables.
- No hay promoción automática de modelos: si se reentrena, hay que
  actualizar `MODEL_URI`.
- `/health` responde 200 aunque el modelo no esté disponible: indica que el
  servidor funciona. Para saber si puede predecir hay que leer
  `modelo.disponible` (o `estado`).
- Antes de cargar, el servicio quita de `sys.modules` los módulos con el
  mismo nombre que los archivos de `code/` del modelo. Por eso los
  `code_paths` del modelo deben contener solo `nypd_features.py`.

El detalle de decisiones, pruebas y pendientes está en
[`docs/BITACORA_TECNICA.md`](docs/BITACORA_TECNICA.md).
