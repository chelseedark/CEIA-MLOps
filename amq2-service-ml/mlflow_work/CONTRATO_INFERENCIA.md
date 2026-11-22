# Contrato de inferencia del pipeline NYPD — integración con FastAPI

## Referencia al modelo
- Run de entrenamiento validado: `996968d1706c42c29c8217cf9965d965`.
- Experimento MLflow: `NYPD-RandomForest-entrenamiento` (ID 2).
- Modelo lógico: `pipeline_random_forest`, tipo `sklearn.pipeline.Pipeline`.
- Model ID comprobado tras recrear Docker: `m-ac43771116e3439ea0ad758bf04e64d5`. Puede utilizarse directamente como referencia de inferencia en el entorno MLflow actual.
- Etapas verificadas: `prep` (`NYPDFeatureTransformer`) y `model` (`RandomForestClassifier`).
- La URI del servidor de tracking **entre contenedores Docker** es `http://mlflow:5000`. El puerto de Windows es `http://localhost:5001`; no funciona como destino de otro contenedor.
- El modelo se almacena como *Logged Model* de MLflow 3; no confundirlo con el registro formal de versiones (*Model Registry*).

## Datos requeridos por predict

La entrada a `pipeline.predict()` es un DataFrame de pandas con las siguientes 15 columnas **ya preparadas mediante limpieza determinística**:

| Campo | Función o tipo esperado |
| --- | --- |
| `LATITUDE` | coordenada numérica |
| `LONGITUDE` | coordenada numérica |
| `DEMORA_REPORTE_DIAS` | días transcurridos entre hecho y reporte, numérico |
| `CMPLNT_FR_MONTH` | mes del hecho (1–12), numérico |
| `CMPLNT_FR_DOW` | día de semana del hecho, codificación utilizada por el TP original |
| `CMPLNT_FR_HOUR` | hora del hecho (0–23), numérico |
| `CRM_ATPT_CPTD_CD` | estado del hecho, categórico |
| `LOC_OF_OCCUR_DESC` | descripción de ubicación, categórico |
| `PREM_TYP_DESC` | tipo de establecimiento, categórico |
| `HADEVELOPT` | referencia de vivienda/desarrollo, categórico |
| `STATION_NAME` | estación, categórico |
| `PARKS_NM` | parque, categórico |
| `HOUSING_PSA` | identificación de unidad de vivienda, categórico |
| `TRANSIT_DISTRICT` | distrito de tránsito, categórico |
| `JURIS_DESC` | jurisdicción, categórico |

Las categorías exactas, sus valores faltantes y el tratamiento numérico siguen la implementación de `nypd_features.py`; no inventar validaciones incompatibles con el modelo entrenado.

**Importante:** `NYPDFeatureTransformer` ejecuta codificaciones y escalados aprendidos durante entrenamiento, pero el cálculo de demora y de campos temporales y la limpieza determinística pertenecen a `limpieza_deterministica()`, previa al pipeline. Si la API recibe registros NYPD originales, deberá efectuar esa preparación antes de llamar a `predict()`. Alternativamente, el endpoint puede exigir las 15 columnas ya preparadas y documentar ese contrato. Esta decisión corresponde a Julián.

## Descubrimiento y carga del modelo

Ejemplo de uso **dentro del contenedor FastAPI**, con las dependencias Python apropiadas y acceso al almacenamiento configurado (MinIO/S3):

```python
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://mlflow:5000")
RUN_ID = "996968d1706c42c29c8217cf9965d965"
models = mlflow.search_logged_models(
    experiment_ids=["2"], output_format="list"
)
model_id = next(
    m.model_id for m in models
    if m.source_run_id == RUN_ID and m.name == "pipeline_random_forest"
)
pipeline = mlflow.sklearn.load_model(f"models:/{model_id}")
# El DataFrame X debe contener las 15 columnas preparadas.
# labels = pipeline.predict(X)
```

El `model_id` verificado para esta corrida es `m-ac43771116e3439ea0ad758bf04e64d5`. Se puede configurar mediante una variable de entorno para evitar búsquedas en cada petición. Si se implementa una promoción de modelos en el futuro, esta referencia debe actualizarse de forma explícita. El modelo se guardó con `cloudpickle`: cargar exclusivamente artefactos confiables. Verificar que el contenedor FastAPI cuenta con dependencias compatibles y credenciales para MinIO. **Todavía no hay una prueba de extremo a extremo desde FastAPI.**

## Metodología y estado

Entrenamiento ampliado: 25.000 registros de train, 4 candidatos, 3 folds; F1 macro CV = 0,45118020976727485. Evaluación del modelo guardado sobre test reservado de 55.901 filas: F1 macro = 0,4601111580732929; balanced accuracy = 0,49203424561938447; accuracy = 0,4774869859215399. Estos números describen el modelo ajustado con la muestra, no un entrenamiento con todas las 223.602 observaciones de train.

No se ha probado todavía la API ni la ejecución desde Airflow. No repetir la evaluación del test para seleccionar parámetros.
