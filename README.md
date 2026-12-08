# Trabajo práctico final de Operaciones de Aprendizaje de Máquina

## Operacionalización de un clasificador de denuncias del NYPD

Especialización en Inteligencia Artificial, Facultad de Ingeniería, Universidad de Buenos Aires.

Integrantes:

- Christian Marcelo Yanez Flores
- Maria Celeste Corominas
- Federico Giordano Zacchigna
- Julián Alejandro Fierens

## Resumen

Este trabajo toma el modelo desarrollado en Aprendizaje de Máquina I por Christian Yanez Flores y Celeste Corominas, "Clasificación multiclase de la severidad legal de denuncias del NYPD", y lo lleva a un entorno de producción simulado con contenedores. No se repite el análisis exploratorio ni se busca un modelo nuevo. El objetivo es que el entrenamiento, el seguimiento de experimentos, el registro del modelo y la exposición de predicciones queden automatizados y se puedan reproducir.

El problema consiste en predecir la categoría legal con la que el NYPD registró una denuncia a partir de variables de contexto: cuándo ocurrió el hecho, dónde, en qué tipo de lugar y cuánto se demoró en reportarlo. Se dejan afuera las variables que describen el delito en sí, porque anticiparían la respuesta.

El entorno parte de la plantilla de la cátedra que está en `amq2-service-ml/`, con Apache Airflow, MLflow, MinIO, PostgreSQL y FastAPI levantados con Docker Compose.

## Datos

Se usa NYPD Complaint Data Current (Year To Date), publicado por el NYPD en NYC Open Data (recurso `5uac-w243`). El período analizado va del 1 de enero al 30 de junio de 2026 según la fecha de reporte.

Como la fuente se actualiza todo el tiempo, el proyecto trabaja con una copia congelada que se distribuye comprimida como `NYPD_Complaint_Data_Current_2026_Q2.zip`. El archivo va sin descomprimir en `amq2-service-ml/datasets/` y no se versiona en Git. Las instrucciones para descargarlo están en [data/README.md](data/README.md). La copia que usa el entorno MLOps tiene 279.513 registros y la huella SHA-256 del CSV de adentro es `3B4C4B6773BDC8F6C9909C2CCEC5319C012CEE658F62A06B5871B9089B6592DF`.

La variable objetivo es `LAW_CAT_CD`, con tres clases:

| Clase | Significado | Proporción en el TP original |
|---|---|---:|
| VIOLATION | Infracción | 16,36 % |
| MISDEMEANOR | Delito menor | 52,15 % |
| FELONY | Delito grave | 31,49 % |

Estas categorías son la clasificación legal que figura en el registro policial. No equivalen a una medición de la gravedad real del hecho ni a una decisión judicial.

El modelo recibe 15 predictores, algunos derivados durante la limpieza:

```text
LATITUDE                 LONGITUDE
DEMORA_REPORTE_DIAS      CMPLNT_FR_MONTH
CMPLNT_FR_DOW            CMPLNT_FR_HOUR
CRM_ATPT_CPTD_CD         LOC_OF_OCCUR_DESC
PREM_TYP_DESC            HADEVELOPT
STATION_NAME             PARKS_NM
HOUSING_PSA              TRANSIT_DISTRICT
JURIS_DESC
```

Quedan excluidas `PD_CD`, `PD_DESC`, `KY_CD` y `OFNS_DESC`, que están directamente ligadas a la clase, y `CMPLNT_NUM`, que es un identificador. Tampoco se usan atributos de víctimas o sospechosos.

## Modelo de partida

En Aprendizaje de Máquina I se compararon baselines y varios modelos con validación cruzada estratificada, usando F1 macro como métrica principal y balanced accuracy como complemento. El elegido fue un Random Forest dentro de un `Pipeline` de scikit-learn, de modo que el escalado, la codificación de categóricas y las variables cíclicas se ajustan solo con datos de entrenamiento. La partición fue 80/20 estratificada con semilla 42.

| Modelo | Accuracy | Balanced accuracy | F1 macro |
|---|---:|---:|---:|
| Baseline de clase mayoritaria | 0,5215 | 0,3333 | 0,2285 |
| Baseline contextual | 0,5258 | 0,3444 | 0,2642 |
| Random Forest seleccionado | 0,5107 | 0,4819 | 0,4741 |

El Random Forest obtuvo además un ROC-AUC macro one-vs-rest de 0,6812 y un intervalo bootstrap del 95 % para el F1 macro de [0,4699; 0,4783].

## Resultados en el entorno MLOps

La limpieza, el transformador `NYPDFeatureTransformer` y el entrenamiento se pasaron de la notebook a scripts de Python en `amq2-service-ml/mlflow_work/`. El entrenamiento corre dentro de los contenedores y registra todo en MLflow.

Sobre la copia congelada quedan 279.503 registros aptos para modelar, que se dividen en 223.602 para entrenamiento y 55.901 para prueba. La búsqueda de hiperparámetros usa una muestra estratificada de 25.000 registros de entrenamiento, compara cuatro configuraciones con tres folds y elige por F1 macro. La mejor combinación fue `n_estimators=120`, `max_depth=18`, `min_samples_leaf=2` y `max_features='sqrt'`, con `class_weight='balanced_subsample'`. En validación cruzada obtuvo un F1 macro de 0,4512 y una balanced accuracy de 0,4775.

El conjunto de prueba no participó de la búsqueda. Evaluado una sola vez sobre esos 55.901 registros, el modelo dio:

| Métrica | Valor |
|---|---:|
| F1 macro | 0,4601 |
| Balanced accuracy | 0,4920 |
| Accuracy | 0,4775 |
| F1 VIOLATION | 0,3874 |
| F1 MISDEMEANOR | 0,5480 |
| F1 FELONY | 0,4449 |

El reporte de clasificación y la matriz de confusión quedan guardados como artefactos en MinIO. Las clases más difíciles siguen siendo VIOLATION, con una precisión de 0,2967, y FELONY, con un recall de 0,4476.

Estos números no son directamente comparables con los del TP I. El modelo nuevo se ajustó con 25.000 observaciones y no con todo el conjunto de entrenamiento, y la copia del CSV no es idéntica byte a byte a la usada en la notebook (su huella SHA-256 registrada es `d3ea370e2866443e738b22dbfb4983f73b48f7ff288a3e665ed33c6c3900dd1b`). También hay una diferencia de ocho registros modelables entre ambas ejecuciones que todavía no se explicó con una comparación fila a fila.

La primera corrida de referencia quedó registrada en el experimento `NYPD-RandomForest-entrenamiento`, con el run de entrenamiento `996968d1706c42c29c8217cf9965d965`, el modelo `m-ac43771116e3439ea0ad758bf04e64d5` y el run de evaluación `adea305df44a4d8e89cd6f18c32a5174`. Esos identificadores existen solo en el entorno donde se generaron; en una instalación nueva el modelo se vuelve a entrenar con la misma configuración.

La integración se verificó en un entorno levantado desde cero el 05/12/2026. La corrida de referencia se reprodujo con los mismos valores al sexto decimal y quedó publicada en el Model Registry como la versión 4 del modelo `nypd_law_cat_random_forest`, con alias `champion`, a partir del run de entrenamiento `95406785b48c4336a4de3da26473b30b`. Que las métricas coincidan exactamente con las de la primera corrida MLOps muestra que el pipeline vuelve a generar el mismo modelo en una instalación nueva. La comparación con la notebook del TP I sigue sujeta a las diferencias explicadas más arriba.

## Arquitectura

```mermaid
flowchart TD
    D["Snapshot NYPD 2026 Q2"] --> A["Apache Airflow"]
    A --> P["Validación del snapshot"]
    P --> T["Búsqueda de hiperparámetros y evaluación"]
    T --> M["MLflow: métricas, parámetros y modelo"]
    M --> S["MinIO: artefactos"]
    M --> API["FastAPI: carga del modelo vigente"]
    API --> C["Cliente REST"]
    DB[("PostgreSQL")] --- A
    DB --- M
```

| Componente | Función |
|---|---|
| Docker Compose | Levanta y conecta todos los servicios |
| Apache Airflow | Orquesta la validación de datos y el entrenamiento |
| MLflow | Registra experimentos y versiona el modelo |
| MinIO | Guarda los artefactos de MLflow |
| PostgreSQL | Guarda los metadatos de Airflow y MLflow |
| FastAPI | Expone el modelo como servicio REST |
| scikit-learn | Preprocesamiento, entrenamiento y predicción |

## Organización del repositorio

```text
.
├── README.md
├── data/README.md                      descarga y procedencia del snapshot
├── notebooks/                          notebook del TP de Aprendizaje de Máquina I
└── amq2-service-ml/                    entorno basado en la plantilla de la cátedra
    ├── docker-compose.yaml
    ├── datasets/                       snapshot comprimido (no se versiona)
    ├── airflow/dags/                   DAG de validación y DAG de entrenamiento
    ├── dockerfiles/                    imágenes de cada servicio, incluida la API
    ├── mlflow_work/                    limpieza, transformador, entrenamiento y evaluación
    ├── scripts/                        prueba completa del sistema
    └── tests/                          pruebas unitarias de la API
```

## Guía para la revisión

Para revisar el trabajo desde cero alcanza con seguir estos pasos en orden. Cada uno remite a la sección donde está el detalle.

1. Clonar el repositorio: `git clone https://github.com/chelseedark/CEIA-MLOps.git`.
2. Descargar `NYPD_Complaint_Data_Current_2026_Q2.zip` desde el enlace de [data/README.md](data/README.md) y copiarlo, sin descomprimir, en `amq2-service-ml/datasets/`.
3. Levantar el entorno como se indica en "Puesta en marcha" y esperar a que `docker compose ps` muestre todos los servicios como healthy, salvo `fastapi`: su healthcheck exige un modelo cargado, así que en un entorno nuevo queda unhealthy hasta el primer entrenamiento. Eso no impide entrenar, porque ningún servicio depende de él. La primera vez se construyen las imágenes y eso lleva varios minutos.
4. Ejecutar en Airflow el DAG `nypd_pipeline_entrenamiento`. En un entorno nuevo la API arranca sin modelo y responde 503 hasta que este DAG publica la primera versión. Con la configuración por defecto la corrida tarda unos pocos minutos.
5. Revisar los resultados en MLflow, probar la API y correr las pruebas, según las secciones "Revisión en MLflow", "Uso de la API" y "Pruebas".

El script `scripts/prueba_e2e.py` hace los pasos 4 y 5 de forma automática, por si se prefiere no recorrer las interfaces.

## Puesta en marcha

Hace falta Docker con al menos 4 GB de memoria disponibles y el snapshot `NYPD_Complaint_Data_Current_2026_Q2.zip` colocado sin descomprimir en `amq2-service-ml/datasets/`. Si solo se dispone del CSV original, se puede generar un ZIP con **un único miembro** llamado `NYPD_Complaint_Data_Current_2026_Q2.csv` (por ejemplo, desde PowerShell: `Compress-Archive -Path '.\datasets\NYPD_Complaint_Data_Current_2026_Q2.csv' -DestinationPath '.\datasets\NYPD_Complaint_Data_Current_2026_Q2.zip'`). El DAG valida la cantidad de filas, las columnas esenciales, las etiquetas y, cuando está configurada, la huella SHA-256 del CSV interior; no debe ignorarse ninguna discrepancia de integridad. En Linux conviene poner en `AIRFLOW_UID` del archivo `.env` el resultado de `id -u`, para que Airflow no deje sus carpetas a nombre de root.

Desde `amq2-service-ml/`, todo el entorno se levanta con un único comando:

```bash
docker compose --profile all up -d --build
```

Una vez que los servicios están en estado healthy se puede acceder a Airflow en http://localhost:8080 (usuario y contraseña `airflow`), a MLflow en http://localhost:5001, a la consola de MinIO en http://localhost:9001 y a la documentación de la API en http://localhost:8800/docs.

El DAG `nypd_validacion_mlflow` verifica la huella, el esquema y las etiquetas del snapshot y comprueba que exista una versión del modelo publicada como champion. El DAG `nypd_pipeline_entrenamiento` corre el recorrido completo (validación, entrenamiento, evaluación, registro y recarga de la API) y solo arranca si se lo dispara a mano con la confirmación explícita, para evitar corridas largas por accidente.

En la interfaz de Airflow los DAGs aparecen pausados, así que primero hay que activar `nypd_pipeline_entrenamiento` con su interruptor. Después se presiona Trigger, se abre Advanced Options y en el campo Configuration JSON se escribe `{"confirmar_entrenamiento": true}`. Si se dispara sin esa configuración, la primera tarea falla a propósito con un mensaje que explica lo que falta y las demás quedan como upstream_failed. El DAG `nypd_validacion_mlflow` no necesita configuración y conviene correrlo después del entrenamiento, cuando ya hay un modelo publicado.

Por línea de comandos:

```bash
docker compose exec airflow-scheduler airflow dags unpause nypd_pipeline_entrenamiento
docker compose exec airflow-scheduler airflow dags trigger nypd_pipeline_entrenamiento \
  --conf '{"confirmar_entrenamiento": true, "sample_size": 25000, "n_iter": 4, "cv_folds": 3, "promover": true}'
```

Los valores por defecto del DAG ya reproducen la corrida de referencia (25000 registros, cuatro configuraciones y tres folds). El parámetro `promover` decide si la versión nueva reemplaza al champion; si se omite, la versión queda como challenger. **La promoción es explícita y está protegida**: con `promover=true`, el script compara el F1 macro de validación cruzada del candidato y del `champion` vigente usando sus runs de origen. Solo cambia el alias `champion` cuando se cuenta con huella del mismo dataset, parámetros de validación comparables (`muestra_cv`, `cv_folds`, `n_iter`, `seed` y `target`) y un F1 macro **no inferior**. Si faltan datos, las configuraciones difieren o el candidato tiene peor F1, se registra como `challenger` y se conserva el `champion`. Un empate permite promoción; la decisión sigue requiriendo `promover=true`. No se usa el conjunto de test para seleccionar el modelo. Esta protección se validó con 12 pruebas unitarias adicionales; los resultados de la batería completa se detallan en «Pruebas». Al terminar, en MLflow se ve el run de búsqueda con sus runs hijos, el run de evaluación y la versión registrada con su alias.

Para apagar los servicios sin perder datos se usa `docker compose --profile all down`. Agregar `-v` borra los volúmenes y con ellos los experimentos y el modelo.

## Revisión en MLflow

En la interfaz de MLflow hay que elegir el modo Model training, arriba a la izquierda; en el modo GenAI no aparece el registro de modelos. En Model registry, `nypd_law_cat_random_forest` lista las versiones publicadas con sus alias (champion es la que sirve la API y challenger la última sin promover) y cada versión guarda en sus tags las métricas de validación cruzada y de test. En Experiments, `NYPD-RandomForest-entrenamiento` tiene un run por cada búsqueda de hiperparámetros, que se despliega para ver sus candidatos, y a su lado el run `evaluacion_test_...` con las métricas de test y, en Artifacts, el reporte de clasificación y la matriz de confusión.

## Uso de la API

La API sirve el modelo publicado con el alias champion. Los campos de entrada usan los nombres de columna del dataset. Una petición de ejemplo:

```bash
curl -X POST http://localhost:8800/predict \
  -H 'Content-Type: application/json' \
  -d '{"CMPLNT_FR_DT":"03/02/2026","CMPLNT_FR_TM":"00:08:00","RPT_DT":"03/02/2026","LATITUDE":40.526814,"LONGITUDE":-74.177565,"CRM_ATPT_CPTD_CD":"COMPLETED","LOC_OF_OCCUR_DESC":"FRONT OF","PREM_TYP_DESC":"RESIDENCE-HOUSE","JURIS_DESC":"N.Y. POLICE DEPT"}'
```

La respuesta obtenida con el modelo de referencia:

```json
{"predicted_class":"VIOLATION","probabilities":{"FELONY":0.2492,"MISDEMEANOR":0.2287,"VIOLATION":0.5221},"model_name":"nypd_law_cat_random_forest","model_version":"4"}
```

En Windows, desde PowerShell, la misma petición es:

```powershell
$body = '{"CMPLNT_FR_DT":"03/02/2026","CMPLNT_FR_TM":"00:08:00","RPT_DT":"03/02/2026","LATITUDE":40.526814,"LONGITUDE":-74.177565,"CRM_ATPT_CPTD_CD":"COMPLETED","LOC_OF_OCCUR_DESC":"FRONT OF","PREM_TYP_DESC":"RESIDENCE-HOUSE","JURIS_DESC":"N.Y. POLICE DEPT"}'
Invoke-RestMethod -Method Post -Uri http://localhost:8800/predict -ContentType 'application/json' -Body $body
```

También se puede probar cada endpoint desde http://localhost:8800/docs: se abre el endpoint, se presiona Try it out, se edita el ejemplo si hace falta y se presiona Execute.

Los puntos `GET /health` y `GET /model` informan si hay modelo cargado, su versión, sus métricas y los runs de los que salió. `POST /predict/batch` acepta hasta 1000 registros por petición. Si algún campo obligatorio queda inválido tras la limpieza, la API responde 422 indicando cuál es. `HOUSING_PSA` y `TRANSIT_DISTRICT` se pueden mandar como número o como texto; la API los lleva al formato que vio el modelo durante el entrenamiento. La documentación interactiva está en http://localhost:8800/docs.

`POST /model/reload` hace que la API vuelva a cargar la versión publicada como champion. Lo llama el DAG de entrenamiento al terminar. No pide autenticación: esta configuración es **exclusivamente para uso local de desarrollo**. No se deben exponer estos servicios, los puertos publicados ni las credenciales de ejemplo en redes externas sin incorporar autenticación, secretos propios y restricciones de acceso. En la configuración actual de Docker Compose, los puertos publicados del host ya están restringidos a `127.0.0.1`; esto reduce la exposición en el laboratorio, pero no sustituye los controles de autenticación y autorización requeridos fuera de él.

**Recuperación ante una promoción incompleta:** el registro del nuevo alias en MLflow ocurre antes de que Airflow solicite la recarga de FastAPI. Si esta última falla, el DAG informa `failed`, pero el alias `champion` podría apuntar ya a la versión nueva mientras la API mantiene en memoria la anterior. En tal caso se debe revisar tanto el alias en Model Registry como la versión que informa `GET /model`; una vez restablecida la conectividad, se puede repetir únicamente la recarga o, si corresponde, restaurar manualmente el alias anterior y volver a recargar. No debe suponerse que una tarea fallida revierte automáticamente el alias.

## Pruebas

Las pruebas unitarias de FastAPI usan modelos o cargadores simulados para verificar los endpoints, la preparación de datos y el comportamiento ante fallas sin requerir un modelo publicado ni todo el entorno levantado. Algunas pruebas específicas de disponibilidad comprueban también los tiempos de respuesta del cliente de MLflow frente a un puerto cerrado. La imagen de la API no incluye pytest; las pruebas corren sobre la etapa `test` del mismo Dockerfile, que agrega solo las dependencias de `requirements-dev.txt`. Desde `amq2-service-ml/`:

```bash
docker build --target test -t backend_fastapi:test dockerfiles/fastapi
docker run --rm -v ./mlflow_work:/workspace/mlflow_work:ro -v ./tests:/workspace/tests:ro -e PYTHONPATH=/workspace/mlflow_work backend_fastapi:test python -m pytest -q -p no:cacheprovider /workspace/tests
```

**Resultado verificado en el entorno local el 08/12/2026:** la batería de FastAPI y disponibilidad finalizó con `51 passed, 21 warnings in 12.31s`. Los 21 avisos **no provocaron fallos ni impidieron superar las pruebas**; incluyen advertencias de deprecación de Starlette/FastAPI sobre `httpx`/`TestClient` y de pandas sobre `Series.dt.dayofweek`. No deben describirse como errores funcionales detectados en esta ejecución, pero tampoco ignorarse indefinidamente: corresponde revisar la compatibilidad y volver a probar al actualizar dependencias. **Las 15 pruebas de Airflow también se ejecutaron correctamente el 08/12/2026:** `Ran 15 tests in 4.787s` y `OK`. En total, se verificaron **66 de 66 pruebas aprobadas** en el entorno local, además de `docker compose --profile all config --quiet` sin errores. Estas comprobaciones cubren las pruebas automatizadas y la validez de la configuración Compose, pero no implican una nueva ejecución integral de entrenamiento e inferencia tras los cambios de documentación y puertos.

Las pruebas de la tarea `recargar_api` del DAG de entrenamiento simulan la API con un servidor local y corren sobre la imagen de Airflow, también desde `amq2-service-ml/`:

```bash
docker run --rm --entrypoint python -v ./airflow/dags:/opt/airflow/dags:ro -v ./airflow/tests:/opt/airflow/tests:ro -e PYTHONPATH=/opt/airflow/dags extending_airflow -m unittest discover -s /opt/airflow/tests -v
```

`GET /health` responde 200 mientras el servicio esté vivo; `model_loaded` indica si además puede hacer inferencias, y `model_loading` y `model_error` informan una carga en curso o el último error. El healthcheck de Docker usa `model_loaded`.

La prueba completa `scripts/prueba_e2e.py` dispara los dos DAGs, sigue cada corrida hasta que termina, consulta la API y envía a `/predict/batch` 200 filas del conjunto de test con sus campos crudos para comparar la respuesta con la del modelo. Usa solo la librería estándar de Python y se corre desde `amq2-service-ml/`:

```bash
python3 scripts/prueba_e2e.py
```

En Windows el comando es `python` en lugar de `python3`. Sin opciones entrena con una configuración reducida para terminar rápido; `--referencia` repite la corrida de referencia y compara sus métricas con las documentadas, y `--sin-entrenar` no entrena y trabaja con el modelo ya publicado. Si todo está bien, termina con `PRUEBA COMPLETA OK`.

**Verificación adicional de la protección del `champion` (08/12/2026):** tras incorporar 12 casos unitarios en `tests/test_champion_policy.py` (candidatos mejores, iguales y peores; bloqueo por datos faltantes y entrenamientos no comparables), se ejecutó la batería de FastAPI y política de promoción: **`63 passed, 21 warnings in 13.23s`**. A continuación, las pruebas de Airflow terminaron con **`Ran 15 tests in 4.616s`** y **`OK`**. El total verificado para esta revisión es **78 de 78 pruebas aprobadas, sin fallos**. Estas comprobaciones son automatizadas (la política de promoción se valida con tests unitarios); **no implican que se haya realizado una nueva promoción real ni un reentrenamiento**. Los 21 avisos de compatibilidad siguen sin bloquear las pruebas.

## Estado del trabajo

### Verificación final del entorno local — 08/12/2026

Como parte del cierre del **trabajo conjunto del equipo**, se realizaron comprobaciones adicionales después de integrar el código y los ajustes de documentación y red:

- La configuración `docker compose --profile all config --quiet` se validó sin errores. Se ejecutó `docker compose --profile all up -d --build`; las imágenes se construyeron y los servicios se iniciaron.
- La batería de FastAPI y disponibilidad terminó con **`51 passed, 21 warnings in 12.31s`**. Los avisos no impidieron superar las pruebas y corresponden a aspectos de compatibilidad futura de dependencias, no a fallas funcionales demostradas en esa ejecución.
- Las pruebas de Airflow de recarga y tratamiento de errores terminaron con **`Ran 15 tests in 4.787s`** y **`OK`**. Se verificaron, en total, **66 de 66 casos automatizados aprobados**.
- Inicialmente, `GET /health` devolvió `status: ok` y `model_loaded: false` porque el Model Registry de **esa instalación local** todavía no contenía el modelo registrado con el alias `champion`. Los experimentos y el Logged Model de referencia sí estaban disponibles.
- Sin volver a entrenar, se registró el Logged Model **`m-ac43771116e3439ea0ad758bf04e64d5`** del run de referencia **`996968d1706c42c29c8217cf9965d965`** (`random_forest_cv3_n25000_iter4`) como `nypd_law_cat_random_forest`, **versión 1** de ese Model Registry. Se asignó el alias `champion` mediante el cliente de MLflow porque la interfaz web presentó un error al intentar gestionarlo.
- La solicitud `POST /model/reload` respondió satisfactoriamente con el modelo `nypd_law_cat_random_forest`, alias `champion`, versión `1`. Luego `POST /predict` devolvió una predicción real **`VIOLATION`**, con probabilidades aproximadas de `VIOLATION: 0.5221`, `FELONY: 0.2492` y `MISDEMEANOR: 0.2287`.
- **DAG de validación en ejecución real:** el **08/12/2026** se disparó manualmente `nypd_validacion_mlflow`. El primer intento falló en `verificar_snapshot` porque faltaba el archivo comprimido `/workspace/datasets/NYPD_Complaint_Data_Current_2026_Q2.zip`; el CSV ya estaba presente en la carpeta local `datasets/`. Se creó el ZIP a partir de ese CSV, **sin modificarlo ni volver a entrenar**. La segunda ejecución, a las **16:44:10 (hora de Argentina)**, finalizó **correctamente**: `verificar_modelo`, `verificar_snapshot` y `cierre` quedaron en estado exitoso. Airflow conserva el intento fallido anterior en el historial como evidencia de la incidencia resuelta; **el último DAG Run es exitoso**. La ejecución confirma la aceptación del snapshot por la validación programada y la existencia del modelo `champion` con un run de entrenamiento finalizado.

**Diferencia entre versiones:** la **versión 4** mencionada en la prueba integral del **05/12/2026** y la **versión 1** recuperada el **08/12/2026** pertenecen a **instalaciones distintas del registro de MLflow**. Esos números son locales a cada registro y, por sí solos, no significan que se hayan entrenado modelos diferentes. La recuperación manual del alias y del registro corresponde al **estado del servicio MLflow**, no a cambios de código que deban versionarse en Git.

**Alcance:** estas últimas comprobaciones acreditan la configuración de Docker Compose, las 66 pruebas automatizadas, la ejecución exitosa del DAG de validación, la recarga del modelo y una inferencia real con FastAPI. **No se repitió el DAG integral de entrenamiento ni el script `scripts/prueba_e2e.py` después de estos ajustes.** El recorrido completo de entrenamiento, evaluación, registro y publicación que se informa a continuación fue probado y documentado previamente, el **05/12/2026**.

### Validación integral previa — 05/12/2026

Al 05/12/2026 el recorrido completo está verificado. El stack levanta con un único comando. El DAG `nypd_pipeline_entrenamiento` valida el snapshot, entrena, evalúa sobre el test reservado, registra el modelo en MLflow y recarga la API. FastAPI sirve las predicciones desde el alias champion. La corrida de referencia se reprodujo con los mismos valores que la primera ejecución (F1 macro 0,451180 en validación cruzada y 0,460111 en test) en un entorno levantado desde cero.

El DAG `nypd_validacion_mlflow` cumple el requisito mínimo de Airflow. Se ejecutó el 05/12/2026 y comprobó la integridad del snapshot y la existencia del modelo publicado.

El repositorio contiene **66 casos de prueba definidos**: 38 casos de FastAPI, validaciones y preparación de entradas (`tests/test_api.py`, contando las parametrizaciones), 13 pruebas de disponibilidad, concurrencia y recuperación (`tests/test_disponibilidad.py`), y 15 pruebas de recarga y comportamiento del DAG (`airflow/tests/test_recargar_api.py`). **Los 66 casos se ejecutaron y aprobaron el 08/12/2026**, según los resultados de consola de las dos baterías; se recomienda conservar esas capturas como evidencia de la entrega. En la prueba integral documentada el 05/12/2026, las predicciones y probabilidades de la API coincidieron en 200 filas de test con las del modelo aplicado a esas mismas filas preparadas como en el entrenamiento.

## Seguridad del entorno de demostración

Este repositorio implementa un **entorno académico local**, no un servicio preparado para Internet ni para producción. Se conserva el [README original de la plantilla de la cátedra](amq2-service-ml/README.md), identificado como documentación docente; las siguientes advertencias describen la **implementación integrada del equipo** y no modifican las instrucciones del docente.

### Riesgos y medidas concretas

- **Acceso de red:** en esta revisión, los seis puertos del host (PostgreSQL, MinIO, consola de MinIO, MLflow, FastAPI y Airflow) se vinculan a `127.0.0.1`. Los contenedores se siguen comunicando entre sí mediante las redes de Docker. Esto reduce el acceso directo desde otros equipos, pero no equivale a autenticación ni protege frente a procesos del mismo host. No habilitar acceso remoto ni publicar los puertos en Internet.
- **Credenciales de ejemplo:** el archivo `amq2-service-ml/.env` y algunos valores de reserva de Docker Compose contienen usuarios, contraseñas y claves de laboratorio. **Son públicos, no secretos.** No reutilizarlos en ningún sistema real; antes de usar otro entorno, generar claves nuevas y suministrarlas mediante una configuración local excluida de Git o un gestor de secretos. Evitar contraseñas y tokens en notebooks, logs y capturas.
- **Airflow:** las credenciales de ejemplo permiten acceder a una interfaz capaz de lanzar tareas y entrenamientos. Restringir su acceso al equipo de demostración. Los DAGs exigen confirmación explícita para iniciar entrenamientos, pero esto no reemplaza los permisos de usuarios ni el aislamiento del entorno.
- **MLflow y MinIO:** se desactiva el middleware de seguridad de MLflow con `MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE=true`; el almacén de artefactos y el Model Registry no tienen protección adecuada para usuarios no confiables. Restringir el acceso y evitar que terceros modifiquen modelos, artefactos o alias.
- **FastAPI:** `POST /model/reload` no exige autenticación. Los endpoints de predicción y consulta de modelos tampoco implementan control de acceso. En una red compartida serían necesarios autenticación, autorización, TLS/HTTPS, restricciones de acceso al endpoint administrativo y límites de peticiones. La limitación de los lotes a 1000 registros no es una protección general contra abuso.
- **Deserialización de modelos:** el pipeline se almacena con `cloudpickle`, cuyo contenido podría ejecutar código durante la carga si el artefacto no fuera confiable. Solo cargar modelos generados por el equipo y conservar bajo control los permisos de almacenamiento y promoción del alias `champion`. Ejecutar FastAPI con un usuario sin privilegios reduce el riesgo, pero no lo elimina.
- **Datos y trazabilidad:** el dataset ZIP no se incluye en Git; se descarga según [data/README.md](data/README.md) y se verifica la huella SHA-256 del CSV interior. No reemplazar el snapshot congelado por la descarga dinámica actual ni subir datos personales al repositorio. Las métricas documentadas dependen de esa copia y de las versiones del entorno.
- **Integridad y persistencia:** PostgreSQL y MinIO almacenan ejecuciones, modelos y artefactos. `docker compose down -v` elimina volúmenes y puede destruir la evidencia de la entrega. Conservar una copia si se necesita reproducir o auditar los resultados.
- **Dependencias y actualizaciones:** algunas imágenes y dependencias pueden cambiar con futuras reconstrucciones. Documentar las versiones utilizadas, revisar vulnerabilidades y repetir las pruebas luego de actualizar imágenes o paquetes.
- **Promoción y recarga:** la protección compara métricas de validación cruzada y bloquea candidatos con F1 inferior, procedencia no comparable o metadatos incompletos. No garantiza superioridad estadística ni calidad en producción; un empate permite promoción por decisión explícita. El cambio de alias y la recarga de la API no son atómicos; si falla la recarga, comparar el alias de MLflow con `GET /model`, conservar la versión anterior y corregir o revertir la publicación según corresponda. El conjunto de test se reserva para evaluación, no para escoger repetidamente el mejor modelo.

**Límite de seguridad:** estas medidas reducen riesgos del laboratorio, pero **no hacen seguro el sistema para producción**. Si se modifican puertos o variables, comprobar `docker compose --profile all config --quiet` y ejecutar las pruebas indicadas en este README antes de integrar los cambios.

## Limitaciones

La integración continua (CI) no se implementó porque no forma parte de los requisitos mínimos de la consigna. Las pruebas se ejecutaron manualmente y finalizaron con **78 casos aprobados** (63 de FastAPI y política de promoción, y 15 de Airflow). Como mejora futura, se podría utilizar GitHub Actions para ejecutarlas automáticamente ante cada cambio.

El modelo aprende asociaciones entre el contexto de una denuncia y la categoría legal registrada. Sus predicciones se equivocan con frecuencia y no reemplazan un análisis jurídico ni una evaluación humana.

Los datos corresponden a un semestre concreto y la validación fue aleatoria, no temporal, por lo que el rendimiento no tiene por qué mantenerse en períodos posteriores. Además, la corrida MLOps no replica exactamente todos los pasos de selección y ajuste final del TP I.

## Referencias

- NYPD y NYC Open Data. NYPD Complaint Data Current (Year To Date). https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Current-Year-To-Date-/5uac-w243
- Yanez Flores, C. M. y Corominas, M. C. (2026). Clasificación multiclase de la severidad legal de denuncias del NYPD. Trabajo práctico final de Aprendizaje de Máquina I, FIUBA.
- Repositorio de la cátedra de Aprendizaje de Máquina II. https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/aprendizaje_maquina_II
- scikit-learn: https://scikit-learn.org/stable/
- Apache Airflow: https://airflow.apache.org/
- MLflow: https://mlflow.org/
- FastAPI: https://fastapi.tiangolo.com/
