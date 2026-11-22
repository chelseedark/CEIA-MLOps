# Trabajo práctico final — Operaciones de Aprendizaje de Máquina (MLOps)

## Operacionalización de un modelo de clasificación de denuncias del NYPD

**Facultad de Ingeniería, Universidad de Buenos Aires (FIUBA)**  
**Especialización en Inteligencia Artificial — Operaciones de Aprendizaje de Máquina**

### Integrantes

- Christian Marcelo Yanez Flores
- Maria Celeste Corominas
- Federico Giordano Zacchigna
- Julián Alejandro Fierens

> **Estado del proyecto (22/11/2026):** entorno Docker, experimentos MLflow, modelo Random Forest recuperable, evaluación de test y almacenamiento de artefactos comprobados. Quedan pendientes las pruebas de funcionamiento del DAG de Airflow, el endpoint de predicción de FastAPI y la integración extremo a extremo. Las secciones que siguen distinguen los resultados del TP I de las mediciones realizadas en MLOps.

## 1. Resumen del proyecto

El objetivo del trabajo es implementar un flujo reproducible de **Machine Learning Operations (MLOps)** que abarque la preparación de datos, el entrenamiento, el seguimiento de experimentos, la selección y el registro de modelos, y la exposición de predicciones mediante una API REST.

Se utilizará como punto de partida el **trabajo práctico final de Aprendizaje de Máquina I desarrollado por Christian Marcelo Yanez Flores y Maria Celeste Corominas**, denominado *Clasificación multiclase de la severidad legal de denuncias del NYPD*. El foco de este nuevo proyecto no será volver a realizar el análisis exploratorio ni desarrollar otro modelo desde cero, sino transformar ese trabajo experimental en una solución ejecutable y mantenible mediante **contenedores**.

El problema original consiste en predecir la categoría legal registrada de una denuncia a partir de variables contextuales (temporales, geográficas y del lugar del hecho), sin utilizar atributos que identifican directamente el delito y producirían *data leakage*.

## 2. Dataset

Se utiliza **NYPD Complaint Data Current (Year To Date)**, publicado por el New York City Police Department a través de NYC Open Data.

- **Fuente oficial:** https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Current-Year-To-Date-/5uac-w243
- **Identificador del recurso:** `5uac-w243`
- **Período analizado:** del 1 de enero al 30 de junio de 2026, según la fecha de reporte.
- **Snapshot utilizado en el TP original:** `NYPD_Complaint_Data_Current_2026_Q2.csv`
- **Dimensiones originales informadas:** 279.513 registros y 36 variables.
- **Registros conservados en la ejecución documentada del TP I:** 279.495 (salida guardada en la notebook).
- **Registros modelables observados en MLOps:** 279.503; partición estratificada 223.602 train / 55.901 test.

La fuente *Current YTD* es dinámica. Por ese motivo, **el proyecto de MLOps deberá trabajar con un snapshot congelado y verificable**, no depender de la descarga de la versión actualizada del portal en cada ejecución. La ejecución MLOps utiliza el CSV local `amq2-service-ml/datasets/NYPD_Complaint_Data_Current_2026_Q2.csv`, excluido de Git. Su huella SHA-256, comprobada en Windows mediante `Get-FileHash`, es `3B4C4B6773BDC8F6C9909C2CCEC5319C012CEE658F62A06B5871B9089B6592DF`. La salida guardada de la notebook original informa otra huella (`d3ea370e2866443e738b22dbfb4983f73b48f7ff288a3e665ed33c6c3900dd1b`), por lo que no se debe afirmar identidad de bytes entre ambas copias. La diferencia de ocho registros modelables todavía no está explicada mediante una comparación fila a fila; la notebook también contiene salidas de distintas etapas que deben verificarse al volver a ejecutarla. La trazabilidad de la copia MLOps está fijada, pero la equivalencia con el snapshot inicial sigue sin demostrarse.

### Variable objetivo

La variable a predecir es `LAW_CAT_CD`, con tres clases:

| Clase | Descripción simplificada | Proporción en el TP original |
|---|---|---:|
| `VIOLATION` | Infracción | 16,36 % |
| `MISDEMEANOR` | Delito de menor gravedad penal | 52,15 % |
| `FELONY` | Delito grave | 31,49 % |

Estas categorías reflejan la **clasificación legal registrada** por el NYPD; no deben interpretarse como una medición causal de la gravedad del hecho ni como una decisión judicial.

### Variables de entrada

El modelo utiliza 15 predictores contextuales, algunos de ellos derivados durante el preprocesamiento:

```text
LATITUDE                 LONGITUDE
DEMORA_REPORTE_DIAS      CMPLNT_FR_MONTH
CMPLNT_FR_DOW            CMPLNT_FR_HOUR
CRM_ATPT_CPTD_CD        LOC_OF_OCCUR_DESC
PREM_TYP_DESC            HADEVELOPT
STATION_NAME             PARKS_NM
HOUSING_PSA              TRANSIT_DISTRICT
JURIS_DESC
```

Se excluyen expresamente `PD_CD`, `PD_DESC`, `KY_CD` y `OFNS_DESC`, por su relación directa o casi directa con la variable objetivo, así como `CMPLNT_NUM`, por ser un identificador. El modelo original tampoco incorpora atributos sensibles de víctimas o sospechosos.

## 3. Modelo de partida y resultados previos

En Aprendizaje de Máquina I se compararon baselines y modelos supervisados mediante validación cruzada estratificada. El modelo finalmente seleccionado fue un **Random Forest**, acompañado de un `Pipeline` de `scikit-learn` para garantizar que las transformaciones aprendidas se ajustaran exclusivamente con los datos de entrenamiento.

Principales decisiones metodológicas heredadas:

- Partición estratificada de 80 % entrenamiento y 20 % prueba: 223.596 y 55.899 observaciones.
- Selección de familias sobre una muestra estratificada de entrenamiento de 50.000 casos, con tres folds.
- **F1 macro** como métrica principal y *balanced accuracy* como complemento.
- Comparación con baseline de clase mayoritaria y baseline contextual por tipo de lugar.
- Búsqueda de hiperparámetros con `RandomizedSearchCV` y selección final considerando desempeño y parsimonia.
- Preprocesamiento con escalado, variables temporales cíclicas y codificación de variables categóricas; el pipeline original produce 43 características transformadas.
- Semilla de referencia: `42`.

### Resultados obtenidos en el TP de Aprendizaje de Máquina I

| Modelo | Accuracy en test | Balanced accuracy | F1 macro |
|---|---:|---:|---:|
| Baseline de clase mayoritaria | 0,5215 | 0,3333 | 0,2285 |
| Baseline contextual | 0,5258 | 0,3444 | 0,2642 |
| **Random Forest seleccionado** | **0,5107** | **0,4819** | **0,4741** |

Otras métricas del Random Forest original: ROC-AUC macro One-vs-Rest de **0,6812** e intervalo bootstrap del 95 % del F1 macro de **[0,4699; 0,4783]**.

**Importante:** estos valores corresponden al trabajo anterior; los resultados MLOps se presentan a continuación. No constituyen una comparación controlada: el nuevo modelo fue ajustado con una muestra de entrenamiento de 25.000 observaciones, y no se ha demostrado que los dos archivos CSV sean idénticos.

### Resultados verificados en el entorno MLOps

El pipeline `NYPDFeatureTransformer` + `RandomForestClassifier` se entrenó dentro del contenedor MLflow sobre una muestra estratificada de 25.000 registros de train. Se compararon cuatro configuraciones mediante tres folds, usando F1 macro como criterio principal. Los mejores parámetros fueron `n_estimators=120`, `max_depth=18`, `min_samples_leaf=2` y `max_features='sqrt'`, con `class_weight='balanced_subsample'` y semilla 42. La búsqueda obtuvo F1 macro CV **0,451180** y balanced accuracy CV **0,477451**.

La evaluación independiente del modelo persistido sobre los **55.901 registros de test reservado** registró:

| Métrica | Resultado MLOps |
|---|---:|
| F1 macro | **0,460111** |
| Balanced accuracy | **0,492034** |
| Accuracy | **0,477487** |
| F1 VIOLATION | 0,387449 |
| F1 MISDEMEANOR | 0,548013 |
| F1 FELONY | 0,444871 |

La matriz de confusión y el reporte de clasificación se guardaron como artefactos JSON en MinIO. El modelo presenta limitaciones predictivas; en especial, la precisión de VIOLATION (0,296653) y el recall de FELONY (0,447588). Se mantuvo reservado el test durante la búsqueda, y las métricas de test no se utilizan para elegir una nueva configuración.

Identificadores de trazabilidad:

- Experimento: `NYPD-RandomForest-entrenamiento` (ID 2).
- Run de entrenamiento ampliado: `996968d1706c42c29c8217cf9965d965`.
- Logged Model: `m-ac43771116e3439ea0ad758bf04e64d5`, modelo `pipeline_random_forest`, etapas `prep` y `model`.
- Run de evaluación test: `adea305df44a4d8e89cd6f18c32a5174`.
- Artefactos: `classification_report_test.json` y `confusion_matrix_test.json`.

El objeto es un **Logged Model** de MLflow 3; no se documentó su publicación como versión en el Model Registry.

## 4. Objetivos del trabajo de MLOps

El alcance previsto es:

1. **Reproducibilidad:** separar la lógica de procesamiento y entrenamiento de la notebook y fijar dependencias, semillas, configuración y versión de los datos.
2. **Contenedorización:** ejecutar los servicios mediante Docker y Docker Compose.
3. **Orquestación:** crear al menos un DAG de Apache Airflow que automatice un flujo de validación de datos, preprocesamiento, entrenamiento y evaluación.
4. **Seguimiento de experimentos:** utilizar MLflow para registrar parámetros, métricas, configuraciones y artefactos.
5. **Búsqueda de hiperparámetros:** comparar ejecuciones y registrar los resultados en MLflow, sin usar el conjunto de test para elegir el modelo.
6. **Gestión del modelo:** conservar el pipeline completo, sus metadatos y la versión seleccionada.
7. **Servicio de predicción:** publicar una API REST con FastAPI para inferencia sobre nuevos registros.
8. **Validación integral:** probar el recorrido completo desde los datos hasta la respuesta de la API.

## 5. Arquitectura propuesta

### Flujo implementado y flujo pendiente

La secuencia **comprobada** comprende snapshot CSV local → limpieza determinística → separación train/test → búsqueda Random Forest sobre train → registro del pipeline en MLflow → evaluación sobre test reservado → reportes de test en MinIO. La persistencia del modelo y el acceso a los scripts por montajes Docker también fueron verificados tras recrear el contenedor.

La orquestación desde un DAG y el consumo del modelo desde FastAPI son etapas de integración **pendientes de validación**, no resultados inferidos de las pruebas de MLflow. El diagrama siguiente representa el objetivo completo y debe leerse junto con esta distinción.

La arquitectura siguiente describe el **flujo objetivo de integración**. Docker, MLflow, PostgreSQL y MinIO ya se verificaron; la ejecución controlada del DAG y las predicciones reales desde FastAPI siguen pendientes.

```mermaid
flowchart TD
    D["Snapshot NYPD 2026 Q2"] --> A["Apache Airflow<br/>DAG de entrenamiento"]
    A --> P["Validación y preprocesamiento"]
    P --> T["Entrenamiento y evaluación"]
    T --> M["MLflow<br/>métricas, parámetros y modelo"]
    M --> S["Almacenamiento de artefactos<br/>MinIO"]
    M --> API["FastAPI<br/>carga del modelo aprobado"]
    API --> C["Cliente REST<br/>predicciones"]
    DB[("PostgreSQL<br/>metadatos")] --- A
    DB --- M
```

Se utilizará **Docker Compose** para coordinar los contenedores. La distribución de responsabilidades prevista es:

| Componente | Función |
|---|---|
| Docker / Docker Compose | Empaquetado y ejecución de los servicios |
| Apache Airflow | Orquestación del pipeline |
| MLflow | Seguimiento de experimentos y gestión del modelo |
| MinIO | Almacenamiento de artefactos |
| PostgreSQL | Persistencia de metadatos de servicios |
| FastAPI | Exposición del servicio de inferencia |
| scikit-learn | Preprocesamiento, entrenamiento y predicción |

La arquitectura podrá ajustarse durante la implementación para reutilizar el entorno de referencia de la cátedra.

## 6. Organización del repositorio y componentes comprobados

La siguiente estructura representa la propuesta inicial; los archivos reales del componente MLflow se encuentran en `amq2-service-ml/mlflow_work/` y están documentados debajo:

```text
.
├── README.md
├── .gitignore
├── .env.example
├── docker-compose.yml
├── data/
│   └── README.md                 # origen y versión del dataset
├── notebooks/
│   └── tp_aprendizaje_maquina_I.ipynb
├── src/
│   ├── data/                     # carga y validación
│   ├── features/                 # transformaciones
│   ├── training/                 # entrenamiento y evaluación
│   └── inference/                # carga del modelo y predicciones
├── dags/                         # DAG de Airflow
├── api/                          # aplicación FastAPI
├── tests/                        # pruebas automáticas
└── docs/                         # decisiones y evidencias
```

**Realizado:** se extrajeron `nypd_features.py`, `train_nypd.py` y `evaluate_nypd.py`, y el pipeline guardado conserva el transformador personalizado. Se incorporó `docker-compose.mlflow-work.yaml` como override opcional con montajes de solo lectura para scripts y CSV, validados tras recrear MLflow. La entrada de inferencia requiere las 15 variables preparadas, tal como precisa `mlflow_work/CONTRATO_INFERENCIA.md`.

**Pendiente de integración:** montar el acceso correspondiente en el entorno real de Airflow, implementar la predicción desde FastAPI y verificar el recorrido completo.

El dataset completo y los artefactos de entrenamiento no se incorporarán automáticamente a Git: primero se evaluarán su tamaño, su licencia, la trazabilidad y el mecanismo de almacenamiento más apropiado. Nunca deberán versionarse contraseñas ni archivos `.env` con credenciales.

## 7. Flujo de funcionamiento esperado

**Entrenamiento:** carga y verificación del snapshot → limpieza determinística → partición y preprocesamiento sin fuga de información → experimentos y búsqueda de hiperparámetros → evaluación → registro y selección del modelo.

**Inferencia:** solicitud JSON → validación de los campos de entrada → generación de variables derivadas → ejecución del pipeline guardado → devolución de la clase predicha y, cuando corresponda, las probabilidades por clase.

La API incluirá, como mínimo, endpoints de comprobación de estado y predicción. Sus contratos JSON y comandos de ejecución se documentarán **una vez implementados y probados**.

## 8. Avance del proyecto y reproducibilidad

- [x] Dataset y características del problema provenientes del TP I identificados.
- [x] CSV local congelado para la ejecución MLOps y huella SHA-256 comprobada.
- [x] Código de limpieza, transformador y entrenamiento extraído a Python.
- [x] Docker Compose iniciado, servicios verificados y montajes locales probados.
- [x] Búsqueda de hiperparámetros registrada en MLflow, con cuatro candidatos y tres folds.
- [x] Pipeline guardado, recuperado desde MLflow y usado en inferencia.
- [x] Evaluación en test reservado registrada y reportes guardados en MinIO.
- [x] Comprobación de persistencia tras recrear el contenedor y preflight sin entrenamiento.
- [x] Contratos y guías para FastAPI y Airflow versionados.
- [ ] Explicación verificada de la diferencia entre los snapshots/salidas del TP I y MLOps.
- [ ] DAG de Airflow ejecutado correctamente (Federico).
- [ ] API REST de predicción probada con entradas reales (Julián).
- [ ] Prueba integral de entrenamiento orquestado e inferencia por API (equipo).

### Procedimiento de reproducción local comprobado

Desde `amq2-service-ml`, con Docker Desktop en funcionamiento y el CSV
local en `datasets/`:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all config --quiet
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all up -d mlflow
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all exec mlflow python -u /workspace/mlflow_work/preflight_airflow.py
```

El preflight comprueba scripts, dataset, dependencias esenciales y HTTP 200
del servidor de tracking, **sin entrenar ni crear runs**. La copia local del
CSV no se publica en GitHub; los montajes son de solo lectura.

Un nuevo entrenamiento, si fuera necesario y con decisión explícita del
equipo, se ejecutaría con:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all exec -e NYPD_SAMPLE_SIZE=25000 -e NYPD_N_ITER=4 -e NYPD_CV_FOLDS=3 mlflow python -u /workspace/mlflow_work/train_nypd.py
```

Este último comando **crea una ejecución nueva** y no debe utilizarse como
simple prueba de infraestructura. Para acceder desde otros contenedores,
la URI interna de MLflow es `http://mlflow:5000`; para el navegador local,
el entorno expone `http://localhost:5001`. Los resultados del modelo
anterior persisten en PostgreSQL y MinIO y fueron recuperados tras la
recreación del contenedor.

### Documentación técnica complementaria

- [Contrato de inferencia FastAPI](amq2-service-ml/mlflow_work/CONTRATO_INFERENCIA.md).
- [Integración con Airflow](amq2-service-ml/mlflow_work/INTEGRACION_AIRFLOW.md).
- [Montajes y comandos Docker](amq2-service-ml/mlflow_work/INTEGRACION_DOCKER.md).
- [Cierre técnico de MLflow: flujo, resultados y limitaciones](amq2-service-ml/mlflow_work/CIERRE_TECNICO_MLFLOW.md).
- [Control de cierre y limitaciones](amq2-service-ml/mlflow_work/CONTROL_CIERRE.md).

## 9. Consideraciones y limitaciones

El modelo aprende asociaciones entre el contexto de la denuncia y la clasificación legal registrada. Sus predicciones pueden ser incorrectas y no reemplazan un análisis jurídico o una evaluación humana.

El rendimiento publicado en Aprendizaje de Máquina I no debe generalizarse sin más a períodos posteriores: el conjunto original proviene de un recorte temporal concreto, el recurso fuente cambia con el tiempo y la validación aleatoria no equivale a validación temporal. La copia de MLOps tiene una huella SHA-256 distinta de la registrada en la salida de la notebook anterior. Además, la evaluación MLOps corresponde al modelo entrenado sobre 25.000 observaciones y no constituye una réplica exacta de todos los pasos de selección, parsimonia y ajuste final del TP I. Se procurará conservar el test como instancia de evaluación final y evitar la filtración de información durante cada etapa del pipeline.

## 10. Referencias

- NYPD / NYC Open Data. **NYPD Complaint Data Current (Year To Date)**: https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Current-Year-To-Date-/5uac-w243
- Yanez Flores, C. M. y Corominas, M. C. (2026). *Clasificación multiclase de la severidad legal de denuncias del NYPD*. Trabajo práctico final de Aprendizaje de Máquina I, FIUBA.
- Repositorio de la cátedra, **Aprendizaje de Máquina II**: https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/aprendizaje_maquina_II
- scikit-learn: https://scikit-learn.org/stable/
- Apache Airflow: https://airflow.apache.org/
- MLflow: https://mlflow.org/
- FastAPI: https://fastapi.tiangolo.com/

---

*Documento actualizado con las evidencias verificadas del componente MLflow. Los estados de Airflow, FastAPI y la validación integral deberán revisarse cuando el equipo aporte pruebas.*
