# Trabajo práctico final — Operaciones de Aprendizaje de Máquina (MLOps)

## Operacionalización de un modelo de clasificación de denuncias del NYPD

**Facultad de Ingeniería, Universidad de Buenos Aires (FIUBA)**  
**Especialización en Inteligencia Artificial — Operaciones de Aprendizaje de Máquina**

### Integrantes

- Christian Marcelo Yanez Flores
- Maria Celeste Corominas
- Federico Giordano Zacchigna
- Julián Alejandro Fierens

> **Estado del proyecto:** en preparación. Este README documenta la propuesta, el trabajo de origen y la arquitectura prevista. Los componentes de MLOps detallados más abajo todavía deben implementarse, integrarse y probarse.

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
- **Registros conservados tras la limpieza:** 279.495.

La fuente *Current YTD* es dinámica. Por ese motivo, **el proyecto de MLOps deberá trabajar con un snapshot congelado y verificable**, no depender de la descarga de la versión actualizada del portal en cada ejecución. El archivo de datos del TP anterior se encuentra disponible en la carpeta de origen, comprimido como `NYPD_Complaint_Data_Current_2026_Q2.rar`. Se deberá extraer el CSV y verificar su contenido y su huella SHA-256 antes de ejecutar el pipeline.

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

**Importante:** estos valores corresponden al trabajo anterior. No son resultados medidos aún en el nuevo entorno de contenedores. En el TP de MLOps deberán reproducirse los experimentos y registrar cualquier diferencia de datos, código, versiones o configuración.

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

La siguiente arquitectura es **objetivo de implementación**, no una descripción de servicios que ya se hayan ejecutado.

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

## 6. Organización propuesta del repositorio

La siguiente estructura será creada progresivamente:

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

**Pendiente:** convertir las celdas reutilizables de la notebook original en módulos Python importables, preservar el mismo preprocesamiento en entrenamiento e inferencia y definir la ubicación definitiva del snapshot.

El dataset completo y los artefactos de entrenamiento no se incorporarán automáticamente a Git: primero se evaluarán su tamaño, su licencia, la trazabilidad y el mecanismo de almacenamiento más apropiado. Nunca deberán versionarse contraseñas ni archivos `.env` con credenciales.

## 7. Flujo de funcionamiento esperado

**Entrenamiento:** carga y verificación del snapshot → limpieza determinística → partición y preprocesamiento sin fuga de información → experimentos y búsqueda de hiperparámetros → evaluación → registro y selección del modelo.

**Inferencia:** solicitud JSON → validación de los campos de entrada → generación de variables derivadas → ejecución del pipeline guardado → devolución de la clase predicha y, cuando corresponda, las probabilidades por clase.

La API incluirá, como mínimo, endpoints de comprobación de estado y predicción. Sus contratos JSON y comandos de ejecución se documentarán **una vez implementados y probados**.

## 8. Avance del proyecto

- [x] Selección de problema y dataset provenientes de Aprendizaje de Máquina I.
- [x] Identificación del modelo de referencia, métricas y variables principales.
- [x] Definición inicial de la arquitectura con contenedores.
- [ ] Extracción y verificación del snapshot del dataset.
- [ ] Extracción del código de la notebook a módulos Python.
- [ ] Primera ejecución reproducible del entrenamiento en contenedor.
- [ ] Registro de experimentos y búsqueda de hiperparámetros en MLflow.
- [ ] DAG de entrenamiento ejecutado correctamente en Airflow.
- [ ] Registro y carga del modelo seleccionado.
- [ ] API REST de predicción con validación de entradas.
- [ ] Pruebas de integración y documentación de ejecución.
- [ ] Comparación de métricas obtenidas frente al TP original.

## 9. Consideraciones y limitaciones

El modelo aprende asociaciones entre el contexto de la denuncia y la clasificación legal registrada. Sus predicciones pueden ser incorrectas y no reemplazan un análisis jurídico o una evaluación humana.

El rendimiento publicado en Aprendizaje de Máquina I no debe generalizarse sin más a períodos posteriores: el conjunto original proviene de un recorte temporal concreto, el recurso fuente cambia con el tiempo y la validación aleatoria no equivale a validación temporal. Se procurará conservar el test como instancia de evaluación final y evitar la filtración de información durante cada etapa del pipeline.

## 10. Referencias

- NYPD / NYC Open Data. **NYPD Complaint Data Current (Year To Date)**: https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Current-Year-To-Date-/5uac-w243
- Yanez Flores, C. M. y Corominas, M. C. (2026). *Clasificación multiclase de la severidad legal de denuncias del NYPD*. Trabajo práctico final de Aprendizaje de Máquina I, FIUBA.
- Repositorio de la cátedra, **Aprendizaje de Máquina II**: https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/aprendizaje_maquina_II
- scikit-learn: https://scikit-learn.org/stable/
- Apache Airflow: https://airflow.apache.org/
- MLflow: https://mlflow.org/
- FastAPI: https://fastapi.tiangolo.com/

---

*Documento inicial del equipo. Se actualizará conforme se implementen y validen los componentes del proyecto.*
