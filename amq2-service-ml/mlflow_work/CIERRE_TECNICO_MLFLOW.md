# Cierre técnico del componente MLflow

**Proyecto:** operacionalización del clasificador de categorías legales NYPD 2026 Q2  
**Responsables del componente:** Celeste Corominas y Christian Yanez Flores  
**Estado:** pruebas locales de entrenamiento, evaluación, persistencia e inferencia verificadas. Integración de Airflow/FastAPI pendiente del equipo.

## Objetivo y delimitación

El objetivo fue extraer la lógica del TP I a módulos de Python, ejecutar
búsquedas reproducibles de hiperparámetros en un entorno contenedorizado y
registrar los resultados, el pipeline completo y sus evidencias mediante
MLflow y MinIO, sin elegir parámetros con datos de test. No se pretendió
validar todavía la API ni el DAG de Airflow.

## Secuencia de implementación efectivamente comprobada

1. **Entorno y acceso.** Se utilizó el proyecto docente con Docker Compose,
   PostgreSQL, MLflow y MinIO. El CSV quedó fuera de Git mediante
   `.gitignore`. El montaje de solo lectura `docker-compose.mlflow-work.yaml`
   permite a MLflow acceder directamente al dataset y a los scripts.
2. **Datos y transformación.** El script `train_nypd.py` fija el período de
   reporte del 01/01/2026 al 30/06/2026, restringe el objetivo
   `LAW_CAT_CD` a las tres categorías y aplica
   `limpieza_deterministica()`. El `NYPDFeatureTransformer` original,
   guardado dentro del pipeline, aprende la codificación y escalado solo
   durante `fit`, para evitar fuga de información entre folds.
3. **Separación de conjuntos.** De los 279.513 registros del período se
   obtuvieron 279.503 modelables. La división estratificada con semilla 42
   dejó 223.602 en train y 55.901 en test. La búsqueda utilizó solo una
   muestra de 25.000 elementos del train.
4. **Búsqueda y registro.** Cuatro combinaciones del Random Forest fueron
   comparadas mediante validación cruzada estratificada de tres folds.
   Se seleccionó por F1 macro y se registraron los candidatos,
   parámetros, métricas y modelo en MLflow.
5. **Recuperación e inferencia.** El pipeline guardado se cargó desde MLflow
   y se usó para predecir registros preparados, sin entrenar otra vez.
   La carga también fue verificada tras recrear el contenedor.
6. **Evaluación.** Se evaluó el modelo seleccionado sobre las 55.901
   observaciones de test no usadas en la búsqueda. Se registraron el
   reporte por clase y la matriz de confusión en MinIO.
7. **Reproducibilidad y entrega.** Se comprobó el acceso a CSV y scripts
   montados, el estado persistente del run y el preflight HTTP/dependencias
   del contenedor MLflow; quedaron documentados los contratos de
   integración para Airflow y FastAPI. No se ejecutó un DAG ni el servicio
   de inferencia como parte de estas verificaciones.

## Flujo verificado de la parte MLflow

```mermaid
flowchart TD
    A["Snapshot NYPD Q2 2026 (CSV local)"] --> B["Montaje de solo lectura en Docker"]
    B --> C["Filtro temporal y limpieza determinística"]
    C --> D["Train/test estratificado (80/20)"]
    D --> E["25.000 registros de train"]
    D --> H["Test reservado: 55.901"]
    E --> F["RandomizedSearchCV: 4 candidatos × 3 folds"]
    F --> G["Pipeline NYPDFeatureTransformer + RandomForest"]
    G --> M["MLflow: parámetros, métricas y Logged Model"]
    G --> H
    H --> I["Evaluación final del modelo guardado"]
    I --> J["Reporte por clase y matriz de confusión"]
    J --> K["MinIO / bucket mlflow"]
    M --> K
```

La conexión Airflow → entrenamiento y la conexión FastAPI → predicción
pertenecen al flujo objetivo del equipo, **no** al flujo integral ya
validado.

## Configuración y resultados reproducibles

- Dataset local: `NYPD_Complaint_Data_Current_2026_Q2.csv`.
- SHA-256: `3B4C4B6773BDC8F6C9909C2CCEC5319C012CEE658F62A06B5871B9089B6592DF`.
- Train/test: 223.602 / 55.901.
- Muestra de búsqueda: 25.000; `n_iter=4`; `cv_folds=3`; semilla 42.
- Mejor configuración: `n_estimators=120`, `max_depth=18`,
  `min_samples_leaf=2`, `max_features='sqrt'` y
  `class_weight='balanced_subsample'`.
- Run entrenamiento: `996968d1706c42c29c8217cf9965d965`.
- Logged Model: `m-ac43771116e3439ea0ad758bf04e64d5`.
- F1 macro CV: **0,45118020976727485**.
- Balanced accuracy CV: **0,4774512421466733**.
- Run test: `adea305df44a4d8e89cd6f18c32a5174`.
- F1 macro test: **0,4601111580732929**.
- Balanced accuracy test: **0,49203424561938447**.
- Accuracy test: **0,4774869859215399**.

| Clase | Precision | Recall | F1 | Test |
| --- | ---: | ---: | ---: | ---: |
| VIOLATION | 0,296653 | 0,558338 | 0,387449 | 9.145 |
| MISDEMEANOR | 0,656734 | 0,470177 | 0,548013 | 29.155 |
| FELONY | 0,442187 | 0,447588 | 0,444871 | 17.601 |

Matriz de confusión: filas reales / columnas predichas, en orden
`[VIOLATION, MISDEMEANOR, FELONY]`:

```text
[[ 5106,  2027,  2012],
 [ 7521, 13708,  7926],
 [ 4585,  5138,  7878]]
```

Las métricas evidencian una capacidad predictiva **limitada**. El objetivo
principal del TP MLOps es llevar a un flujo operacional reproducible el
clasificador contextual del TP I; no debe confundirse el éxito de
orquestación/registro con un aumento garantizado de exactitud predictiva.

## Comparación con el TP I y riesgos metodológicos

El TP I reportó un Random Forest con F1 macro test **0,4741**,
balanced accuracy **0,4819** y accuracy **0,5107**; en MLOps se obtuvo
respectivamente **0,4601**, **0,4920** y **0,4775** para el modelo ajustado
a 25.000 ejemplos de train. No corresponde atribuir las diferencias al
entorno de Docker: no se verificó igualdad de bytes del CSV ni el mismo
procedimiento completo de entrenamiento y selección.

La notebook original muestra una huella SHA-256
`d3ea370e2866443e738b22dbfb4983f73b48f7ff288a3e665ed33c6c3900dd1b`,
diferente de la copia MLOps. Además, la notebook conserva 279.495
filas modelables frente a 279.503 de MLOps. Aunque ambas ejecuciones
partieron de 279.513 filas del período, **la causa de las ocho filas
diferentes no está demostrada**; comparar entradas y pasos de limpieza
es trabajo de conciliación posterior, no un resultado establecido.

La selección y el preprocesamiento aprendido respetaron la
separación train/test, pero la evaluación realizada corresponde al
modelo ajustado a la muestra de búsqueda. No se documenta un
reentrenamiento final sobre las 223.602 observaciones completas.
Dado que ya se observaron las métricas de test, cualquier nuevo
experimento deberá evitar optimizar parámetros contra ese mismo test.

## Entorno y consideraciones operativas

El Dockerfile de MLflow parte de `python:3.12-slim`, e instala MLflow
3.16.1; en pruebas del contenedor se observaron pandas 3.1.1 y
scikit-learn 1.9.1. La imagen `python:3.12-slim` es una etiqueta que
puede cambiar con el tiempo: una reproducción estricta debería fijar
digest de imagen y versiones exactas de todas las dependencias.
El modelo se guarda con `cloudpickle` por incompatibilidad práctica
de `skops` con el transformador personalizado. Solo debe
deserializarse código de fuentes confiables.

El servidor MLflow usa PostgreSQL para metadatos y MinIO para
artefactos; el acceso interno es `http://mlflow:5000`, y en la
computadora local se consulta por `http://localhost:5001`.
Los montajes son de solo lectura y las credenciales no se publican.

## Entrega y límites de responsabilidad

**Completado por el subequipo MLflow:** código separado, búsqueda
de hiperparámetros, registro y recuperación del modelo, evaluación y
reportes de test, montajes reproducibles, preflight, contratos de entrada
para FastAPI y guía para Airflow, y documentación técnica.

**Pendiente en integración del equipo:** ejecutar el DAG desde su
entorno real, conectar FastAPI y verificar su OpenAPI y sus
predicciones reales, y realizar una prueba de extremo a extremo.
La disponibilidad del modelo dentro del contenedor MLflow no acredita
por sí misma ninguna de esas tres pruebas.

### Archivos para la integración

- [Entrenamiento](train_nypd.py) y [transformaciones](nypd_features.py).
- [Evaluación](evaluate_nypd.py) y [preflight](preflight_airflow.py).
- [Guía Docker](INTEGRACION_DOCKER.md).
- [Contrato FastAPI](CONTRATO_INFERENCIA.md).
- [Guía Airflow](INTEGRACION_AIRFLOW.md).
- [Control de pendientes](CONTROL_CIERRE.md).
