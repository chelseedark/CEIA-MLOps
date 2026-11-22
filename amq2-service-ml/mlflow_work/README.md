# Componente MLflow — clasificación NYPD 2026 Q2

Este directorio contiene el código y la documentación del trabajo de MLflow
realizado por Celeste Corominas y Christian Yanez Flores. Se utilizaron Docker
Compose, MLflow 3, PostgreSQL y MinIO para registrar y recuperar un pipeline
de clasificación multiclase construido a partir del TP I.

**Estado verificado:** entrenamiento y búsqueda de hiperparámetros ejecutados,
modelo cargado y utilizado en inferencia, evaluación sobre test realizada,
artefactos guardados, persistencia después de recrear MLflow y montaje
reproducible de CSV y scripts comprobados. La ejecución desde Airflow y la API
FastAPI siguen pendientes de validación del equipo.

## Archivos y responsabilidades

| Archivo | Función |
| --- | --- |
| `nypd_features.py` | Limpieza determinística y `NYPDFeatureTransformer` heredado del TP I |
| `train_nypd.py` | Partición train/test, búsqueda Random Forest, validación cruzada y registro MLflow |
| `evaluate_nypd.py` | Evaluación del modelo guardado sobre test reservado y registro de métricas y reportes |
| `check_connection.py` | Verificación inicial del servidor de tracking |
| `preflight_airflow.py` | Comprobación no destructiva de dataset, scripts, dependencias y conexión MLflow |
| `CIERRE_TECNICO_MLFLOW.md` | Informe consolidado: flujo ejecutado, métricas, decisiones y limitaciones |
| `CONTRATO_INFERENCIA.md` | Entrada de 15 variables y referencia al modelo para FastAPI |
| `INTEGRACION_AIRFLOW.md` | Entradas, requisitos y límites de la integración con el DAG |
| `INTEGRACION_DOCKER.md` | Activación de los montajes de solo lectura y verificación local |
| `CONTROL_CIERRE.md` | Auditoría de requisitos, diferencias de snapshot y pendientes del equipo |

El archivo `../docker-compose.mlflow-work.yaml` agrega los montajes al
contenedor MLflow sin modificar el Compose base del docente.

## Verificación reproducible en Windows 11

En PowerShell, desde `amq2-service-ml`, con Docker Desktop funcionando
y el CSV en `datasets/NYPD_Complaint_Data_Current_2026_Q2.csv`:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all config --quiet
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all up -d mlflow
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all exec mlflow python -u /workspace/mlflow_work/preflight_airflow.py
```

Se comprobó que los archivos y las dependencias están disponibles en el
contenedor MLflow y que el servidor responde HTTP 200; no se genera
ningún entrenamiento al ejecutar el preflight. No utilizar `down -v`,
porque elimina volúmenes persistentes.

### Entrenamiento (solo si se decide realizar una corrida nueva)

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all exec -e NYPD_SAMPLE_SIZE=25000 -e NYPD_N_ITER=4 -e NYPD_CV_FOLDS=3 mlflow python -u /workspace/mlflow_work/train_nypd.py
```

Este comando crea ejecuciones nuevas de búsqueda y modelado; **no** hace
falta volver a entrenar para consultar el modelo que ya se registró.
La selección de hiperparámetros se hace únicamente con train y CV,
manteniendo test separado.

## Experimentos, modelo y evaluación comprobados

- Experimento MLflow: `NYPD-RandomForest-entrenamiento` (ID 2).
- Run de entrenamiento: `996968d1706c42c29c8217cf9965d965`.
- Logged Model: `m-ac43771116e3439ea0ad758bf04e64d5`, pipeline `['prep','model']`.
- Datos: 279.503 filas modelables; train 223.602, test 55.901.
- Búsqueda: muestra de 25.000, cuatro candidatos, tres folds.
- F1 macro CV: 0,45118020976727485.
- Balanced accuracy CV: 0,4774512421466733.
- Run de test: `adea305df44a4d8e89cd6f18c32a5174`.
- F1 macro test: 0,4601111580732929.
- Balanced accuracy test: 0,49203424561938447.
- Accuracy test: 0,4774869859215399.

Los artefactos JSON `classification_report_test.json` y
`confusion_matrix_test.json` están identificados en MinIO.
El modelo de este run se ajustó sobre **25.000 casos** y no sobre los
223.602 casos completos de train. El tratamiento de faltantes y el
preprocesamiento aprendido se encapsulan parcialmente en el pipeline;
las características temporales y de demora requieren una limpieza
determinística anterior a `predict` (consultar contrato de inferencia).

## Trazabilidad del dataset y límites

Huella SHA-256 comprobada del CSV utilizado en MLOps:
`3B4C4B6773BDC8F6C9909C2CCEC5319C012CEE658F62A06B5871B9089B6592DF`.
La notebook de AMq I registra otra huella,
`d3ea370e2866443e738b22dbfb4983f73b48f7ff288a3e665ed33c6c3900dd1b`,
y 279.495 observaciones modelables. La diferencia de ocho registros y
la falta de identidad de bytes son limitaciones documentadas: la causa
exacta no ha sido verificada comparando ambas copias.

Se conserva la compatibilidad con la versión del modelo que se registró;
el formato `cloudpickle` requiere deserializar solo código confiable.
En ningún caso se debe utilizar el resultado de test para seleccionar
nuevos hiperparámetros.

Para el análisis completo, las métricas por clase, el flujo ejecutado
y los límites de la integración, consultar
[el cierre técnico](CIERRE_TECNICO_MLFLOW.md).
