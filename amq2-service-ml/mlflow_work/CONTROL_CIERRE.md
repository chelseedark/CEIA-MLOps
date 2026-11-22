# Control de cierre de la parte MLflow — NYPD MLOps

## Referencia: requisitos mínimos de la cátedra

El README de `amq2-service-ml` requiere: (1) un DAG en Airflow, que
puede realizar entrenamiento o ETL; (2) un experimento de búsqueda de
hiperparámetros en MLflow; (3) servir el modelo de AMq I desde FastAPI;
(4) documentación consistente con el modelo real.

La búsqueda ampliada y su evaluación están completas. Los flujos Airflow,
FastAPI y la prueba de extremo a extremo **no** se consideran validados.

## Resultados MLflow confirmados

- Dataset: snapshot NYPD 2026 Q2; 279.513 filas del período;
  **279.503 para modelado** según `train_nypd.py`.
- Train/test: 223.602 / 55.901, estratificado, seed 42.
- Búsqueda: 25.000 registros de train, 4 candidatos, 3 folds.
- Run de búsqueda: `996968d1706c42c29c8217cf9965d965`.
- Métricas CV: F1 macro 0,45118020976727485;
  balanced accuracy 0,4774512421466733.
- Run de test: `adea305df44a4d8e89cd6f18c32a5174`.
- Test: F1 macro 0,4601111580732929; balanced accuracy
  0,49203424561938447; accuracy 0,4774869859215399.
- Modelo: Random Forest ajustado a la muestra de 25.000, no a todo train.
- `classification_report_test.json` y `confusion_matrix_test.json`
  identificados en MinIO.
- Montajes de dataset y scripts, recuperación del Logged Model y preflight
  verificados en el contenedor `mlflow` después de recrearlo.

## Diferencias detectadas en la documentación

El README raíz se actualizó para distinguir el estado verificado de MLflow
y los pendientes de Airflow, FastAPI e integración de extremo a extremo. También
informa **279.495** registros limpios y partición 223.596/55.899 para el TP
anterior. La ejecución MLOps informó **279.503** y 223.602/55.901. No
reemplazar los números de origen sin explicar que corresponden a procesos
diferentes, y conservar la discrepancia hasta contar con comparación del procesamiento y de los archivos. El README informa
F1 macro 0,4741 para el Random Forest del TP anterior, frente a 0,46011
del nuevo modelo ajustado a una muestra de 25.000. La diferencia no
demuestra deterioro por contenedorización sin controlar datos, versiones,
parámetros y tamaño de entrenamiento.

El README solicita verificar el snapshot mediante **SHA-256**. La huella
local fue comprobada en PowerShell el 22/11/2026:

- Archivo: `datasets/NYPD_Complaint_Data_Current_2026_Q2.csv`
- SHA-256: `3B4C4B6773BDC8F6C9909C2CCEC5319C012CEE658F62A06B5871B9089B6592DF`
- La notebook original registra en su salida la huella SHA-256
  `d3ea370e2866443e738b22dbfb4983f73b48f7ff288a3e665ed33c6c3900dd1b`.
  Las huellas son diferentes, por lo que **no se puede afirmar identidad de
  bytes**. La diferencia de ocho registros modelables aún no tiene una causa
  verificada: podría relacionarse con la copia de datos o el procesamiento,
  y requiere contrastar ambas ejecuciones con evidencia. La huella local
  permite reproducir y verificar esta copia, no autentica su procedencia.

También se verificó la carga del Logged Model del run ampliado después de
recrear Docker. Model ID: `m-ac43771116e3439ea0ad758bf04e64d5`;
tipo `Pipeline`; etapas `['prep', 'model']`. El preflight del contenedor MLflow
confirmó los archivos, módulos Python y respuesta HTTP 200. Esto no valida
por sí solo la ejecución de DAG ni la API FastAPI.

## Comando reproducible de comprobación del snapshot

Desde PowerShell en `amq2-service-ml`, ejecutar:

```powershell
Get-FileHash .\datasets\NYPD_Complaint_Data_Current_2026_Q2.csv -Algorithm SHA256
```

Registrar nombre, tamaño, huella SHA-256 y procedencia del snapshot en la
bitácora y, si coincide con la copia de origen, dejarlo documentado.
La huella permite detectar cambios de bytes entre copias; no prueba por
sí sola la legitimidad de la fuente.

## Pendiente para cierre del grupo

- Federico: DAG importable y ejecución comprobada, con archivos y
  dependencias presentes en el entorno de tarea.
- Julián: endpoint de predicción, contrato JSON y documentación OpenAPI
  fiel a las variables y preprocesamiento del modelo.
- Equipo: prueba end-to-end, manejo de errores y actualización del estado
  del README cuando haya evidencias de Airflow y FastAPI.
- Comparación explicativa fila a fila entre snapshots y limpieza del TP I/MLOps,
  una vez disponibles ambas copias; no sustituir por una suposición.

No repetir entrenamientos ni evaluación de test solo para completar
casillas de documentación.
