# Entrega de MLflow para la integración con Airflow

## Alcance y responsabilidad

Esta guía está destinada a Federico y conserva la separación de responsabilidades:
el equipo de MLflow mantiene `train_nypd.py`, `nypd_features.py`, la especificación
del dataset y los experimentos; Federico define el DAG, su programación y el mecanismo
de ejecución. **No se modifica ninguno de sus DAG.**

El entrenamiento validado utiliza NYPD Complaint Data 2026 Q2, tres clases
(`VIOLATION`, `MISDEMEANOR`, `FELONY`), un `Pipeline` de scikit-learn
con preprocesamiento propio y `RandomForestClassifier`.
Se registra el experimento `NYPD-RandomForest-entrenamiento` en MLflow.
El modelo de la búsqueda ampliada fue almacenado como un Logged Model
del run `996968d1706c42c29c8217cf9965d965`.

## Entradas, salida y efectos de train_nypd.py

- Entradas: CSV indicado por `NYPD_CSV`, módulo `nypd_features.py`, librerías
  Python del entorno de MLflow, URI `MLFLOW_TRACKING_URI`.
- Configuración: `NYPD_SAMPLE_SIZE` (6000 por defecto),
  `NYPD_N_ITER` (2 por defecto) y `NYPD_CV_FOLDS` (2 por defecto).
  La corrida ampliada validada utilizó 25000, 4 y 3, respectivamente.
- Proceso: lectura, filtro temporal, limpieza determinística, partición
  estratificada (80 % train, 20 % test reservado), búsqueda aleatoria
  con validación cruzada sobre una muestra de train, refit del mejor estimador
  sobre esa muestra y registro en MLflow.
- Salidas: run de entrenamiento, métricas CV, cuatro runs hijos de candidatos
  en la configuración ampliada y Logged Model `pipeline_random_forest`.
- Efectos: **cada ejecución inicia un entrenamiento real y crea nuevos runs**.
  No ejecutar una DAG de entrenamiento como prueba de infraestructura.

## Disponibilidad actual en el servicio MLflow

El archivo opcional `docker-compose.mlflow-work.yaml` está validado en
Windows 11. Solo el contenedor `mlflow` dispone por ahora de estos montajes
de solo lectura:

| Recurso | Ruta en el contenedor mlflow |
| --- | --- |
| CSV | `/workspace/datasets/NYPD_Complaint_Data_Current_2026_Q2.csv` |
| Entrenamiento | `/workspace/mlflow_work/train_nypd.py` |
| Preprocesamiento | `/workspace/mlflow_work/nypd_features.py` |
| Preflight | `/workspace/mlflow_work/preflight_airflow.py` |

El dataset es local y está ignorado por Git. No se distribuye por GitHub.
Los experimentos se guardan en PostgreSQL y los artefactos en MinIO.

**Advertencia:** el worker de Airflow no hereda estas rutas ni necesariamente
dispone de `scikit-learn`, `mlflow` o el CSV. Para hacer ejecutable un DAG,
Federico debe elegir un entorno que reúna los archivos, las dependencias y
la conectividad. El servicio `mlflow` actual contiene las dependencias
verificadas para ejecutar el entrenamiento; el hecho de que el DAG lo active
debe implementarse y probarse aparte.

## Opciones de integración, sin imponer un DAG

1. **Tarea en un contenedor de entrenamiento dedicado:** configurar una imagen
   con las dependencias verificadas, montar código y datos de solo lectura,
   incorporar credenciales de MinIO y `MLFLOW_TRACKING_URI=http://mlflow:5000`,
   y hacer que Airflow ejecute esa tarea. Es la opción más aislada.
2. **Proceso en el worker Airflow:** requiere instalar las dependencias
   necesarias y montar allí el CSV y los scripts. Evitar asumir que
   `/workspace/mlflow_work` existe por el mero hecho de estar montado en
   el servicio `mlflow`.
3. **Invocación explícita de un servicio de entrenamiento:** necesita exponer
   una interfaz de ejecución segura; el servidor MLflow de seguimiento no
   proporciona por sí mismo un endpoint que ejecute `train_nypd.py`.
   Evitar montar el socket de Docker en el worker solo para simplificar
   la invocación, porque otorga privilegios elevados sobre el host.

Desde un contenedor de tarea, `localhost` designa ese contenedor;
para el servidor MLflow en la red Docker, usar `http://mlflow:5000`.
El endpoint de MinIO dentro de Docker es `http://s3:9000`; proporcionar
las credenciales mediante configuración/secretos del entorno.

## Prueba previa, sin entrenamiento

Se incorporó `mlflow_work/preflight_airflow.py` para comprobar que existen
el CSV y ambos scripts, que están disponibles módulos Python necesarios y
que la URI de MLflow responde por HTTP. La prueba no lee las 279.503 filas
ni inicia una ejecución de entrenamiento.

En PowerShell, desde `amq2-service-ml`, actualizar GitHub Desktop antes de
ejecutar el archivo nuevo. Para probarlo en el **contenedor MLflow ya montado**:

```powershell
docker compose -f docker-compose.yaml -f docker-compose.mlflow-work.yaml --profile all exec mlflow python -u /workspace/mlflow_work/preflight_airflow.py
```

En este servicio la URI configurada apunta a `http://localhost:5000`.
La salida esperada es `Preflight OK; no se ha ejecutado entrenamiento.`
No se debe considerar este resultado como una prueba del worker Airflow.
Federico deberá repetir la verificación **desde el entorno de ejecución real
del DAG** y ajustar `NYPD_WORK_DIR`, `NYPD_CSV` y `MLFLOW_TRACKING_URI`
según corresponda.

## Condiciones de aceptación para la integración

1. El DAG se importa sin errores y su tarea dispone de dependencias, rutas
   y credenciales (comprobación previa sin entrenamiento).
2. El DAG desencadena el script de entrenamiento cuando se lo ejecuta
   expresamente, no al importarse.
3. Una ejecución controlada registra un nuevo run y sus métricas en MLflow,
   sin sobrescribir el resultado validado.
4. La ejecución fallida o la ausencia de dataset reporta error y no genera
   una falsa finalización satisfactoria.
5. El CSV no se incorpora a la imagen de Docker ni a GitHub.

## Referencias

- `mlflow_work/train_nypd.py` — entrenamiento.
- `mlflow_work/nypd_features.py` — limpieza y transformación.
- `mlflow_work/preflight_airflow.py` — prueba sin entrenamiento.
- `mlflow_work/INTEGRACION_DOCKER.md` — montaje local verificado.
- `mlflow_work/CONTRATO_INFERENCIA.md` — contrato para FastAPI.
