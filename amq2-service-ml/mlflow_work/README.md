# MLflow — primer paso de Celeste y Christian

Objetivo: verificar que el entorno Docker del docente permite crear un experimento, registrar un run y persistir un artefacto. **Esta prueba no entrena el modelo NYPD.**

## Procedimiento en Windows 11 (PowerShell)

1. Abrir Docker Desktop y verificar «Engine running».
2. Abrir PowerShell en `amq2-service-ml`.
3. Si fuera necesario iniciar los servicios:

```powershell
docker compose --profile all up -d
```

4. Si el repositorio ya está clonado, actualizarlo desde GitHub Desktop (Fetch origin / Pull origin) para disponer del script.
5. Copiar el archivo al contenedor existente:

```powershell
docker cp .\mlflow_work\check_connection.py mlflow:/tmp/check_connection.py
```

6. Ejecutar la prueba desde el contenedor:

```powershell
docker compose --profile all exec mlflow python /tmp/check_connection.py
```

7. Comprobar en http://localhost:5001 el experimento `NYPD-MLflow-verificacion`, run `prueba-conexion`, artefacto `verificacion.txt`.

El servidor MLflow escucha en el puerto 5000 **dentro** del contenedor y se expone en el puerto 5001 de Windows según el archivo .env observado. No se generan métricas falsas ni se ejecuta entrenamiento.

## Próximo desarrollo

Aislar el preprocesamiento y el pipeline Random Forest de la notebook original; registrar una búsqueda de hiperparámetros con validación cruzada estratificada y métricas F1 macro y balanced accuracy, sin usar test para selección. Guardar el pipeline completo y documentar cómo lo cargará FastAPI.

Referencia: [notebook del TP I](../../notebooks/TP_Final_Amq_COROMINAS_YANEZ_FLORES.ipynb).
