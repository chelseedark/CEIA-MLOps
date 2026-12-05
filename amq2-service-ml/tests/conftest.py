"""Configuración compartida de las pruebas unitarias de la API."""
import sys

# La aplicación vive en /app dentro del contenedor fastapi, no en el
# directorio de pruebas. Se agrega para poder importar app, schemas y
# model_service.
sys.path.insert(0, "/app")
