# Dataset del TP de Aprendizaje de Máquina I

## Snapshot reproducible (2026 Q2)

El proyecto utiliza el snapshot `NYPD_Complaint_Data_Current_2026_Q2.csv`, conservado en el archivo comprimido:

**[Descargar NYPD_Complaint_Data_Current_2026_Q2.rar (Google Drive)](https://drive.google.com/file/d/1ABpEcgppdYxd0jpS3R3v4GwErc0g9aN1/view)**

El enlace puede requerir permisos de acceso de Google Drive.

1. Descargar el archivo RAR.
2. Extraer el CSV en `data/raw/NYPD_Complaint_Data_Current_2026_Q2.csv`.
3. No modificar el CSV original. Documentar/verificar su huella SHA-256 antes de iniciar la experimentación.
4. Mantener los datos descargados fuera del control de versiones; usar el mismo snapshot para comparar ejecuciones.

## Procedencia

- Fuente original: [NYPD Complaint Data Current (Year To Date), NYC Open Data](https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Current-Year-To-Date-/5uac-w243)
- Identificador del conjunto: `5uac-w243`
- Período del snapshot: 1 de enero al 30 de junio de 2026, según la fecha de reporte.

**Advertencia:** la fuente oficial es dinámica; no descargar la versión actual como sustituto del snapshot Q2 2026 cuando se intenta reproducir el TP I.

## Trabajo previo

La notebook original está disponible en [`notebooks/TP_Final_Amq_COROMINAS_YANEZ_FLORES.ipynb`](../notebooks/TP_Final_Amq_COROMINAS_YANEZ_FLORES.ipynb).
