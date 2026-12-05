# Dataset del TP de Aprendizaje de Máquina I

## Snapshot reproducible (2026 Q2)

El proyecto usa una copia congelada del dataset del NYPD distribuida como archivo comprimido. El archivo es `NYPD_Complaint_Data_Current_2026_Q2.zip` y contiene un único CSV, `NYPD_Complaint_Data_Current_2026_Q2.csv`.

[Descargar NYPD_Complaint_Data_Current_2026_Q2.zip (Google Drive)](https://drive.google.com/file/d/1cysIZFqgyQeRD2Caaf8NoG0Gu9_X4p3X/view?usp=sharing)

El enlace tiene acceso de lectura para cualquier persona. Los pasos son:

1. Descargar el archivo zip.
2. Copiarlo tal cual, sin descomprimir, en `amq2-service-ml/datasets/`.
3. Verificar la huella antes de empezar la experimentación.

Nada se descomprime a disco: pandas lee el CSV directamente desde el zip y la validación del snapshot lo recorre por dentro.

## Huellas

La huella que importa para la trazabilidad es la del CSV de adentro, porque es la que se registró en la corrida original y no depende de cómo se comprima:

```text
3B4C4B6773BDC8F6C9909C2CCEC5319C012CEE658F62A06B5871B9089B6592DF
```

En Linux se verifica con:

```bash
unzip -p amq2-service-ml/datasets/NYPD_Complaint_Data_Current_2026_Q2.zip | sha256sum
```

En Windows se descomprime el zip en una carpeta temporal con `Expand-Archive` y se calcula la huella del CSV con `Get-FileHash`. El valor tiene que coincidir con el de arriba, sin importar mayúsculas o minúsculas.

La huella del zip en sí sirve solo para comprobar que la descarga llegó completa:

```text
8E32F9C0E4C91E2BD8A7DEC289751B70AE51A01BDD700EB42302C4DBFB879171
```

## Procedencia

El dataset es NYPD Complaint Data Current (Year To Date), publicado por el NYPD en NYC Open Data con el identificador `5uac-w243`. El snapshot abarca del 1 de enero al 30 de junio de 2026 según la fecha de reporte y tiene 279.513 registros.

La fuente oficial es dinámica. No sirve descargar la versión actual como sustituto del snapshot Q2 2026 cuando se quiere reproducir el TP.

## Trabajo previo

La notebook original está en [notebooks/TP_Final_Amq_COROMINAS_YANEZ_FLORES.ipynb](../notebooks/TP_Final_Amq_COROMINAS_YANEZ_FLORES.ipynb).
