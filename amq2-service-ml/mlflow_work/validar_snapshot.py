"""Validación del snapshot NYPD distribuido como archivo comprimido.

Comprueba que el .zip contenga un único miembro con el nombre esperado, que la
huella SHA-256 del CSV de adentro coincida con la documentada y que el esquema,
la cantidad de filas y las etiquetas sean las esperadas. No descomprime nada a
disco y no usa el conjunto de test.
"""
import csv
import hashlib
import io
import os
import sys
import zipfile
from pathlib import Path

DATASET = Path(os.getenv(
    "NYPD_DATASET",
    "/workspace/datasets/NYPD_Complaint_Data_Current_2026_Q2.zip",
))
MIEMBRO = os.getenv(
    "NYPD_DATASET_MEMBER", "NYPD_Complaint_Data_Current_2026_Q2.csv"
)
SHA_ESPERADO = os.getenv("NYPD_DATA_SHA256", "").strip().upper()

FILAS_ESPERADAS = 279513
COLUMNAS_ESPERADAS = {
    "RPT_DT", "CMPLNT_FR_DT", "CMPLNT_FR_TM", "LAW_CAT_CD",
    "LATITUDE", "LONGITUDE",
}
ETIQUETAS_ESPERADAS = {"VIOLATION", "MISDEMEANOR", "FELONY"}


def validar():
    """Valida el snapshot y devuelve un resumen con filas, huella y categorías."""
    if not DATASET.is_file():
        raise FileNotFoundError(f"Snapshot no encontrado: {DATASET}")

    with zipfile.ZipFile(DATASET) as zf:
        nombres = zf.namelist()
        if len(nombres) != 1:
            raise ValueError(
                f"El .zip debe contener un único miembro; tiene {len(nombres)}."
            )
        if nombres[0] != MIEMBRO:
            raise ValueError(
                f"El miembro se llama {nombres[0]}; se esperaba {MIEMBRO}."
            )

        sha = hashlib.sha256()
        with zf.open(nombres[0]) as f:
            for bloque in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(bloque)
        actual = sha.hexdigest().upper()

        if SHA_ESPERADO and actual != SHA_ESPERADO:
            raise ValueError(
                f"SHA-256 diferente del snapshot documentado: {actual} "
                f"(esperado {SHA_ESPERADO}). No continuar con datos distintos."
            )

        with zf.open(nombres[0]) as f:
            lector = csv.DictReader(
                io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
            )
            columnas = {c.strip().upper() for c in (lector.fieldnames or [])}
            faltantes = COLUMNAS_ESPERADAS - columnas
            if faltantes:
                raise ValueError(f"Columnas esenciales ausentes: {sorted(faltantes)}")
            target_col = next(
                c for c in lector.fieldnames if c.strip().upper() == "LAW_CAT_CD"
            )
            total = 0
            etiquetas = {}
            for fila in lector:
                total += 1
                clave = (fila.get(target_col) or "").strip().upper()
                etiquetas[clave] = etiquetas.get(clave, 0) + 1

        if total != FILAS_ESPERADAS:
            raise ValueError(
                f"El snapshot contiene {total} registros; la copia "
                f"documentada contenía {FILAS_ESPERADAS}."
            )
        inesperadas = set(etiquetas) - ETIQUETAS_ESPERADAS
        if inesperadas:
            raise ValueError(f"Valores LAW_CAT_CD inesperados: {sorted(inesperadas)}")

    resultado = {
        "archivo": DATASET.name,
        "miembro": MIEMBRO,
        "filas": total,
        "sha256": actual,
        "categorias": etiquetas,
    }
    print("Snapshot validado:", resultado, flush=True)
    return resultado


if __name__ == "__main__":
    try:
        validar()
    except Exception as exc:
        print(f"ERROR: {exc}", flush=True)
        sys.exit(1)
