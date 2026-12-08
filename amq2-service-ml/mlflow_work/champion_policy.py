"""Política conservadora para promover un nuevo champion.

La decisión utiliza solo métricas de validación cruzada. El test reservado
no participa de la selección. Ante datos faltantes o incomparables se conserva
el champion y el modelo nuevo permanece como challenger.
"""
import math

PARAMETROS_COMPARABLES = ("muestra_cv", "cv_folds", "n_iter", "seed", "target")


def evaluar_promocion(metric_nueva, metric_vigente, params_nuevos, params_vigentes,
                      sha_nuevo, sha_vigente):
    """Devuelve (permitida, motivo) sin modificar estado ni consultar servicios."""
    try:
        nueva, vigente = float(metric_nueva), float(metric_vigente)
    except (TypeError, ValueError):
        return False, "Falta F1 macro de validación cruzada válido"
    if not (math.isfinite(nueva) and math.isfinite(vigente) and
            0 <= nueva <= 1 and 0 <= vigente <= 1):
        return False, "F1 macro no finito o fuera del intervalo [0, 1]"

    if not sha_nuevo or not sha_vigente:
        return False, "Falta huella del dataset para comparar los entrenamientos"
    if sha_nuevo.strip().upper() != sha_vigente.strip().upper():
        return False, "El dataset de entrenamiento es diferente"

    params_nuevos = params_nuevos or {}
    params_vigentes = params_vigentes or {}
    for clave in PARAMETROS_COMPARABLES:
        nuevo = str(params_nuevos.get(clave, "")).strip()
        anterior = str(params_vigentes.get(clave, "")).strip()
        if not nuevo or not anterior:
            return False, f"Falta el parámetro comparable {clave}"
        if nuevo != anterior:
            return False, f"Configuraciones no comparables: {clave} ({nuevo} vs {anterior})"

    if nueva < vigente:
        return False, f"F1 macro inferior ({nueva:.6f} < {vigente:.6f})"
    return True, f"F1 macro comparable y no inferior ({nueva:.6f} >= {vigente:.6f})"
