"""Pruebas unitarias puras de la política conservadora de promoción.

Se ejecutan con la batería de FastAPI/pytest, sin entrenar ni conectar MLflow.
"""
from champion_policy import evaluar_promocion

P = dict(muestra_cv="25000", cv_folds="3", n_iter="4", seed="42",
         target="LAW_CAT_CD")
SHA = "A" * 64


def decidir(nuevo=0.48, vigente=0.45, pn=None, pv=None, sn=SHA, sv=SHA):
    return evaluar_promocion(nuevo, vigente, P if pn is None else pn,
                             P if pv is None else pv, sn, sv)


def test_mejora_comparable_permite_promocion():
    permitido, motivo = decidir()
    assert permitido and "no inferior" in motivo


def test_igualdad_comparable_permite_promocion():
    assert decidir(nuevo=0.45)[0]


def test_modelo_peor_no_reemplaza_champion():
    permitido, motivo = decidir(nuevo=0.43)
    assert not permitido and "inferior" in motivo


def test_no_se_comparan_diferentes_tamanos_de_muestra():
    distinto = dict(P, muestra_cv="6000")
    permitido, motivo = decidir(pn=distinto)
    assert not permitido and "muestra_cv" in motivo


def test_no_se_comparan_diferentes_folds():
    distinto = dict(P, cv_folds="2")
    assert not decidir(pn=distinto)[0]


def test_no_se_comparan_diferentes_busquedas():
    distinto = dict(P, n_iter="2")
    assert not decidir(pn=distinto)[0]


def test_sin_parametro_del_champion_se_conserva():
    distinto = dict(P)
    del distinto["muestra_cv"]
    assert not decidir(pv=distinto)[0]


def test_datasets_distintos_se_conserva_champion():
    assert not decidir(sv="B" * 64)[0]


def test_sin_huella_se_conserva_champion():
    assert not decidir(sv="")[0]


def test_si_falta_metrica_se_conserva_champion():
    assert not decidir(vigente=None)[0]


def test_metrica_no_finita_se_conserva_champion():
    assert not decidir(nuevo=float("nan"))[0]


def test_metrica_fuera_de_rango_se_conserva_champion():
    assert not decidir(nuevo=1.2)[0]
