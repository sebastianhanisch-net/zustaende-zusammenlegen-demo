"""Die vorgerechnete Datei: Form, Wertebereich und Stichproben, neu gerechnet (nur der Anfang jeder Messreihe, damit die CI kurz bleibt)."""

import numpy as np
import pytest

import zzl_erzeugen as E
import zzl_evaluation as ev
import zzl_kern as K


def test_alle_faelle_stehen_drin():
    d = ev.messreihen()
    for name, r in E.REIHEN.items():
        for stufe in r["stufen"]:
            a = d[f"{name}__{stufe}"]
            assert a.shape == (len(r["lager"]), len(r["punkte"])), (name, stufe)
            assert ((a >= 0) & (a <= 1)).all()
    assert d["planung_zeilen"].shape == (40, 7) and d["planung_ankunft"].shape == (40, 4)


@pytest.mark.parametrize("name,stufe,lager", [("haupt", "bis2", 18), ("haupt", "zug", 1), ("zufallsgruppen", "bis2", 2), ("a10", "tabelle", 1),
                                              ("p0", "bis4", 3), ("qlernen_zufall", "bis2", 1), ("gross12", "tabelle", 1)])
def test_anfang_eines_falls_neu_gerechnet(name, stufe, lager):
    r = E.REIHEN[name]
    punkte = tuple(p for p in r["punkte"] if p <= 2000)
    neu = E.rechne(r, stufe, r["lager"][lager - 1], punkte)
    assert np.allclose(neu, ev.kurven(name, stufe)[lager - 1, : len(punkte)], atol=1e-9)


def test_planung_stichprobe():
    d = ev.messreihen()
    L = K.Lager(520)
    assert list(d["planung_zeilen"][0]) == [L.S - 1, K.gleiche_folgen(L).max(), K.gleiche_werte(L).max()] + [
        K.gruppen(L, "zug", r).max() for r in ("zufall", "min", "max", "gross")]
