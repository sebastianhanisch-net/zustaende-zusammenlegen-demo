"""Jede Zahl der README wird aus der Datendatei nachgerechnet (dieselben Funktionen wie in der App)."""

from pathlib import Path

import numpy as np
import pytest

import zzl_evaluation as ev
import zzl_kern as K

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
NAMEN = {"tabelle": "Tabelle", "bis1": "Abstand genau", "bis2": "Zweierstufen", "bis4": "Viererstufen", "bis8": "Achterstufen", "zug": "nur der Zug"}


def jt(werte):
    return " / ".join(str(v) for v in werte)


@pytest.mark.parametrize("stufe", K.STUFEN)
def test_haupttabelle(stufe):
    zellen = [NAMEN[stufe]] + [ev.prozent(ev.bei("haupt", stufe, t)) for t in (1000, 2000, 4000, 20000, 60000)]
    zellen += [ev.ab_text(ev.ab_mittel("haupt", stufe)), "–" if stufe == "tabelle" else jt(ev.zaehlung("haupt", stufe))]
    assert "| " + " | ".join(zellen) + " |" in README


@pytest.mark.parametrize("reihe,name", [("a02", "Lernrate 0,2"), ("a04", "Lernrate 0,4"), ("a07", "Lernrate 0,7"), ("a10", "Lernrate 1,0"), ("a10_e0", "Lernrate 1,0, ε = 0"),
                                        ("a10_l06_e0", "Lernrate 1,0, λ = 0,6, ε = 0")])
def test_lernratentabelle(reihe, name):
    zellen = [name] + [ev.ab_text(ev.ab_mittel(reihe, s)) for s in ("tabelle", "bis2", "bis4")] + [jt(ev.zaehlung(reihe, s)) for s in ("bis2", "bis4")]
    assert "| " + " | ".join(zellen) + " |" in README


def test_wann_der_vorsprung_kippt():
    """„Je Lager bei den Viererstufen schon bei 0,4, bei den Zweierstufen bei 0,7“: dort liegt die Mehrheit der Lager hinter der Tabelle, darunter nicht."""
    hinten = {(r, s): ev.zaehlung(r, s)[2] for r in ("a02", "a04", "a07") for s in ("bis2", "bis4")}
    assert hinten["a02", "bis4"] < 10 < hinten["a04", "bis4"]
    assert hinten["a02", "bis2"] < 10 and hinten["a04", "bis2"] < 10 < hinten["a07", "bis2"]
    assert ev.ab_mittel("a10", "bis2") > ev.ab_mittel("a10", "tabelle")


def test_abgestimmte_tabelle():
    assert ev.ab_mittel("a10_l06_e0", "tabelle") == ev.ab_mittel("haupt", "bis2") == 1500
    assert ev.ab_mittel("a10_l06_e0", "bis2") == 1000


def test_zweierstufen_in_allen_lagern_frueher():
    assert ev.zaehlung("haupt", "bis2") == (20, 0, 0)


def test_ohne_zufallszuege_kommt_nur_der_zug_an():
    assert ev.unter_95("e0", "zug", 60000) == 0 and ev.ab_mittel("e0", "zug") == 27500


def test_zufaellig_zugeteilt():
    assert ev.ab_mittel("zufallsgruppen", "bis2") == 12500 and ev.ab_mittel("haupt", "bis2") == 1500
    assert ev.zaehlung("zufallsgruppen", "bis2", gegen="bis2", gegen_reihe="haupt") == (0, 0, 20)


def test_grosses_lager():
    assert [ev.ab_mittel("gross12", s) for s in ("tabelle", "bis2", "bis4", "zug")] == [15000, 5000, 5500, None]


def test_zufallsfahrten():
    for wert in (ev.bei("zufallsfahrt", "tabelle", 20000), ev.bei("zufallsfahrt", "bis2", 20000),
                 ev.bei("qlernen_zufall", "tabelle", 20000), ev.bei("qlernen_zufall", "bis2", 20000)):
        assert ev.prozent(wert) in README


def test_verlustfreie_regeln_legen_nichts_zusammen():
    z = ev.messreihen()["planung_zeilen"]
    assert len(z) == 40 and np.array_equal(z[:, 1], z[:, 0]) and np.array_equal(z[:, 2], z[:, 0])


def test_beste_fahrweise_passt_in_jede_stufe():
    """„obwohl die beste Fahrweise in seine wenigen Zeilen passt“: je Zeile ist ein gemeinsamer bester Zug vorhanden."""
    for seed in range(520, 540):
        L = K.Lager(seed)
        g = K.gruppen(L, "zug")
        for gruppe in np.unique(g[~L.ende]):
            assert L.optimal[g == gruppe].all(axis=0).any()


def test_ohne_zufallszuege_bleiben_die_zweierstufen_vorn():
    """Die Umkehr hängt an großer Lernrate UND Zufallszügen: nur ε geändert, Lernrate 1,0."""
    assert ev.zaehlung("a10", "bis2")[2] > 10 and ev.ab_mittel("a10", "bis2") > ev.ab_mittel("a10", "tabelle")
    assert ev.zaehlung("a10_e0", "bis2") == (16, 2, 2)
    assert (ev.ab_mittel("a10_e0", "bis2"), ev.ab_mittel("a10_e0", "tabelle")) == (1000, 2000)


def test_nur_der_zug_im_grossen_lager_in_drei_von_zehn():
    assert ev.unter_95("gross12", "zug", 60000) == 7
