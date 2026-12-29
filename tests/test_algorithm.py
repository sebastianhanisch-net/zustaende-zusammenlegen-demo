"""Die Rechnungen von Hand (App: „Rechnen von Hand“) und die Eigenschaften der Stufen und des Lerners."""

import numpy as np
import pytest

import zzl_kern as K
from conftest import gang

OST = 1
SEEDS = (520, 527, 537)


def test_erster_schritt_ins_ziel_gibt_minus_6_2(gang2):
    """Von der Zelle links neben dem Ziel, alle vier Werte -10: nach Osten wird -10 + 0,2 * (9 - (-10)) = -6,2."""
    Q = K.lernen(gang2, np.arange(2), laeufe=40, punkte=(1,), alpha=0.2, lam=0.8, eps=0.02, start_wert=-10.0)[1]
    start = gang2.w.start
    osten = Q[:, start, OST] != -10.0
    assert osten.any() and not osten.all()
    assert np.allclose(Q[osten, start, OST], -10 + 0.2 * (9 - (-10)))


def test_spur_wirkt_auf_die_zelle_davor(gang3):
    """Gang mit zwei Zellen vor dem Ziel: Wer beide Male nach Osten fährt, senkt die erste Zelle auf -10,18 und gibt ihr dann 0,99 * 0,8 der Änderung: -7,17."""
    Q = K.lernen(gang3, np.arange(3), laeufe=400, punkte=(2,), alpha=0.2, lam=0.8, eps=0.0, start_wert=-10.0)[2]
    erste = -10 + 0.2 * (-1 + 0.99 * -10 - -10)
    assert erste == pytest.approx(-10.18)
    erwartet = erste + 0.2 * (9 - (-10)) * 0.99 * 0.8
    assert erwartet == pytest.approx(-7.17, abs=0.005)
    treffer = np.isclose(Q[:, 1, OST], -6.2)          # Läufe, deren zweiter Schritt von der Mitte ins Ziel ging
    erst_ost = treffer & np.isclose(Q[:, 0, OST], erwartet)
    assert erst_ost.any()
    assert (np.abs(Q[erst_ost][:, 0, [0, 2, 3]] + 10) < 1e-12).all()


def test_wert_auf_dem_kuerzesten_weg():
    """Ohne Rutschen: 1 Schritt vor dem Ziel 9, 10 Schritte davor -0,43."""
    L = gang(11)
    assert L.V[9] == pytest.approx(9.0)
    hand = -sum(0.99 ** t for t in range(9)) + 0.99 ** 9 * 9
    assert L.V[0] == pytest.approx(hand) and round(float(L.V[0]), 2) == -0.43


def test_gruppen_auf_einem_gang():
    """Gang mit 5 Zellen vor dem Ziel, überall Osten, Abstände 5, 4, 3, 2, 1."""
    L = gang(6)
    assert list(L.w.entfernung) == [5, 4, 3, 2, 1, 0]
    assert list(K.gruppen(L, "tabelle")) == [0, 1, 2, 3, 4, 5]
    assert list(K.gruppen(L, "bis1")) == [0, 1, 2, 3, 4, 5]
    assert list(K.gruppen(L, "bis2")) == [0, 1, 1, 2, 2, 3]       # Abstand 5 | 4 und 3 | 2 und 1 | Ziel
    assert list(K.gruppen(L, "bis4")) == [0, 1, 1, 1, 1, 2]
    assert list(K.gruppen(L, "zug")) == [0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize("seed", SEEDS)
def test_stufen_sind_geschachtelt_und_nur_gleicher_zug_teilt_sich_eine_zeile(seed):
    L = K.Lager(seed)
    g = {s: K.gruppen(L, s) for s in K.STUFEN}
    for fein, grob in zip(K.STUFEN, K.STUFEN[1:]):
        for gruppe in np.unique(g[fein]):
            assert len(np.unique(g[grob][g[fein] == gruppe])) == 1, (fein, grob)
        assert g[grob].max() <= g[fein].max()
    zug = K.bester_zug(L)
    assert L.optimal[np.arange(L.S), zug][~L.ende].all()
    for stufe in K.STUFEN[1:]:
        for gruppe in np.unique(g[stufe]):
            zellen = g[stufe] == gruppe
            assert len(np.unique(zug[zellen])) == 1 or L.ende[zellen].all()
            assert not (L.ende[zellen].any() and not L.ende[zellen].all())
    assert list(K.gruppen(L, "bis1000")) == list(g["zug"])


@pytest.mark.parametrize("seed", SEEDS)
def test_zufallsgruppen_haben_dieselben_groessen_und_denselben_zug(seed):
    L = K.Lager(seed)
    g = K.gruppen(L, "bis2")
    z = K.zufallsgruppen(L, g)
    zug = K.bester_zug(L)
    assert sorted(np.bincount(z)) == sorted(np.bincount(g))
    assert (z != g).any()
    for gruppe in np.unique(z):
        zellen = z == gruppe
        assert len(np.unique(zug[zellen])) == 1
        assert not L.ende[zellen].any() or zellen.sum() == 1


def test_lauf_haengt_nicht_an_der_zahl_der_laeufe_und_ein_kurzer_lauf_ist_der_anfang_eines_langen():
    L = K.Lager(520)
    g = K.gruppen(L, "bis2")
    kurz = K.lernen(L, g, 3, (500,), **K.EINSTELLUNG)[500]
    lang = K.lernen(L, g, 8, (500, 1500), **K.EINSTELLUNG)
    assert np.array_equal(kurz, lang[500][:3])


def test_ab_95_zaehlt_nur_dauerhaft():
    punkte = (1, 2, 3, 4)
    assert K.ab_95(punkte, [0.5, 0.96, 0.97, 0.98]) == 2
    assert K.ab_95(punkte, [0.96, 0.5, 0.96, 0.97]) == 3        # erstes Überschreiten zählt nicht, weil danach unter 90 %
    assert K.ab_95(punkte, [0.96, 0.92, 0.91, 0.90]) == 1
    assert K.ab_95(punkte, [0.5, 0.6, 0.7, 0.94]) is None
    assert K.ab_95(punkte, [0.5, 0.95, 0.96, 0.89]) is None


def test_ankunft_auf_dem_gang_von_hand(gang3):
    assert K.ankunft(gang3, np.array([OST, OST, OST]))[0] == 1.0
    assert K.ankunft(gang3, np.array([3, 3, 3]))[0] == 0.0
    L = gang(3, p=0.1)                                           # quer prallt an der Wand ab: in 2 Schritten mit 0,9 * 0,9
    assert K.ankunft(L, np.array([OST, OST, OST]), schritte=2)[0] == pytest.approx(0.81)
