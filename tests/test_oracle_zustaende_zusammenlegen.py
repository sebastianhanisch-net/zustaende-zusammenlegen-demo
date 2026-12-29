"""Unabhängiger Rechenweg: eine schlichte Ein-Lauf-Fassung des Lerners mit denselben Zufallsströmen, eine eigene Wertiteration und eine eigene
Verteilungsrechnung, alle direkt aus der Geometrie des Lagers (ohne die Übergangsmatrix des Kerns)."""

import numpy as np
import pytest

import rw_rng as rng
import zzl_kern as K


def richtungen(a, p):
    """(tatsächliche Richtung, Wahrscheinlichkeit) bei gewähltem Zug a."""
    return [(a, 1 - p), ((a + 1) % 4, p / 2), ((a + 3) % 4, p / 2)]


def schritt(L, s, d):
    s2 = int(L.w.bewegung[s, d])
    return s2, (9.0 if s2 == L.w.ziel else -1.0)


def eigene_werte(L):
    V = [0.0] * L.S
    for _ in range(3000):
        neu = [0.0] * L.S
        for s in range(L.S):
            if s == L.w.ziel:
                continue
            werte = []
            for a in range(4):
                summe = 0.0
                for d, p in richtungen(a, L.p):
                    s2, r = schritt(L, s, d)
                    summe += p * (r + 0.99 * V[s2])
                werte.append(summe)
            neu[s] = max(werte)
        if max(abs(x - y) for x, y in zip(neu, V)) < 1e-12:
            return neu
        V = neu
    return V


def ein_lauf(L, g, lauf, T, alpha, lam, eps, start_wert, zerfall):
    """SARSA(lam) bzw. Q-Lernen für einen Lauf, Schritt für Schritt in reinem Python."""
    s0 = K.SEED + 101 * L.w.seed
    u = lambda strom, t: float(rng.uniform(s0, strom, lauf, t))
    G = int(g.max()) + 1
    Q = [[float(start_wert)] * 4 for _ in range(G)]
    Q[int(g[L.w.ziel])] = [0.0] * 4
    E = {}

    def waehle(s, t):
        if u(rng.STROM_ERKUNDEN, t) < eps:
            return int(rng.ganzzahl(s0, rng.STROM_ZUFALLSAKTION, lauf, t, 4))
        q = Q[int(g[s])]
        beste = [a for a in range(4) if q[a] >= max(q) - K.TOL]
        return max(beste, key=lambda a: u(rng.STROM_TIEBREAK, 4 * t + a))

    s, t_fahrt, a = L.w.start, 0, None
    for t in range(T):
        rate = alpha * zerfall / (zerfall + t) if zerfall else alpha
        if a is None or not lam:
            a = waehle(s, t)
        ur = u(rng.STROM_RUTSCHEN, t)
        d = (a + 1) % 4 if ur < L.p / 2 else ((a + 3) % 4 if ur < L.p else a)
        s2, r = schritt(L, s, d)
        am_ziel = s2 == L.w.ziel
        x, x2 = int(g[s]), int(g[s2])
        t_fahrt += 1
        if lam:
            a2 = waehle(s2, t + 1)
            delta = r + (0.0 if am_ziel else 0.99 * Q[x2][a2]) - Q[x][a]
            for k in [k for k in E if k[0] == x]:
                del E[k]
            E[(x, a)] = 1.0
            for (xx, aa), e in E.items():
                Q[xx][aa] += rate * delta * e
            E = {k: e * 0.99 * lam for k, e in E.items()}
        else:
            ziel = r + (0.0 if am_ziel else 0.99 * max(Q[x2]))
            Q[x][a] += rate * (ziel - Q[x][a])
        if am_ziel or t_fahrt >= 200:
            s, t_fahrt = L.w.start, 0
            if lam:
                E = {}
                a = waehle(s, t + 1)
        else:
            s = s2
            if lam:
                a = a2
    return np.array(Q)


def eigene_ankunft(L, zug_je_zelle, schritte=64):
    d = [0.0] * L.S
    d[L.w.start] = 1.0
    for _ in range(schritte):
        neu = [0.0] * L.S
        for s, masse in enumerate(d):
            if masse == 0.0:
                continue
            if s == L.w.ziel:
                neu[s] += masse
                continue
            for richtung, p in richtungen(int(zug_je_zelle[s]), L.p):
                neu[schritt(L, s, richtung)[0]] += masse * p
        d = neu
    return d[L.w.ziel]


@pytest.mark.parametrize("seed", [520, 537])
def test_werte_und_beste_zuege_gegen_eigene_wertiteration(seed):
    L = K.Lager(seed)
    V = eigene_werte(L)
    assert np.allclose(L.V, V, atol=1e-8)
    zug = K.bester_zug(L)
    for s in range(L.S):
        if s == L.w.ziel:
            continue
        a = int(zug[s])
        wert = sum(p * (schritt(L, s, d)[1] + 0.99 * V[schritt(L, s, d)[0]]) for d, p in richtungen(a, L.p))
        assert wert == pytest.approx(V[s], abs=1e-7)


@pytest.mark.parametrize("stufe,lam", [("tabelle", 0.8), ("bis2", 0.8), ("zug", 0.8), ("bis2", 0.0)])
def test_vektorisierter_lerner_gegen_schlichte_fassung(stufe, lam):
    L = K.Lager(523)
    g = K.gruppen(L, stufe)
    einstellung = dict(alpha=0.2, lam=lam, eps=0.05, start_wert=-10.0, zerfall=500.0)
    T = 700
    Q = K.lernen(L, g, 3, (T,), **einstellung)[T]
    for lauf in range(3):
        assert np.allclose(Q[lauf], ein_lauf(L, g, lauf, T, **einstellung), atol=1e-9)


@pytest.mark.parametrize("seed", [520, 527])
def test_ankunft_gegen_eigene_verteilungsrechnung(seed):
    L = K.Lager(seed)
    g = K.gruppen(L, "bis4")
    Q = K.lernen(L, g, 4, (3000,), **K.EINSTELLUNG)[3000]
    zuege = K.gierig(Q, K.prioritaet(L, int(g.max()) + 1)[None])[:, g]
    assert np.allclose(K.bewerte(L, g, Q), [eigene_ankunft(L, z) for z in zuege], atol=1e-12)
