"""Lager, Stufen des Zusammenlegens, Lerner und Bewertung.

Die Welt stammt aus `rw_welt.py` (wortgleiche Kopie aus dem Messkern der Reihe): Lagerroboter im Labyrinth, Schritt -1, Ziel +10, gamma = 0,99, Rutschen quer.
Die Gruppen werden aus dem exakt gelösten Lager gebildet (wer die Demo baut, kennt die Lösung); der Lerner sieht nur die Gruppennummer.
"""

import numpy as np

import rw_rng as rng
import rw_welt as welt_mod

GAMMA = 0.99
TOL = 1e-9
FAHRT_MAX = 200                              # eine Fahrt endet spätestens nach so vielen Schritten
SEED = 991                                   # Grund-Zufalls-Seed des Lerners
SCHRITTE_BEWERTUNG = 64                      # Ankunft = in höchstens so vielen Schritten am Ziel
ANTEIL_REGALE = 0.22

STUFEN = ("tabelle", "bis1", "bis2", "bis4", "bis8", "zug")
# Einstellung des Lerners in der Demo: SARSA(0,8), ersetzende Spuren, 2 % Zufall beim Fahren, Startwert -10, Lernrate 0,2 * 10000 / (10000 + t)
EINSTELLUNG = {"lam": 0.8, "alpha": 0.2, "zerfall": 10000.0, "eps": 0.02, "start_wert": -10.0}
PUNKTE = tuple(range(500, 10001, 500)) + tuple(range(12500, 60001, 2500))


class Lager:
    """Ein Lager samt exakter Lösung (Wertiteration)."""

    def __init__(self, seed: int, p: float = 0.1, groesse: int = 8, welt=None):
        """`welt`: fertige Welt statt der gezogenen (für Handrechnungen in den Tests)."""
        w = welt_mod.neue_welt(groesse, seed=seed, p=p, anteil=ANTEIL_REGALE) if welt is None else welt
        belohnung = welt_mod.Belohnung(schritt=-1.0, ziel=10.0, gamma=GAMMA)
        self.w, self.S, self.p, self.seed, self.groesse = w, w.n, w.p, seed, groesse
        self.Rsd = belohnung.tabelle(w)          # (S, 4) je tatsächlicher Richtung
        self.R = belohnung.erwartet(w)           # (S, 4) je gewählter Richtung
        self.P = w.P                             # (S, 4, S)
        self.ende = w.endzustand
        V = np.zeros(self.S)
        while True:
            Q = self.R + GAMMA * self.P @ V
            Q[self.ende] = 0.0
            neu = Q.max(axis=1)
            if np.abs(neu - V).max() < 1e-12:
                break
            V = neu
        self.Q, self.V = Q, neu
        self.optimal = Q >= Q.max(axis=1, keepdims=True) - 1e-8


def bester_zug(L: Lager, gleichstand: str = "zufall") -> np.ndarray:
    """Je Zelle EIN bester Zug. Unter gleich guten Zügen: 'zufall' feste Zufallspriorität je Lager (Standard), 'min'/'max' kleinster/größter Index,
    'gross' der Zug, der in den meisten Zellen optimal ist (möglichst wenige Gruppen)."""
    opt = L.optimal & ~L.ende[:, None]
    if gleichstand == "min":
        prio = -np.arange(4)[None, :] * np.ones((L.S, 1))
    elif gleichstand == "max":
        prio = np.arange(4)[None, :] * np.ones((L.S, 1))
    elif gleichstand == "gross":
        prio = opt.sum(axis=0)[None, :] * np.ones((L.S, 1))
    else:
        prio = rng.uniform(0, rng.STROM_PRIORITAET, L.w.seed, np.arange(L.S * 4)).reshape(L.S, 4)
    return np.where(opt, prio, -np.inf).argmax(axis=1)


def _nummern(schluessel) -> np.ndarray:
    """Gruppennummern in der Reihenfolge des ersten Auftretens."""
    ids, aus = {}, np.empty(len(schluessel), dtype=np.int64)
    for i, k in enumerate(schluessel):
        aus[i] = ids.setdefault(k, len(ids))
    return aus


def stufenbreite(stufe: str) -> int:
    """Breite der Abstandsstufe von 'bis<k>'."""
    return int(stufe[3:])


def gruppen(L: Lager, stufe: str, gleichstand: str = "zufall") -> np.ndarray:
    """Gruppennummer je Zelle. 'tabelle': jede Zelle für sich. 'bis<k>': gleicher bester Zug und Abstand zum Ziel (kürzester Weg in Schritten, d) in
    derselben Stufe floor((d - 1) / k). 'zug': nur gleicher bester Zug. Das Ziel bildet immer eine eigene Gruppe."""
    if stufe == "tabelle":
        return np.arange(L.S)
    zug = bester_zug(L, gleichstand)
    if stufe == "zug":
        return _nummern([(bool(L.ende[s]), int(zug[s])) for s in range(L.S)])
    if stufe.startswith("bis"):
        k = stufenbreite(stufe)
        return _nummern([(bool(L.ende[s]), int(zug[s]), 0 if L.ende[s] else int((L.w.entfernung[s] - 1) // k)) for s in range(L.S)])
    raise ValueError(stufe)


def zufallsgruppen(L: Lager, g: np.ndarray, gleichstand: str = "zufall") -> np.ndarray:
    """Gegenstück zu `g`: je Zug dieselben Gruppengrößen, die Zellen mit diesem besten Zug aber zufällig auf die Gruppen verteilt.
    Gleicher Zug bleibt also richtig, der ähnliche Abstand geht verloren. Das Ziel bleibt für sich."""
    zug = bester_zug(L, gleichstand)
    schluessel = rng.uniform(SEED, rng.STROM_DATEN, L.w.seed + 7919, np.arange(L.S))
    neu = g.copy()
    for a in range(4):
        zellen = np.flatnonzero((zug == a) & ~L.ende)
        gemischt = zellen[np.argsort(schluessel[zellen], kind="stable")]
        neu[gemischt] = g[zellen]
    return neu


def lernen(L: Lager, g: np.ndarray, laeufe: int, punkte=PUNKTE, *, alpha: float, lam: float, eps: float, start_wert: float,
           zerfall: float = 0.0, zufallsstart: bool = False, seed: int = SEED) -> dict:
    """SARSA(lam) mit ersetzenden Spuren (lam = 0: einstufiges Q-Lernen) auf den Gruppennummern. Alle Läufe laufen gleichzeitig.

    Lernrate: alpha, mit `zerfall` > 0: alpha * zerfall / (zerfall + t). eps: Anteil zufälliger Züge (1 = reines Zufallsverhalten).
    zufallsstart: jede Fahrt beginnt in einer zufälligen Zelle statt am Start. Liefert {Schritt: Q (laeufe, Gruppen, 4)}."""
    R = laeufe
    G = int(g.max()) + 1
    T = max(punkte)
    lauf = np.arange(R, dtype=np.uint64)[:, None]
    zz = np.arange(T + 1, dtype=np.uint64)[None, :]      # einer mehr als Schritte: der letzte Schritt schaut schon auf den nächsten Zug
    s0 = seed + 101 * L.w.seed
    u_eps = rng.uniform(s0, rng.STROM_ERKUNDEN, lauf, zz)
    a_zufall = rng.ganzzahl(s0, rng.STROM_ZUFALLSAKTION, lauf, zz, 4)
    u_rutsch = rng.uniform(s0, rng.STROM_RUTSCHEN, lauf, zz)
    u_tie = rng.uniform(s0, rng.STROM_TIEBREAK, lauf[..., None], zz[..., None] * np.uint64(4) + np.arange(4, dtype=np.uint64))
    u_start = rng.uniform(s0, rng.STROM_DATEN, lauf, zz)
    frei = np.flatnonzero(~L.ende)
    Q = np.full((R, G, 4), float(start_wert))
    Q[:, np.unique(g[L.ende])] = 0.0
    E = np.zeros_like(Q) if lam else None
    ar = np.arange(R)
    s = np.full(R, L.w.start)
    if zufallsstart:
        s = frei[(u_start[:, 0] * len(frei)).astype(int)]
    t_fahrt = np.zeros(R, dtype=np.int64)
    a = None
    aus, punktmenge = {}, set(punkte)

    def waehle(zelle, t):
        q = Q[ar, g[zelle]]
        gierig_ = np.where(q >= q.max(axis=1, keepdims=True) - TOL, u_tie[:, t], -1.0).argmax(axis=1)
        return np.where(u_eps[:, t] < eps, a_zufall[:, t], gierig_)

    for t in range(T):
        rate = alpha * zerfall / (zerfall + t) if zerfall else alpha
        if a is None or not lam:
            a = waehle(s, t)
        richtung = welt_mod.rutsch_richtung(a, u_rutsch[:, t], L.p)
        s2 = L.w.bewegung[s, richtung]
        r = L.Rsd[s, richtung]
        am_ziel = L.ende[s2]
        x, x2 = g[s], g[s2]
        t_fahrt += 1
        if lam:
            a2 = waehle(s2, t + 1)
            delta = r + np.where(am_ziel, 0.0, GAMMA * Q[ar, x2, a2]) - Q[ar, x, a]
            E[ar, x] = 0.0
            E[ar, x, a] = 1.0
            Q += rate * delta[:, None, None] * E
            E *= GAMMA * lam
        else:
            ziel = r + np.where(am_ziel, 0.0, GAMMA * Q[ar, x2].max(axis=1))
            Q[ar, x, a] += rate * (ziel - Q[ar, x, a])
        neu = am_ziel | (t_fahrt >= FAHRT_MAX)
        naechster_start = frei[(u_start[:, t] * len(frei)).astype(int)] if zufallsstart else L.w.start
        s = np.where(neu, naechster_start, s2)
        t_fahrt = np.where(neu, 0, t_fahrt)
        if lam:
            E[neu] = 0.0
            a = np.where(neu, waehle(s, t + 1), a2)
        if t + 1 in punktmenge:
            aus[t + 1] = Q.copy()
    return aus


def prioritaet(L: Lager, G: int) -> np.ndarray:
    """Feste Rangfolge (Gruppe, Zug), nach der die gierige Fahrweise unter gleich bewerteten Zügen wählt."""
    return rng.uniform(7, rng.STROM_PRIORITAET, L.w.seed, np.arange(G * 4)).reshape(G, 4)


def gierig(Q: np.ndarray, prio: np.ndarray) -> np.ndarray:
    """Bester Zug je Gruppe (letzte Achse: die vier Züge)."""
    best = Q >= Q.max(axis=-1, keepdims=True) - TOL
    return np.where(best, prio, -1.0).argmax(axis=-1)


def ankunft(L: Lager, zuege: np.ndarray, schritte: int = SCHRITTE_BEWERTUNG) -> np.ndarray:
    """Exakte Wahrscheinlichkeit je Fahrweise, vom Start aus in höchstens `schritte` Schritten anzukommen. zuege: (Läufe, Zellen)."""
    zuege = np.atleast_2d(zuege)
    Pp = L.P[np.arange(L.S)[None, :], zuege]                 # (Läufe, S, S)
    d = np.zeros((len(zuege), 1, L.S))
    d[:, 0, L.w.start] = 1.0
    for _ in range(schritte):
        d = d @ Pp
    return np.minimum(1.0, d[:, 0, L.w.ziel])


def bewerte(L: Lager, g: np.ndarray, Q_laeufe: np.ndarray) -> np.ndarray:
    """Ankunft der gierigen Fahrweise je Lauf aus Q (Läufe, Gruppen, 4)."""
    prio = prioritaet(L, int(g.max()) + 1)
    return ankunft(L, gierig(Q_laeufe, prio[None])[:, g])


def planen(L: Lager, g: np.ndarray) -> np.ndarray:
    """Zusammengefasstes Lager (Mittel je Gruppe, alle Zellen gleich gewichtet) exakt lösen; liefert Q (Gruppen, 4)."""
    G = int(g.max()) + 1
    M = np.zeros((L.S, G))
    M[np.arange(L.S), g] = 1.0
    W = M.T / M.sum(axis=0)[:, None]
    R = W @ L.R
    P = np.einsum("gs,sat->gat", W, L.P) @ M
    ende = (W @ L.ende.astype(float)) > 0.5
    V = np.zeros(G)
    for _ in range(20000):
        Q = R + GAMMA * P @ V
        Q[ende] = 0.0
        neu = Q.max(axis=1)
        if np.abs(neu - V).max() < 1e-11:
            break
        V = neu
    return Q


def gleiche_folgen(L: Lager, stellen: int = 7) -> np.ndarray:
    """Gröbste Zerlegung mit gleicher Belohnung und gleichen Übergängen in die Gruppen (Bisimulation, „gleiche Folgen“)."""
    g = _nummern([(bool(L.ende[s]), tuple(np.round(L.R[s], stellen))) for s in range(L.S)])
    while True:
        M = np.zeros((L.S, g.max() + 1))
        M[np.arange(L.S), g] = 1.0
        nach = np.round(L.P @ M, stellen)
        neu = _nummern([(int(g[s]), nach[s].tobytes()) for s in range(L.S)])
        if neu.max() == g.max():
            return neu
        g = neu


def gleiche_werte(L: Lager, stellen: int = 7) -> np.ndarray:
    """Zellen mit gleichen optimalen Werten für alle vier Züge."""
    return _nummern([(bool(L.ende[s]), tuple(np.round(L.Q[s], stellen))) for s in range(L.S)])


def ab_95(punkte, kurve) -> int | None:
    """Erster Messpunkt mit mindestens 95 % Ankunft, nach dem die Kurve nie mehr unter 90 % fällt; None: nicht erreicht."""
    kurve = np.asarray(kurve)
    for j, wert in enumerate(kurve):
        if wert >= 0.95 - 1e-9 and (kurve[j:] >= 0.90 - 1e-9).all():
            return int(punkte[j])
    return None
