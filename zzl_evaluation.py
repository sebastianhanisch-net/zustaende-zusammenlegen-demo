"""Vorgerechnete Messreihen lesen, zählen und in Sätze fassen (alle Verdikte sind reine Funktionen)."""

from functools import lru_cache
from pathlib import Path

import numpy as np

import zzl_constants as C
import zzl_kern as K

DATEN = Path(__file__).resolve().parent / "zzl_daten.npz"
KURZ = tuple(p for p in K.PUNKTE if p <= 20000)      # Messreihen mit 20.000 Schritten
NIE = float("inf")


@lru_cache(maxsize=1)
def messreihen() -> dict:
    with np.load(DATEN) as d:
        return {k: d[k] for k in d.files}


def kurven(reihe: str, stufe: str) -> np.ndarray:
    """(Lager, Messpunkte): Ankunft, Mittel über die Läufe."""
    return messreihen()[f"{reihe}__{stufe}"]


def punkte(reihe: str, stufe: str = "tabelle") -> tuple:
    n = kurven(reihe, stufe).shape[1]
    return K.PUNKTE[:n]


def ab_je_lager(reihe: str, stufe: str) -> list:
    """Je Lager: erster Messpunkt mit 95 %, danach nie unter 90 %; None: nicht erreicht."""
    p = punkte(reihe, stufe)
    return [K.ab_95(p, k) for k in kurven(reihe, stufe)]


def ab_mittel(reihe: str, stufe: str) -> int | None:
    """Dasselbe auf der über die Lager gemittelten Kurve."""
    return K.ab_95(punkte(reihe, stufe), kurven(reihe, stufe).mean(axis=0))


def bei(reihe: str, stufe: str, schritte: int) -> float:
    """Mittlere Ankunft über die Lager nach `schritte` Lernschritten."""
    return float(kurven(reihe, stufe)[:, punkte(reihe, stufe).index(schritte)].mean())


def zaehlung(reihe: str, stufe: str, gegen: str = "tabelle", gegen_reihe: str | None = None) -> tuple:
    """(früher, gleich, später): je Lager, wann `stufe` 95 % erreicht, gegen `gegen`. Nicht erreicht zählt als unendlich spät."""
    a = [NIE if x is None else x for x in ab_je_lager(reihe, stufe)]
    b = [NIE if x is None else x for x in ab_je_lager(gegen_reihe or reihe, gegen)]
    frueher = sum(x < y for x, y in zip(a, b))
    gleich = sum(x == y for x, y in zip(a, b))
    return frueher, gleich, len(a) - frueher - gleich


def unter_95(reihe: str, stufe: str, schritte: int) -> int:
    """Zahl der Lager, die nach `schritte` Lernschritten unter 95 % liegen."""
    return int((kurven(reihe, stufe)[:, punkte(reihe, stufe).index(schritte)] < 0.95).sum())


def preset_lager() -> dict:
    """Die Lager der Presets nach fester Regel (App-Nummern 1 bis 20)."""
    zeitpunkte = [K.PUNKTE.index(t) for t in (2000, 4000, 20000, 60000)]
    werte = np.array([kurven("haupt", s)[:, zeitpunkte] for s in C.STUFEN])             # (Stufen, Lager, Zeitpunkte)
    abstand = np.abs(werte - np.median(werte, axis=1, keepdims=True)).sum(axis=(0, 2))
    ende = np.round(kurven("haupt", "zug")[:, K.PUNKTE.index(60000)], 2)                # ganze Prozent
    return {
        "Typisches Lager": int(np.argmin(abstand)) + 1,
        "Nur der Zug: kommt spät": int(np.argmax(ende)) + 1,
        "Nur der Zug: drei von vier Fahrten": int(np.argmin(ende)) + 1,
    }


# --- Zahlen schreiben ----------------------------------------------------------------------------------------------------------------------

def tausender(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def prozent(x: float, stellen: int = 1) -> str:
    return f"{100 * x:.{stellen}f}".replace(".", ",") + " %"


def ab_text(wert) -> str:
    return "nicht erreicht" if wert is None else tausender(wert)


# --- Verdikte ------------------------------------------------------------------------------------------------------------------------------

def verdict_fall(stufe: str, ab_stufe, ab_tabelle, ende: float) -> tuple:
    """Ein Satz zum gezeigten Lager: (Art, Text)."""
    if stufe == "tabelle":
        if ab_tabelle is None:
            return "info", f"Die Tabelle erreicht oder hält in diesem Lager 95 % nicht; am Ende kommen {prozent(ende)} der Fahrten an."
        return "info", f"Die Tabelle erreicht in diesem Lager nach {tausender(ab_tabelle)} Lernschritten 95 % und fällt danach nie unter 90 %. Damit vergleichen sich die anderen Stufen."
    name = C.STUFEN_NAMEN[stufe]
    anfang = f"In diesem Lager mit „{name}“:"
    if ab_stufe is None:
        rest = "die Tabelle erreicht es auch nicht" if ab_tabelle is None else f"die Tabelle schafft das nach {tausender(ab_tabelle)} Lernschritten"
        return "warning", f"{anfang} 95 % werden nicht erreicht oder nicht gehalten; am Ende kommen {prozent(ende)} der Fahrten an, {rest}."
    if ab_tabelle is None:
        return "success", f"{anfang} 95 % nach {tausender(ab_stufe)} Lernschritten; die Tabelle erreicht oder hält das nicht."
    if ab_stufe < ab_tabelle:
        return "success", f"{anfang} 95 % schon nach {tausender(ab_stufe)} Lernschritten, mit der Tabelle erst nach {tausender(ab_tabelle)}."
    if ab_stufe == ab_tabelle:
        return "info", f"{anfang} 95 % nach {tausender(ab_stufe)} Lernschritten, genauso früh wie mit der Tabelle."
    return "warning", f"{anfang} 95 % erst nach {tausender(ab_stufe)} Lernschritten, mit der Tabelle schon nach {tausender(ab_tabelle)}."


def text_alle(stufe: str, zahlen: tuple, nicht: int, n: int = 20) -> str:
    """Zählung über alle Lager zur gewählten Stufe; `nicht` = Lager, die 95 % nicht dauerhaft erreichen."""
    if stufe == "tabelle":
        if nicht:
            return f"**Über alle {n} Lager:** Die Tabelle erreicht und hält 95 % in {n - nicht} Lagern, in {nicht} nicht."
        return f"**Über alle {n} Lager:** Die Tabelle erreicht in jedem Lager 95 % und fällt danach nie unter 90 %."
    frueher, gleich, spaeter = zahlen
    text = f"**Über alle {n} Lager** (ab wann 95 %, danach nie unter 90 %, gegen die Tabelle): in **{frueher}** früher, in **{gleich}** gleich, in **{spaeter}** später."
    if nicht:
        text += f" In {nicht} Lagern werden 95 % nicht erreicht oder nicht gehalten."
    return text
