"""Rechnet alle Messreihen der Demo neu und schreibt `zzl_daten.npz`.

Aufruf: python zzl_erzeugen.py [--prozesse N] [--cache ORDNER]
Jeder Fall (Messreihe, Stufe, Lager) wird einzeln im Cache abgelegt; ein abgebrochener Lauf setzt dort fort.
Die Messreihen stehen in REIHEN: Name -> Einstellung. Je Fall wird das Mittel der Ankunft über die Läufe je Messpunkt gespeichert.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import zzl_kern as K

HIER = Path(__file__).resolve().parent
ZIEL = HIER / "zzl_daten.npz"

LAGER = tuple(range(520, 540))               # 20 Lager der Demo
LAGER10 = tuple(range(520, 530))
KURZ = tuple(p for p in K.PUNKTE if p <= 20000)
VIER = ("tabelle", "bis2", "bis4", "zug")


def reihe(stufen, lager, laeufe, punkte, p=0.1, groesse=8, zufall=False, **aenderung):
    return {"stufen": stufen, "lager": lager, "laeufe": laeufe, "punkte": punkte, "p": p, "groesse": groesse, "zufall": zufall,
            "einstellung": {**K.EINSTELLUNG, **aenderung}}


REIHEN = {
    "haupt": reihe(K.STUFEN, LAGER, 40, K.PUNKTE),
    # gleiche Gruppengrößen wie die Zweierstufen, Zellen aber zufällig zugeteilt
    "zufallsgruppen": reihe(("bis2",), LAGER, 40, K.PUNKTE, zufall=True),
    # Lernrate (und Abstimmung der Tabelle), 5 Läufe
    "a02": reihe(VIER, LAGER, 5, KURZ),
    "a04": reihe(VIER, LAGER, 5, KURZ, alpha=0.4),
    "a07": reihe(VIER, LAGER, 5, KURZ, alpha=0.7),
    "a10": reihe(VIER, LAGER, 5, KURZ, alpha=1.0),
    "a10_e0": reihe(VIER, LAGER, 5, KURZ, alpha=1.0, eps=0.0),
    "a10_l06": reihe(VIER, LAGER, 5, KURZ, alpha=1.0, lam=0.6),
    "a10_l06_e005": reihe(VIER, LAGER, 5, KURZ, alpha=1.0, lam=0.6, eps=0.005),
    "a10_l06_e0": reihe(VIER, LAGER, 5, KURZ, alpha=1.0, lam=0.6, eps=0.0),
    "e0": reihe(VIER, LAGER, 5, K.PUNKTE, eps=0.0),
    "p0": reihe(VIER, LAGER, 5, K.PUNKTE, p=0.0),
    # je eine Änderung gegenüber der Einstellung der Demo, 10 Lager
    "start0": reihe(("tabelle", "bis2"), LAGER10, 5, KURZ, start_wert=0.0),
    "start10": reihe(("tabelle", "bis2"), LAGER10, 5, KURZ, start_wert=10.0),
    "lam05": reihe(("tabelle", "bis2"), LAGER10, 5, KURZ, lam=0.5),
    "lam095": reihe(("tabelle", "bis2"), LAGER10, 5, KURZ, lam=0.95),
    "eps01": reihe(("tabelle", "bis2"), LAGER10, 5, KURZ, eps=0.1),
    "eps03": reihe(("tabelle", "bis2"), LAGER10, 5, KURZ, eps=0.3),
    # reines Zufallsverhalten
    "zufallsfahrt": reihe(("tabelle", "bis2"), LAGER10, 5, KURZ, eps=1.0),
    "qlernen_zufall": reihe(("tabelle", "bis1", "bis2", "bis4", "zug"), LAGER10, 10, KURZ, p=0.0, lam=0.0, zerfall=0.0, eps=1.0,
                            start_wert=0.0, zufallsstart=True),
    # größeres Lager
    "gross12": reihe(VIER, LAGER10, 5, K.PUNKTE, groesse=12),
}


def faelle():
    for name, r in REIHEN.items():
        for stufe in r["stufen"]:
            for seed in r["lager"]:
                yield name, stufe, seed


def fall(auftrag):
    """Ein Fall: Mittel der Ankunft über die Läufe je Messpunkt."""
    name, stufe, seed, cache = auftrag
    datei = Path(cache) / f"{name}_{stufe}_{seed}.npy"
    if datei.exists():
        return
    r = REIHEN[name]
    np.save(datei, rechne(r, stufe, seed))


def rechne(r, stufe, seed, punkte=None):
    punkte = r["punkte"] if punkte is None else punkte
    L = K.Lager(seed, p=r["p"], groesse=r["groesse"])
    g = K.gruppen(L, stufe)
    if r["zufall"]:
        g = K.zufallsgruppen(L, g)
    verlauf = K.lernen(L, g, r["laeufe"], punkte, **r["einstellung"])
    return np.array([K.bewerte(L, g, verlauf[t]).mean() for t in punkte])


def planung():
    """Volles Wissen: wie viele Zeilen die verlustfreien Regeln lassen und wo das Planen auf „nur der Zug“ ankommt (40 Lager, p = 0,1)."""
    zeilen, ankunft = [], []
    for seed in range(520, 560):
        L = K.Lager(seed)
        zeilen.append([L.S - 1, K.gleiche_folgen(L).max(), K.gleiche_werte(L).max()] + [K.gruppen(L, "zug", r).max() for r in ("zufall", "min", "max", "gross")])
        werte = []
        for regel in ("zufall", "min", "max", "gross"):
            g = K.gruppen(L, "zug", regel)
            zug = K.gierig(K.planen(L, g), K.prioritaet(L, int(g.max()) + 1))
            werte.append(K.ankunft(L, zug[g])[0])
        ankunft.append(werte)
    return np.array(zeilen), np.array(ankunft)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prozesse", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--cache", default=str(HIER / ".erzeugt_cache"))
    args = ap.parse_args()
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    auftraege = [(n, s, seed, str(cache)) for n, s, seed in faelle()]
    with Pool(args.prozesse) as pool:
        for i, _ in enumerate(pool.imap_unordered(fall, auftraege), 1):
            if i % 100 == 0 or i == len(auftraege):
                print(f"{i} von {len(auftraege)} Fällen", flush=True)

    daten = {}
    for name, r in REIHEN.items():
        for stufe in r["stufen"]:
            daten[f"{name}__{stufe}"] = np.array([np.load(cache / f"{name}_{stufe}_{seed}.npy") for seed in r["lager"]])
    daten["planung_zeilen"], daten["planung_ankunft"] = planung()
    np.savez_compressed(ZIEL, **daten)
    print("geschrieben:", ZIEL)


if __name__ == "__main__":
    main()
