"""Konstanten: Regler, Namen, Farben und Presets."""

import zzl_kern as K

STUFEN = K.STUFEN
STUFEN_REGLER = {
    "tabelle": "jede Zelle für sich", "bis1": "genau", "bis2": "Zweierstufen", "bis4": "Viererstufen", "bis8": "Achterstufen", "zug": "gar nicht",
}
STUFEN_NAMEN = {
    "tabelle": "Tabelle (jede Zelle für sich)", "bis1": "Abstand genau", "bis2": "Zweierstufen", "bis4": "Viererstufen",
    "bis8": "Achterstufen", "zug": "nur der Zug",
}
DEFAULT_STUFE = "bis2"

LAGER_MIN, LAGER_MAX = 1, 20
LAGER_SEED0 = 519                      # Lager n der App hat den Zufalls-Seed 519 + n
DEFAULT_LAGER = 18
LAEUFE = 40

PRESETS = {
    "Typisches Lager": {"stufe": "bis2", "lager": 18},
    "Nur der Zug: kommt spät": {"stufe": "zug", "lager": 1},
    "Nur der Zug: drei von vier Fahrten": {"stufe": "zug", "lager": 8},
}
PRESET_HELP = {
    "Typisches Lager": "Zweierstufen in dem Lager, das dem mittleren Verlauf aller Stufen am nächsten kommt.",
    "Nur der Zug: kommt spät": "Ohne den Abstand: eines der Lager, in denen diese Stufe am Ende rund 100 % erreicht. 95 % kommen trotzdem viel später als mit der Tabelle.",
    "Nur der Zug: drei von vier Fahrten": "Ohne den Abstand: das Lager, in dem diese Stufe am Ende am schlechtesten dasteht.",
}

# Farbe je bestem Zug (Norden, Osten, Süden, Westen), hell genug für dunkle Schrift
FARBEN_ZUG = ("#cfe3f5", "#fde2c4", "#d8efd3", "#ecd9f0")
FARBE_REGAL = "#8d939b"
FARBE_SCHRIFT = "#1f2933"
FARBE_GRENZE = "#1f2933"
FARBE_STUFE = "#2F6B65"
FARBE_TABELLE = "#9aa0a6"
FARBEN_STUFEN = {"tabelle": "#9aa0a6", "bis1": "#6b4c9a", "bis2": "#2F6B65", "bis4": "#4c78a8", "bis8": "#d9822b", "zug": "#c0392b"}
