"""Plotly-Abbildungen: das Lager mit seinen Gruppen und die Lernkurven (alle Achsen fest)."""

import plotly.graph_objects as go

import zzl_constants as C
import zzl_kern as K

NAMEN_ZUG = ("nach Norden", "nach Osten", "nach Süden", "nach Westen")
PFEILE = ("↑", "→", "↓", "←")


def zeilennummern(L, g) -> list:
    """Zeilennummer je Zelle ab 1, in Lesereihenfolge; das Ziel zählt nicht mit (0)."""
    nummer, aus = {}, []
    for s in range(L.S):
        aus.append(0 if L.ende[s] else nummer.setdefault(int(g[s]), len(nummer) + 1))
    return aus


def figur_lager(L, g) -> go.Figure:
    """Jede Zelle: Farbe und Pfeil = bester Zug, Zahl = Zeile der Tabelle; dicke Linie zwischen Nachbarzellen verschiedener Zeilen."""
    w = L.w
    zug = K.bester_zug(L)
    nummern = zeilennummern(L, g)
    index = {z: i for i, z in enumerate(w.zellen)}
    fig = go.Figure()
    for r in range(w.zeilen):
        for c in range(w.spalten):
            s = index.get((r, c))
            farbe = C.FARBE_REGAL if s is None else ("#ffffff" if L.ende[s] else C.FARBEN_ZUG[zug[s]])
            fig.add_shape(type="rect", x0=c - 0.5, x1=c + 0.5, y0=r - 0.5, y1=r + 0.5, fillcolor=farbe, line={"color": "#ffffff", "width": 1}, layer="below")
    for (r, c), s in index.items():
        if L.ende[s]:
            text = "<b>Ziel</b>"
        else:
            pfeil = f"Start {PFEILE[zug[s]]}" if s == w.start else PFEILE[zug[s]]
            text = f"<b>{pfeil}</b><br>{nummern[s]}"
        fig.add_annotation(x=c, y=r, text=text, showarrow=False, font={"size": 12, "color": C.FARBE_SCHRIFT})
        for (dr, dc) in ((0, 1), (1, 0)):
            t = index.get((r + dr, c + dc))
            if t is not None and g[s] != g[t]:
                x = (c + 0.5, c + 0.5) if dc else (c - 0.5, c + 0.5)
                y = (r - 0.5, r + 0.5) if dc else (r + 0.5, r + 0.5)
                fig.add_shape(type="line", x0=x[0], x1=x[1], y0=y[0], y1=y[1], line={"color": C.FARBE_GRENZE, "width": 3})
    hover = [
        "Ziel" if L.ende[s] else f"Zeile {nummern[s]} · bester Zug {NAMEN_ZUG[zug[s]]} · {int(w.entfernung[s])} Schritte bis zum Ziel"
        for s in range(L.S)
    ]
    fig.add_trace(go.Scatter(x=[c for _, c in w.zellen], y=[r for r, _ in w.zellen], mode="markers", marker={"size": 26, "opacity": 0},
                             hovertext=hover, hoverinfo="text", showlegend=False))
    # unsichtbare Eckpunkte: gleicher Maßstab braucht den automatischen Bereich
    fig.add_trace(go.Scatter(x=[-0.5, w.spalten - 0.5], y=[-0.5, w.zeilen - 0.5], mode="markers", marker={"opacity": 0}, hoverinfo="skip", showlegend=False))
    fig.update_xaxes(visible=False, fixedrange=True)
    fig.update_yaxes(visible=False, fixedrange=True, autorange="reversed", scaleanchor="x", scaleratio=1)
    fig.update_layout(height=430, margin={"l": 0, "r": 0, "t": 4, "b": 4}, plot_bgcolor="rgba(0,0,0,0)")
    return fig


def _log_achse(fig, punkte):
    marken = [t for t in (500, 2000, 10000, 60000) if t <= punkte[-1]]
    if punkte[-1] == 20000:
        marken.append(20000)
    fig.update_xaxes(type="log", title_text="Lernschritte", tickvals=marken, ticktext=[f"{t:,}".replace(",", ".") for t in marken], fixedrange=True)
    fig.update_yaxes(title_text="Ankunft (%)", range=[0, 103], fixedrange=True)


def figur_kurven(punkte, kurve_stufe, kurve_tabelle, name_stufe: str) -> go.Figure:
    """Ankunft über die Lernschritte: gewählte Stufe farbig, Tabelle grau (kurve_stufe None: nur die Tabelle)."""
    fig = go.Figure()
    x = list(punkte)
    fig.add_trace(go.Scatter(x=x, y=[100 * v for v in kurve_tabelle], mode="lines", name="Tabelle", line={"color": C.FARBE_TABELLE, "width": 3}))
    if kurve_stufe is not None:
        fig.add_trace(go.Scatter(x=x, y=[100 * v for v in kurve_stufe], mode="lines", name=name_stufe, line={"color": C.FARBE_STUFE, "width": 3}))
    fig.add_hline(y=95, line={"dash": "dot", "width": 1, "color": C.FARBE_TABELLE}, annotation_text="95 %", annotation_position="bottom right")
    _log_achse(fig, punkte)
    fig.update_layout(height=430, margin={"l": 0, "r": 30, "t": 4, "b": 4}, legend={"orientation": "h", "y": 1.08, "x": 0})
    return fig


def figur_alle(punkte, kurven: dict) -> go.Figure:
    """Mittlere Kurve jeder Stufe über alle Lager."""
    fig = go.Figure()
    for stufe, kurve in kurven.items():
        fig.add_trace(go.Scatter(x=list(punkte), y=[100 * v for v in kurve], mode="lines", name=C.STUFEN_NAMEN[stufe],
                                 line={"color": C.FARBEN_STUFEN[stufe], "width": 2}))
    _log_achse(fig, punkte)
    fig.update_layout(height=420, margin={"l": 0, "r": 30, "t": 4, "b": 4}, legend={"orientation": "h", "y": -0.25, "x": 0})
    return fig
