"""Wie viel darf man zusammenlegen? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein Lagerroboter lernt mit einer Tabelle (eine Zeile je Zelle, vier Zahlen je Zeile), zum Ziel zu fahren. Welche Zellen dürfen sich eine Zeile teilen?
Die Messreihen sind vorgerechnet (`zzl_daten.npz`, Neuberechnung: `zzl_erzeugen.py`); Lager, Zeilen und Bild entstehen live.

Lauffähig mit: streamlit run app.py
"""

# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")       # ein BLAS-Thread vor dem ersten numpy-Import: gleiche Rundung auf jedem Rechner
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import streamlit as st

import zzl_constants as C
import zzl_evaluation as ev
import zzl_kern as K
from zzl_evaluation import ab_text, prozent, tausender
from zzl_layout import dunkles_design, kopf_css
from zzl_pdf_export import bericht
from zzl_presets import init_session_state_defaults, load_permalink_settings, neues_lager, sidebar_presets, sync_query_params
from zzl_visualization import figur_alle, figur_kurven, figur_lager

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Zustände zusammenlegen – Sebastian Hanisch", layout="wide")


@st.cache_resource(show_spinner=False, max_entries=40)
def _lager(seed):
    return K.Lager(seed)


def tabelle(kopf, zeilen):
    """Markdown-Tabelle; Zahl und Prozentzeichen bleiben in einer Zeile."""
    koerper = ["| " + " | ".join(zelle.replace(" %", "\u00a0%") for zelle in z) + " |" for z in zeilen]
    return "\n".join(["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf)] + koerper)


def jt(werte):
    """(früher, gleich, später) als Text."""
    return " / ".join(str(v) for v in werte)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in zzl_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🗂️ Wie viel darf man zusammenlegen?")
st.markdown(
    """
Ein **Lagerroboter** lernt durch Probieren, zum Ziel zu fahren, und merkt sich für jede Zelle des Lagers eine **Zeile** mit vier Zahlen, eine je Fahrtrichtung.
Legt man passende Zellen zusammen (gleicher bester Zug, Abstand zum Ziel in feinen Stufen), lernt er **mit den kleinen Lernschritten dieser Demo** schneller; legt man zu grob zusammen, langsamer, und bei großen Lernschritten kann sich der Vorteil umkehren.
Die Frage dieser Demo: **Welche Zellen darf er sich in eine Zeile schreiben?**

Weiter unten: **✏️ Rechnen von Hand**, **🔬 Fachteil**, **🚧 Wo die Annahmen enden** und **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktioniert das Zusammenlegen", expanded=True):
    st.markdown(
        """
1. Die vier Zahlen einer Zeile schätzen, wie gut **Norden, Osten, Süden und Westen** dort sind. Der Roboter fährt meist in die Richtung mit der größten Zahl.
2. Jeder Schritt kostet 1 Punkt, das Ziel bringt 10. In einem von zehn Fällen rutscht der Roboter quer. Aus jeder Fahrt passt er die Zahlen ein Stück an.
3. **Zusammenlegen** heißt: Mehrere Zellen benutzen dieselbe Zeile. Was er in einer lernt, gilt sofort für alle.
4. Zusammengelegt wird nur, was **denselben besten Zug** hat und (außer bei „gar nicht“) ungefähr **gleich weit vom Ziel** ist. Wie genau dieser Abstand zählt, stellen Sie links ein.
5. **95 % Ankunft ab** nennt die Zahl der Lernschritte, ab der mindestens 95 von 100 Fahrten das Ziel in 64 Schritten erreichen (und an keinem späteren Messpunkt weniger als 90).
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    stufe = st.select_slider("Wie genau zählt der Abstand?", options=C.STUFEN, key="stufe_wahl", format_func=C.STUFEN_REGLER.get,
                             help="Jede Zelle für sich = die gewöhnliche Tabelle. Zweierstufen = Zellen, die 1 bis 2, 3 bis 4, 5 bis 6, … Schritte vom Ziel sind, "
                                  "zählen als gleich weit. Gar nicht = nur der beste Zug entscheidet.")
    nummer = st.slider("Lager", C.LAGER_MIN, C.LAGER_MAX, key="lager_slider", help="Eines von 20 vorgerechneten Lagern (8 × 8 Zellen).")
    st.button("🎲 Neues Lager", width="stretch", on_click=neues_lager)

sync_query_params({"stufe_wahl": stufe, "lager_slider": int(nummer)})

i = int(nummer) - 1
L = _lager(C.LAGER_SEED0 + int(nummer))
g = K.gruppen(L, stufe)
zeilen = int(g.max())                   # ohne das Ziel
kurve_stufe = ev.kurven("haupt", stufe)[i]
kurve_tab = ev.kurven("haupt", "tabelle")[i]
ab_stufe = ev.ab_je_lager("haupt", stufe)[i]
ab_tab = ev.ab_je_lager("haupt", "tabelle")[i]

st.info(
    "Die Gruppen sind **aus der bekannten Lösung** gebildet. Hier geht es darum, was gutes Zusammenlegen bringt, nicht darum, wie man es findet. "
    "Gezeigt wird Lernrate 0,2; bei großen Lernschritten kann sich der Vorteil umkehren (Fachteil)."
)

st.markdown(f"## 🎯 Lager {int(nummer)}: {C.STUFEN_NAMEN[stufe]}")
m1, m2, m3 = st.columns(3)
m1.metric("Zeilen in der Tabelle", str(zeilen), delta=None if stufe == "tabelle" else f"{zeilen - (L.S - 1)} gegen eine je Zelle", delta_color="off")
delta = None
if stufe != "tabelle" and ab_stufe is not None and ab_tab is not None:
    delta = f"{'+' if ab_stufe > ab_tab else '−' if ab_stufe < ab_tab else '±'}{tausender(abs(ab_stufe - ab_tab))} gegen die Tabelle"
    delta = delta.replace("−", "-")      # Streamlit erkennt das Vorzeichen nur am ASCII-Minus
m2.metric("95 % Ankunft ab (Lernschritte)", ab_text(ab_stufe), delta=delta, delta_color="off" if ab_stufe == ab_tab else "inverse")
m3.metric("Ankunft nach 60.000 Lernschritten", prozent(float(kurve_stufe[-1])))

links, rechts = st.columns(2)
with links:
    st.markdown("**Das Lager und seine Zeilen**")
    st.plotly_chart(figur_lager(L, g), width="stretch", key="bild_lager")
    st.caption("Pfeil und Farbe: bester Zug. Zahl: Zeile der Tabelle (gleiche Zahl = gemeinsame Zeile). Dicke Linien trennen verschiedene Zeilen. Grau: Regal oder vom Start aus nicht erreichbar.")
with rechts:
    st.markdown("**Wie schnell der Roboter ankommt**")
    st.plotly_chart(figur_kurven(K.PUNKTE, None if stufe == "tabelle" else kurve_stufe, kurve_tab, C.STUFEN_NAMEN[stufe]), width="stretch", key="bild_kurven")
    st.caption(f"Anteil der Fahrten, die das Ziel in 64 Schritten erreichen; Mittel über {C.LAEUFE} Lernläufe. Die Achse der Lernschritte ist logarithmisch.")

art, text = ev.verdict_fall(stufe, ab_stufe, ab_tab, float(kurve_stufe[-1]))
getattr(st, art)(text)
nicht = sum(x is None for x in ev.ab_je_lager("haupt", stufe))
st.markdown(ev.text_alle(stufe, ev.zaehlung("haupt", stufe), nicht))

_auswahl = (stufe, int(nummer))
if st.button("📄 PDF erstellen", key="pdf_erstellen"):
    st.session_state["pdf_bytes"] = bericht(
        [("Lager", str(int(nummer))), ("Stufe", C.STUFEN_NAMEN[stufe])],
        [("Zeilen in der Tabelle", str(zeilen)), ("95 % Ankunft ab (Lernschritte)", ab_text(ab_stufe)), ("Ankunft nach 60.000 Lernschritten", prozent(float(kurve_stufe[-1])))],
        [text, ev.text_alle(stufe, ev.zaehlung("haupt", stufe), nicht),
         "Die Gruppen sind aus der bekannten Lösung gebildet. Gezeigt wird Lernrate 0,2; bei großen Lernschritten kann sich der Vorteil umkehren."],
    )
    st.session_state["pdf_fuer"] = _auswahl
if st.session_state.get("pdf_fuer") == _auswahl:
    st.download_button("PDF herunterladen", st.session_state["pdf_bytes"], file_name="zusammenlegen.pdf", mime="application/pdf", key="pdf_laden")

st.markdown("---")

# --- Rechnen von Hand -----------------------------------------------------------------------------------------------------------------------

with st.expander("✏️ Rechnen von Hand"):
    st.markdown(
        """
**Was Zusammenlegen bringt.** Der Roboter erreicht zum ersten Mal das Ziel, von der Zelle links daneben aus. Dort stehe für alle vier Züge noch der Startwert −10.
Der Schritt bringt −1 + 10 = 9 Punkte. Bei Lernrate 0,2 wird aus „nach Osten“:

−10 + 0,2 · (9 − (−10)) = **−6,2**

Damit ist Osten dort jetzt der beste Zug. Mit eigener Zeile je Zelle wirkt das nur auf diese Zelle und, abgeschwächt, auf die gerade davor durchfahrenen.
Kam er von links: Jene Zelle wurde beim Weiterfahren schon ein wenig gesenkt (auf −10,18) und bekommt jetzt zusätzlich 0,99 · 0,8 = 0,792 der Änderung:
−10,18 + 0,2 · 19 · 0,792 = **−7,17**.
Teilt die Zelle ihre Zeile mit anderen, in denen ebenfalls Osten richtig ist, gilt −6,2 sofort auch dort, auch in Zellen, die der Roboter noch nie gesehen hat.

**Was zu grobes Zusammenlegen kostet.** Ohne Rutschen, auf dem kürzesten Weg, ist eine Zelle **1** Schritt vor dem Ziel **9** wert,
eine Zelle **10** Schritte davor **−0,43** (neunmal −1, dann +9, je Schritt mit 0,99 abgezinst). Liegen beide in derselben Zeile, muss eine Zahl für beide stehen.
(Dass daran die Langsamkeit von „gar nicht“ hängt, ist eine Deutung und nicht gemessen.)
        """
    )

# --- Fachteil -------------------------------------------------------------------------------------------------------------------------------

with st.expander("🔬 Fachteil"):
    st.markdown("**Alle Stufen im Mittel über 20 Lager** (40 Läufe je Lager, Ankunft in %)")
    st.plotly_chart(figur_alle(K.PUNKTE, {s: ev.kurven("haupt", s).mean(axis=0) for s in C.STUFEN}), width="stretch", key="bild_alle")
    spalten = (1000, 2000, 4000, 20000, 60000)
    st.markdown(tabelle(
        ["Stufe"] + [tausender(t) for t in spalten] + ["95 % ab", "früher / gleich / später als Tabelle", "Lager unter 95 % am Ende"],
        [[C.STUFEN_NAMEN[s]] + [prozent(ev.bei("haupt", s, t)) for t in spalten]
         + [ab_text(ev.ab_mittel("haupt", s)), "–" if s == "tabelle" else jt(ev.zaehlung("haupt", s)), str(ev.unter_95("haupt", s, 60000))] for s in C.STUFEN],
    ))
    st.caption("„95 % ab“ gilt hier für die gemittelte Kurve, die Zählung für jedes Lager einzeln. Messpunkte alle 500 Schritte bis 10.000, dann alle 2.500.")

    st.markdown("**Die Lernrate** (nur die genannten Größen geändert; 20 Lager, 5 Läufe, 20.000 Lernschritte). Die Schrittzahlen gelten für die gemittelte Kurve, "
                "die Zählungen für jedes Lager einzeln, jeweils „95 %, danach nie unter 90 %“ und gegen die Tabelle mit derselben Einstellung.")
    reihen = [("a02", "Lernrate 0,2 (Demo)"), ("a04", "0,4"), ("a07", "0,7"), ("a10", "1,0"), ("a10_e0", "1,0, ε = 0"), ("a10_l06", "1,0, λ = 0,6"),
              ("a10_l06_e005", "1,0, λ = 0,6, ε = 0,005"), ("a10_l06_e0", "1,0, λ = 0,6, ε = 0")]
    st.markdown(tabelle(
        ["Einstellung", "Tabelle", "Zweierstufen", "Viererstufen", "nur der Zug", "Zweierstufen früher / gleich / später", "Viererstufen früher / gleich / später"],
        [[n] + [ab_text(ev.ab_mittel(r, s)) for s in ("tabelle", "bis2", "bis4", "zug")] + [jt(ev.zaehlung(r, "bis2")), jt(ev.zaehlung(r, "bis4"))] for r, n in reihen],
    ))
    st.markdown(
        f"**Mit 2 % Zufallszügen kippt der Vorsprung bei großen Lernschritten**, je Lager früher als im Mittel: Bei Lernrate 0,4 liegen die Viererstufen in {ev.zaehlung('a04', 'bis4')[2]} von 20 "
        f"Lagern hinter der Tabelle (diese Zählung schwankt mit dem Zufall um einige Lager), bei 0,7 die Zweierstufen in {ev.zaehlung('a07', 'bis2')[2]} von 20. "
        f"**Ohne Zufallszüge bleiben die Zweierstufen auch bei Lernrate 1,0 vorn** ({ev.zaehlung('a10_e0', 'bis2')[0]} Lager früher, {ev.zaehlung('a10_e0', 'bis2')[2]} später). "
        f"Eine Deutung, nicht gemessen: Eine geteilte Zeile wird von jeder einzelnen Erfahrung jeder ihrer Zellen überschrieben. "
        f"**Die Tabelle lässt sich auch anders beschleunigen:** Mit Lernrate 1,0, λ = 0,6 und ohne Zufallszüge erreicht sie 95 % nach {ab_text(ev.ab_mittel('a10_l06_e0', 'tabelle'))} "
        f"Lernschritten, die Zweierstufen der Demo nach {ab_text(ev.ab_mittel('haupt', 'bis2'))} (mit derselben Einstellung wie die Tabelle nach {ab_text(ev.ab_mittel('a10_l06_e0', 'bis2'))}); "
        f"diese Einstellung reagiert aber stark auf ε."
    )

    st.markdown("**Ohne Rutschen oder ohne Zufallszüge** (zwei getrennte Reihen; 5 Läufe, 60.000 Lernschritte)")
    st.markdown(tabelle(
        ["Messreihe", "Stufe", "95 % ab", "früher / gleich / später als Tabelle", "Lager unter 95 % am Ende"],
        [[n, C.STUFEN_NAMEN[s], ab_text(ev.ab_mittel(r, s)), "–" if s == "tabelle" else jt(ev.zaehlung(r, s)), str(ev.unter_95(r, s, 60000))]
         for r, n in (("p0", "ohne Rutschen"), ("e0", "ohne Zufallszüge (ε = 0)")) for s in ("tabelle", "bis2", "bis4", "zug")],
    ))

    st.markdown("**Je eine Änderung gegenüber der Demo** (10 Lager, 5 Läufe)")
    st.markdown(tabelle(
        ["Änderung", "Tabelle nach 2.000", "Zweierstufen nach 2.000", "Zweierstufen früher / gleich / später"],
        [[n, prozent(ev.bei(r, "tabelle", 2000)), prozent(ev.bei(r, "bis2", 2000)), jt(ev.zaehlung(r, "bis2"))]
         for r, n in (("start0", "Startwert 0"), ("start10", "Startwert +10"), ("lam05", "λ = 0,5"), ("lam095", "λ = 0,95"), ("eps01", "ε = 0,1"), ("eps03", "ε = 0,3"))],
    ))

    st.markdown("**Aus reinen Zufallsfahrten** (20.000 Lernschritte, 10 Lager; Ankunft der gelernten Fahrweise)")
    st.markdown(tabelle(
        ["Verfahren", "Tabelle", "genau", "Zweierstufen", "Viererstufen", "nur der Zug"],
        [["SARSA wie in der Demo, mit Rutschen", prozent(ev.bei("zufallsfahrt", "tabelle", 20000)), "–", prozent(ev.bei("zufallsfahrt", "bis2", 20000)), "–", "–"],
         ["einstufiges Q-Lernen, Lernrate 0,2 fest, Startwert 0, zufälliger Startplatz, ohne Rutschen"]
         + [prozent(ev.bei("qlernen_zufall", s, 20000)) for s in ("tabelle", "bis1", "bis2", "bis4", "zug")]],
    ))

    d = ev.messreihen()
    z, a = d["planung_zeilen"], d["planung_ankunft"]
    ohne_gewinn = int(((z[:, 1] == z[:, 0]) & (z[:, 2] == z[:, 0])).sum())
    an, nicht_an = (a > 0.95).sum(axis=0), (a < 0.05).sum(axis=0)
    st.markdown(
        f"**Mit vollem Wissen über das Lager** (40 Lager, Rutschen 0,1): Die verlustfreien Regeln „gleiche Folgen“ (Bisimulation) und „gleiche Werte“ legen in {ohne_gewinn} von 40 Lagern "
        f"gar nichts zusammen. Plant man auf den Gruppen „nur der Zug“ (alle Zellen einer Gruppe gleich gewichtet), kommt die Fahrweise je nach Wahl unter gleich guten Zügen "
        f"in {an.min()} bis {an.max()} der 40 Lager fast immer an (über 95 %) und in {nicht_an.min()} bis {nicht_an.max()} fast nie (unter 5 %)."
    )

    st.markdown("**Zellen zufällig zugeteilt:** gleich viele Zeilen und gleiche Gruppengrößen wie die Zweierstufen, gleicher bester Zug, aber ohne den ähnlichen Abstand (20 Lager, 40 Läufe)")
    st.markdown(tabelle(
        ["Gruppen", "95 % ab", "Ankunft nach 2.000", "Lager unter 95 % am Ende"],
        [["Zweierstufen", ab_text(ev.ab_mittel("haupt", "bis2")), prozent(ev.bei("haupt", "bis2", 2000)), str(ev.unter_95("haupt", "bis2", 60000))],
         ["zufällig zugeteilt", ab_text(ev.ab_mittel("zufallsgruppen", "bis2")), prozent(ev.bei("zufallsgruppen", "bis2", 2000)), str(ev.unter_95("zufallsgruppen", "bis2", 60000))]],
    ))

    st.markdown("**Größeres Lager, 12 × 12** (10 Lager, 5 Läufe, 60.000 Lernschritte; Fahrten wie oben auf 64 Schritte bewertet)")
    st.markdown(tabelle(
        ["Stufe", "95 % ab", "früher / gleich / später als Tabelle", "Lager unter 95 % am Ende"],
        [[C.STUFEN_NAMEN[s], ab_text(ev.ab_mittel("gross12", s)), "–" if s == "tabelle" else jt(ev.zaehlung("gross12", s)), str(ev.unter_95("gross12", s, 60000))]
         for s in ("tabelle", "bis2", "bis4", "zug")],
    ))

    st.markdown(
        """**Literatur.** L. Li, T. J. Walsh, M. L. Littman: *Towards a Unified Theory of State Abstraction for MDPs*, 2006 (fünf Regeln zum Zusammenlegen; bei „nur gleicher
bester Zug“ kann Planen und Q-Lernen auf den Gruppen zu einer schlechteren Fahrweise führen, Sätze 3 und 4). D. Abel, D. E. Hershkowitz, M. L. Littman:
*Near Optimal Behavior via Approximate State Abstraction*, ICML 2016 (Zusammenlegen ähnlicher Zustände mit beschränktem Verlust). S. P. Singh, T. Jaakkola, M. I. Jordan:
*Reinforcement Learning with Soft State Aggregation*, 1995, und B. Van Roy: *Performance Loss Bounds for Approximate Value Iteration with State Aggregation*, 2006
(was eine Gruppe lernt, hängt daran, wie oft welche ihrer Zellen besucht wird).

Verwandte Demos: [Merkmale statt Tabelle](https://sebastianhanisch-merkmale-statt-tabelle-demo.streamlit.app/),
[Kacheln zum Steuern](https://sebastianhanisch-kacheln-steuern-demo.streamlit.app/), [Ähnliche Hände bündeln](https://sebastianhanisch-haende-buendeln-demo.streamlit.app/)."""
    )

# --- Grenzen und Formeln --------------------------------------------------------------------------------------------------------------------

with st.expander("🚧 Wo die Annahmen enden"):
    st.markdown(
        """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Die Gruppen kennen die Lösung** | Wie man sie ohne Lösung findet, ist nicht Gegenstand und nicht gemessen. |
| **Kleine Lernschritte** (Lernrate 0,2, fallend) | Mit 2 % Zufallszügen liegen schon bei 0,4 die Viererstufen in vielen Lagern hinter der Tabelle, bei 0,7 auch die Zweierstufen, bei 1,0 auch im Mittel. Ohne Zufallszüge bleiben die Zweierstufen vorn (Fachteil). |
| **Diese Einstellung für die Tabelle** | Anders abgestimmt erreicht sie 95 % etwa so früh wie die Zweierstufen der Demo. Wie groß der Vorsprung ist, hängt auch an Startwert, λ und ε. |
| **Der Roboter fährt nach dem, was er gelernt hat** | Aus reinen Zufallsfahrten sieht das Bild anders aus und hängt am Lernverfahren (Fachteil). |
| **Tabelle mit geteilten Zeilen** | Netze, die ihre Merkmale selbst lernen, sind nicht gemessen. |
| **Ein Lagertyp** (8 × 8, Rutschen 0,1, diese Belohnung) | Größer nur 12 × 12 nachgemessen; andere Aufgaben nicht. |
"""
    )

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Lesehilfe.** Gegeben ist ein Lager mit Zellen $s$, vier Zügen $a$ und eine Zuteilung $g(s)$ jeder Zelle zu einer Zeile. Gesucht sind die Zahlen $Q(g, a)$, mit denen
der Roboter schnell zum Ziel findet.

| Symbol | Bedeutung |
|---|---|
| $g(s)$ | Zeile der Zelle $s$ |
| $Q(x, a)$ | geschätzter Wert des Zugs $a$ in Zeile $x$ |
| $d(s)$ | kürzeste Schrittzahl von $s$ zum Ziel |
| $\pi^*(s)$ | bester Zug in $s$ (aus der exakten Lösung) |
| $\alpha_t$ | Lernrate im Schritt $t$ |
| $\gamma, \lambda, \varepsilon$ | Abzinsung 0,99, Spur 0,8, Anteil zufälliger Züge 0,02 |

**Stufe $k$.** Zwei Zellen teilen sich eine Zeile, wenn $\pi^*(s) = \pi^*(s')$ und $\lfloor (d(s)-1)/k \rfloor = \lfloor (d(s')-1)/k \rfloor$. Die Stufen 1, 2, 4, 8 sind geschachtelt;
ohne die zweite Bedingung entsteht „nur der Zug“.

**SARSA($\lambda$) auf den Zeilen**, mit ersetzenden Spuren $e$:
$$\delta_t = r_t + \gamma\, Q(g(s_{t+1}), a_{t+1}) - Q(g(s_t), a_t), \qquad e(g(s_t), \cdot) = 0,\; e(g(s_t), a_t) = 1,$$
$$Q \leftarrow Q + \alpha_t\, \delta_t\, e, \qquad e \leftarrow \gamma \lambda\, e, \qquad \alpha_t = 0{,}2 \cdot \frac{10\,000}{10\,000 + t}.$$

Startwert $-10$ (Ziel: 0), Schritt $-1$, Ziel $+10$, eine Fahrt endet spätestens nach 200 Schritten. Die Ankunft wird exakt aus den Übergangswahrscheinlichkeiten berechnet.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
