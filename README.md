# Wie viel darf man zusammenlegen? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-zustaende-zusammenlegen-demo.streamlit.app/)**

Ein Anschlussstück zu den Demos über Reinforcement Learning auf der Website „Sebastian Hanisch – Operations Research und Machine Learning“, neben [Merkmale statt Tabelle](https://sebastianhanisch-merkmale-statt-tabelle-demo.streamlit.app/), [Kacheln zum Steuern](https://sebastianhanisch-kacheln-steuern-demo.streamlit.app/) und [Ähnliche Hände bündeln](https://sebastianhanisch-haende-buendeln-demo.streamlit.app/). Ein Lagerroboter lernt mit einer Tabelle, durch ein Lager mit 8 × 8 Zellen zum Ziel zu fahren: eine Zeile je Zelle, vier Zahlen je Zeile.

## Kernfrage

**Welche Zellen darf der Roboter sich in eine Zeile schreiben?** Geprüft werden Zellen mit demselben besten Zug und ähnlichem Abstand zum Ziel (kürzester Weg in Schritten): Abstand genau, in Stufen zu 2, 4, 8 Schritten, oder gar nicht.

**Die Gruppen sind aus der bekannten Lösung gebildet.** Die Demo zeigt, was gutes Zusammenlegen bringt, nicht, wie man es findet.

## Modell

Schritt −1, Ziel +10, Abzinsung 0,99, in einem von zehn Fällen rutscht der Roboter quer. Gelernt wird mit SARSA(0,8) und ersetzenden Spuren, 2 % Zufallszüge, Startwert −10, Lernrate 0,2 · 10.000 / (10.000 + t), eine Fahrt endet spätestens nach 200 Schritten. Die Ankunft ist die exakt berechnete Wahrscheinlichkeit, in 64 Schritten am Ziel zu sein. Formeln im Expander „📐 Mathematische Formulierung“ der App.

„95 % ab“ heißt: ab dieser Zahl von Lernschritten mindestens 95 % und an keinem späteren Messpunkt unter 90 %. Messpunkte alle 500 Schritte bis 10.000, dann alle 2.500.

## Befunde (20 Lager, 40 Läufe, die Einstellung oben)

| Stufe | 1.000 | 2.000 | 4.000 | 20.000 | 60.000 | 95 % ab | je Lager früher / gleich / später als Tabelle |
|---|---|---|---|---|---|---|---|
| Tabelle | 12,5 % | 73,7 % | 99,6 % | 100,0 % | 100,0 % | 3.000 | – |
| Abstand genau | 22,3 % | 89,6 % | 99,5 % | 99,8 % | 99,9 % | 2.500 | 16 / 4 / 0 |
| Zweierstufen | 68,3 % | 98,9 % | 99,7 % | 99,9 % | 100,0 % | 1.500 | 20 / 0 / 0 |
| Viererstufen | 66,5 % | 97,3 % | 99,8 % | 99,3 % | 99,9 % | 2.000 | 18 / 2 / 0 |
| Achterstufen | 38,9 % | 70,3 % | 91,0 % | 99,2 % | 99,3 % | 5.500 | 2 / 3 / 15 |
| nur der Zug | 21,5 % | 44,9 % | 68,7 % | 83,0 % | 93,4 % | nicht erreicht | 0 / 0 / 20 |

* Die Spalten 1.000 bis 60.000 sind die Ankunft im Mittel über die Lager; „95 % ab“ gilt für die gemittelte Kurve.
* **Zweierstufen** erreichen 95 % in allen 20 Lagern früher als die Tabelle.
* **Nur der Zug** kommt viel langsamer voran, obwohl die beste Fahrweise in seine wenigen Zeilen passt. Dass er nie ankäme, stimmt nicht: Ohne Zufallszüge (ε = 0, 5 Läufe) liegt er nach 60.000 Schritten in keinem Lager unter 95 % (95 % im Mittel ab 27.500).
* **Es kommt auf den ähnlichen Abstand an, nicht nur auf die Zeilenzahl:** Gleich viele Zeilen mit denselben Gruppengrößen und demselben besten Zug, die Zellen aber zufällig zugeteilt, erreichen 95 % erst ab 12.500 statt 1.500 Schritten, in allen 20 Lagern später als die Zweierstufen.
* **Größeres Lager (12 × 12, 10 Lager, 5 Läufe):** Tabelle 95 % ab 15.000, Zweierstufen ab 5.000, Viererstufen ab 5.500; „nur der Zug“ erreicht es im Mittel nicht (am Ende nur in 3 von 10 Lagern mindestens 95 %).

## Bei welcher Lernrate das gilt

20 Lager, 5 Läufe, 20.000 Lernschritte; nur die genannten Größen geändert.

| Einstellung | Tabelle 95 % ab | Zweierstufen | Viererstufen | Zweierstufen früher / gleich / später | Viererstufen früher / gleich / später |
|---|---|---|---|---|---|
| Lernrate 0,2 | 3.000 | 1.500 | 1.500 | 18 / 0 / 2 | 17 / 2 / 1 |
| Lernrate 0,4 | 2.500 | 1.500 | 1.500 | 13 / 1 / 6 | 4 / 4 / 12 |
| Lernrate 0,7 | 2.000 | 2.000 | 4.000 | 5 / 0 / 15 | 5 / 1 / 14 |
| Lernrate 1,0 | 3.000 | 5.000 | 9.500 | 6 / 2 / 12 | 2 / 2 / 16 |
| Lernrate 1,0, ε = 0 | 2.000 | 1.000 | 2.500 | 16 / 2 / 2 | 9 / 3 / 8 |
| Lernrate 1,0, λ = 0,6, ε = 0 | 1.500 | 1.000 | 3.000 | 17 / 3 / 0 | 9 / 3 / 8 |

* **Ob Zusammenlegen schneller lernt, hängt an Lernrate und Zufallszügen.** Mit den 2 % Zufallszügen der Demo kippt der Vorsprung bei großen Lernschritten, je Lager früher als im Mittel: bei den Viererstufen bei 0,4 in 12 von 20 Lagern (diese Zählung schwankt mit dem Zufall um einige Lager), bei den Zweierstufen bei 0,7 in 15 von 20.
* **Ohne Zufallszüge bleiben die Zweierstufen auch bei Lernrate 1,0 vorn** (1.000 gegen 2.000 Schritte, 16 Lager früher, 2 gleich, 2 später).
* **Die Tabelle lässt sich auch anders beschleunigen:** Gut abgestimmt (letzte Zeile) erreicht sie 95 % nach 1.500 Schritten, etwa so früh wie die Zweierstufen mit der Einstellung oben. Mit derselben Abstimmung brauchen die Zweierstufen 1.000.

## Ehrliche Grenzen

* Die Gruppen kennen die Lösung. Wie man sie ohne Lösung findet, ist nicht gemessen.
* Wie groß der Vorsprung ist, hängt an Lernrate, Startwert, λ und ε (Tabellen im Fachteil der App).
* Aus reinen Zufallsfahrten sieht das Bild anders aus und hängt am Lernverfahren: Mit SARSA wie oben liegen Tabelle und Zweierstufen nach 20.000 Schritten bei 41,6 % und 43,4 %; mit einstufigem Q-Lernen (feste Lernrate 0,2, Startwert 0, zufälliger Startplatz, ohne Rutschen) kommt die Tabelle auf 100,0 %, die Zweierstufen auf 53,0 %.
* Ein Lagertyp, diese Belohnung, eine Tabelle. Netze sind nicht gemessen.
* Verlustfreie Regeln („gleiche Folgen“, „gleiche Werte“) legen bei diesem Rutschen in allen 40 geprüften Lagern nichts zusammen.

## Methodik und Verifikation

* **Vorgerechnet:** alle Messreihen in `zzl_daten.npz` (`python zzl_erzeugen.py`); Lager, Zeilen und Bild entstehen live.
* **Handrechnung:** `tests/test_algorithm.py` (erster Schritt ins Ziel, Spur, Werte auf dem kürzesten Weg, Gruppen auf einem Gang) und die Eigenschaften der Stufen.
* **Orakel:** `tests/test_oracle_zustaende_zusammenlegen.py` rechnet Lerner, Wertiteration und Ankunft ein zweites Mal in reinem Python.
* **Zahlen dieser README:** `tests/test_claims.py` liest sie aus der Datendatei; `tests/test_daten.py` rechnet den Anfang einzelner Fälle neu.
* Die Zählungen je Lager sind Zahlen dieser Datendatei; mit anderem Zufall verschieben sie sich um einige Lager.

## Literatur

L. Li, T. J. Walsh, M. L. Littman: *Towards a Unified Theory of State Abstraction for MDPs*, 2006. D. Abel, D. E. Hershkowitz, M. L. Littman: *Near Optimal Behavior via Approximate State Abstraction*, ICML 2016. S. P. Singh, T. Jaakkola, M. I. Jordan: *Reinforcement Learning with Soft State Aggregation*, 1995. B. Van Roy: *Performance Loss Bounds for Approximate Value Iteration with State Aggregation*, 2006. Dass „nur gleicher bester Zug“ scheitern kann, steht bereits bei Li, Walsh und Littman.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `zzl_kern.py` | Lager, Stufen, Lerner, Bewertung |
| `zzl_erzeugen.py`, `zzl_daten.npz` | Vorrechnung und ihr Ergebnis |
| `zzl_evaluation.py` | Zählungen und Verdikt-Sätze |
| `zzl_visualization.py` | Lagerbild und Lernkurven |
| `zzl_constants.py`, `zzl_presets.py`, `zzl_layout.py`, `zzl_pdf_export.py` | Regler, Presets, Kopf, PDF |
| `rw_welt.py`, `rw_rng.py` | Welt und Zufall (unveränderte Kopien) |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu |
| `tests/` | Handrechnung, Orakel, Aussagen, Presets, Layout, App |

## Bewusst nicht umgesetzt

* Gruppen ohne Kenntnis der Lösung finden (anderes, größeres Thema).
* Ein Regler für die Lernrate: Die Demo stellt eine Frage; die Lernrate steht als Bedingung in Kernaussage, Fachteil und Grenzen.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
