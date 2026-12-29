"""Verdikte als reine Funktionen: jeder Zweig und jede Zahl im Text."""

import zzl_evaluation as ev


def test_fall_frueher_gleich_spaeter_nie():
    art, text = ev.verdict_fall("bis2", 1500, 2500, 0.999)
    assert art == "success" and "schon nach 1.500" in text and "erst nach 2.500" in text and "Zweierstufen" in text
    art, text = ev.verdict_fall("bis4", 2000, 2000, 0.99)
    assert art == "info" and "2.000" in text and "genauso früh" in text
    art, text = ev.verdict_fall("zug", 45000, 2500, 0.96)
    assert art == "warning" and "erst nach 45.000" in text and "schon nach 2.500" in text
    art, text = ev.verdict_fall("zug", None, 4000, 0.742)
    assert art == "warning" and "nicht erreicht oder nicht gehalten" in text and "74,2 %" in text and "4.000" in text


def test_fall_ohne_tabellenwert():
    art, text = ev.verdict_fall("bis2", None, None, 0.5)
    assert art == "warning" and "auch nicht" in text
    art, text = ev.verdict_fall("bis2", 1500, None, 0.99)
    assert art == "success" and "erreicht oder hält das nicht" in text
    art, text = ev.verdict_fall("tabelle", 3000, 3000, 1.0)
    assert art == "info" and "3.000" in text
    art, text = ev.verdict_fall("tabelle", None, None, 0.6)
    assert art == "info" and "60,0 %" in text


def test_text_ueber_alle_lager():
    assert "**20** früher, in **0** gleich, in **0** später." in ev.text_alle("bis2", (20, 0, 0), 0)
    assert "In 7 Lagern werden 95 % nicht erreicht oder nicht gehalten." in ev.text_alle("zug", (0, 0, 20), 7)
    assert "in jedem Lager" in ev.text_alle("tabelle", (0, 0, 0), 0)
    assert "in 19 Lagern" in ev.text_alle("tabelle", (0, 0, 0), 1)


def test_zahlen():
    assert ev.tausender(60000) == "60.000" and ev.prozent(0.9987) == "99,9 %" and ev.ab_text(None) == "nicht erreicht"
