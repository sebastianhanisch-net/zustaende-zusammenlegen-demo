"""AppTest: Standard, jedes Preset, jede Stufe, Ränder der Regler, Knopf, Permalink, PDF erst auf Klick."""

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import zzl_constants as C
import zzl_evaluation as ev

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def _app(**query) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for k, v in query.items():
        at.query_params[k] = v
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _verdikt(at):
    return [e.value for e in list(at.success) + list(at.warning) + list(at.info) if e.value.startswith("In diesem Lager") or e.value.startswith("Die Tabelle erreicht")]


def test_standard():
    at = _app()
    assert [m.label for m in at.metric] == ["Zeilen in der Tabelle", "95 % Ankunft ab (Lernschritte)", "Ankunft nach 60.000 Lernschritten"]
    assert len(_verdikt(at)) == 1 and not at.error
    assert not at.get("download_button")


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_jedes_preset_zeigt_die_erwartete_satzform(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception and not at.error
    text = _verdikt(at)[0]
    erwartet = {
        "Typisches Lager": "95 % schon nach",
        "Nur der Zug: kommt spät": "95 % erst nach",
        "Nur der Zug: drei von vier Fahrten": "nicht erreicht oder nicht gehalten",
    }[name]
    assert erwartet in text, text


@pytest.mark.parametrize("stufe", C.STUFEN)
def test_jede_stufe(stufe):
    at = _app(stufe=stufe)
    assert not at.error and len(_verdikt(at)) == 1
    assert at.select_slider(key="stufe_wahl").value == stufe


@pytest.mark.parametrize("lager", [C.LAGER_MIN, C.LAGER_MAX])
@pytest.mark.parametrize("stufe", ["tabelle", "zug"])
def test_raender(stufe, lager):
    assert not _app(stufe=stufe, lager=str(lager)).error


def test_permalink_und_ungueltige_werte():
    at = _app(stufe="bis4", lager="7")
    assert at.select_slider(key="stufe_wahl").value == "bis4" and at.slider(key="lager_slider").value == 7
    at = _app(stufe="bis3", lager="99")
    assert at.select_slider(key="stufe_wahl").value == C.DEFAULT_STUFE and at.slider(key="lager_slider").value == C.LAGER_MAX


def test_knopf_neues_lager_waehlt_ein_anderes():
    at = _app()
    vorher = at.slider(key="lager_slider").value
    at.sidebar.button[len(C.PRESETS)].click().run()
    assert not at.exception and at.slider(key="lager_slider").value != vorher


def test_pdf_erst_nach_klick():
    at = _app()
    at.button(key="pdf_erstellen").click().run()
    assert not at.exception
    assert at.session_state["pdf_bytes"][:4] == b"%PDF"


def test_fachteil_nennt_die_zahlen_aus_den_daten():
    at = _app()
    fach = next(e for e in at.expander if e.label == "🔬 Fachteil")
    text = "\n".join(m.value for m in fach.markdown).replace("\u00a0", " ")
    assert ev.ab_text(ev.ab_mittel("a10", "bis2")) in text and ev.prozent(ev.bei("qlernen_zufall", "bis2", 20000)) in text
