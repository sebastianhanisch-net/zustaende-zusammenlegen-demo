"""Presets: vollständig, gültig, und die Lager folgen der festen Regel (nicht ausgesucht)."""

import zzl_constants as C
import zzl_evaluation as ev
import zzl_presets as P


def test_jedes_preset_hat_hilfe_und_alle_schluessel():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert preset["stufe"] in C.STUFEN and C.LAGER_MIN <= preset["lager"] <= C.LAGER_MAX


def test_erstes_preset_ist_die_voreinstellung():
    assert next(iter(C.PRESETS.values())) == {"stufe": C.DEFAULT_STUFE, "lager": C.DEFAULT_LAGER}


def test_lager_der_presets_folgen_der_regel():
    assert {name: preset["lager"] for name, preset in C.PRESETS.items()} == ev.preset_lager()
