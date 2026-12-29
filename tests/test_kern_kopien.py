"""`rw_welt.py` und `rw_rng.py` sind wortgleiche Kopien aus dem gemeinsamen Messkern der Reihe (Prüfsumme mit LF-Zeilenenden)."""

import hashlib
from pathlib import Path

import pytest

WURZEL = Path(__file__).resolve().parent.parent
PRUEFSUMMEN = {
    "rw_welt.py": "420e5d031891e0c5cdf60fe2a36ae0497cc3e79c62c54ea7a700675324b72915",
    "rw_rng.py": "76eb2bca74ed0acf557f780937f4f2bf8b07178ec9a36f6b27da0f28e8cdd186",
}


@pytest.mark.parametrize("name", list(PRUEFSUMMEN))
def test_kopie_ist_unveraendert(name):
    text = (WURZEL / name).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(text).hexdigest() == PRUEFSUMMEN[name]
