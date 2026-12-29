"""Gemeinsames für die Tests: Projektpfad und kleine Gänge, an denen sich alles von Hand rechnen lässt."""

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import rw_welt  # noqa: E402
import zzl_kern as K  # noqa: E402


def gang(laenge, p=0.0):
    """Ein gerader Gang: Start links, Ziel rechts."""
    welt = rw_welt.baue_welt(np.zeros((1, laenge), dtype=bool), p=p)
    return K.Lager(0, welt=welt)


@pytest.fixture
def gang2():
    return gang(2)


@pytest.fixture
def gang3():
    return gang(3)
