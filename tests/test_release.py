"""The data release script's version 1.1 crop of the padded Bolshoi grids."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "make_data_release", Path(__file__).parents[1] / "scripts" / "make_data_release.py")
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def test_unpad_returns_the_original_and_checks_the_padding():
    rng = np.random.default_rng(0)
    base = rng.random((12, 12, 12)).astype(np.float32)
    padded = np.pad(base, ((0, 3),) * 3, mode="wrap")
    assert np.array_equal(release.unpad(padded, 12), base)
    padded[-1, 5, 5] += 1.0                       # padding that is not a copy
    with pytest.raises(ValueError):
        release.unpad(padded, 12)
