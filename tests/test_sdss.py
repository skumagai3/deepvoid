import numpy as np
import pytest

from deepvoid.observe.survey import comoving_distance
from deepvoid.sources.sdss import ABSM_BANDS, M_STAR, PLANCK2018, read_lss_catalog

fits = pytest.importorskip("astropy.io.fits")


def _write(path, n=5, drop=None):
    absm = np.tile(np.arange(len(ABSM_BANDS), dtype=np.float32), (n, 1)) - 20
    cols = {"OBJECT_POSITION": ("J", np.arange(n) * 10), "RA": ("D", np.linspace(0, 180, n)),
            "DEC": ("D", np.linspace(-10, 90, n)), "M": ("E", np.full(n, 16.0)),
            "ABSM": (f"{len(ABSM_BANDS)}E", absm), "Z": ("E", np.linspace(0.02, 0.1, n)),
            "LETTER_MASK": ("J", np.array([89, 95, 121, 127, 95])[:n])}
    cols.pop(drop, None)
    fits.BinTableHDU.from_columns([fits.Column(name=k, format=f, array=a)
                                   for k, (f, a) in cols.items()]).writeto(path)


def test_read_lss_catalog(tmp_path):
    path = tmp_path / "post_catalog.dr72test0.fits"
    _write(path)
    g = read_lss_catalog(path)
    assert len(g) == 5 and g.meta["file"] == path.name
    assert np.allclose(g.abs_mag, -18) and np.allclose(g.color, -1)       # r is the third band, g the second
    assert g.borrowed.tolist() == [False, False, True, True, False]
    assert np.allclose(g.luminosity, 10 ** (-0.4 * (-18 - M_STAR)))
    kept = g.subset(~g.borrowed)
    assert kept.object_id.tolist() == [0, 10, 40]


def test_positions(tmp_path):
    path = tmp_path / "c.fits"
    _write(path)
    g = read_lss_catalog(path)
    pos = g.positions()
    assert np.allclose(np.linalg.norm(pos, axis=1), comoving_distance(g.z, PLANCK2018))
    assert np.allclose(pos[-1], [0, 0, g.distance()[-1]], atol=1e-6)      # Dec = 90: the z axis
    assert pos[0, 0] > 0 and abs(pos[0, 1]) < 1e-9                        # RA = 0: the x-z plane


def test_missing_column(tmp_path):
    path = tmp_path / "c.fits"
    _write(path, drop="LETTER_MASK")
    with pytest.raises(ValueError, match="LETTER_MASK"):
        read_lss_catalog(path)
