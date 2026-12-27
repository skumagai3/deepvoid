"""SDSS DR7 galaxies: the NYU-VAGC large-scale-structure samples (Blanton et al. 2005).

Files: ``post_catalog.dr72[letter][post].fits`` from
http://sdss.physics.nyu.edu/lss/dr72. The letter fixes the flux limit and what
is done about fiber collisions (two targets closer than 55 arcsec can't both
get a fiber on one plate, so one of them may have no redshift):

- ``bbright``: r < 17.6, only galaxies with their own redshift;
- ``bright``: the same limit, and a galaxy that lost its fiber takes the
  redshift of its nearest neighbor. These are flagged (:data:`BORROWED_BIT`).

The survey window, completeness and bright-star holes of the same release are
in :mod:`deepvoid.observe.sky_mask`.

Magnitudes. ``M`` is the apparent r magnitude the flux limit applies to.
``ABSM`` holds absolute magnitudes for h = 1 (M - 5 log10 h), K-corrected to
the bands shifted to z = 0.1, for u g r i z J H K. They carry no evolution
correction: ABSM - (M - distance modulus) falls with redshift as a
K-correction alone does (median +0.18 at z = 0.015, +0.11 at 0.1, -0.02 at
0.2). Neither band order nor these conventions are written in the files.

A galaxy's distance comes from its redshift, so positions are in redshift
space. NumPy only (astropy is imported inside the reader).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields

import numpy as np

from . import Cosmology

PLANCK2018 = Cosmology(omega_m=0.3153, h=0.6736)

#: Bands of the ABSM column, all shifted to z = 0.1.
ABSM_BANDS = ("u", "g", "r", "i", "z", "J", "H", "K")

#: Bit of LETTER_MASK set for a galaxy whose redshift is its neighbor's. Found by
#: comparing dr72bright0 with dr72bbright0: 32,677 galaxies of the first carry it, none
#: of the second.
BORROWED_BIT = 32

#: Characteristic magnitude that sets the unit of :attr:`GalaxySample.luminosity`
#: (as in the TNG galaxy samples, Blanton et al. 2003).
M_STAR = -20.44


@dataclass
class GalaxySample:
    """Galaxies of a redshift survey, one array entry per galaxy."""

    ra: np.ndarray             # degrees
    dec: np.ndarray            # degrees
    z: np.ndarray              # redshift
    m_r: np.ndarray            # apparent r magnitude
    abs_mag: np.ndarray        # 0.1r absolute magnitude, h = 1
    color: np.ndarray          # 0.1(g - r)
    borrowed: np.ndarray       # True: the redshift is the nearest neighbor's
    object_id: np.ndarray      # row in the full NYU-VAGC
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.ra)

    def subset(self, index) -> "GalaxySample":
        """The galaxies selected by an index or boolean mask."""
        arrays = {f.name: getattr(self, f.name)[index] for f in fields(self) if f.name != "meta"}
        return GalaxySample(**arrays, meta=dict(self.meta))

    @property
    def luminosity(self) -> np.ndarray:
        """0.1r luminosity, 10^(-0.4 (M_r - M_STAR)), the weight of the ``lum-light`` samples."""
        return 10.0 ** (-0.4 * (np.asarray(self.abs_mag, np.float64) - M_STAR))

    def distance(self, cosmology: Cosmology = PLANCK2018) -> np.ndarray:
        """Comoving distance to each redshift, h^-1 Mpc."""
        from ..observe.survey import comoving_distance
        return comoving_distance(self.z, cosmology)

    def positions(self, cosmology: Cosmology = PLANCK2018) -> np.ndarray:
        """(N, 3) comoving positions in h^-1 Mpc with the observer at the origin.

        x points to RA = 0, Dec = 0 and z to the north celestial pole, the
        frame of the DR7 :class:`~deepvoid.observe.sky_mask.SkyMask`.
        """
        from ..observe.sky_mask import unit_vectors
        return unit_vectors(self.ra, self.dec) * self.distance(cosmology)[:, None]


def read_lss_catalog(path: str | os.PathLike) -> GalaxySample:
    """Read an NYU-VAGC ``post_catalog`` file."""
    from astropy.io import fits
    with fits.open(path, memmap=False) as h:
        d = h[1].data
        need = {"OBJECT_POSITION", "RA", "DEC", "Z", "M", "ABSM", "LETTER_MASK"}
        missing = need - set(d.columns.names)
        if missing:
            raise ValueError(f"{path}: not a post_catalog file, no column {sorted(missing)}; "
                             f"it has {d.columns.names}")
        absm = np.asarray(d["ABSM"], dtype=np.float64)
        if absm.ndim != 2 or absm.shape[1] != len(ABSM_BANDS):
            raise ValueError(f"{path}: ABSM has shape {absm.shape}, expected (N, {len(ABSM_BANDS)})")
        g, r = absm[:, ABSM_BANDS.index("g")], absm[:, ABSM_BANDS.index("r")]
        return GalaxySample(
            ra=np.asarray(d["RA"], np.float64), dec=np.asarray(d["DEC"], np.float64),
            z=np.asarray(d["Z"], np.float64), m_r=np.asarray(d["M"], np.float64),
            abs_mag=r, color=g - r,
            borrowed=(np.asarray(d["LETTER_MASK"], np.int64) & BORROWED_BIT) > 0,
            object_id=np.asarray(d["OBJECT_POSITION"], np.int64),
            meta={"source": "NYU-VAGC dr72", "file": os.path.basename(os.fspath(path))})
