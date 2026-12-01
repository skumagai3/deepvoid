"""Survey geometry and selection for mock surveys cut from a periodic box.

What this module does (first version, real space only):

- distances: comoving distance <-> redshift for a flat LCDM cosmology;
- a **corner observer**: the observer sits at a box corner and sees the
  octant x, y, z >= 0 measured from it. Out to one box side there is no
  repeated structure (a periodic copy of a point is at least one box side
  away), so the survey's outer radius may not exceed the box side;
- a **volume-limited selection**: every object brighter than a fixed
  absolute magnitude, inside a fixed distance. In a box this means a fixed
  number density, set here by keeping the N highest-ranked halos, as in
  subhalo abundance matching (SHAM) without scatter;
- optional **magnitude scatter** (off by default), as in the Uchuu-SDSS
  mocks (Dong-Paez et al. 2022, section 3.2): magnitudes are assigned by
  matching ranks to a luminosity function, Gaussian scatter is added, and
  the brightest N after scatter are kept;
- the **survey window** on a grid (inside / outside) and each inside point's
  distance to the survey boundary.

- optional **redshift space** (off by default): tracers moved along their
  own line of sight from the observer
  (:func:`deepvoid.observe.rsd.to_redshift_space_radial`) before the survey
  cut, so the cut is made on observed (redshift-space) distance.

What it does not do yet: angular masks with holes, flux-limited selection,
fiber collisions, completeness, lightcones (evolution with redshift).

The ranking property is whatever ``tracers.mass`` holds. For SMDPL that is
the Rockstar virial mass; published SHAM mocks rank by V_peak, the peak
circular velocity over a halo's history, because a subhalo loses mass to
tidal stripping after it falls into a larger halo (Dong-Paez et al. 2022).
Ranking by mass therefore keeps fewer satellites than those mocks would.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import special

from ..sources import Cosmology, Tracers

C_KM_S = 299_792.458

#: SDSS r-band luminosity function, Schechter fit at z0 = 0.1 (Blanton et al.
#: 2003), as tabulated in Dong-Paez et al. 2022 Table 2. Magnitudes are
#: 0.1M_r - 5 log10 h; phi_star in h^3 Mpc^-3. Evolution (P, Q) not applied.
SDSS_LF = {"alpha": -1.05, "phi_star": 1.49e-2, "m_star": -20.44}

#: Measured number density of the SDSS volume-limited sample 0.1M_r - 5 log h
#: < -20 (z < 0.106), in h^3 Mpc^-3: Dong-Paez et al. 2022 Table 1. Mean
#: tracer spacing n^(-1/3) = 5.46 h^-1 Mpc.
SDSS_MR20_DENSITY = 6.13e-3

#: A single k-correction for every galaxy, -2.5 log10(1.1) = -0.103: the
#: value every color-dependent curve of Smith et al. 2017 (Table 1) takes at
#: z = 0.1. NOT the proper method: from that table the k-correction ranges
#: from -0.05 to -0.22 mag over 0.02 < z < 0.14 depending on color, so this
#: is off by up to ~0.11 mag. A volume-limited sample does not use it.
K_CORRECTION_CONSTANT = -2.5 * np.log10(1.1)


# --------------------------------------------------------------------------
# distances

def _distance_table(cosmology: Cosmology, z_max: float = 2.0, n: int = 4001):
    z = np.linspace(0.0, z_max, n)
    inv_e = 1.0 / np.sqrt(cosmology.omega_m * (1 + z) ** 3 + 1 - cosmology.omega_m)
    # cumulative trapezoid; error ~1e-8 of the distance at this spacing
    d = np.concatenate([[0.0], np.cumsum(0.5 * (inv_e[1:] + inv_e[:-1]) * np.diff(z))])
    return z, d * C_KM_S / 100.0          # h^-1 Mpc


def comoving_distance(z, cosmology: Cosmology) -> np.ndarray:
    """Line-of-sight comoving distance in h^-1 Mpc to redshift ``z`` (flat LCDM, z <= 2)."""
    z = np.asarray(z, dtype=float)
    if np.any(z < 0) or np.any(z > 2):
        raise ValueError("redshift must be in [0, 2]")
    zt, dt = _distance_table(cosmology)
    return np.interp(z, zt, dt)


def redshift_at_distance(d, cosmology: Cosmology) -> np.ndarray:
    """Inverse of :func:`comoving_distance` (cosmological redshift, no peculiar velocity)."""
    d = np.asarray(d, dtype=float)
    zt, dt = _distance_table(cosmology)
    if np.any(d < 0) or np.any(d > dt[-1]):
        raise ValueError(f"distance must be in [0, {dt[-1]:.0f}] h^-1 Mpc")
    return np.interp(d, dt, zt)


# --------------------------------------------------------------------------
# geometry

@dataclass
class CornerSurvey:
    """A survey seen from a corner of a periodic box.

    The observer is at ``observer`` (h^-1 Mpc); positions are measured from
    it modulo the box, so every point lies in the octant x, y, z >= 0 seen
    from the observer. The survey is the shell ``r_min <= r <= r_max`` of
    that octant (5,157 deg^2, an eighth of the sky), with no holes.
    """

    box_size: float
    r_max: float
    r_min: float = 0.0
    observer: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        if not 0 <= self.r_min < self.r_max:
            raise ValueError("need 0 <= r_min < r_max")
        if self.r_max > self.box_size:
            raise ValueError(f"r_max {self.r_max} exceeds the box side {self.box_size}: "
                             "the survey would contain repeated structure")
        self.observer = tuple(float(o) for o in self.observer)

    @property
    def volume(self) -> float:
        """Survey volume in (h^-1 Mpc)^3: an eighth of a spherical shell."""
        return np.pi / 6 * (self.r_max ** 3 - self.r_min ** 3)

    @property
    def area_deg2(self) -> float:
        return 4 * np.pi * (180 / np.pi) ** 2 / 8

    def relative(self, pos: np.ndarray) -> np.ndarray:
        """Positions measured from the observer, each coordinate in [0, box)."""
        return (np.asarray(pos, float) - np.asarray(self.observer)) % self.box_size

    def distance(self, pos: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.relative(pos), axis=-1)

    def sky(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(RA, Dec) in degrees in box coordinates: RA from the x axis toward y, Dec from the x-y plane."""
        rel = self.relative(pos)
        r = np.linalg.norm(rel, axis=-1)
        ra = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
        dec = np.degrees(np.arcsin(np.divide(rel[:, 2], r, out=np.zeros_like(r), where=r > 0)))
        return ra, dec

    def contains(self, pos: np.ndarray) -> np.ndarray:
        r = self.distance(pos)
        return (r >= self.r_min) & (r <= self.r_max)

    def window(self, n: int, shift: float = 0.0, chunk: int = 64) -> np.ndarray:
        """Boolean (n, n, n): True at grid points inside the survey.

        Grid point i sits at (i + shift) * cell, cell = box / n
        (``shift`` 0 is the :func:`deepvoid.grid.cic` convention).
        """
        cell = self.box_size / n
        coords = [((np.arange(n) + shift) * cell - o) % self.box_size for o in self.observer]
        cy2 = coords[1][:, None] ** 2
        cz2 = coords[2][None, :] ** 2
        out = np.empty((n, n, n), dtype=bool)
        for start in range(0, n, chunk):
            x2 = coords[0][start:start + chunk, None, None] ** 2
            r2 = x2 + cy2[None] + cz2[None]
            out[start:start + chunk] = (r2 >= self.r_min ** 2) & (r2 <= self.r_max ** 2)
        return out

    def edge_distance(self, n: int, shift: float = 0.0, chunk: int = 64) -> np.ndarray:
        """Float32 (n, n, n): for grid points inside the survey, the distance
        (h^-1 Mpc) to the survey boundary; 0 outside.

        The boundary is the outer sphere r = r_max, the inner sphere r = r_min
        (if r_min > 0) and the three planes through the observer. Across those
        planes the periodic box continues with points at least one box side
        from the observer, which are outside the survey, so the planes are
        edges too. Computed from the geometry, not from the grid:
        min(r_max - r, r - r_min, x, y, z) with x, y, z measured from the
        observer.
        """
        cell = self.box_size / n
        coords = [((np.arange(n) + shift) * cell - o) % self.box_size for o in self.observer]
        cy, cz = coords[1][:, None], coords[2][None, :]
        out = np.zeros((n, n, n), dtype=np.float32)
        for start in range(0, n, chunk):
            cx = coords[0][start:start + chunk, None, None]
            r = np.sqrt(cx ** 2 + cy[None] ** 2 + cz[None] ** 2)
            d = np.minimum(self.r_max - r, np.minimum(cx, np.minimum(cy[None], cz[None])))
            if self.r_min > 0:
                d = np.minimum(d, r - self.r_min)
            out[start:start + chunk] = np.where(d >= 0, d, 0)
        return out


# --------------------------------------------------------------------------
# magnitudes and selection

def schechter_cumulative(m, alpha: float, phi_star: float, m_star: float) -> np.ndarray:
    """Number density brighter than magnitude ``m`` for a Schechter function.

    n(< M) = phi* Gamma(alpha + 1, 10^(0.4 (M* - M))), in units of phi*.
    Uses the upper incomplete gamma function; valid for alpha > -2.
    """
    x = 10 ** (0.4 * (m_star - np.asarray(m, float)))
    a = alpha + 1
    if a > 0:
        return phi_star * special.gammaincc(a, x) * special.gamma(a)
    # Gamma(a, x) for -1 < a <= 0 from Gamma(a + 1, x) = a Gamma(a, x) + x^a e^-x
    return phi_star * (special.gammaincc(a + 1, x) * special.gamma(a + 1) - x ** a * np.exp(-x)) / a


def magnitude_at_density(n, alpha: float, phi_star: float, m_star: float) -> np.ndarray:
    """Inverse of :func:`schechter_cumulative`: the magnitude M with n(< M) = n."""
    from scipy.optimize import brentq
    n = np.atleast_1d(np.asarray(n, float))
    out = np.array([brentq(lambda m: schechter_cumulative(m, alpha, phi_star, m_star) - v,
                           m_star - 10, m_star + 15) for v in n])
    return out


def abundance_match(tracers: Tracers, lf: dict = SDSS_LF, scatter: float = 0.0,
                    seed: int | None = None) -> np.ndarray:
    """Absolute magnitude for every tracer by abundance matching on ``tracers.mass``.

    The k-th most massive tracer gets the magnitude at which the luminosity
    function holds k / V objects (V = box volume). With ``scatter`` > 0, a
    Gaussian of that width (mag) is added and the magnitudes are re-assigned
    by rank of the scattered values, so the luminosity function is kept
    exactly (Dong-Paez et al. 2022, steps i-v). Returns magnitudes in the
    luminosity function's units, aligned with ``tracers``.
    """
    if tracers.mass is None:
        raise ValueError("abundance matching needs a ranking property in tracers.mass")
    if scatter < 0:
        raise ValueError("scatter must be >= 0")
    volume = tracers.box_size ** 3
    order = np.argsort(-tracers.mass, kind="stable")             # most massive first
    density = (np.arange(1, len(order) + 1) - 0.5) / volume      # n(> this one), mid-rank
    m_sorted = _magnitudes_for_densities(density, lf)
    mags = np.empty(len(order))
    mags[order] = m_sorted
    if scatter > 0:
        rng = np.random.default_rng(seed)
        scattered = mags + rng.normal(0.0, scatter, size=len(mags))
        order2 = np.argsort(scattered, kind="stable")             # brightest first
        mags[order2] = m_sorted                                    # re-map: LF kept exactly
    return mags


def _magnitudes_for_densities(density: np.ndarray, lf: dict) -> np.ndarray:
    """Monotone inversion of the cumulative LF on a fine magnitude table."""
    m = np.linspace(lf["m_star"] - 6, lf["m_star"] + 12, 20001)
    n = schechter_cumulative(m, **lf)                              # increasing in m
    if density.max() > n[-1]:
        raise ValueError("more tracers than the luminosity function holds over this range")
    return np.interp(density, n, m)


def top_ranked(tracers: Tracers, number_density: float, scatter: float = 0.0,
               seed: int | None = None, lf: dict = SDSS_LF,
               return_index: bool = False):
    """The whole box's N = n * V_box top-ranked tracers: a volume-limited sample before any survey cut.

    Without scatter: the N most massive (ties broken by input order, the
    same N as :func:`deepvoid.observe.select_by_spacing` at spacing
    n^(-1/3)). With scatter: each tracer gets a magnitude by abundance
    matching to ``lf`` plus Gaussian scatter (mag), and the N brightest are
    kept; the luminosity function only sets the scatter's units, not N. Only
    the tracers passed in can scatter into the sample: if ``tracers`` is
    itself a top-ranked cut (as the SMDPL download is), check that its
    faintest member is several sigma fainter than the threshold.

    Returns the selected tracers in input order (and their indices if
    ``return_index``).
    """
    if number_density <= 0:
        raise ValueError("number_density must be positive")
    n_keep = round(number_density * tracers.box_size ** 3)
    if n_keep > len(tracers):
        raise ValueError(f"density {number_density} needs {n_keep} tracers, only {len(tracers)} exist")
    if scatter > 0:
        mags = abundance_match(tracers, lf, scatter, seed)
        keep = np.argsort(mags, kind="stable")[:n_keep]
    else:
        if tracers.mass is None:
            raise ValueError("selection needs a ranking property in tracers.mass")
        keep = np.argsort(-tracers.mass, kind="stable")[:n_keep]
    keep = np.sort(keep)
    out = tracers.subset(keep)
    out.meta.update({
        "selection": "top-ranked by mass" + (f", magnitude scatter {scatter}" if scatter else ""),
        "number_density": number_density, "spacing": number_density ** (-1 / 3),
        "scatter": scatter, "seed": seed, "n_box": n_keep,
    })
    return (out, keep) if return_index else out


def volume_limited(tracers: Tracers, survey: CornerSurvey, number_density: float,
                   scatter: float = 0.0, seed: int | None = None,
                   lf: dict = SDSS_LF, redshift_space: bool = False,
                   cosmology: Cosmology | None = None) -> Tracers:
    """A volume-limited sample inside ``survey``: :func:`top_ranked` over the whole box, then cut to the survey.

    Selecting over the whole box first makes the density inside the survey
    the target density. With ``redshift_space``, the selected tracers are
    moved along their line of sight from the survey's observer before the
    cut, so the cut is on redshift-space distance (``cosmology`` or
    ``tracers.meta['cosmology']`` needed); tracers beyond (r_max + box) / 2
    move along the line of sight of their nearest image (see
    :func:`deepvoid.observe.rsd.to_redshift_space_radial`). ``meta`` records the selection,
    density, scatter, survey and counts.
    """
    if tracers.box_size != survey.box_size:
        raise ValueError("tracers and survey have different box sizes")
    box_sample = top_ranked(tracers, number_density, scatter, seed, lf)
    if redshift_space:
        from .rsd import to_redshift_space_radial
        box_sample = to_redshift_space_radial(box_sample, survey.observer, cosmology,
                                              octant_radius=0.5 * (survey.r_max + survey.box_size))
    inside = survey.contains(box_sample.pos)
    out = box_sample.subset(inside)
    out.meta.update({
        "selection": "volume-limited, " + box_sample.meta["selection"], "n_survey": int(inside.sum()),
        "survey": {"geometry": "corner octant", "observer": list(survey.observer),
                   "r_min": survey.r_min, "r_max": survey.r_max},
    })
    return out


def apparent_magnitude(abs_mag, distance, cosmology: Cosmology,
                       k_correction: float = K_CORRECTION_CONSTANT) -> np.ndarray:
    """Apparent magnitude r = M + 5 log10(d_L / h^-1 Mpc) + 25 + k.

    ``distance`` is comoving (h^-1 Mpc); d_L = (1 + z) d. The default
    k-correction is ONE CONSTANT for every galaxy and redshift, which is not
    the proper method (see :data:`K_CORRECTION_CONSTANT`). Not used by the
    volume-limited selection; kept for the flux-limited mock, still to come.
    """
    d = np.asarray(distance, float)
    z = redshift_at_distance(d, cosmology)
    return np.asarray(abs_mag, float) + 5 * np.log10(d * (1 + z)) + 25 + k_correction


@dataclass
class VolumeLimitedSpec:
    """Settings of one volume-limited corner survey, validated, for notebooks and saved metadata."""

    z_max: float = 0.114              # Douglass, Veyrat & BenZvi 2023 (SDSS DR7, M_r < -20)
    z_min: float = 0.0
    number_density: float = SDSS_MR20_DENSITY
    scatter: float = 0.0              # mag; 0.5 in Dong-Paez et al. 2022
    seed: int = 0
    observer: tuple[float, float, float] = (0.0, 0.0, 0.0)
    redshift_space: bool = False      # radial line of sight from the observer; cut on redshift-space distance
    notes: dict = field(default_factory=dict)

    def __post_init__(self):
        if not 0 <= self.z_min < self.z_max <= 2:
            raise ValueError("need 0 <= z_min < z_max <= 2")
        if self.number_density <= 0:
            raise ValueError("number_density must be positive")
        if self.scatter < 0:
            raise ValueError("scatter must be >= 0")

    def survey(self, box_size: float, cosmology: Cosmology) -> CornerSurvey:
        return CornerSurvey(box_size=box_size,
                            r_max=float(comoving_distance(self.z_max, cosmology)),
                            r_min=float(comoving_distance(self.z_min, cosmology)),
                            observer=self.observer)

    def as_dict(self) -> dict:
        return {"z_min": self.z_min, "z_max": self.z_max, "number_density": self.number_density,
                "scatter": self.scatter, "seed": self.seed, "observer": list(self.observer),
                "redshift_space": "radial" if self.redshift_space else False, "notes": self.notes}
