"""Galaxy magnitudes in the conventions of SDSS large-scale-structure samples.

SDSS clustering and void work (Zehavi et al. 2011; Douglass et al. 2023;
Dong-Paez et al. 2022) quotes absolute magnitudes in the r band shifted to
z = 0.1 (written 0.1r), for h = 1 (that is, M_r - 5 log10 h). Simulated
magnitudes are usually rest-frame in the unshifted SDSS bands and computed
with the simulation's own h. This module holds the two conversions and the
SDSS volume-limited samples used to translate a mean tracer spacing into the
magnitude limit an astronomer would quote. Project doc 12 ("Galaxy selection
for survey-like inputs") has the sources and the reasons.

Nothing here is applied automatically: each conversion is called explicitly
where a sample is built, so the convention in use stays visible.
"""

from __future__ import annotations

import numpy as np

# TNG band order. Group catalog field SubhaloStellarPhotometrics (no dust, all
# bound stars): U, B, V, K (Vega) then g, r, i, z (AB). Supplementary catalog
# (k), Subhalo_StellarPhot_p07c_cf00dust_res_conv_ns1_rad30pkpc (Nelson et al.
# 2018 model C: resolved dust, 30 physical kpc aperture), first five bands:
# sdss_u, g, r, i, z (AB).
TNG_GROUPCAT_BANDS = ("U", "B", "V", "K", "g", "r", "i", "z")
TNG_DUST_BANDS = ("u", "g", "r", "i", "z")


def r01_from_gr(g: np.ndarray, r: np.ndarray) -> np.ndarray:
    """0.1r magnitude from unshifted SDSS g and r (AB).

    Blanton & Roweis (2007), Table 2: 0.1r = g - 0.4075 - 0.8577 [(g - r) - 0.6102],
    a linear fit to their template galaxies, good to about 0.05 mag. At the
    typical color g - r = 0.61 this is r + 0.20: a magnitude in the shifted band
    is about 0.2 mag fainter. Works for absolute or apparent rest-frame
    magnitudes alike (the relation is between bands, not distances).
    """
    g = np.asarray(g, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    return g - 0.4075 - 0.8577 * ((g - r) - 0.6102)


def gr01_from_gr(g: np.ndarray, r: np.ndarray) -> np.ndarray:
    """0.1(g - r) color from unshifted g and r, from the same table.

    0.1g = g + 0.3113 + 0.4620 [(g - r) - 0.6102] (Blanton & Roweis 2007, Table 2),
    minus :func:`r01_from_gr`.
    """
    g = np.asarray(g, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    g01 = g + 0.3113 + 0.4620 * ((g - r) - 0.6102)
    return g01 - r01_from_gr(g, r)


def to_h1(magnitude: np.ndarray, h: float) -> np.ndarray:
    """M - 5 log10 h: an absolute magnitude computed with Hubble parameter ``h``,
    expressed in the h = 1 convention of SDSS samples.

    Only for magnitudes that do not already carry h. Whether TNG's photometry
    does is not stated in the TNG documentation (doc 12); check with the
    luminosity function before applying it.
    """
    return np.asarray(magnitude, dtype=np.float64) - 5.0 * np.log10(h)



def zehavi_red(m_r01_h1: np.ndarray, gr01: np.ndarray) -> np.ndarray:
    """Red galaxies by the color cut of Zehavi et al. 2011, eq. 13:
    0.1(g - r) > 0.21 - 0.03 M_r, with M_r in 0.1r and the h = 1 convention
    (``to_h1`` for magnitudes that carry no h)."""
    return np.asarray(gr01, dtype=np.float64) > 0.21 - 0.03 * np.asarray(m_r01_h1, dtype=np.float64)

# SDSS DR7 volume-limited threshold samples: magnitude limit in 0.1r for h = 1,
# limiting redshift, number density in h^3 Mpc^-3. Two published versions of
# the same idea; they differ by a few percent at the same cut (footprint and
# catalog version).
SDSS_THRESHOLDS = {
    "zehavi2011": {          # Zehavi et al. 2011, Table 2 (NYU-VAGC dr72)
        -19.5: (0.085, 1.12e-2),
        -20.0: (0.106, 6.56e-3),
        -20.5: (0.132, 3.18e-3),
        -21.0: (0.159, 1.16e-3),
        -21.5: (0.199, 2.8e-4),
        -22.0: (0.245, 5.0e-5),
    },
    "uchuu_sdss": {          # Dong-Paez et al. 2022, Table 1 (after Guo et al. 2015)
        -18.0: (0.041, 3.195e-2),
        -19.0: (0.064, 1.447e-2),
        -20.0: (0.106, 6.13e-3),
        -20.5: (0.132, 3.03e-3),
        -21.0: (0.159, 1.13e-3),
        -21.5: (0.198, 2.8e-4),
        -22.0: (0.245, 4.5e-5),
    },
}


def sdss_spacings(source: str = "uchuu_sdss") -> dict[float, float]:
    """Mean spacing lambda = n^(-1/3) (h^-1 Mpc) of each SDSS threshold sample."""
    return {m: n ** (-1.0 / 3.0) for m, (_, n) in SDSS_THRESHOLDS[source].items()}


def sdss_magnitude_for_spacing(spacing: float, source: str = "uchuu_sdss") -> float:
    """The SDSS 0.1r magnitude limit (h = 1) whose sample has mean spacing ``spacing``.

    Interpolated linearly in log10 n between the published samples; outside
    their range the result is extrapolated and should be read as rough.
    """
    table = SDSS_THRESHOLDS[source]
    mags = np.array(list(table), dtype=np.float64)
    logn = np.log10([n for _, n in table.values()])
    order = np.argsort(logn)
    logn, mags = logn[order], mags[order]
    target = -3.0 * np.log10(spacing)
    if logn[0] <= target <= logn[-1]:
        return float(np.interp(target, logn, mags))
    end = slice(0, 2) if target < logn[0] else slice(-2, None)      # extrapolate the end segment
    slope = (mags[end][1] - mags[end][0]) / (logn[end][1] - logn[end][0])
    return float(mags[end][0] + slope * (target - logn[end][0]))


def luminosity_function(magnitudes: np.ndarray, volume: float, bins: np.ndarray):
    """Number density per magnitude, Phi(M) in h^3 Mpc^-3 mag^-1, of a complete
    sample in ``volume`` (h^-3 Mpc^3). Returns (bin centers, Phi, Poisson error)."""
    m = np.asarray(magnitudes, dtype=np.float64)
    m = m[np.isfinite(m)]
    counts, edges = np.histogram(m, bins=bins)
    width = np.diff(edges)
    return 0.5 * (edges[1:] + edges[:-1]), counts / (volume * width), np.sqrt(counts) / (volume * width)


def schechter_magnitude(m: np.ndarray, phi_star: float, m_star: float, alpha: float) -> np.ndarray:
    """Schechter function in magnitudes, Phi(M) per mag (same units as phi_star)."""
    x = 10.0 ** (-0.4 * (np.asarray(m, dtype=np.float64) - m_star))
    return 0.4 * np.log(10.0) * phi_star * x ** (alpha + 1) * np.exp(-x)


# Blanton et al. 2003b SDSS 0.1r Schechter fit at z = 0.1, h = 1, as used by
# Uchuu-SDSS (Dong-Paez et al. 2022, Table 2): alpha, phi* (h^3 Mpc^-3), M*.
BLANTON2003_R01 = {"alpha": -1.05, "phi_star": 1.49e-2, "m_star": -20.44}
