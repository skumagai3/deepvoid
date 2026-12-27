"""Inputs seen through a survey mask, built from tracers.

A survey observes the tracers whose direction from the observer falls in its
footprint (:class:`~deepvoid.observe.sky_mask.SkyMask`, turned by a rotation
``R``: a direction d looks up the mask at R d) and whose distance is at most
``r_max``. Within the footprint a tracer is kept with probability equal to
the completeness of its direction (0 in a bright-star hole). The kept
tracers are weighted by mass / (c (1 - f_star)), with c the completeness map
and f_star the mask's share of covered sky in star holes, so the expected
weighted density equals the true density wherever anything is observed, and
the box mean density stays the density scale (``preprocess.Normalizer`` with
``mean`` = the box mean of the unmasked grid).

Fill of the unobserved space:

- ``"empty"``: nothing there. The smoothed channel is normalized by the
  smoothed coverage (as at the box faces of radial inputs,
  ``inputs.smooth_field``), and unobserved voxels have density 0 in both
  channels.
- ``"random"``: Poisson tracers at the mean number density wherever nothing
  is observed (outside the footprint, in gaps, beyond ``r_max``, beyond the
  box faces), with masses drawn from the real tracers. The smoothing is then
  a plain Gaussian.

A voxel is observed if its grid point (i * cell) is inside the box, at
distance r_min < r <= r_max (r_min is 0 in training), and its direction has completeness > 0 in the map
(star holes ignored: they are far smaller than a voxel at most distances and
act only as thinning).

Gridding is cloud-in-cell without wrapping (grid point i at i * cell), so
tracers near a box face do not leak to the opposite face.

The same functions build whole boxes (:func:`masked_box`, for scoring) and
the reference for one training crop (:func:`crop_reference`), which the
TensorFlow sampler (``survey_sampler.py``) must reproduce.

NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .observe.sky_mask import SkyMask

TRUNCATE = 4.0          # Gaussian kernels cut at 4 sigma, as scipy.ndimage and inputs.smooth_field


def kernel_radius(sigma_cells: float) -> int:
    """Half-width of the Gaussian kernel in cells, as scipy.ndimage computes it."""
    return int(TRUNCATE * float(sigma_cells) + 0.5)


def gaussian_kernel(sigma_cells: float) -> np.ndarray:
    """The 1-D kernel scipy.ndimage.gaussian_filter uses (normalized, radius :func:`kernel_radius`)."""
    r = kernel_radius(sigma_cells)
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma_cells)) ** 2)
    return k / k.sum()


def star_fraction(mask: SkyMask) -> float:
    """Share of the covered sky in star holes: holes with covered centers, area over covered area."""
    if len(mask.star_radii) == 0:
        return 0.0
    covered = mask.map_completeness(mask.star_centers) > 0
    area = 2 * np.pi * (1 - np.cos(np.radians(mask.star_radii[covered])))
    return float(area.sum() / (mask.area()["covered"] / (180 / np.pi) ** 2))


@dataclass
class View:
    """How one crop or box sees the survey: which mask, turned how, out to what distance.

    ``r_min``: nothing is observed at this distance or closer. ``thinned``: the
    tracers are a survey's own galaxies, which its incompleteness has already
    thinned, so every one of them is kept (outside star holes) and only weighted.
    """

    mask: str
    rotation: np.ndarray
    r_max: float
    r_min: float = 0.0
    thinned: bool = False


def uniform_hash(seed: int, ids: np.ndarray) -> np.ndarray:
    """A uniform number in [0, 1) for each (seed, tracer id): splitmix64 of the pair.

    Thinning draws come from this rather than from a sequential generator,
    so a tracer gets the same draw for a given seed however the tracers were
    selected (one crop, another crop, the whole box).
    """
    with np.errstate(over="ignore"):
        x = np.asarray(ids, np.uint64) + np.uint64(seed % 2 ** 63) * np.uint64(0x9E3779B97F4A7C15)
        x = (x + np.uint64(0x9E3779B97F4A7C15))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(2 ** 53)


class TracerIndex:
    """Tracers sorted into cubic bins, to find those in a box-aligned cube quickly.

    Each tracer keeps its id (its index in the arrays given), for
    :func:`uniform_hash`.
    """

    def __init__(self, pos: np.ndarray, mass: np.ndarray, box: float, bins: int = 16):
        self.box, self.bins = float(box), int(bins)
        b = np.clip((pos / self.box * bins).astype(np.int64), 0, bins - 1)
        key = (b[:, 0] * bins + b[:, 1]) * bins + b[:, 2]
        order = np.argsort(key, kind="stable")
        self.pos, self.mass = np.ascontiguousarray(pos[order]), np.ascontiguousarray(mass[order])
        self.ids = order.astype(np.int64)
        self.start = np.searchsorted(key[order], np.arange(bins ** 3 + 1))

    def __len__(self) -> int:
        return len(self.pos)

    def cube(self, lo, hi) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Positions, masses and ids with lo <= pos < hi on every axis (box units, no wrapping)."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        b0 = np.clip(np.floor(lo / self.box * self.bins).astype(int), 0, self.bins - 1)
        b1 = np.clip(np.floor(hi / self.box * self.bins).astype(int), 0, self.bins - 1)
        parts = []
        for i in range(b0[0], b1[0] + 1):
            for j in range(b0[1], b1[1] + 1):
                k0 = (i * self.bins + j) * self.bins
                parts.append(np.arange(self.start[k0 + b0[2]], self.start[k0 + b1[2] + 1]))
        idx = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        p = self.pos[idx]
        keep = np.all((p >= lo) & (p < hi), axis=1)
        return p[keep], self.mass[idx[keep]], self.ids[idx[keep]]


def observed_voxels(points: np.ndarray, masks: dict, view: View, box: float,
                    observer=(0.0, 0.0, 0.0)) -> np.ndarray:
    """True where a position (h^-1 Mpc, box frame) counts as observed (module docstring)."""
    d = np.asarray(points, np.float64) - np.asarray(observer, np.float64)
    r = np.linalg.norm(d, axis=-1)
    inside = np.all((points >= 0) & (points < box), axis=-1) & (r > view.r_min) & (r <= view.r_max)
    out = np.zeros(r.shape, bool)
    if inside.any():
        m = d[inside] @ np.asarray(view.rotation).T
        out[inside] = masks[view.mask].map_completeness(m) > 0
    return out


def observe_tracers(pos: np.ndarray, mass: np.ndarray, u: np.ndarray, masks: dict, view: View, box: float,
                    star_fractions: dict, observer=(0.0, 0.0, 0.0)):
    """The tracers the survey keeps and their weights, mass / (c (1 - f_star)).

    ``pos`` must lie inside the box; ``u`` is one uniform number per tracer
    (:func:`uniform_hash`): a tracer is kept if u < its completeness, or
    wherever the completeness is above 0 if ``view.thinned``.
    """
    d = np.asarray(pos, np.float64) - np.asarray(observer, np.float64)
    r = np.linalg.norm(d, axis=1)
    m = d @ np.asarray(view.rotation).T
    mask = masks[view.mask]
    c_map = mask.map_completeness(m)
    c = np.where(mask.in_star_hole(m), 0.0, c_map) if len(mask.star_radii) else c_map
    keep = (r > view.r_min) & (r <= view.r_max) & ((c > 0) if view.thinned else (u < c))
    w = mass[keep] / (c_map[keep].astype(np.float64) * (1.0 - star_fractions[view.mask]))
    return pos[keep], w


def fill_tracers(lo, hi, number_density: float, mass_pool: np.ndarray, masks: dict, view: View,
                 box: float, rng: np.random.Generator, observer=(0.0, 0.0, 0.0)):
    """Poisson tracers at ``number_density`` in the cube [lo, hi) wherever nothing is observed.

    Masses are drawn from ``mass_pool`` (the real tracers' masses).
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = rng.poisson(number_density * np.prod(hi - lo))
    p = lo + rng.random((n, 3)) * (hi - lo)
    p = p[~observed_voxels(p, masks, view, box, observer)]
    return p, rng.choice(mass_pool, size=len(p))


def cic_local(pos_cells: np.ndarray, weights: np.ndarray, shape) -> np.ndarray:
    """Cloud-in-cell onto a grid of ``shape`` whose point i sits at local cell coordinate i.

    No wrapping: weight that would land outside the grid is dropped. float64.
    """
    shape = tuple(int(s) for s in shape)
    grid = np.zeros(int(np.prod(shape)), np.float64)
    if len(pos_cells) == 0:
        return grid.reshape(shape)
    i0 = np.floor(pos_cells).astype(np.int64)
    d = pos_cells - i0
    for dx in (0, 1):
        wx = d[:, 0] if dx else 1 - d[:, 0]
        for dy in (0, 1):
            wy = d[:, 1] if dy else 1 - d[:, 1]
            for dz in (0, 1):
                wz = d[:, 2] if dz else 1 - d[:, 2]
                ix, iy, iz = i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz
                ok = (ix >= 0) & (ix < shape[0]) & (iy >= 0) & (iy < shape[1]) & (iz >= 0) & (iz < shape[2])
                flat = (ix[ok] * shape[1] + iy[ok]) * shape[2] + iz[ok]
                grid += np.bincount(flat, weights=(weights * wx * wy * wz)[ok], minlength=grid.size)
    return grid.reshape(shape)


def _grid_points(origin_cells, shape, cell):
    """Positions (h^-1 Mpc) of the grid points of a block starting at origin_cells, (..., 3)."""
    axes = [(origin_cells[a] + np.arange(shape[a])) * cell for a in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def build_block(pos, weights, origin_cells, shape, cell, box, masks, view, sigma_cells, fill,
                observer=(0.0, 0.0, 0.0), chunk: int = 16):
    """Raw density, smoothed density and coverage on a block of grid points (float64, float64, bool).

    ``pos``/``weights``: every tracer that can reach the block (observed
    ones weighted, fill tracers included), in h^-1 Mpc. The block's smoothed
    values use only the block (zero beyond it), so a caller wanting exact
    values in a region pads it by :func:`kernel_radius` cells on each side.
    """
    shape = tuple(int(s) for s in shape)
    local = np.asarray(pos, np.float64) / cell - np.asarray(origin_cells, np.float64)
    raw = cic_local(local, np.asarray(weights, np.float64), shape)
    cover = np.zeros(shape, bool)
    for i in range(0, shape[0], chunk):
        sub = (shape[0] if i + chunk > shape[0] else i + chunk) - i
        pts = _grid_points((origin_cells[0] + i, origin_cells[1], origin_cells[2]),
                           (sub, shape[1], shape[2]), cell)
        cover[i:i + sub] = observed_voxels(pts, masks, view, box, observer)
    if fill == "random":
        smooth = ndimage.gaussian_filter(raw, sigma_cells, mode="constant", cval=0.0, truncate=TRUNCATE)
    elif fill == "empty":
        raw = raw * cover
        num = ndimage.gaussian_filter(raw, sigma_cells, mode="constant", cval=0.0, truncate=TRUNCATE)
        den = ndimage.gaussian_filter(cover.astype(np.float64), sigma_cells, mode="constant", cval=0.0,
                                      truncate=TRUNCATE)
        smooth = np.divide(num, den, out=np.zeros_like(num), where=den > 0) * cover
    else:
        raise ValueError("fill must be 'empty' or 'random'")
    return raw, smooth, cover


def gather_tracers(index: TracerIndex, origin, crop: int, rad: int, cell: float, box: float, masks: dict,
                   view: View, fill: str, seed: int, rng: np.random.Generator, star_fractions: dict,
                   observer=(0.0, 0.0, 0.0)):
    """The weighted tracers (observed and fill) that reach a crop padded by ``rad`` cells.

    Returns (positions in h^-1 Mpc, weights, block origin in cells, block side).
    Thinning uses :func:`uniform_hash` with ``seed``; the fill uses ``rng``.
    """
    o = np.asarray(origin, np.int64) - rad
    g = crop + 2 * rad
    lo, hi = (o - 1) * cell, (o + g) * cell             # tracers that can reach the block's points
    p, m, ids = index.cube(np.maximum(lo, 0.0), np.minimum(hi, box))
    p, w = observe_tracers(p, m, uniform_hash(seed, ids), masks, view, box, star_fractions, observer)
    if fill == "random":
        fp, fm = fill_tracers(lo, hi, len(index) / box ** 3, index.mass, masks, view, box, rng, observer)
        p, w = np.concatenate([p, fp]), np.concatenate([w, fm])
    return p, w, o, g


def crop_reference(index: TracerIndex, origin, crop: int, cell: float, box: float, masks: dict, view: View,
                   sigma_cells: float, fill: str, seed: int, rng: np.random.Generator, star_fractions: dict,
                   observer=(0.0, 0.0, 0.0)):
    """One crop built in NumPy from the same tracers the sampler uses (:func:`gather_tracers`).

    Returns (raw, smooth, coverage) of shape (crop,) * 3, raw and smooth as
    unnormalized densities (float64). For the ``wide`` channel, call it with
    ``inputs.WIDE_FACTOR`` times the smoothing: the smoothed field returned is
    the wide one.
    """
    rad = kernel_radius(sigma_cells)
    p, w, o, g = gather_tracers(index, origin, crop, rad, cell, box, masks, view, fill, seed, rng,
                                star_fractions, observer)
    raw, smooth, cover = build_block(p, w, o, (g, g, g), cell, box, masks, view, sigma_cells, fill, observer)
    s = slice(rad, rad + crop)
    return raw[s, s, s], smooth[s, s, s], cover[s, s, s]


def masked_box(pos, mass, n: int, box: float, masks: dict, view: View, sigma_cells: float, fill: str,
               seed: int, rng: np.random.Generator, star_fractions: dict, observer=(0.0, 0.0, 0.0)):
    """A whole box seen through the survey: (raw, smooth, coverage), (n,) * 3.

    float32 raw and smooth densities (unnormalized), bool coverage. The box
    is padded by the kernel radius so the smoothing near the faces sees the
    fill (random) or the unobserved outside (empty), exactly as a crop does.
    Thinning uses :func:`uniform_hash` with ``seed`` and the tracers' indices
    as ids, so it matches crops drawn with the same seed.
    """
    rad = kernel_radius(sigma_cells)
    p, w = observe_tracers(np.asarray(pos, np.float64), np.asarray(mass, np.float64),
                           uniform_hash(seed, np.arange(len(pos))), masks, view, box, star_fractions, observer)
    if fill == "random":
        lo, hi = np.full(3, -(rad + 1) * box / n), np.full(3, (n + rad) * box / n)
        fp, fm = fill_tracers(lo, hi, len(pos) / box ** 3, np.asarray(mass), masks, view, box, rng, observer)
        p, w = np.concatenate([p, fp]), np.concatenate([w, fm])
    g = n + 2 * rad
    raw, smooth, cover = build_block(p, w, (-rad,) * 3, (g, g, g), box / n, box, masks, view, sigma_cells, fill,
                                     observer)
    s = slice(rad, rad + n)
    return raw[s, s, s].astype(np.float32), smooth[s, s, s].astype(np.float32), cover[s, s, s]


def observed_fraction(origin, crop: int, cell: float, box: float, masks: dict, view: View, samples: int = 8,
                      observer=(0.0, 0.0, 0.0)) -> float:
    """Share of a crop's voxels observed, estimated on samples^3 evenly spaced grid points."""
    idx = np.asarray(origin)[:, None] + ((np.arange(samples) + 0.5) * crop / samples).astype(np.int64)[None]
    pts = np.stack(np.meshgrid(idx[0] * cell, idx[1] * cell, idx[2] * cell, indexing="ij"), axis=-1)
    return float(observed_voxels(pts, masks, view, box, observer).mean())
