"""Voids in a survey's predicted classes, on the survey's own bounding box.

The void voxels of a :class:`~deepvoid.survey_predict.SurveyClasses` are split into
voids as in ``voids.py``: distance to structure, basins around its peaks,
neighbors merged at a depth Δ. A survey adds three things:

- everything unobserved counts as structure, so no void crosses the survey's edge;
- narrow gaps in the survey would then cut voids apart that have the same class
  on both sides. :func:`fill_narrow_gaps` gives those voxels the class of the
  nearest observed one and leaves wide gaps and the outer edge alone;
- the volume is large, so the classes can be put on coarser voxels first
  (:func:`coarsen`).

NumPy and SciPy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import voids as V
from .labels import IGNORE, VOID


@dataclass
class VoidGrid:
    """Void voxels and observed voxels; voxel (i, j, k) is centered at ``origin + (i, j, k) * step`` (h^-1 Mpc)."""

    void: np.ndarray
    observed: np.ndarray
    origin: np.ndarray
    step: float

    def index(self, pos) -> tuple[np.ndarray, np.ndarray]:
        """Nearest voxel of each position, and whether it is on the grid (index 0 where it isn't)."""
        i = np.rint((np.asarray(pos, np.float64) - self.origin) / self.step).astype(np.int64)
        ok = np.all((i >= 0) & (i < self.void.shape), axis=-1)
        return np.where(ok[..., None], i, 0), ok

    def at(self, values: np.ndarray, pos, off=0) -> np.ndarray:
        """``values`` (an array on this grid) at the voxel nearest each position; ``off`` outside the grid."""
        i, ok = self.index(pos)
        return np.where(ok, values[i[..., 0], i[..., 1], i[..., 2]], off)


def coarsen(classes: np.ndarray, first, cell: float, factor: int = 2) -> VoidGrid:
    """Void and observed voxels on voxels ``factor`` times larger.

    A large voxel is observed if at least half of its small ones are, and void
    if more than half of its observed ones are void: a tie counts as structure,
    which keeps a wall that fills half of it.
    """
    f = int(factor)
    shape = tuple(-(-s // f) for s in classes.shape)
    void, observed = np.zeros(shape, bool), np.zeros(shape, bool)
    for i in range(shape[0]):
        slab = classes[i * f:(i + 1) * f]
        pad = [(0, f - slab.shape[0])] + [(0, n * f - s) for n, s in zip(shape[1:], classes.shape[1:])]
        slab = np.pad(slab, pad, constant_values=IGNORE).reshape(f, shape[1], f, shape[2], f)
        n_seen = (slab != IGNORE).sum(axis=(0, 2, 4))
        n_void = (slab == VOID).sum(axis=(0, 2, 4))
        observed[i] = 2 * n_seen >= f ** 3
        void[i] = observed[i] & (2 * n_void > n_seen)
    return VoidGrid(void, observed, (np.asarray(first, np.float64) + 0.5 * (f - 1)) * cell, cell * f)


def fill_narrow_gaps(grid: VoidGrid, width: float) -> VoidGrid:
    """The grid with unobserved gaps up to about ``width`` h^-1 Mpc across filled from the nearest observed voxel.

    The gaps are what a morphological closing of the observed volume with a
    ball of radius ``width / 2`` adds. A gap wider than the ball stays open, and
    so does the outer edge, except in notches narrower than ``width``.
    """
    if width <= 0:
        return grid
    r = 0.5 * width / grid.step
    pad = int(np.ceil(r)) + 1
    seen = np.pad(grid.observed, pad)
    near = ndimage.distance_transform_edt(~seen) <= r                 # dilated by the ball
    closed = ndimage.distance_transform_edt(near) > r                 # and eroded by it
    closed = closed[(slice(pad, -pad),) * 3] | grid.observed
    gaps = closed & ~grid.observed
    if not gaps.any():
        return grid
    source = ndimage.distance_transform_edt(~grid.observed, return_distances=False, return_indices=True)
    void = grid.void.copy()
    void[gaps] = grid.void[tuple(s[gaps] for s in source)]
    return VoidGrid(void, closed, grid.origin, grid.step)


def split_voids(grid: VoidGrid, persistence: float, min_radius: float) -> tuple[np.ndarray, np.ndarray]:
    """(void id of every voxel, distance to structure in h^-1 Mpc); id 0 is no void.

    As ``voids.distance_voids`` with everything unobserved or off the grid as
    structure: basins merge where the smaller one's center radius exceeds the
    throat between them by at most ``persistence``, and voids whose largest
    empty sphere is smaller than ``min_radius`` are dropped.
    """
    void = np.pad(grid.void & grid.observed, 1)                       # a border of structure: nothing wraps around
    distance = (ndimage.distance_transform_edt(void) * grid.step).astype(np.float32)
    basins = V.ascent_basins(distance, void)[0]
    labels = V.cut_tree(basins, V.merge_tree(basins, distance), persistence, distance=distance, min_radius=min_radius)
    core = (slice(1, -1),) * 3
    return labels[core].astype(np.int32), distance[core]


def survey_catalog(labels: np.ndarray, grid: VoidGrid) -> dict:
    """Per void: ``volume``, ``r_eff``, ``center`` (volume-weighted, h^-1 Mpc from the observer) and ``edge``.

    ``edge``: True if one of the void's voxels touches a voxel that isn't observed
    (faces only), so the survey's edge may have cut the void short.
    """
    n = int(labels.max())
    count = np.bincount(labels.ravel(), minlength=n + 1).astype(np.float64)
    center = np.zeros((n + 1, 3))
    for a, size in enumerate(labels.shape):
        moved = np.moveaxis(labels, a, 0)
        for i in range(size):
            center[:, a] += i * np.bincount(moved[i].ravel(), minlength=n + 1)
    center = center[1:] / np.maximum(count[1:, None], 1) * grid.step + grid.origin
    seen = np.pad(grid.observed, 1)
    inner = ndimage.binary_erosion(seen)[(slice(1, -1),) * 3]
    edge = np.zeros(n + 1, bool)
    edge[np.unique(labels[~inner])] = True
    volume = count[1:] * grid.step ** 3
    return {"volume": volume, "r_eff": (3 * volume / (4 * np.pi)) ** (1 / 3), "center": center, "edge": edge[1:]}


def paint_spheres(centers, radii, ids, grid: VoidGrid) -> np.ndarray:
    """Void ids (int32, 0: none) from the spheres that make up each void, such as VoidFinder's.

    ``ids`` start at 1. Where voids overlap, a voxel keeps the lowest id.
    """
    out = np.zeros(grid.void.shape, np.int32)
    centers, radii, ids = np.asarray(centers, float), np.asarray(radii, float), np.asarray(ids, np.int64)
    if len(ids) and ids.min() < 1:
        raise ValueError("ids start at 1; 0 means no void")
    for k in np.argsort(ids, kind="stable"):
        c, r = (centers[k] - grid.origin) / grid.step, radii[k] / grid.step
        lo = np.maximum(np.ceil(c - r).astype(int), 0)
        hi = np.minimum(np.floor(c + r).astype(int) + 1, out.shape)
        if (lo >= hi).any():
            continue
        d = [(np.arange(a, b) - x) ** 2 for a, b, x in zip(lo, hi, c)]
        inside = d[0][:, None, None] + d[1][None, :, None] + d[2][None, None, :] <= r * r
        block = out[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        block[inside & (block == 0)] = ids[k]
    return out
