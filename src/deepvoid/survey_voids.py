"""Voids in a survey's predicted classes, on the survey's own bounding box.

The void voxels of a :class:`~deepvoid.survey_predict.SurveyClasses` are split into
voids as in ``voids.py``: distance to structure, basins around its peaks,
neighbors merged at a depth Δ. A survey adds three things:

- everything unobserved counts as structure, so no void crosses the survey's edge;
- narrow gaps in the survey would then cut voids apart that have the same class
  on both sides. :func:`fill_narrow_gaps` gives those voxels the class of the
  nearest observed one and leaves wide gaps and the outer edge alone;
- the box around a survey can hold close to a billion voxels, so the arrays are
  worked through in slabs along the first axis. The voids are the same as on the
  whole array at once (tested). :func:`coarsen` makes larger voxels if wanted.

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


def _edt(mask: np.ndarray, **kw):
    # distance to the nearest False voxel, in voxels; infinite if there is none
    return np.full(mask.shape, np.inf) if mask.all() else ndimage.distance_transform_edt(mask, **kw)


def _slabs(n: int, slab: int):
    return ((lo, min(lo + slab, n)) for lo in range(0, n, slab))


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


def fill_narrow_gaps(grid: VoidGrid, width: float, slab: int = 64) -> VoidGrid:
    """The grid with unobserved gaps up to about ``width`` h^-1 Mpc across filled from the nearest observed voxel.

    The gaps are what a morphological closing of the observed volume with a
    ball of radius ``width / 2`` adds. A gap wider than the ball stays open, and
    so does the outer edge, except in notches narrower than ``width``.
    """
    if width <= 0:
        return grid
    r = 0.5 * width / grid.step
    pad = int(np.ceil(r)) + 1
    halo = 2 * pad                                                     # reach of the dilation plus the erosion
    seen, void = grid.observed, grid.void.copy()
    closed = seen.copy()
    for lo, hi in _slabs(len(seen), slab):
        a, b = max(lo - halo, 0), min(hi + halo, len(seen))
        s = np.pad(seen[a:b], pad)
        if not s.any():
            continue
        d, source = ndimage.distance_transform_edt(~s, return_indices=True)
        inner = _edt(d <= r) > r                                       # dilated by the ball, then eroded by it
        del d
        core = (slice(pad + lo - a, pad + hi - a), slice(pad, -pad), slice(pad, -pad))
        gaps = inner[core] & ~seen[lo:hi]
        i, j, k = (x[core][gaps] - pad for x in source)
        void[lo:hi][gaps] = grid.void[i + a, j, k]
        closed[lo:hi] |= gaps
    return VoidGrid(void, closed, grid.origin, grid.step)


def _distance(void: np.ndarray, slab: int) -> np.ndarray:
    """Distance of every void voxel to the nearest voxel that isn't void or is off the grid, in voxels (float32)."""
    out = np.zeros(void.shape, np.float32)
    n, halo = len(void), 32
    for lo, hi in _slabs(n, slab):
        if not void[lo:hi].any():
            continue
        while True:
            a, b = max(lo - halo, 0), min(hi + halo, n)
            block = np.pad(void[a:b], ((a == 0, b == n), (1, 1), (1, 1)))
            d = _edt(block)[lo - a + (a == 0):hi - a + (a == 0), 1:-1, 1:-1]
            # right if no structure beyond the block can be closer than what was found inside it
            if (a == 0 and b == n) or d.max() <= halo:
                break
            halo *= 2
        out[lo:hi] = d
    return out


def _basins(distance: np.ndarray, void: np.ndarray, slab: int) -> tuple[np.ndarray, np.ndarray]:
    """``voids.ascent_basins`` without wrapping, kept for the void voxels only.

    Returns the basin (1..n) of every void voxel in array order, and the
    distance at each basin's peak (index = basin, index 0 unused).
    """
    n0 = len(void)
    start = np.r_[0, np.cumsum([np.count_nonzero(v) for v in void])]       # void voxels before each layer
    itype = np.int32 if start[-1] < 2 ** 31 else np.int64
    ptr = np.empty(start[-1], itype)
    for lo, hi in _slabs(n0, slab):
        a, b = max(lo - 1, 0), min(hi + 1, n0)
        ends = ((lo == 0, hi == n0), (1, 1), (1, 1))
        v = np.pad(void[a:b], ends)
        f = np.where(v, np.pad(distance[a:b], ends), -np.inf).astype(np.float32)
        rank = (np.cumsum(v.ravel(), dtype=np.int64) - 1 + start[a]).reshape(v.shape).astype(itype)
        core = (slice(1, -1),) * 3
        best, up = f[core].copy(), rank[core].copy()
        for off in V._OFFSETS:
            view = tuple(slice(1 + o, s - 1 + o) for o, s in zip(off, f.shape))
            higher = f[view] > best
            best[higher] = f[view][higher]
            up[higher] = rank[view][higher]
        ptr[start[lo]:start[hi]] = up[v[core]]
    while True:                                                            # follow the pointers to the peaks
        nxt = ptr[ptr]
        if np.array_equal(nxt, ptr):
            break
        ptr = nxt
    root = ptr == np.arange(len(ptr), dtype=itype)
    label = np.cumsum(root, dtype=itype)                                   # at a peak: its basin's id
    peak = np.r_[np.float32(0), distance[void][root]]
    return label[ptr], peak


def _throats(basin: np.ndarray, distance: np.ndarray, void: np.ndarray, slab: int):
    """``voids._pair_saddles`` without wrapping, from the basins of the void voxels."""
    n = int(basin.max(initial=0))
    start = np.r_[0, np.cumsum([np.count_nonzero(v) for v in void])]
    keys, vals = [np.zeros(0, np.int64)], [np.zeros(0, np.float32)]
    for lo, hi in _slabs(len(void), slab):
        b = min(hi + 1, len(void))
        lab = np.zeros(void[lo:b].shape, basin.dtype)
        lab[void[lo:b]] = basin[start[lo]:start[b]]
        f, m = distance[lo:b], hi - lo
        k, v = [], []
        for one, two in (((slice(0, b - lo - 1),), (slice(1, None),)),
                         ((slice(0, m), slice(0, -1)), (slice(0, m), slice(1, None))),
                         ((slice(0, m), slice(None), slice(0, -1)), (slice(0, m), slice(None), slice(1, None)))):
            p, q = lab[one], lab[two]
            sel = (p != q) & (p > 0) & (q > 0)
            p, q = p[sel].astype(np.int64), q[sel].astype(np.int64)
            k.append(np.minimum(p, q) * (n + 1) + np.maximum(p, q))
            v.append(np.minimum(f[one][sel], f[two][sel]))
        k, v = _widest(np.concatenate(k), np.concatenate(v))
        keys.append(k)
        vals.append(v)
    k, v = _widest(np.concatenate(keys), np.concatenate(vals))
    return k // (n + 1), k % (n + 1), v


def _widest(keys, vals):
    # the largest value of each key, keys sorted
    if not len(keys):
        return keys, vals
    order = np.argsort(keys, kind="stable")
    keys, vals = keys[order], vals[order]
    first = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
    return keys[first], np.maximum.reduceat(vals, first)


def split_voids(grid: VoidGrid, persistence: float, min_radius: float, slab: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """(void id of every voxel, distance to structure in h^-1 Mpc); id 0 is no void.

    As ``voids.distance_voids`` with everything unobserved or off the grid as
    structure: basins merge where the smaller one's center radius exceeds the
    throat between them by at most ``persistence``, and voids whose largest
    empty sphere is smaller than ``min_radius`` are dropped. ``slab``: layers
    worked on at a time; it changes the memory used, not the voids.
    """
    void = grid.void & grid.observed
    labels = np.zeros(void.shape, np.int32)
    distance = _distance(void, slab)
    distance *= grid.step
    if not void.any():
        return labels, distance
    basin, peak = _basins(distance, void, slab)
    n = len(peak) - 1
    _, hist, pairs = V._merge_pairs(peak, *_throats(basin, distance, void, slab), lambda s, pa, pb: True)
    tree = {"child_edge": pairs[:, 2], "parent_edge": pairs[:, 3], "child_peak": hist[:, 0], "pass_": hist[:, 1],
            "persistence": hist[:, 0] - hist[:, 1]}
    roots = V._cut_roots(n, tree, V.merge_mask(tree, persistence))
    radius = np.zeros(n + 1)
    np.maximum.at(radius, roots, peak)                                     # largest empty sphere of each void
    kept = np.unique(roots[1:])
    kept = kept[radius[kept] >= min_radius]
    ids = np.zeros(n + 1, np.int32)
    ids[kept] = np.arange(1, len(kept) + 1)
    labels[void] = ids[roots][basin]
    return labels, distance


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
    edge[labels[~inner & (labels > 0)]] = True
    volume = count[1:] * grid.step ** 3
    return {"volume": volume, "r_eff": (3 * volume / (4 * np.pi)) ** (1 / 3), "center": center, "edge": edge[1:]}


def survey_edge(mask: np.ndarray, grid: VoidGrid):
    """KD-tree of the voxels just outside ``mask`` (an array on the grid): ``.query(pos)[0]`` is the distance to its edge."""
    from scipy.spatial import cKDTree
    m = np.pad(np.asarray(mask, bool), 1)                              # the end of the grid is an edge too
    outside = np.argwhere(ndimage.binary_dilation(m) & ~m) - 1
    return cKDTree(grid.origin + outside * grid.step)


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


def _shell_points(rng, center, radius: float, edges: np.ndarray, n: int) -> np.ndarray:
    # n random points, uniform in volume, in each shell around a void: (shells * n, 3)
    m, lo, hi = len(edges) - 1, edges[:-1, None] ** 3, edges[1:, None] ** 3
    u = rng.normal(size=(m, n, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    d = np.cbrt(lo + (hi - lo) * rng.random((m, n))) * radius
    return (center + u * d[..., None]).reshape(-1, 3)


def galaxy_profile(centers, radii, pos, expected, density: float, edges, n_points: int = 200,
                   n_bootstrap: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean galaxy density around void centers over the survey's mean, and its standard error.

    ``edges``: shells in units of each void's radius. ``expected``: function of
    positions giving the share of galaxies the survey would have there (the
    completeness; 0 where nothing was observed). ``pos``: the survey's galaxies,
    where ``expected`` is above 0. ``density``: galaxies per (h^-1 Mpc)^3 where it is 1.

    A void's shell has N galaxies in a volume V of which the share f is observed
    (from ``n_points`` random points per shell). The profile is the sum of N / V over
    the voids divided by the sum of ``density`` * f: the plain mean over voids where
    everything was observed, and a mean weighted by the observed share where it wasn't.
    The error is the scatter of the profile over voids drawn again with replacement.
    """
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    centers, radii, edges = np.asarray(centers, float), np.asarray(radii, float), np.asarray(edges, float)
    tree, pos, m = cKDTree(pos), np.asarray(pos, float), len(edges) - 1
    found, seen = np.zeros((len(radii), m)), np.zeros((len(radii), m))
    for i, (c, r) in enumerate(zip(centers, radii)):
        near = pos[tree.query_ball_point(c, edges[-1] * r)]
        volume = 4 / 3 * np.pi * np.diff((edges * r) ** 3)
        found[i] = np.histogram(np.linalg.norm(near - c, axis=1) / r, edges)[0] / volume
        seen[i] = np.asarray(expected(_shell_points(rng, c, r, edges, n_points)), float).reshape(m, n_points).mean(axis=1)

    def ratio(pick):
        with np.errstate(invalid="ignore", divide="ignore"):
            return found[pick].sum(axis=0) / (density * seen[pick].sum(axis=0))

    draws = np.array([ratio(rng.integers(len(radii), size=len(radii))) for _ in range(n_bootstrap)])
    return ratio(slice(None)), draws.std(axis=0)


def field_profile(centers, radii, field, inside, edges, n_points: int = 200,
                  n_bootstrap: int = 200, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean of a field (a density over the mean, say) around void centers, and its standard error.

    ``field`` and ``inside``: functions of positions, the field's value and
    whether the place counts. ``edges``: shells in units of each void's radius.
    The profile is the plain mean over voids where all of a shell counts and a
    mean weighted by the share that does where it doesn't, as in
    :func:`galaxy_profile`; the error comes from drawing the voids again with
    replacement.
    """
    rng = np.random.default_rng(seed)
    centers, radii, edges = np.asarray(centers, float), np.asarray(radii, float), np.asarray(edges, float)
    m = len(edges) - 1
    total, seen = np.zeros((len(radii), m)), np.zeros((len(radii), m))
    for i, (c, r) in enumerate(zip(centers, radii)):
        p = _shell_points(rng, c, r, edges, n_points)
        on = np.asarray(inside(p), bool)
        values = np.zeros(len(p))
        values[on] = field(p[on])
        total[i] = values.reshape(m, n_points).mean(axis=1)
        seen[i] = on.reshape(m, n_points).mean(axis=1)

    def ratio(pick):
        with np.errstate(invalid="ignore", divide="ignore"):
            return total[pick].sum(axis=0) / seen[pick].sum(axis=0)

    draws = np.array([ratio(rng.integers(len(radii), size=len(radii))) for _ in range(n_bootstrap)])
    return ratio(slice(None)), draws.std(axis=0)
