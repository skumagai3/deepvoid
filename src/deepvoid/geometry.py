"""Line-of-sight input channels for redshift-space inputs seen by one observer.

With a radial line of sight (a survey, or ``observe.radial_view``), the
direction of the redshift-space distortions changes from voxel to voxel. A
network that sees random crops cannot know that direction, so it is given
as extra input channels, in the spirit of CoordConv (Liu et al. 2018, which
adds coordinate channels so a convolution can depend on position). Here the
channels are relative to the observer, not to the crop:

- r_hat_x, r_hat_y, r_hat_z: unit vector from the observer to the grid point;
- r_std: the distance r, standardized with the mean and standard deviation
  of r over the training slab (saved with the run and reused unchanged at
  prediction time, so a value always means the same distance).

Grid point (i, j, k) sits at (i, j, k) * cell, as in ``grid.cic``.
For an observer inside the box, positions are measured from the observer
modulo the box, in the octant x, y, z >= 0 seen from it (as
``observe.to_redshift_space_radial``), so a tile that wraps around the box
gets the values of the voxels' stored positions. At the observer itself
r_hat is 0. For an observer outside the box (``observe.outside_view``), the
observer sees one copy of the box: positions are measured from it without
wrapping.

The TensorFlow version used for training crops is in ``pipeline.py``; this
module is NumPy only.

Glued faces: after a radial view of a periodic box, the planes through the
observer (where positions relative to it wrap from the box size back to 0)
join voxels whose redshift-space positions do not match. Training crops
never cross them; ``face_distance_masks`` marks voxels by their distance to
the nearest such plane, for scoring near and far from them.
"""

from __future__ import annotations

import numpy as np

N_CHANNELS = 4


def observer_outside(observer, box_size: float) -> bool:
    """Whether ``observer`` lies outside the box [0, box_size)^3."""
    o = np.asarray(observer, dtype=np.float64)
    return not bool(np.all((o >= 0) & (o < box_size)))


def relative_positions(i, j, k, n: int, box_size: float, observer=(0.0, 0.0, 0.0)):
    """Grid-point positions minus the observer, broadcast over i, j, k.

    Modulo the box for an observer inside it; without wrapping for an
    observer outside it (module docstring).
    """
    cell = box_size / n
    obs = np.asarray(observer, dtype=np.float64)
    out = [np.asarray(a, np.float64) * cell - o for a, o in zip((i, j, k), obs)]
    if not observer_outside(obs, box_size):
        out = [a % box_size for a in out]
    return tuple(out)


def line_of_sight_channels(i, j, k, n: int, box_size: float, r_mean: float, r_std: float,
                           observer=(0.0, 0.0, 0.0), distance: bool = True) -> np.ndarray:
    """The channels on the grid points (i x j x k), shape (len(i), len(j), len(k), 4).

    ``i``, ``j``, ``k`` are 1-D index arrays (for example a tile's wrapped
    indices); the output is their outer product, float32. With
    ``distance=False`` only the three unit-vector channels (last axis 3).
    """
    if not r_std > 0:
        raise ValueError("r_std must be positive")
    i, j, k = (np.asarray(a).reshape(-1) for a in (i, j, k))
    x, y, z = relative_positions(i[:, None, None], j[None, :, None], k[None, None, :],
                                 n, box_size, observer)
    x, y, z = np.broadcast_arrays(x, y, z)
    r = np.sqrt(x * x + y * y + z * z)
    inv = np.divide(1.0, r, out=np.zeros_like(r), where=r > 0)
    parts = [x * inv, y * inv, z * inv] + ([(r - r_mean) / r_std] if distance else [])
    return np.stack(parts, axis=-1).astype(np.float32)


def distance_stats(n: int, box_size: float, mask_slices=None, observer=(0.0, 0.0, 0.0),
                   chunk: int = 32, mask: np.ndarray | None = None) -> dict:
    """Mean and standard deviation of r over the grid points of a region.

    ``mask_slices`` is a tuple of three slices (the training slab), default
    the whole box; or ``mask``, a boolean (n, n, n) array (a training
    wedge). Accumulated in float64 over chunks of the first axis.
    """
    if mask is not None:
        total, total2, count = 0.0, 0.0, 0
        idx = np.arange(n)
        for a in range(0, n, chunk):
            x, y, z = relative_positions(idx[a:a + chunk, None, None], idx[None, :, None],
                                         idx[None, None, :], n, box_size, observer)
            r2 = (x * x + y * y + z * z)[mask[a:a + chunk]]
            total += float(np.sqrt(r2).sum())
            total2 += float(r2.sum())
            count += r2.size
        mean = total / count
        return {"r_mean": mean, "r_std": float(np.sqrt(max(total2 / count - mean * mean, 0.0)))}
    sl = mask_slices or (slice(None),) * 3
    idx = [np.arange(n)[s] for s in sl]
    total, total2, count = 0.0, 0.0, 0
    for a in range(0, len(idx[0]), chunk):
        x, y, z = relative_positions(idx[0][a:a + chunk, None, None], idx[1][None, :, None],
                                     idx[2][None, None, :], n, box_size, observer)
        r2 = x * x + y * y + z * z
        r = np.sqrt(r2)
        total += float(r.sum())
        total2 += float(r2.sum())
        count += r.size
    mean = total / count
    return {"r_mean": mean, "r_std": float(np.sqrt(max(total2 / count - mean * mean, 0.0)))}


def face_distance_masks(n: int, box_size: float, edges, observer=(0.0, 0.0, 0.0)) -> dict:
    """Boolean (n, n, n) masks of grid points by distance to the box edge.

    The box edge of a radial view: the three planes through the observer,
    where the position relative to it wraps; with the observer at a corner,
    the box faces, which are the edges of the observed volume. Distance is
    to the nearest of them on either side (in a periodic box, a plane at
    x = 0 is also the face at x = box size). For an observer outside the
    box, the box faces themselves. ``edges`` are increasing
    distances in box units, starting at 0; the last band is open, e.g.
    ``(0, 10, 20)`` gives the bands "0-10", "10-20" and ">=20". A grid point
    at distance d is in [a, b) if a <= d < b.
    """
    edges = [float(e) for e in edges]
    if not edges or edges[0] != 0 or any(b <= a for a, b in zip(edges, edges[1:])):
        raise ValueError("edges must start at 0 and increase")
    idx = np.arange(n)
    if observer_outside(observer, box_size):
        observer = (0.0, 0.0, 0.0)     # the edges of its one copy of the box are the box faces
    per_axis = []
    for a in range(3):
        rel = relative_positions(idx, idx, idx, n, box_size, observer)[a]
        per_axis.append(np.minimum(rel, box_size - rel))
    shape = [(-1, 1, 1), (1, -1, 1), (1, 1, -1)]

    def at_least(d):   # every axis at least d from its plane
        m = np.ones((n, n, n), dtype=bool)
        for a in range(3):
            m &= (per_axis[a] >= d).reshape(shape[a])
        return m

    masks, bounds = {}, edges + [np.inf]
    for lo, hi in zip(bounds, bounds[1:]):
        name = f">={lo:g}" if np.isinf(hi) else f"{lo:g}-{hi:g}"
        masks[name] = at_least(lo) & ~at_least(hi) if np.isfinite(hi) else at_least(lo)
    return masks
