"""Thin structure in a label grid: walls and filaments with void close on both sides.

A voxel of one of the chosen classes is *thin* at thickness T (cells) if,
along at least one grid axis, the unbroken run of non-void voxels through it
(between the nearest void voxel on each side) is at most T cells long. A
layer at most T cells thick along an axis is tagged in full; a thicker one
not at all. A layer tilted against the grid looks thicker along an axis than
along its normal, by up to a factor sqrt(3) for the axis closest to the
normal, so every layer at most T / sqrt(3) cells thick is tagged whatever
its orientation, and layers along the axes up to T cells.

The run counts every non-void class, so a thin wall that meets a filament is
measured together with it: the test is how far apart the voids on either
side are. The box is periodic. Since the test uses all three axes and both
directions, tagging commutes with the 48 symmetries of the cube: tagging a
rotated label grid gives the rotated tag.

Used by the thin-wall loss weighting (``training.loss.thin_wall``,
``pipeline.CropSampler``) and to score how well models keep thin walls
(:func:`thin_scores`). NumPy only.
"""

from __future__ import annotations

import numpy as np

from .labels import CLASS_NAMES, VOID


def thickness_cells(thickness_mpc: float, cell_mpc: float) -> int:
    """A thickness in h^-1 Mpc as a whole number of cells (at least 1)."""
    if not thickness_mpc > 0 or not cell_mpc > 0:
        raise ValueError("thickness and cell size must be positive")
    return max(1, int(round(thickness_mpc / cell_mpc)))


def class_ids(names) -> list[int]:
    """Class ids for class names ("wall", "filament", ...)."""
    bad = [c for c in names if c not in CLASS_NAMES]
    if bad:
        raise ValueError(f"unknown classes {bad}; known: {list(CLASS_NAMES)}")
    return [CLASS_NAMES.index(c) for c in names]


def thin_structure(labels: np.ndarray, thickness: int, classes=(1, 2)) -> np.ndarray:
    """Boolean grid: True at voxels of ``classes`` whose run of non-void voxels
    along some axis is at most ``thickness`` cells long (periodic box)."""
    labels = np.asarray(labels)
    if labels.ndim != 3:
        raise ValueError(f"need a 3D label grid, got shape {labels.shape}")
    thickness = int(thickness)
    if thickness < 1:
        raise ValueError("thickness must be at least 1 cell")
    if VOID in classes:
        raise ValueError("void cannot be thin structure")
    void = labels == VOID
    far = thickness + 1                 # "no void within thickness cells"
    thin = np.zeros(labels.shape, bool)
    for axis in range(3):
        # steps to the nearest void voxel before and after each voxel, capped at `far`
        before = np.full(labels.shape, far, np.int16)
        after = np.full(labels.shape, far, np.int16)
        for k in range(thickness, 0, -1):
            before[np.roll(void, k, axis=axis)] = k    # void at index i - k
            after[np.roll(void, -k, axis=axis)] = k    # void at index i + k
        thin |= before + after - 1 <= thickness       # run length through the voxel
    return thin & np.isin(labels, list(classes))


def thickness(labels: np.ndarray, cap: int) -> np.ndarray:
    """Local thickness of structure in cells: the shortest run of non-void voxels
    through each voxel along the three axes (periodic box).

    Runs longer than ``cap`` cells get ``cap + 1``; void voxels get 0. A voxel
    has ``thickness <= T`` exactly where :func:`thin_structure` tags it at T.
    """
    labels = np.asarray(labels)
    if labels.ndim != 3:
        raise ValueError(f"need a 3D label grid, got shape {labels.shape}")
    cap = int(cap)
    if cap < 1:
        raise ValueError("cap must be at least 1 cell")
    void = labels == VOID
    out = np.full(labels.shape, cap + 1, np.int16)
    for axis in range(3):
        before = np.full(labels.shape, cap + 1, np.int16)
        after = np.full(labels.shape, cap + 1, np.int16)
        for k in range(cap, 0, -1):
            before[np.roll(void, k, axis=axis)] = k
            after[np.roll(void, -k, axis=axis)] = k
        np.minimum(out, before + after - 1, out=out)
    out[void] = 0
    return out


def thin_scores(labels: np.ndarray, pred: np.ndarray, tag: np.ndarray, classes=(1, 2)) -> dict:
    """How a prediction treats thin and other voxels of each class.

    ``labels``, ``pred`` and ``tag`` are matching arrays (whole grids or the
    same voxels picked out of each, e.g. a validation region). For each class
    name: the number of thin voxels, the share of the class that is thin, the
    recall on thin and on other voxels of the class, the share of each
    predicted void, and the share of the class's voxels predicted void that
    are thin.
    """
    labels, pred, tag = (np.asarray(a).ravel() for a in (labels, pred, tag))
    if not labels.shape == pred.shape == tag.shape:
        raise ValueError("labels, pred and tag must have the same number of voxels")
    out = {}
    for c in classes:
        cls = labels == c
        t, o = cls & tag, cls & ~tag
        to_void = cls & (pred == VOID)

        def share(a, b):
            n = int(b.sum())
            return float(a.sum()) / n if n else float("nan")

        out[CLASS_NAMES[c]] = {
            "thin_voxels": int(t.sum()),
            "thin_share": share(t, cls),
            "thin_recall": share(t & (pred == c), t),
            "other_recall": share(o & (pred == c), o),
            "thin_to_void": share(t & (pred == VOID), t),
            "other_to_void": share(o & (pred == VOID), o),
            "to_void_thin_share": share(to_void & tag, to_void),
        }
    return out
