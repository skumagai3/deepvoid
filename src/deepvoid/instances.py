"""Void cores as instances: training targets and grouping for flow heads and
for center and offset heads.

Two ways of telling the network which void a voxel belongs to are here.

Flow (:func:`flow_targets`, :func:`group_flow`), after Omnipose (Cutler et
al. 2022, Nature Methods, doi:10.1038/s41592-022-01639-4). At every voxel of
a core the target is the unit vector along the gradient of the distance to
structure: the direction in which the voxel gets deeper inside its core.
Inside one core these vectors point towards its medial axis (skeleton);
where two cores meet across a wall they point away from each other. The
vectors depend only on a voxel's surroundings, however large the core is,
so they can be learned from crops smaller than the largest voids, which a
center can not (an offset to a center 50 h^-1 Mpc away has to be predicted
from a crop that does not contain it). Voxels are grouped by moving them
along the predicted flow and then joining voxels that end up next to each
other (:func:`group_flow`).

Center and offset (:func:`instance_targets`, :func:`group_instances`).
The approach follows Panoptic-DeepLab (Cheng et al. 2020, CVPR,
doi:10.1109/CVPR42600.2020.01249): besides the class output, the network
predicts a heatmap that peaks at each void's center and, at every void
voxel, the vector from that voxel to its void's center. Void voxels are
then grouped by where their predicted vectors point.

Truth (:func:`instance_targets`). The voids are the periodic connected
components of a void mask (for the lambda_th = 0 T-web labels these are
separate cores). Cores with an effective radius below ``min_radius`` get no
center and no offset target; their voxels stay void in the class labels. A
core's center is its deepest voxel: the voxel farthest from the nearest
non-void voxel. Unlike the volume-weighted center it always lies inside the
core, which matters for curved cores. Ties between equally deep voxels go to
the one whose neighborhood is deepest on average (distance smoothed with a
Gaussian of one cell), then to the first in array order. The heatmap is,
at every voxel, the largest of exp(-d^2 / (2 sigma^2)) over the centers,
with d the periodic distance to the center. The offset at a voxel of a kept
core is the periodic (minimum-image) vector from the voxel to its core's
center, in the units of ``cell``; it is zero elsewhere, and a mask marks
where it applies.

Grouping (:func:`group_instances`). Centers come from one of two fields:

- ``"heatmap"``: the predicted heatmap, as in Panoptic-DeepLab;
- ``"votes"``: every predicted void voxel casts a vote at the voxel nearest
  to its position plus its predicted offset, and the vote counts (smoothed
  with a Gaussian of ``vote_sigma`` cells) are the field. This follows the
  "clustering pseudo heatmap" of Panoptic-PHNet (Li et al. 2022, CVPR,
  doi:10.1109/CVPR52688.2022.01151), which takes centers from where the
  shifted points pile up, so they cannot disagree with the offsets.

In either field a center is a local maximum over a cube of ``kernel`` cells
(periodic) above ``threshold``. Centers closer than ``merge_radius`` are
merged into one group (Panoptic-PHNet's center grouping, against one large
void being split into several). Each predicted void voxel joins the group of
the center nearest to its position plus its offset. A voxel only shares a
void with voxels of its own connected component of predicted void: a void is
the set of voxels of one component that join one group. The heads can thus
split a component of the class map but never join two components.

Everything assumes a periodic cube. Positions follow the package grid
convention (point i at i * cell). NumPy and SciPy only.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .voids import distance_to_structure, label_periodic

__all__ = ["core_labels", "core_centers", "center_heatmap", "center_offsets",
           "instance_targets", "flow_targets", "target_stack", "vote_field", "find_centers",
           "merge_centers", "group_instances", "absorb_small", "follow_flow", "group_flow", "offset_error",
           "flow_error", "TARGET_CHANNELS"]

# Channels of the packed target array (target_stack): channel 0 is the center heatmap
# (offset targets) or the distance to structure in h^-1 Mpc (flow targets), channels
# 1-3 the vector (offset in h^-1 Mpc, or unit flow), channel 4 the mask of voxels
# that have a vector target.
TARGET_CHANNELS = ("heatmap_or_distance", "vector_x", "vector_y", "vector_z", "mask")


# ---------------------------------------------------------------------------
# Truth
# ---------------------------------------------------------------------------

def core_labels(void: np.ndarray, cell: float, min_radius: float = 0.0,
                connectivity: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Periodic connected components of ``void`` with R_eff >= ``min_radius``.

    Returns the labels (int32, 1..k for kept cores, 0 elsewhere, small cores
    included) and the kept cores' effective radii (radius of the sphere of
    equal volume, units of ``cell``), in label order.
    """
    labels, n = label_periodic(np.asarray(void, dtype=bool), connectivity)
    if n == 0:
        return labels.astype(np.int32), np.zeros(0)
    counts = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    r_eff = (3.0 * counts * float(cell) ** 3 / (4.0 * np.pi)) ** (1.0 / 3.0)
    keep = r_eff >= min_radius
    lut = np.zeros(n + 1, dtype=np.int32)
    lut[1:][keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    return lut[labels], r_eff[keep]


def core_centers(labels: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Deepest voxel of each labeled core, (k, 3) integer voxel indices.

    ``distance`` is the distance to structure (``voids.distance_to_structure``).
    Ties: the voxel with the largest distance smoothed by a periodic Gaussian
    of one cell, then the first in array order.
    """
    k = int(labels.max())
    if k == 0:
        return np.zeros((0, 3), dtype=np.int64)
    d = np.asarray(distance, dtype=np.float64)
    smooth = ndimage.gaussian_filter(d, 1.0, mode="wrap")
    # The smoothed term only breaks ties: distances of different voxels differ by
    # far more than 1e-6 of the largest smoothed distance.
    key = d + 1e-6 * smooth / max(float(smooth.max()), 1e-12)
    pos = ndimage.maximum_position(key, labels, np.arange(1, k + 1))
    return np.asarray(pos, dtype=np.int64).reshape(k, 3)


def center_heatmap(shape: tuple[int, int, int], centers: np.ndarray, sigma_cells: float,
                   truncate: float = 4.0) -> np.ndarray:
    """max over centers of exp(-d^2 / (2 sigma^2)), d the periodic distance in cells.

    Each Gaussian is evaluated within ``truncate`` sigma of its center
    (exp(-8) = 3e-4 at 4 sigma) and is 0 beyond.
    """
    n = shape[0]
    heat = np.zeros(shape, dtype=np.float32)
    if len(centers) == 0:
        return heat
    r = int(np.ceil(truncate * sigma_cells))
    if 2 * r + 1 > n:
        raise ValueError(f"the heatmap Gaussian ({2 * r + 1} cells across) is wider than the box")
    off = np.arange(-r, r + 1)
    g1 = np.exp(-0.5 * (off / sigma_cells) ** 2)
    blob = (g1[:, None, None] * g1[None, :, None] * g1[None, None, :]).astype(np.float32)
    for c in centers:
        ix = np.ix_(*((int(ci) + off) % n for ci in c))
        heat[ix] = np.maximum(heat[ix], blob)
    return heat


def center_offsets(labels: np.ndarray, centers: np.ndarray, cell: float) -> np.ndarray:
    """(n, n, n, 3) float32: at each voxel of core k, the periodic vector to center k.

    Minimum image along each axis, in units of ``cell``; zero outside the cores.
    """
    n = labels.shape[0]
    out = np.zeros(labels.shape + (3,), dtype=np.float32)
    idx = np.nonzero(labels)
    if len(idx[0]) == 0:
        return out
    lab = labels[idx] - 1
    for a in range(3):
        delta = centers[lab, a] - idx[a]
        delta = (delta + n // 2) % n - n // 2          # minimum image, in cells
        out[idx + (a,)] = delta * np.float32(cell)
    return out


def instance_targets(void: np.ndarray, cell: float, min_radius: float, sigma: float,
                     connectivity: int = 1, margin: int = 64) -> dict:
    """Center and offset targets for the cores of a void mask.

    Parameters
    ----------
    void:
        Boolean void mask (n, n, n), periodic.
    cell:
        Cell size (h^-1 Mpc); ``min_radius``, ``sigma`` and the offsets are in
        the same units.
    min_radius:
        Cores with a smaller effective radius get no center and no offsets.
    sigma:
        Width of the heatmap Gaussian around each center.

    Returns a dict with ``labels`` (kept cores 1..k), ``centers`` ((k, 3)
    voxel indices of the deepest voxels), ``r_eff`` ((k,)), ``depth`` ((k,),
    distance to structure at the center), ``heatmap`` (n, n, n), ``offsets``
    (n, n, n, 3) and ``mask`` (n, n, n), True at voxels of kept cores.
    """
    void = np.asarray(void, dtype=bool)
    labels, r_eff = core_labels(void, cell, min_radius, connectivity)
    distance = distance_to_structure(void, cell, margin)
    centers = core_centers(labels, distance)
    return {"labels": labels, "centers": centers, "r_eff": r_eff,
            "depth": distance[tuple(centers.T)] if len(centers) else np.zeros(0),
            "heatmap": center_heatmap(void.shape, centers, sigma / cell),
            "offsets": center_offsets(labels, centers, cell),
            "mask": labels > 0}


def flow_targets(void: np.ndarray, cell: float, min_radius: float, smooth_cells: float = 1.0,
                 connectivity: int = 1, margin: int = 64) -> dict:
    """Flow targets for the cores of a void mask.

    The flow at a voxel of a kept core (R_eff >= ``min_radius``, units of
    ``cell``) is the unit vector along the gradient of the distance to
    structure (``voids.distance_to_structure``), smoothed first by a periodic
    Gaussian of ``smooth_cells`` cells: the exact distance transform of a
    voxel mask has ridges from the staircase boundary that reach deep into a
    region, and Omnipose found smoothing them out important for training.
    The gradient is a central difference. The flow is zero outside the kept
    cores and where the gradient vanishes (below 1e-6 per cell).

    Returns a dict with ``labels`` and ``r_eff`` (as :func:`core_labels`),
    ``distance`` (n, n, n; distance to structure in units of ``cell`` inside
    kept cores, 0 elsewhere), ``flow`` (n, n, n, 3) and ``mask`` (n, n, n).
    """
    void = np.asarray(void, dtype=bool)
    labels, r_eff = core_labels(void, cell, min_radius, connectivity)
    exact = distance_to_structure(void, 1.0, margin)                          # in cells
    distance = exact.astype(np.float64)
    if smooth_cells > 0:
        distance = ndimage.gaussian_filter(distance, smooth_cells, mode="wrap")
    mask = labels > 0
    grad = np.stack([(np.roll(distance, -1, a) - np.roll(distance, 1, a)) / 2.0 for a in range(3)],
                    axis=-1)
    norm = np.sqrt((grad ** 2).sum(-1, keepdims=True))
    flow = np.where((norm > 1e-6) & mask[..., None], grad / np.maximum(norm, 1e-12), 0.0)
    return {"labels": labels, "r_eff": r_eff,
            "distance": np.where(mask, exact * np.float32(cell), 0).astype(np.float32),
            "flow": flow.astype(np.float32), "mask": mask}


def target_stack(targets: dict, dtype=np.float16) -> np.ndarray:
    """The targets packed as one (n, n, n, 5) array (``TARGET_CHANNELS``).

    Offset targets (:func:`instance_targets`): heatmap, offset x, y, z, mask.
    Flow targets (:func:`flow_targets`): distance to structure, flow x, y, z,
    mask. This is the form the crop sampler cuts and turns with the labels
    (``pipeline.CropSampler(instances=...)``); channels 1-3 turn as a vector.
    """
    if "flow" in targets:
        first, vec = targets["distance"], targets["flow"]
    else:
        first, vec = targets["heatmap"], targets["offsets"]
    return np.concatenate([first[..., None], vec, targets["mask"][..., None]], axis=-1).astype(dtype)


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

def _shifted_positions(void_pred: np.ndarray, offsets: np.ndarray, cell: float):
    """Void voxel indices and their positions plus offset, in cells, wrapped into [0, n)."""
    n = void_pred.shape[0]
    idx = np.nonzero(void_pred)
    pos = np.stack(idx, axis=1).astype(np.float64) + np.asarray(offsets[idx], np.float64) / cell
    pos = np.mod(pos, n)
    pos[pos >= n] = 0.0                     # float rounding can give exactly n
    return idx, pos


def vote_field(void_pred: np.ndarray, offsets: np.ndarray, cell: float,
               vote_sigma: float = 1.0) -> np.ndarray:
    """Votes per voxel: each predicted void voxel votes at the voxel nearest to its
    position plus its predicted offset. Smoothed by a periodic Gaussian of
    ``vote_sigma`` cells (0: raw counts)."""
    n = void_pred.shape[0]
    _, pos = _shifted_positions(void_pred, offsets, cell)
    v = np.rint(pos).astype(np.int64) % n
    flat = (v[:, 0] * n + v[:, 1]) * n + v[:, 2]
    votes = np.bincount(flat, minlength=n ** 3).reshape(n, n, n).astype(np.float32)
    if vote_sigma > 0:
        votes = ndimage.gaussian_filter(votes, vote_sigma, mode="wrap")
    return votes


def find_centers(field: np.ndarray, threshold: float, kernel: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Local maxima of ``field`` over a periodic cube of ``kernel`` cells, above ``threshold``.

    Neighbouring voxels with the same maximal value (a plateau) give one
    center. Returns the centers ((k, 3) voxel indices) and their field values,
    strongest first.
    """
    peak = (field == ndimage.maximum_filter(field, size=kernel, mode="wrap")) & (field > threshold)
    lab, k = ndimage.label(peak, structure=np.ones((3, 3, 3)))
    if k == 0:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0)
    pos = np.asarray(ndimage.maximum_position(field, lab, np.arange(1, k + 1)), dtype=np.int64)
    pos = pos.reshape(k, 3)
    val = field[tuple(pos.T)]
    order = np.argsort(-val, kind="stable")
    return pos[order], val[order]


def merge_centers(centers: np.ndarray, n: int, radius_cells: float | None) -> np.ndarray:
    """Group id (0..g-1) of each center: centers within ``radius_cells`` of each other
    (periodic, chained) share a group. None or 0: every center its own group."""
    k = len(centers)
    if k == 0 or not radius_cells:
        return np.arange(k)
    tree = cKDTree(np.asarray(centers, np.float64) % n, boxsize=n)
    pairs = tree.query_pairs(r=float(radius_cells), output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(k)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(k, k))
    return connected_components(graph, directed=False)[1]


def group_instances(void_pred: np.ndarray, offsets: np.ndarray, cell: float,
                    heatmap: np.ndarray | None = None, source: str = "heatmap",
                    threshold: float = 0.1, kernel: int = 5, merge_radius: float | None = None,
                    vote_sigma: float = 1.0, connectivity: int = 1,
                    min_voxels: int = 0) -> tuple[np.ndarray, dict]:
    """Split the predicted void into voids with the predicted centers and offsets.

    Parameters
    ----------
    void_pred:
        Boolean predicted void mask (n, n, n).
    offsets:
        Predicted offsets (n, n, n, 3), units of ``cell`` (h^-1 Mpc).
    heatmap:
        Predicted heatmap (n, n, n); needed for ``source="heatmap"``.
    source:
        ``"heatmap"`` or ``"votes"`` (see the module docstring).
    threshold, kernel:
        A center is a maximum over ``kernel``^3 cells above ``threshold``
        (heatmap value, or smoothed votes per voxel).
    merge_radius:
        Centers closer than this (units of ``cell``) form one group; None: no merging.
    min_voxels:
        A piece smaller than this joins the neighbouring piece it touches most
        (:func:`absorb_small`).

    Returns the labels (int32, 1..m, 0 where not predicted void) and a dict
    with ``centers`` (voxel indices), ``values``, ``group`` (group of each
    center) and ``components`` (number of connected components of the
    predicted void).
    """
    void_pred = np.asarray(void_pred, dtype=bool)
    n = void_pred.shape[0]
    comps, n_comp = label_periodic(void_pred, connectivity)
    if source == "heatmap":
        if heatmap is None:
            raise ValueError("source='heatmap' needs the heatmap")
        field = np.asarray(heatmap, np.float32)
    elif source == "votes":
        field = vote_field(void_pred, offsets, cell, vote_sigma)
    else:
        raise ValueError("source must be 'heatmap' or 'votes'")
    centers, values = find_centers(field, threshold, kernel)
    radius = merge_radius / cell if merge_radius else None
    group = merge_centers(centers, n, radius)
    info = {"centers": centers, "values": values, "group": group, "components": n_comp}
    if n_comp == 0 or len(centers) == 0:
        return comps, info
    idx, pos = _shifted_positions(void_pred, offsets, cell)
    _, nearest = cKDTree(np.asarray(centers, np.float64) % n, boxsize=n).query(pos)
    return _pieces(comps, idx, group[nearest].astype(np.int64), min_voxels), info


def _pieces(comps: np.ndarray, idx: tuple, cluster: np.ndarray, min_voxels: int) -> np.ndarray:
    """Labels of the pieces (component, cluster) of the void voxels ``idx``.

    A piece smaller than ``min_voxels`` is absorbed by :func:`absorb_small`.
    """
    key = comps[idx].astype(np.int64) * (int(cluster.max()) + 2) + cluster + 1
    _, piece = np.unique(key, return_inverse=True)
    labels = np.zeros(comps.shape, dtype=np.int32)
    labels[idx] = piece.ravel() + 1
    return absorb_small(labels, min_voxels) if min_voxels > 1 else labels


def absorb_small(labels: np.ndarray, min_voxels: int) -> np.ndarray:
    """Join each piece smaller than ``min_voxels`` to the neighbouring piece it shares
    the most faces with (periodic). A small piece with no labeled neighbour stays.

    One pass, smallest pieces first; a small piece joined to another small piece
    is not revisited. Returns consecutive labels.
    """
    labels = np.asarray(labels)
    size = np.bincount(labels.ravel())
    small = np.flatnonzero(size < min_voxels)
    small = small[small > 0]
    if len(small) == 0:
        return labels
    m = int(labels.max()) + 1
    pairs = []
    for axis in range(3):
        for shift in (1, -1):
            nb = np.roll(labels, shift, axis)
            touch = (labels > 0) & (nb > 0) & (labels != nb)
            pairs.append(labels[touch].astype(np.int64) * m + nb[touch])
    key, count = np.unique(np.concatenate(pairs), return_counts=True)
    if len(key) == 0:                              # no piece touches another
        return labels
    a, b = key // m, key % m
    target = np.arange(m)
    order = np.lexsort((-count, a))                # by piece, most shared faces first
    first = np.r_[True, a[order][1:] != a[order][:-1]]
    best = np.zeros(m, dtype=np.int64)
    best[a[order][first]] = b[order][first]
    for p in small[np.argsort(size[small], kind="stable")]:
        if best[p] > 0:
            target[p] = target[best[p]]
    out = target[labels]
    _, out = np.unique(out, return_inverse=True)
    out = out.reshape(labels.shape).astype(np.int32)
    return out if (labels == 0).any() else out + 1


def follow_flow(void_pred: np.ndarray, flow: np.ndarray, steps: int = 50,
                step: float = 1.0) -> tuple[tuple, np.ndarray]:
    """Move every predicted void voxel along the flow; return the voxel indices and end positions.

    Euler integration with Omnipose's suppression: at step t (0, 1, ...) a
    voxel moves by ``step`` / (t + 1) cells times the flow at the voxel it is
    nearest to (periodic). The suppression lets voxels on either side of a
    wall separate in the first steps while keeping the voxels of one void
    spread along its skeleton instead of collapsing into fragments; the
    total travel is at most ``step`` times the harmonic number of ``steps``
    (4.5 cells for 50 steps of 1). Positions in cells, wrapped into [0, n).
    """
    n = void_pred.shape[0]
    idx = np.nonzero(np.asarray(void_pred, dtype=bool))
    pos = np.stack(idx, axis=1).astype(np.float64)
    f = np.asarray(flow, np.float32)
    for t in range(int(steps)):
        v = np.rint(pos).astype(np.int64) % n
        pos += (step / (t + 1)) * f[v[:, 0], v[:, 1], v[:, 2]]
    return idx, np.mod(pos, n)


def group_flow(void_pred: np.ndarray, flow: np.ndarray, steps: int = 50, step: float = 1.0,
               join_cells: int = 0, connectivity: int = 1, cluster_connectivity: int = 3,
               min_voxels: int = 0, components: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Split the predicted void into voids by following the predicted flow.

    Each predicted void voxel is moved along ``flow`` (:func:`follow_flow`).
    The cells where voxels end up are marked on the grid, and the marked
    cells are joined into clusters by periodic connectivity
    (``cluster_connectivity``: 3 joins cells that touch at a corner); a voxel
    belongs to the cluster of the cell it ends in. Where the flow diverges
    (at a wall between two voids) the voxels on either side move apart and
    leave a gap of unmarked cells, so the two sides fall into different
    clusters. The flow also diverges, more weakly, at a saddle of the
    distance field inside one void, which can split it; ``join_cells`` > 0
    grows the marked cells by that many cells (26-neighbour dilation,
    periodic) before clustering, so gaps up to about twice that wide are
    bridged. As with :func:`group_instances`, a void is the set of voxels of
    one connected component of predicted void (``connectivity``) that fall
    in one cluster, so components are never joined; a piece smaller than
    ``min_voxels`` joins the neighbouring piece it touches most
    (:func:`absorb_small`). ``components`` replaces the periodic components
    of ``void_pred`` by given ones (labels 1..k, 0 outside), e.g. the regions
    of a mask cut out of the box, which do not wrap around it.

    Returns the labels (int32, 1..m, 0 where not predicted void) and a dict
    with ``clusters`` (number of clusters of end cells) and ``components``.
    """
    void_pred = np.asarray(void_pred, dtype=bool)
    n = void_pred.shape[0]
    if components is None:
        comps, n_comp = label_periodic(void_pred, connectivity)
    else:
        comps = np.asarray(components)
        if comps.shape != void_pred.shape or not np.array_equal(comps > 0, void_pred):
            raise ValueError("components must label exactly the voxels of void_pred")
        n_comp = int(len(np.unique(comps[comps > 0])))
    if n_comp == 0:
        return comps, {"clusters": 0, "components": 0}
    idx, pos = follow_flow(void_pred, flow, steps, step)
    end = np.rint(pos).astype(np.int64) % n
    marked = np.zeros(void_pred.shape, dtype=bool)
    marked[end[:, 0], end[:, 1], end[:, 2]] = True
    if join_cells > 0:
        j = int(join_cells)
        marked = ndimage.binary_dilation(np.pad(marked, j, mode="wrap"), structure=np.ones((3, 3, 3)),
                                         iterations=j)[j:-j, j:-j, j:-j]
    clusters, n_clusters = label_periodic(marked, cluster_connectivity)
    cluster = clusters[end[:, 0], end[:, 1], end[:, 2]].astype(np.int64) - 1
    labels = _pieces(comps, idx, cluster, min_voxels)
    return labels, {"clusters": n_clusters, "components": n_comp}


def flow_error(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> dict:
    """How well predicted flow matches the true flow over ``mask``.

    ``error``: mean length of predicted minus true vector (the true vectors
    have length 1); ``cosine``: mean cosine of the angle between them (1 is
    perfect, 0 for unrelated directions).
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return {"error": float("nan"), "cosine": float("nan")}
    p = np.asarray(pred, np.float64)[m]
    t = np.asarray(true, np.float64)[m]
    err = np.sqrt(((p - t) ** 2).sum(-1)).mean()
    cos = ((p * t).sum(-1) / np.maximum(np.sqrt((p ** 2).sum(-1)) * np.sqrt((t ** 2).sum(-1)), 1e-12)).mean()
    return {"error": float(err), "cosine": float(cos)}


def offset_error(pred: np.ndarray, true: np.ndarray, mask: np.ndarray) -> float:
    """Mean end-point error |pred - true| of the offsets over ``mask`` (units of the offsets).

    Panoptic-PHNet's measure of offset quality: how far a shifted voxel lands
    from its true center.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return float("nan")
    d = np.asarray(pred, np.float64)[m] - np.asarray(true, np.float64)[m]
    return float(np.sqrt((d ** 2).sum(axis=-1)).mean())
