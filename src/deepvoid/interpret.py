"""Tools for looking inside a trained model.

Used by the notebooks in ``notebooks/research/interpretability/``. The NumPy
functions work without TensorFlow; the ones that run a model import it when
called.

- :func:`linear_cka`: how similar two sets of activations are (Kornblith et
  al. 2019), invariant to rotations and scaling of the feature space.
- :func:`probe_r2`: how well a quantity (e.g. log tracer spacing) can be
  read out of features by ridge regression, cross-validated.
- :func:`input_gradient` and :func:`radial_profile`: the effective
  receptive field, i.e. how strongly the prediction at one voxel depends on
  the input at each distance from it.
- :func:`distance_to_tracer` and :func:`binned_scores`: accuracy as a
  function of distance to the nearest tracer.
- :func:`distance_to_class`: distance to the nearest voxel of some classes,
  e.g. to a filament or halo.
- :func:`tracer_features`: the arrangement of the tracers around a point
  (distances, shape, counts, weights), for classifiers that see nothing else.
- :class:`SplitModel` and :func:`swap_effects`: run the U-Net with some of its
  skip connections or its bottleneck taken from another input, and work out
  what each part contributes.
- :func:`channel_correlation` and :func:`corrected_cka`: two more measures of
  how similar features are.
- :func:`ridge_readout`: linear readout fitted in one region, used in another.
- :func:`arrangement` and :func:`tracer_field`: artificial tracers to add to an input.
- :func:`integrated_gradients`, :func:`seg_grad_cam`, :func:`squared_gradient`:
  heatmaps; :func:`untrained_copy` gives the network to compare them with.
- :func:`matched_rates`: compare an error rate between two groups of voxels
  at equal values of other properties.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.special import erf
from scipy.spatial import cKDTree

from .split import Region


# ---------------------------------------------------------------- NumPy only

def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between activations x (n, p) and y (n, q) of the same n samples.

    1 means the two representations are the same up to rotation and
    scaling; values near 0 mean unrelated.
    """
    x = x - x.mean(0)
    y = y - y.mean(0)
    xty = np.linalg.norm(y.T @ x) ** 2
    return float(xty / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y) + 1e-12))


def probe_r2(features: np.ndarray, target: np.ndarray, folds: int = 5,
             alphas=(1e-2, 1e-1, 1.0, 10.0, 100.0), seed: int = 0) -> float:
    """Cross-validated R^2 of a ridge regression from features (n, p) to target (n,).

    Features are standardized; the best ridge strength is picked by the
    same cross-validation, so the result is mildly optimistic for very
    small n.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(target))
    f = features[order].astype(np.float64)
    t = target[order].astype(np.float64)
    parts = np.array_split(np.arange(len(t)), folds)
    best = -np.inf
    for alpha in alphas:
        pred = np.empty_like(t)
        for test in parts:
            train = np.setdiff1d(np.arange(len(t)), test)
            mu, sd = f[train].mean(0), f[train].std(0) + 1e-8
            a, b = (f[train] - mu) / sd, (f[test] - mu) / sd
            tm = t[train].mean()
            w = np.linalg.solve(a.T @ a + alpha * np.eye(a.shape[1]), a.T @ (t[train] - tm))
            pred[test] = b @ w + tm
        r2 = 1 - np.sum((t - pred) ** 2) / np.sum((t - t.mean()) ** 2)
        best = max(best, r2)
    return float(best)


def radial_profile(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean of a cube around its centre in 1-cell shells: (radius in cells, mean)."""
    c = np.array(field.shape) // 2
    idx = np.indices(field.shape)
    r = np.sqrt(sum((idx[a] - c[a]) ** 2 for a in range(3)))
    shell = r.astype(int).ravel()
    sums = np.bincount(shell, weights=field.ravel())
    counts = np.bincount(shell)
    keep = counts > 0
    return np.arange(len(sums))[keep], sums[keep] / counts[keep]


def axis_radii(field: np.ndarray, fractions=(0.5, 0.9)) -> dict[str, list[int]]:
    """How far the mass of a cube extends along each axis from its centre.

    For each axis, the smallest k (cells) such that the slab within k cells
    of the centre along that axis holds the given fraction of the total.
    An isotropic field gives the same k on all three axes; one stretched
    along z gives a larger k for z. Returns {"x": [...], "y": [...], "z": [...]}.
    """
    total = field.sum()
    if not total > 0:
        raise ValueError("the field is zero everywhere (or not finite); nothing to measure")
    out = {}
    for axis, label in enumerate("xyz"):
        other = tuple(a for a in range(3) if a != axis)
        line = field.sum(axis=other)
        c = field.shape[axis] // 2
        offset = np.abs(np.arange(field.shape[axis]) - c)
        cum = np.cumsum(np.bincount(offset, weights=line)) / total
        out[label] = [int(np.searchsorted(cum, f)) for f in fractions]
    return out


def cylinder_map(field: np.ndarray, size: int) -> np.ndarray:
    """Mean of a cube in bins of (|z offset|, distance across z), each 0..size-1 cells.

    Returns an array (size, size): rows are |z - z_c|, columns are
    sqrt((x - x_c)^2 + (y - y_c)^2), both rounded down to whole cells
    (NaN where a bin is empty). Shows whether a dependence is longer along
    the line of sight (z) than across it.
    """
    c = np.array(field.shape) // 2
    idx = np.indices(field.shape)
    rz = np.abs(idx[2] - c[2])
    rp = np.sqrt((idx[0] - c[0]) ** 2 + (idx[1] - c[1]) ** 2).astype(int)
    keep = (rz < size) & (rp < size)
    flat = rz[keep] * size + rp[keep]
    sums = np.bincount(flat, weights=field[keep], minlength=size * size)
    counts = np.bincount(flat, minlength=size * size)
    with np.errstate(invalid="ignore"):
        return (sums / counts).reshape(size, size)


def distance_to_tracer(raw: np.ndarray, region: Region, pad: int = 40) -> np.ndarray:
    """Distance in cells from each voxel of ``region`` to the nearest non-empty cell.

    ``raw`` is the un-normalized tracer field over the whole periodic box.
    The region is padded by ``pad`` cells on every side (wrapping around the
    box) before the distance transform, so distances up to ``pad`` are
    exact; larger ones are capped near ``pad``.
    """
    n = raw.shape[0]
    along = np.arange(region.start - pad, region.stop + pad) % n
    block = np.take(raw, along, axis=region.axis) > 0
    other = [a for a in range(3) if a != region.axis]
    block = np.pad(block, [(0, 0) if a == region.axis else (pad, pad) for a in range(3)],
                   mode="wrap")
    dist = ndimage.distance_transform_edt(~block).astype(np.float32)
    keep = [slice(pad, -pad)] * 3
    out = dist[tuple(keep)]
    assert out.shape[region.axis] == region.size and all(out.shape[a] == n for a in other)
    return out


def distance_to_class(labels: np.ndarray, classes, cap: int = 16) -> np.ndarray:
    """Distance in voxels from every voxel to the nearest one of ``classes`` (periodic box).

    0 inside those classes; distances above ``cap`` are set to ``cap``.
    """
    inside = np.pad(np.isin(labels, list(classes)), cap, mode="wrap")
    dist = ndimage.distance_transform_edt(~inside)[(slice(cap, -cap),) * 3]
    return np.minimum(dist, cap).astype(np.float32)


def binned_scores(dist: np.ndarray, pred: np.ndarray, labels: np.ndarray,
                  edges: np.ndarray, n_classes: int = 4) -> dict:
    """Accuracy, per-class recall and voxel counts in bins of ``dist``."""
    which = np.digitize(dist.ravel(), edges) - 1
    ok = (which >= 0) & (which < len(edges) - 1)
    which, p, y = which[ok], pred.ravel()[ok], labels.ravel()[ok]
    nb = len(edges) - 1
    counts = np.bincount(which, minlength=nb)
    correct = np.bincount(which, weights=(p == y), minlength=nb)
    out = {"edges": edges, "counts": counts,
           "accuracy": np.divide(correct, counts, out=np.full(nb, np.nan), where=counts > 0)}
    for c in range(n_classes):
        m = y == c
        tot = np.bincount(which[m], minlength=nb)
        hit = np.bincount(which[m], weights=(p[m] == c), minlength=nb)
        out[f"recall_{c}"] = np.divide(hit, tot, out=np.full(nb, np.nan), where=tot > 0)
    return out


def region_slice(region: Region) -> tuple[slice, slice, slice]:
    """Index that cuts a region's slab out of a whole-box array."""
    sl = [slice(None)] * 3
    sl[region.axis] = slice(region.start, region.stop)
    return tuple(sl)


def majority_by_distance(dist: np.ndarray, labels: np.ndarray, edges: np.ndarray,
                         n_classes: int = 4) -> np.ndarray:
    """The most common class in each bin of ``dist``: a classifier that sees only distance.

    Returns one class per bin (len(edges) - 1). Distances beyond the last
    edge count in the last bin. A bin with no voxels takes the class of the
    nearest non-empty bin below it (or above, for leading empty bins).
    """
    nb = len(edges) - 1
    which = np.clip(np.digitize(dist.ravel(), edges) - 1, 0, nb - 1)
    counts = np.zeros((nb, n_classes))
    np.add.at(counts, (which, labels.ravel()), 1)
    table = counts.argmax(1)
    filled = counts.sum(1) > 0
    if not filled.any():
        raise ValueError("no voxels to fit")
    for i in range(nb):
        if not filled[i]:
            below = np.nonzero(filled[:i])[0]
            table[i] = table[below[-1]] if len(below) else table[np.nonzero(filled)[0][0]]
    return table


def predict_by_distance(dist: np.ndarray, table: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Apply a :func:`majority_by_distance` table to distances."""
    which = np.clip(np.digitize(dist, edges) - 1, 0, len(table) - 1)
    return table[which].astype(np.uint8)


def mcc_if_fixed_beyond(pred: np.ndarray, labels: np.ndarray, dist: np.ndarray,
                        cutoffs, n_classes: int = 4) -> list[float]:
    """Four-class MCC if every voxel farther than each cutoff were classified correctly.

    Not an achievable score: it shows how much of the MCC is lost in voxels
    far from any tracer, where the input says little about the class.
    """
    from .evaluate import confusion_matrix, scores
    out = []
    for d in cutoffs:
        fixed = np.where(dist > d, labels, pred)
        out.append(scores(confusion_matrix(labels.ravel(), fixed.ravel(), n_classes))["mcc"])
    return out


def tracer_features(points: np.ndarray, pos: np.ndarray, weight: np.ndarray | None = None,
                    k: int = 8, radii=(2, 4, 6, 8, 12, 16, 20), box: float | None = None,
                    observer=None) -> dict[str, np.ndarray]:
    """The arrangement of the tracers around each point, as groups of features.

    ``points`` (m, 3) and ``pos`` (N, 3) are positions in h^-1 Mpc. With
    ``box`` the distances wrap around a periodic box of that side; without it
    they don't (a view from an observer). Returns float32 arrays (m, features):

    - ``distance``: to the nearest tracer.
    - ``distances``: to the 2nd ... k-th nearest.
    - ``shape``: square roots of the eigenvalues, ascending, of the covariance
      of the k nearest tracers' positions (h^-1 Mpc). One small and two large:
      a flat arrangement; two small and one large: an elongated one. The same
      quantity as the shape eigenvalues of Kololgi et al. (2026), with
      the k nearest tracers in place of Delaunay neighbours.
    - ``offset``: distance from the point to the mean position of those tracers.
    - ``counts``: number of tracers within each of ``radii``.
    - ``weights`` (with ``weight``): log10 of the weights (mass, luminosity) of
      the k nearest over the mean weight, nearest first.
    - ``line of sight`` (with ``observer``): |cos| of the angle between the
      direction to the observer and the shape's shortest axis, its longest
      axis, and the direction to the nearest tracer.
    """
    points, pos = np.asarray(points, np.float64), np.asarray(pos, np.float64)
    if len(pos) < k:
        raise ValueError(f"{len(pos)} tracers, fewer than k = {k}")
    if box is not None:
        points, pos = points % box, pos % box
    tree = cKDTree(pos, boxsize=box)
    dist, idx = tree.query(points, k=k, workers=-1)
    step = pos[idx] - points[:, None]
    if box is not None:
        step -= box * np.round(step / box)
    mean = step.mean(1)
    centred = step - mean[:, None]
    val, vec = np.linalg.eigh(np.einsum("mki,mkj->mij", centred, centred) / k)
    out = {"distance": dist[:, :1], "distances": dist[:, 1:],
           "shape": np.sqrt(np.clip(val, 0, None)),
           "offset": np.linalg.norm(mean, axis=1)[:, None],
           "counts": np.stack([tree.query_ball_point(points, r, return_length=True, workers=-1)
                               for r in radii], axis=1)}
    if weight is not None:
        w = np.asarray(weight, np.float64)
        out["weights"] = np.log10(w[idx] / w.mean())
    if observer is not None:
        los = points - np.asarray(observer, np.float64)
        los /= np.maximum(np.linalg.norm(los, axis=1, keepdims=True), 1e-9)
        near = step[:, 0] / np.maximum(dist[:, :1], 1e-9)
        out["line of sight"] = np.abs(np.stack(
            [(los * a).sum(1) for a in (vec[:, :, 0], vec[:, :, 2], near)], axis=1))
    return {name: v.astype(np.float32) for name, v in out.items()}


def matched_rates(hit: np.ndarray, group: np.ndarray, strata: np.ndarray, blocks: np.ndarray,
                  n_boot: int = 200, min_count: int = 50, seed: int = 0) -> dict:
    """How often ``hit`` is true in two groups, before and after matching them.

    ``group`` is boolean, ``strata`` an integer bin of the properties to hold
    equal (e.g. distance bin x eigenvalue bin) and ``blocks`` an integer region
    of space per element. The raw rates are plain means. The matched rates are
    the means over strata of each group's rate, both groups weighted by the
    number of elements of either group in the stratum (direct standardization),
    using strata with at least ``min_count`` elements of each group. ``covered``
    is the share of elements in those strata.

    The ``std`` values come from resampling whole blocks, since neighboring
    voxels are not independent. Rates are ordered (group False, group True) and
    the differences are True minus False.
    """
    hit, group, strata, blocks = (np.asarray(a).ravel() for a in (hit, group, strata, blocks))
    if not len(hit) == len(group) == len(strata) == len(blocks):
        raise ValueError("hit, group, strata and blocks must have the same length")
    _, blocks = np.unique(blocks, return_inverse=True)
    _, strata = np.unique(strata, return_inverse=True)
    shape = (blocks.max() + 1, strata.max() + 1, 2)
    flat = np.ravel_multi_index((blocks, strata, group.astype(int)), shape)
    size = int(np.prod(shape))
    n = np.bincount(flat, minlength=size).reshape(shape).astype(float)
    h = np.bincount(flat, weights=hit.astype(float), minlength=size).reshape(shape)
    keep = (n.sum(0) >= min_count).all(1)

    def rates(w):
        nn, hh = np.tensordot(w, n, 1), np.tensordot(w, h, 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = hh.sum(0) / nn.sum(0)
            use = keep & (nn > 0).all(1)
            weight = nn[use].sum(1)
            matched = (weight[:, None] * hh[use] / nn[use]).sum(0) / weight.sum()
        return np.array([*raw, raw[1] - raw[0], *matched, matched[1] - matched[0]])

    best = rates(np.ones(shape[0]))
    rng = np.random.default_rng(seed)
    boot = np.array([rates(np.bincount(rng.integers(0, shape[0], shape[0]), minlength=shape[0]).astype(float))
                     for _ in range(n_boot)])
    std = np.nanstd(boot, axis=0)
    return {"raw": best[:2], "raw_difference": best[2], "raw_difference_std": std[2],
            "matched": best[3:5], "matched_difference": best[5], "matched_difference_std": std[5],
            "covered": float(n.sum(0)[keep].sum() / n.sum())}


def channel_correlation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlation of each feature channel between two inputs, (n, c) and (n, c) -> (c,).

    For the same network on two inputs, channel k means the same thing in
    both, so no rotation has to be allowed for as in CKA. NaN where a channel
    is constant.
    """
    a, b = a - a.mean(0), b - b.mean(0)
    size = np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))
    return np.divide((a * b).sum(0), size, out=np.full(a.shape[1], np.nan), where=size > 1e-9)


def _similarity(x: np.ndarray) -> np.ndarray:
    """Centered matrix of dot products between samples (n, n)."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(0)
    return x @ x.T


def corrected_cka(x: np.ndarray, y: np.ndarray, x_input: np.ndarray, y_input: np.ndarray) -> float:
    """Linear CKA after removing the similarity already present in the inputs (Cui et al. 2022).

    The matrix of dot products between the input samples is fitted to the
    same matrix of the features and subtracted, negative eigenvalues are
    dropped, and CKA is computed from what is left. Cui et al. compare two
    networks on one input. Here ``x`` and ``y`` can come from two inputs, so
    each has its own term (``x_input``, ``y_input``). All are (n, features)
    for the same n samples; memory and time grow as n^2 and n^3.
    """
    left = []
    for features, inputs in ((x, x_input), (y, y_input)):
        k, k0 = _similarity(features), _similarity(inputs)
        k -= (k * k0).sum() / max((k0 * k0).sum(), 1e-300) * k0
        val, vec = np.linalg.eigh(k)
        k = (vec * np.clip(val, 0, None)) @ vec.T
        k -= k.mean(0)
        left.append(k - k.mean(1)[:, None])
    a, b = left
    return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-300))


def ridge_readout(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, groups: np.ndarray,
                  alphas=(1.0, 10.0, 1e2, 1e3, 1e4)) -> np.ndarray:
    """Linear prediction of ``train_y`` (n,) or (n, t) from features, applied to ``test_x``.

    The ridge strength is the one that does best on the last quarter of the
    ``groups`` (regions of space), fitted on the others, for each target; the
    final fit uses all of them.
    """
    y = train_y.reshape(len(train_y), -1).astype(np.float64)
    names = np.unique(groups)
    held = np.isin(groups, names[-max(1, len(names) // 4):])

    def fit(x, target):
        mu, sd, mean = x.mean(0), x.std(0) + 1e-6, target.mean(0)
        a = (x - mu) / sd
        val, vec = np.linalg.eigh(a.T @ a)
        proj = vec.T @ (a.T @ (target - mean))
        return lambda z, alpha: ((z - mu) / sd) @ (vec @ (proj / (np.clip(val, 0, None) + alpha)[:, None])) + mean

    x = train_x.astype(np.float64)
    trial = fit(x[~held], y[~held])
    error = np.array([((trial(x[held], a) - y[held]) ** 2).mean(0) for a in alphas])
    final = fit(x, y)
    out = np.stack([final(test_x.astype(np.float64), alphas[i])[:, j] for j, i in enumerate(error.argmin(0))], axis=1)
    return out.reshape(len(test_x), *train_y.shape[1:])


def crop_plan(mask: np.ndarray, keep, margin: int, multiple: int, periodic: bool = True) -> list[dict]:
    """Crops that cover the True voxels of ``mask`` with ``margin`` voxels of context around them.

    The box around the True voxels is cut into pieces of at most ``keep``
    voxels per axis. Every crop has the same shape, a multiple of ``multiple``
    per axis. With ``periodic=False`` crops stay inside the box, so next to a
    face the context ends where the data end. Returns dicts with ``index``
    (three index arrays of the crop in the box), ``inside`` (three slices of
    the kept piece within the crop) and ``piece`` (three slices within the box).
    """
    n = mask.shape[0]
    axes = []
    for a in range(3):
        used = np.nonzero(mask.any(axis=tuple(b for b in range(3) if b != a)))[0]
        lo, hi = int(used[0]), int(used[-1]) + 1
        size = min(int(keep[a]), hi - lo)
        crop = -(-(size + 2 * margin) // multiple) * multiple
        if not periodic:
            crop = min(crop, n // multiple * multiple)
        one = []
        for start in range(lo, hi, size):
            stop = min(start + size, hi)
            first = start - (crop - size) // 2
            if not periodic:
                first = min(max(first, 0), n - crop)
            one.append((np.arange(first, first + crop) % n, slice(start - first, stop - first), slice(start, stop)))
        axes.append(one)
    plan = []
    for i in axes[0]:
        for j in axes[1]:
            for k in axes[2]:
                piece = (i[2], j[2], k[2])
                if mask[piece].any():
                    plan.append({"index": (i[0], j[0], k[0]), "inside": (i[1], j[1], k[1]), "piece": piece})
    return plan


def swap_effects(value: dict) -> dict[str, np.ndarray]:
    """What each part of a network contributes, from runs with parts swapped.

    ``value`` maps tuples of 0/1, one entry per part (1: taken from the other
    input), to a number or an array; all 2^d combinations are needed. Returns
    arrays whose first axis is the part:

    - ``alone``: swapping only this part.
    - ``last``: swapping it when all the others already are.
    - ``share``: the mean effect of swapping it over all orders of swapping
      the parts one by one (its Shapley value). The shares add up to the
      effect of swapping everything.
    - ``pair`` (d, d): swapping both, minus each of the two alone. Zero if the
      two don't affect each other.
    """
    from math import factorial
    d = len(next(iter(value)))
    if len(value) != 2 ** d:
        raise ValueError(f"need all {2 ** d} combinations of {d} parts, got {len(value)}")
    value = {k: np.asarray(v, np.float64) for k, v in value.items()}
    none, every = (0,) * d, (1,) * d

    def flip(k, i, to):
        return k[:i] + (to,) + k[i + 1:]

    share = [sum(factorial(sum(k)) * factorial(d - sum(k) - 1) / factorial(d) * (value[flip(k, i, 1)] - value[k])
                 for k in value if not k[i]) for i in range(d)]
    alone = np.stack([value[flip(none, i, 1)] - value[none] for i in range(d)])
    pair = np.zeros((d, d) + value[none].shape)
    for i in range(d):
        for j in range(d):
            if i != j:
                pair[i, j] = value[flip(flip(none, i, 1), j, 1)] - value[none] - alone[i] - alone[j]
    return {"alone": alone, "last": np.stack([value[every] - value[flip(every, i, 0)] for i in range(d)]),
            "share": np.stack(share), "pair": pair}


def arrangement(kind: str, count: int, radius: float, rng, scatter: float = 0.4) -> np.ndarray:
    """Random points on a disk, along a line or in a ball around the origin, (count, 3).

    The disk and the ball have the given radius and the line reaches that far
    to both sides. Uniform inside the shape, turned at random, with a Gaussian
    ``scatter`` along the directions in which the shape has no extent.
    """
    extent = {"line": 1, "disk": 2, "ball": 3}[kind]
    x = rng.normal(size=(count, extent))
    x *= radius * rng.random((count, 1)) ** (1 / extent) / np.linalg.norm(x, axis=1, keepdims=True)
    points = np.concatenate([x, scatter * rng.normal(size=(count, 3 - extent))], axis=1)
    turn, r = np.linalg.qr(rng.normal(size=(3, 3)))
    return points @ (turn * np.sign(np.diag(r))).T


def tracer_field(points: np.ndarray, weights: np.ndarray, size: int, sigma: float = 0.0) -> np.ndarray:
    """Tracers gridded on a (size, size, size) crop, then smoothed.

    ``points`` are in voxels from the crop's first grid point. Same result as
    cloud-in-cell gridding (``grid.cic``) followed by a Gaussian filter of
    ``sigma`` voxels, but quick for a few tracers, since both are products of
    one factor per axis. The time and memory of that grow with the number of
    tracers, so 100 or more are gridded together and filtered once instead.
    Not periodic.
    """
    if sigma > 0 and len(points) >= 100:
        from .survey_inputs import cic_local
        field = cic_local(points, np.asarray(weights), (size,) * 3)
        return ndimage.gaussian_filter(field, sigma, mode="constant", truncate=4.0).astype(np.float32)
    factors = []
    for a in range(3):
        low = np.floor(points[:, a]).astype(int)
        f = np.zeros((len(points), size))
        for step in (0, 1):
            at, w = low + step, 1 - np.abs(points[:, a] - low - step)
            ok = (at >= 0) & (at < size)
            f[np.nonzero(ok)[0], at[ok]] += w[ok]
        factors.append(ndimage.gaussian_filter1d(f, sigma, axis=1, mode="constant", truncate=4.0) if sigma > 0 else f)
    return np.einsum("ti,tj,tk->ijk", factors[0] * np.asarray(weights)[:, None], *factors[1:], optimize=True).astype(np.float32)


def point_tidal_eigenvalues(steps: np.ndarray, weights: np.ndarray, sigma: float) -> np.ndarray:
    """Tidal eigenvalues at one point, ascending, from the tracers around it.

    ``steps`` (m, 3) are the tracers' positions relative to the point and
    ``weights`` their masses over the mean density (units of volume). Each
    tracer is smoothed with a Gaussian of width ``sigma``, whose potential is
    known, so no grid is needed. With the same Poisson equation as
    ``labels.tweb``, del^2 phi = delta. The mean density takes 1/3 off every
    eigenvalue; space beyond the tracers given counts as having the mean
    density, provided they fill a sphere around the point.
    """
    steps, weights = np.asarray(steps, np.float64), np.asarray(weights, np.float64)
    r = np.maximum(np.linalg.norm(steps, axis=1), 1e-6 * sigma)
    x = r / sigma
    density = np.exp(-0.5 * x ** 2) / (2 * np.pi * sigma ** 2) ** 1.5
    inside = erf(x / np.sqrt(2)) - np.sqrt(2 / np.pi) * x * np.exp(-0.5 * x ** 2)     # share of the Gaussian within r
    across = np.where(x > 1e-2, inside / (4 * np.pi * r ** 3), density / 3)           # phi' / r
    along = density - 2 * across                                                      # phi''
    u = steps / r[:, None]
    tensor = np.einsum("t,ti,tj->ij", weights * (along - across), u, u) + np.eye(3) * ((weights * across).sum() - 1 / 3)
    return np.linalg.eigvalsh(tensor)


def sample_input(run, grid, like: str, spacing: float) -> np.ndarray:
    """The input ``run`` would see for a tracer sample that isn't in its catalog.

    ``grid`` is the gridded sample (a Volume) and ``like`` a catalog input of
    the same kind, whose settings (such as the edges of a redshift-space view)
    are used. Smoothing follows ``spacing``, and the normalization is fitted
    on the training region, as for every training input.
    """
    from .inputs import build
    from .volume import Volume
    base, info = run.catalog, {**run.catalog.info(like), "spacing": float(spacing)}
    for key in ("extra", "tracers", "box_size"):
        info.pop(key, None)
    volume = Volume(data=grid.data, box_size=grid.box_size, meta=info)

    class Overlay:
        def load(self, name):
            return volume if name == "sample" else base.load(name)

        def info(self, name):
            return dict(info) if name == "sample" else base.info(name)

    data = run.config["data"]
    return build(Overlay(), "sample", data["smoothing"], {}, run.regions["train"].mask(volume.n),
                 data["normalization"], data.get("extra_channels"))


def entropy(probs: np.ndarray) -> np.ndarray:
    """Entropy in bits, -sum_c s_c log2 s_c, of the class scores along the last axis.

    0 when one class has score 1; 2 when all four are 0.25. It measures how
    evenly the scores are spread, not an uncertainty in any probabilistic
    sense unless the scores have been shown to be calibrated.
    """
    p = np.clip(probs, 1e-12, 1.0)
    return -(p * np.log2(p)).sum(-1)


def periodic_crops(x: np.ndarray, origins, size: int) -> np.ndarray:
    """Crops of side ``size`` from a periodic (n, n, n, ...) array, stacked."""
    n = x.shape[0]
    out = []
    for o in origins:
        ix = [np.arange(o[a], o[a] + size) % n for a in range(3)]
        out.append(x[np.ix_(*ix)])
    return np.stack(out)


def pooled(acts: np.ndarray) -> np.ndarray:
    """Per-crop mean and standard deviation of each channel: (b, ..., C) -> (b, 2C)."""
    flat = acts.reshape(acts.shape[0], -1, acts.shape[-1])
    return np.concatenate([flat.mean(1), flat.std(1)], axis=1)


# ---------------------------------------------------------------- needs TensorFlow

def block_names(model) -> list[str]:
    """Output layer of each U-Net block, from input to output side."""
    names = [layer.name for layer in model.layers]
    enc = sorted({n.split("_")[0] for n in names if n.startswith("enc") and n.endswith("relu2")})
    dec = sorted({n.split("_")[0] for n in names if n.startswith("dec") and n.endswith("relu2")},
                 reverse=True)
    return [f"{b}_relu2" for b in enc] + ["bottom_relu2"] + [f"{b}_relu2" for b in dec]


def model_input(model, x: np.ndarray, spacing: float | None = None):
    """A batch in the form the model takes: the array, or a dict with the spacing."""
    from .models import is_conditioned
    if is_conditioned(model):
        s = np.full((len(x), 1, 1, 1, 1), spacing, np.float32)
        return {"density": x.astype(np.float32), "spacing": s}
    return x.astype(np.float32)


def activations(model, x: np.ndarray, names: list[str], spacing: float | None = None,
                batch_size: int = 2, reduce=None) -> dict[str, np.ndarray]:
    """Outputs of the named layers for a batch of crops x (b, c, c, c, channels).

    ``reduce`` (e.g. :func:`pooled`) is applied to each batch's outputs as
    they come, so only the reduced features are kept in memory.
    """
    import keras
    probe = keras.Model(model.inputs, [model.get_layer(n).output for n in names])
    outs = {n: [] for n in names}
    for i in range(0, len(x), batch_size):
        res = probe.predict_on_batch(model_input(model, x[i:i + batch_size], spacing))
        for n, r in zip(names, res if isinstance(res, list) else [res]):
            r = np.asarray(r, np.float32)
            outs[n].append(reduce(r) if reduce else r)
    return {n: np.concatenate(v) for n, v in outs.items()}


def input_gradient(model, x: np.ndarray, spacing: float | None = None) -> np.ndarray:
    """|d log p(predicted class at the centre voxel) / d input|, averaged over crops.

    x is (b, c, c, c, channels); returns (c, c, c), summed over channels.
    """
    import tensorflow as tf

    from .models import is_conditioned
    conditioned = is_conditioned(model)
    c = x.shape[1] // 2
    total = 0.0
    for i in range(len(x)):
        inp = tf.convert_to_tensor(x[i:i + 1], tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(inp)
            feed = inp if not conditioned else {
                "density": inp, "spacing": tf.fill([1, 1, 1, 1, 1], float(spacing))}
            p = model(feed, training=False)[0, c, c, c]
            target = tf.math.log(tf.reduce_max(p) + 1e-12)
        g = tape.gradient(target, inp)[0].numpy()
        total = total + np.abs(g).sum(-1)
    return total / len(x)


class SplitModel:
    """A U-Net cut into its encoder and decoder, so features can be swapped between inputs.

    ``parts`` are the tensors that cross the cut: the output of every encoder
    block (the skip connections) and of the bottleneck. Everything the decoder
    knows about the tracers goes through them. In a model conditioned on the
    line of sight the decoder also reads the line-of-sight channels, so it is
    given the input as well.

    Inputs are single crops, (1, x, y, z, channels). Not for models that take
    the tracer spacing as a second input.
    """

    def __init__(self, model):
        import keras
        import tensorflow as tf

        from .models import is_conditioned
        if is_conditioned(model):
            raise ValueError("models conditioned on the tracer spacing are not supported")
        self.model = model
        self.blocks = block_names(model)
        end = self.blocks.index("bottom_relu2") + 1
        self.parts = self.blocks[:end]
        cut = [model.get_layer(n).output for n in self.parts]
        logits = model.get_layer("logits").output
        encoder = keras.Model(model.inputs, cut)
        self.decoder_reads_input = any(layer.name == "los_channels" for layer in model.layers)
        decoder = keras.Model(cut + (list(model.inputs) if self.decoder_reads_input else []), logits)
        whole = keras.Model(model.inputs, logits)
        blocks = keras.Model(model.inputs, [model.get_layer(n).output for n in self.blocks])
        self._encode = tf.function(lambda x: encoder(x, training=False), reduce_retracing=True)
        self._decode = tf.function(lambda p: decoder(p, training=False), reduce_retracing=True)
        self._logits = tf.function(lambda x: whole(x, training=False), reduce_retracing=True)
        self._blocks = tf.function(lambda x: blocks(x, training=False), reduce_retracing=True)
        self.encoder, self.decoder, self.whole = encoder, decoder, whole

    @staticmethod
    def _tensor(x):
        import tensorflow as tf
        return tf.convert_to_tensor(np.asarray(x, np.float32))

    def encode(self, x) -> list:
        """The parts for one crop, kept on the GPU."""
        return list(self._encode(self._tensor(x)))

    def decoder_inputs(self, parts, x) -> list:
        return list(parts) + ([self._tensor(x)] if self.decoder_reads_input else [])

    @staticmethod
    def moved(parts, i: int, step: np.ndarray) -> list:
        """The parts with the same ``step`` (one value per channel) added to every voxel of part ``i``."""
        import tensorflow as tf
        parts = list(parts)
        parts[i] = parts[i] + tf.cast(step, parts[i].dtype)
        return parts

    def decode(self, parts, x, inside=(slice(None),) * 3) -> np.ndarray:
        """Logits (x, y, z, classes) of the voxels ``inside`` the crop, from given parts."""
        return self._decode(self.decoder_inputs(parts, x))[0][inside].numpy().astype(np.float32)

    def logits(self, x, inside=(slice(None),) * 3) -> np.ndarray:
        """Logits of the uncut model."""
        return self._logits(self._tensor(x))[0][inside].numpy().astype(np.float32)

    def features_at(self, x, at: np.ndarray) -> dict[str, np.ndarray]:
        """Every block's features at voxels ``at`` (m, 3) of the crop: {block: (m, channels)}.

        A block at 1/2^l resolution gives the features of the coarse voxel that holds the voxel.
        """
        import tensorflow as tf
        x = self._tensor(x)
        out = {}
        for name, f in zip(self.blocks, self._blocks(x)):
            coarse = np.asarray(at) // (x.shape[1] // f.shape[1])
            out[name] = tf.gather_nd(f[0], coarse).numpy().astype(np.float32)
        return out


def recompute_batch_norm(model, batches) -> None:
    """Replace the model's batch-normalization averages by those over ``batches``, in place.

    ``batches`` is a list of inputs (b, x, y, z, channels). The weights stay as
    they are. Each batch is passed through in training mode, and the stored
    mean and variance become the plain mean over the batches (Li et al. 2016).
    """
    import keras
    layers = [layer for layer in model.layers if isinstance(layer, keras.layers.BatchNormalization)]
    momentum = [layer.momentum for layer in layers]
    for i, batch in enumerate(batches):
        for layer in layers:
            layer.momentum = i / (i + 1)
        model(np.asarray(batch, np.float32), training=True)
    for layer, m in zip(layers, momentum):
        layer.momentum = m


def untrained_copy(model, batches, seed: int = 0):
    """The same architecture with new random weights, and batch-normalization averages from ``batches``."""
    import keras
    keras.utils.set_random_seed(seed)
    copy = keras.models.clone_model(model)
    recompute_batch_norm(copy, batches)
    return copy


def _wall_minus_void(logits, at):
    """Mean over voxels ``at`` of the wall logit minus the void logit."""
    import tensorflow as tf
    picked = tf.cast(tf.gather_nd(logits[0], np.asarray(at)), tf.float32)
    return tf.reduce_mean(picked[:, 1] - picked[:, 0])


def integrated_gradients(split: SplitModel, x: np.ndarray, baseline: np.ndarray, at: np.ndarray,
                         steps: int = 32) -> tuple[np.ndarray, float]:
    """What each input voxel adds to the wall-minus-void logit at voxels ``at`` (Sundararajan et al. 2017).

    Gradients are averaged along the straight path from ``baseline`` to ``x``
    (both (1, x, y, z, channels)) and multiplied by their difference. Returns
    the attributions summed over channels, (x, y, z), and the change in the
    logit difference between the two inputs, which the attributions should add
    up to.
    """
    import tensorflow as tf
    x, baseline = split._tensor(x), split._tensor(baseline)
    total = tf.zeros_like(x)
    for i in range(steps):
        point = baseline + (i + 0.5) / steps * (x - baseline)
        with tf.GradientTape() as tape:
            tape.watch(point)
            y = _wall_minus_void(split._logits(point), at)
        total += tape.gradient(y, point)
    change = _wall_minus_void(split._logits(x), at) - _wall_minus_void(split._logits(baseline), at)
    return tf.reduce_sum(total / steps * (x - baseline), -1)[0].numpy(), float(change)


def seg_grad_cam(split: SplitModel, x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Seg-Grad-CAM at the bottleneck for the wall-minus-void logit at ``at`` (Vinogradova et al. 2020).

    Vinogradova et al. use the logit of one class; the difference is used here
    so the map answers the same question as :func:`integrated_gradients`.
    Returns the heatmap on the bottleneck's coarse voxels.
    """
    import tensorflow as tf
    parts = split.encode(x)
    with tf.GradientTape() as tape:
        tape.watch(parts[-1])
        y = _wall_minus_void(split._decode(split.decoder_inputs(parts, x)), at)
    weight = tf.reduce_mean(tf.cast(tape.gradient(y, parts[-1]), tf.float32), axis=(1, 2, 3), keepdims=True)
    return tf.nn.relu(tf.reduce_sum(weight * tf.cast(parts[-1], tf.float32), -1))[0].numpy()


def squared_gradient(split: SplitModel, x: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Squared gradient of the wall-minus-void logit at ``at``, summed over input channels, (x, y, z)."""
    import tensorflow as tf
    x = split._tensor(x)
    with tf.GradientTape() as tape:
        tape.watch(x)
        y = _wall_minus_void(split._logits(x), at)
    return tf.reduce_sum(tape.gradient(y, x) ** 2, -1)[0].numpy()
