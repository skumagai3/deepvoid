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
- :func:`tracer_features`: the arrangement of the tracers around a point
  (distances, shape, counts, weights), for classifiers that see nothing else.
- :func:`matched_rates`: compare an error rate between two groups of voxels
  at equal values of other properties.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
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
