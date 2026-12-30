"""Pieces of a training run through survey masks (``data.survey``): masks, tracers, samplers.

The masks come from ``data.survey.mask_dir`` under the catalog root
(notebook 30): ``dr7.npz`` and ``synthetic_{train,val,test}_NN.npz``. DR7
serves every split, each with its own rotations; each synthetic set serves
one split only.

Requires TensorFlow (through ``survey_sampler``).
"""

from __future__ import annotations

import json
import time
import warnings
import zipfile
import zlib
from pathlib import Path

import numpy as np

from .inputs import smoothing_cells
from .observe.sky_mask import SkyMask, fill_enclosed_gaps
from .preprocess import FLOOR
from .survey_inputs import TracerIndex, star_fraction

SPLITS = ("train", "val", "test")


def load_masks(cfg: dict, catalog) -> tuple[dict, dict]:
    """(name -> SkyMask, split -> {"dr7": [...], "synthetic": [...]})."""
    d = Path(catalog.root) / cfg["data"]["survey"]["mask_dir"]
    if not (d / "dr7.npz").exists():
        raise FileNotFoundError(f"no dr7.npz in {d}; notebook 30 makes the masks")
    masks = {"dr7": SkyMask.load(d / "dr7.npz")}
    groups = {}
    for split in SPLITS:
        names = []
        for p in sorted(d.glob(f"synthetic_{split}_*.npz")):
            masks[p.stem] = SkyMask.load(p)
            names.append(p.stem)
        groups[split] = {"dr7": ["dr7"], "synthetic": names}
    return masks, groups


def tracer_parts(cfg: dict, catalog, names: list[str], norms: dict, n: int, box: float):
    """Per input: TracerIndex, channel normalizers {"raw", "smooth", "wide"}, box mean density, sigma in cells.

    The box mean is the tracers' total mass over n^3 cells, the mean of the
    unmasked grid. A tracer catalog must match its grid's box.
    """
    smoothing = cfg["data"]["smoothing"]
    indexes, norm_list, rho_bar, sigma = [], [], [], []
    for name in names:
        t = catalog.load_tracers(catalog.tracers_for(name))
        if abs(t.box_size - box) > 1e-6:
            raise ValueError(f"{name}: tracer box {t.box_size} differs from the grid's {box}")
        mass = t.mass if t.mass is not None else np.ones(len(t.pos))
        indexes.append(TracerIndex(np.asarray(t.pos, np.float64), np.asarray(mass, np.float64), box))
        rho_bar.append(float(np.sum(mass, dtype=np.float64)) / n ** 3)
        sigma.append(smoothing_cells(smoothing, catalog.info(name).get("spacing"), box / n) if smoothing else None)
        norm_list.append(channel_norms(cfg, norms, name))
    return indexes, norm_list, rho_bar, sigma


def channel_norms(cfg: dict, norms: dict, name: str) -> dict:
    """The saved normalizers of one input's density channels, by channel ("raw", "smooth", "wide")."""
    smoothing, entry = cfg["data"]["smoothing"], {}
    if not smoothing or smoothing.get("keep_raw", True):
        entry["raw"] = norms[name]
    if smoothing:
        entry["smooth"] = norms[f"{name}#smooth"]
        if "wide" in (cfg["data"].get("extra_channels") or ()):
            entry["wide"] = norms[f"{name}#wide"]
    return entry


def samplers(cfg: dict, catalog, out: Path, regions: dict, names: list[str], labels: list[np.ndarray],
             spacings, los: dict | None, label_copies: int, n: int, box: float, thin_wall: dict | None = None):
    """The training sampler and the fixed validation batches (label -> list of (x, y)).

    ``thin_wall`` (weight, thickness in cells, class ids) goes to the training
    sampler only; validation is not weighted. One training crop is checked
    against the NumPy reference first (:func:`check_sampler`).
    """
    from .config import input_label
    from .survey_sampler import SurveySampler
    from .run_setup import _shift, _to_numpy
    sv, tr = cfg["data"]["survey"], cfg["training"]
    norms = json.loads((Path(out) / "normalization.json").read_text())
    masks, groups = load_masks(cfg, catalog)
    stars = {name: star_fraction(m) for name, m in masks.items()}
    indexes, norm_list, rho_bar, sigma = tracer_parts(cfg, catalog, names, norms, n, box)
    observer = cfg["data"]["line_of_sight"]["observer"]
    common = dict(masks=masks, n=n, box=box, fill=sv["fill"], coverage_channel=sv["coverage_channel"],
                  r_max=sv["r_max"], min_observed=sv["min_observed"], observer=observer,
                  star_fractions=stars, line_of_sight=los)
    train = SurveySampler(indexes, labels, regions["train"], mask_groups=groups["train"],
                          mask_mix=sv["mask_mix"], norms=norm_list, rho_bar=rho_bar, sigma_cells=sigma,
                          crop=tr["crop"], batch_size=tr["batch_size"], steps_per_epoch=tr["steps_per_epoch"],
                          rotate=tr["rotate"], seed=cfg["seed"], spacings=spacings,
                          curriculum=tr["curriculum"], label_copies=label_copies,
                          shifts=[_shift(catalog, nm) for nm in names], thin_wall=thin_wall, **common)
    check_sampler(train)
    val_batches = {}
    for i, name in enumerate(names):
        source = SurveySampler([indexes[i]], [labels[i]], regions["val"], mask_groups=groups["val"],
                               mask_mix=sv["validation_mix"], norms=[norm_list[i]], rho_bar=[rho_bar[i]],
                               sigma_cells=[sigma[i]], crop=tr["val_crop"], batch_size=tr["batch_size"],
                               steps_per_epoch=tr["val_batches"], rotate=False, seed=cfg["seed"] + 1,
                               spacings=[spacings[i]] if spacings is not None else None,
                               shifts=[_shift(catalog, name)], **common)
        val_batches[input_label(name)] = [(_to_numpy(x), np.asarray(t, np.uint8))
                                          for x, t in (source.batch_at(j) for j in range(len(source)))]
    return train, val_batches


CHECK_STEPS = 5                  # batches searched for the crops check_sampler uses
CHECK_TOLERANCE = 0.01           # two voxels differ if log10(density / mean + floor) does by more than this
CHECK_SHARE = 1e-4               # share of voxels allowed to differ: positions are float32 on the GPU, which moves a
                                 # little of a galaxy's weight across a cell edge now and then


def check_sampler(sampler) -> dict:
    """Stop early if the sampler's crops differ from the NumPy reference, or do not fit in memory.

    Builds one crop of the input with the least padding both ways
    (``survey_inputs.crop_reference``) and compares its channels as the network
    sees them before standardizing, then one crop of the input with the most
    padding on the sampler's device only, for its memory and time. Returns the
    share of voxels that differ, per channel. Draws nothing the training steps depend on.
    """
    crops = [d for step in range(CHECK_STEPS) for d in sampler.draws(step)["crops"]]
    small = min(crops, key=lambda d: (sampler.rad[d["input"]], -d["observed_estimate"]))
    large = max(crops, key=lambda d: sampler.rad[d["input"]])
    t0 = time.time()
    diffs = compare_crop(sampler, small)
    t1 = time.time()
    np.asarray(sampler.all_fields(large)["smooth"])
    print("survey crops match the NumPy reference (share of voxels that differ: "
          + ", ".join(f"{k} {d:.1e}" for k, d in diffs.items())
          + f"; {t1 - t0:.0f} s); the most padded crop, {large['block']}^3 voxels, took {time.time() - t1:.1f} s",
          flush=True)
    return diffs


def compare_crop(sampler, crop: dict) -> dict:
    """Share of one crop's voxels that differ from the NumPy reference, per channel; raises above ``CHECK_SHARE``."""
    from .inputs import WIDE_FACTOR
    from .survey_inputs import crop_reference
    v = crop["input"]
    got = {k: None if f is None else np.asarray(f) for k, f in sampler.all_fields(crop).items()}
    diffs = {}
    for key, factor in (("smooth", 1.0), ("wide", WIDE_FACTOR)):
        if got[key] is None or not sampler.sigma[v]:
            continue
        # the reference thins with the crop's own seed, so it keeps the same tracers; random fill is not redrawn
        if sampler.fill == "random":
            continue
        raw, ref, cover = crop_reference(sampler.indexes[v], crop["origin"], sampler.crop, sampler.cell, sampler.box,
                                         sampler.masks, crop["view"], factor * sampler.sigma[v], sampler.fill,
                                         crop["thin_seed"], np.random.default_rng(0), sampler.star_fractions,
                                         sampler.observer)
        both = cover & got["cover"]
        diffs["coverage"] = float(np.mean(cover != got["cover"]))
        fields = {key: ref, "raw": raw}
        for name, r in fields.items():
            a, b = (np.log10(np.maximum(x[both], 0) / sampler.rho_bar[v] + FLOOR) for x in (got[name], r))
            diffs[name] = float(np.mean(np.abs(a - b) > CHECK_TOLERANCE)) if both.any() else 0.0
    bad = {k: d for k, d in diffs.items() if d > CHECK_SHARE}
    if bad:
        raise RuntimeError(f"survey crops differ from the NumPy reference (share of voxels, per channel): {bad}")
    return diffs


# ----------------------------------------------------------------------------- scoring

SCORE_MIN_SHARE = 0.2            # a scoring view observes at least this share of the scored region
EDGE_BANDS = (0, 10, 20)         # h^-1 Mpc, bands of distance to a survey boundary (boundary_distances)


def scoring_views(masks: dict, groups: dict, region_mask: np.ndarray, box: float, r_max, counts: dict,
                  seed: int, observer=(0.0, 0.0, 0.0), samples: int = 4000) -> list[tuple[str, "View", int]]:
    """Fixed views for scoring one region: (label, View, thinning seed).

    ``counts["dr7"]`` rotations of DR7 and one view of each of the first
    ``counts["synthetic"]`` masks of the split's synthetic set. Rotations and
    r_max are drawn from ``seed`` until a view observes at least
    ``SCORE_MIN_SHARE`` of the region (estimated on ``samples`` of its voxels).
    """
    from .observe.sky_mask import random_rotation
    from .survey_inputs import View, observed_voxels
    n = region_mask.shape[0]
    rng = np.random.default_rng((seed, 7))
    vox = np.argwhere(region_mask)
    pts = vox[rng.choice(len(vox), size=min(samples, len(vox)), replace=False)] * (box / n)
    plan = [("dr7", k) for k in range(counts.get("dr7", 0))]
    plan += [(name, 0) for name in groups["synthetic"][:counts.get("synthetic", 0)]]
    if counts.get("synthetic", 0) > len(groups["synthetic"]):
        raise ValueError(f"score_views asks for {counts['synthetic']} synthetic masks, the set has "
                         f"{len(groups['synthetic'])}")
    out = []
    for name, k in plan:
        for _ in range(10000):
            view = View(mask=name, rotation=random_rotation(rng), r_max=float(rng.uniform(*r_max)))
            if observed_voxels(pts, masks, view, box, observer).mean() >= SCORE_MIN_SHARE:
                break
        else:
            raise RuntimeError(f"no rotation of {name} observes {SCORE_MIN_SHARE:.0%} of the region")
        out.append((f"{name}#{k}" if name == "dr7" else name, view, int(rng.integers(2 ** 62))))
    return out


def tile_starts(n: int, tile: int, margin: int) -> list[tuple[int, int, int]]:
    """(tile start, first kept, end kept) along one axis; tiles stay inside the box."""
    if tile >= n:
        return [(0, 0, n)]
    step = tile - 2 * margin
    starts = list(range(0, n - tile + 1, step))
    if starts[-1] != n - tile:
        starts.append(n - tile)
    out = []
    for i, s in enumerate(starts):
        lo = 0 if i == 0 else s + margin
        hi = n if i == len(starts) - 1 else s + tile - margin
        if i > 0:
            lo = max(lo, out[-1][2])
        out.append((s, lo, hi))
    return out


def _region_tiles(region_mask: np.ndarray, tile: int, margin: int) -> list[list[tuple[int, int, int]]]:
    """Per axis, the tiles of :func:`tile_starts` whose kept part reaches the region's bounding box."""
    lo, hi = _bounding_box(region_mask)
    return [[t for t in tile_starts(region_mask.shape[0], tile, margin) if t[2] > lo[a] and t[1] < hi[a]]
            for a in range(3)]


def _bounding_box(mask: np.ndarray) -> tuple[list[int], list[int]]:
    """(first, end) index of the True voxels along each axis."""
    idx = [np.flatnonzero(mask.any(axis=tuple(b for b in range(3) if b != a))) for a in range(3)]
    return [int(i[0]) for i in idx], [int(i[-1]) + 1 for i in idx]


def predict_view(model, sampler, view, thin_seed: int, region_mask: np.ndarray, tile: int, margin: int,
                 batch_size: int, fill_seed: int = 0, on_scores=None):
    """Classes (uint8, IGNORE where not predicted or not observed) over the region's bounding box.

    ``sampler`` is a one-input :class:`SurveySampler` with crop = ``tile``;
    tiles are built by its GPU path, the same thinning seed in every tile.
    ``on_scores(scores, truth)``, if given, gets the class scores (voxels, classes)
    and true classes of the region's observed voxels, tile by tile, each voxel once.
    """
    from .labels import IGNORE
    from .survey_inputs import gather_tracers
    n = region_mask.shape[0]
    pred = np.full((n, n, n), IGNORE, np.uint8)
    axes = _region_tiles(region_mask, tile, margin)
    tiles = [(x, y, z) for x in axes[0] for y in axes[1] for z in axes[2]]
    rng = np.random.default_rng((fill_seed, thin_seed % 2 ** 32))
    for b in range(0, len(tiles), batch_size):
        group = tiles[b:b + batch_size]
        crops = []
        for tx, ty, tz in group:
            origin = np.array([tx[0], ty[0], tz[0]], np.int64)
            p, w, o, g = gather_tracers(sampler.indexes[0], origin, tile, sampler.rad[0], sampler.cell,
                                        sampler.box, sampler.masks, view, sampler.fill, thin_seed, rng,
                                        sampler.star_fractions, sampler.observer)
            crops.append({"input": 0, "origin": origin, "view": view, "block_origin": o, "block": g,
                          "pos_cells": (p / sampler.cell - o).astype(np.float32), "weights": w.astype(np.float32)})
        x, y = sampler.build({"crops": crops, "symmetry": None})
        if isinstance(y, tuple):
            y = y[0]
        out = model.predict_on_batch(x)
        if isinstance(out, (list, tuple)):
            out = out[0]
        out, y = np.asarray(out), np.asarray(y)
        cls = out.argmax(-1).astype(np.uint8)
        cls[y == IGNORE] = IGNORE
        for k, (tx, ty, tz) in enumerate(group):
            sl = tuple(slice(t[1], t[2]) for t in (tx, ty, tz))
            inner = tuple(slice(t[1] - t[0], t[2] - t[0]) for t in (tx, ty, tz))
            pred[sl] = cls[k][inner]
            if on_scores is not None:
                use = region_mask[sl] & (y[k][inner] != IGNORE)
                on_scores(out[k][inner][use], y[k][inner][use])
    return pred


def boundary_distances(region: np.ndarray, observed: np.ndarray, footprint_mask, view, box: float,
                       observer=(0.0, 0.0, 0.0), reach: float | None = None) -> dict:
    """Distances (h^-1 Mpc) from the region's grid points to each kind of survey boundary.

    ``observed``: the view's observed grid points (bool, n^3). ``footprint_mask``:
    the view's mask with its enclosed gaps filled (:func:`fill_enclosed_gaps`).
    The outer volume is what the view would observe without those gaps:
    inside the box, 0 < r <= r_max, inside the outer footprint. Returns arrays
    of shape n^3, meaningful on ``region``:

    - ``outer``: to the nearest grid point outside the outer volume (Euclidean
      distance transform; points beyond the box count as outside);
    - ``sphere``: r_max - r; ``box_face``: to the nearest box face, in the
      same convention as ``outer`` (one cell beyond the last grid point);
    - ``gap``: to the nearest unobserved grid point inside the outer volume
      (gaps and zero-completeness sectors); inf if none is within ``reach``;
    - ``nearest``: int8, which outer boundary is nearest: 0 sphere, 1 box face,
      2 footprint edge (the angular edge: neither of the others is within one
      cell of ``outer``).

    Computed on the region's bounding box widened by ``reach`` (default the
    last edge band plus two cells), so a distance beyond ``reach`` is only
    known to be beyond it.
    """
    from scipy import ndimage
    from .survey_inputs import View, _grid_points, observed_voxels
    n = region.shape[0]
    cell = box / n
    reach = reach if reach is not None else EDGE_BANDS[-1] + 2 * cell
    pad = int(np.ceil(reach / cell))
    lo, hi = [], []
    for a in range(3):
        idx = np.flatnonzero(region.any(axis=tuple(b for b in range(3) if b != a)))
        lo.append(max(int(idx[0]) - pad, 0))
        hi.append(min(int(idx[-1]) + 1 + pad, n))
    shape = tuple(h - l for l, h in zip(lo, hi))
    sl = tuple(slice(l, h) for l, h in zip(lo, hi))
    filled_view = View(mask="filled", rotation=view.rotation, r_max=view.r_max)
    outer = np.zeros(shape, bool)
    for i in range(0, shape[0], 16):
        sub = min(16, shape[0] - i)
        pts = _grid_points((lo[0] + i, lo[1], lo[2]), (sub, shape[1], shape[2]), cell)
        outer[i:i + sub] = observed_voxels(pts, {"filled": footprint_mask}, filled_view, box, observer)

    def padded(a, inner_value):
        # One cell of padding: beyond the box is outside (False); a crop side inside the box is not a boundary.
        p = np.pad(a, 1, constant_values=inner_value)
        for ax in range(3):
            if lo[ax] == 0:
                p[(slice(None),) * ax + (0,)] = False
            if hi[ax] == n:
                p[(slice(None),) * ax + (-1,)] = False
        return p

    core = (slice(1, -1),) * 3
    d_outer = (ndimage.distance_transform_edt(padded(outer, True))[core] * cell).astype(np.float32)
    no_gap = observed[sl] | ~outer
    if no_gap.all():
        d_gap = np.full(shape, np.inf, np.float32)
    else:
        d_gap = (ndimage.distance_transform_edt(np.pad(no_gap, 1, constant_values=True))[core] * cell)
        d_gap = d_gap.astype(np.float32)
        d_gap[d_gap > reach] = np.inf
    axes = [l + np.arange(s) for l, s in zip(lo, shape)]
    face = [np.minimum(ax + 1, n - ax) * cell for ax in axes]
    d_box = np.minimum(np.minimum(face[0][:, None, None], face[1][None, :, None]), face[2][None, None, :])
    o = np.asarray(observer, np.float64)
    r = np.sqrt((axes[0][:, None, None] * cell - o[0]) ** 2 + (axes[1][None, :, None] * cell - o[1]) ** 2
                + (axes[2][None, None, :] * cell - o[2]) ** 2)
    d_sphere = view.r_max - r
    is_box = d_box <= d_outer + cell
    is_sphere = d_sphere <= d_outer + cell
    nearest = np.full(shape, 2, np.int8)
    nearest[is_box] = 1
    nearest[is_sphere & (~is_box | (d_sphere <= d_box))] = 0
    out = {}
    for key, v, fill in (("outer", d_outer, np.inf), ("gap", d_gap, np.inf), ("sphere", d_sphere, np.nan),
                         ("box_face", d_box, np.nan), ("nearest", nearest, -1)):
        full = np.full((n, n, n), fill, np.int8 if key == "nearest" else np.float32)
        full[sl] = v
        out[key] = full
    return out


BOUNDARY_KINDS = ("sphere", "box_face", "footprint_edge")    # order of boundary_distances' "nearest"


def boundary_subsets(scored: np.ndarray, dist: dict) -> dict:
    """Named subsets of the ``scored`` voxels by distance to the survey boundaries (``EDGE_BANDS``).

    ``outer_edge_<band>``: by distance to the nearest outer boundary (the
    r_max sphere, a box face or the footprint's outer edge);
    ``outer_edge_<band>_<kind>``: the same, split by which one is nearest;
    ``gap_<band>_outer>=<last band>``: by distance to the nearest gap inside
    the footprint, only voxels at least the last band from every outer boundary.
    """
    edges = list(EDGE_BANDS) + [np.inf]
    bands = [(a, b, f"{a}-{b}" if np.isfinite(b) else f">={a}") for a, b in zip(edges[:-1], edges[1:])]

    def within(d, a, b):            # the last band is open: it also holds inf (nothing within reach)
        return (d >= a) & (d < b) if np.isfinite(b) else d >= a

    out = {}
    for a, b, band in bands:
        m = scored & within(dist["outer"], a, b)
        out[f"outer_edge_{band}"] = m
        for k, kind in enumerate(BOUNDARY_KINDS):
            out[f"outer_edge_{band}_{kind}"] = m & (dist["nearest"] == k)
    far = scored & (dist["outer"] >= EDGE_BANDS[-1])
    for a, b, band in bands:
        out[f"gap_{band}_outer>={EDGE_BANDS[-1]}"] = far & within(dist["gap"], a, b)
    return out


def _view_key(view) -> tuple:
    return view.mask, np.asarray(view.rotation).tobytes(), float(view.r_max)


def _region_distances(region: np.ndarray, observed: np.ndarray, footprint_mask, view, box: float, observer,
                      cache: dict) -> dict:
    """:func:`boundary_distances` at the region's voxels (1D, in the order of ``array[region]``).

    They don't depend on the tracers, so ``cache`` keeps them per view for the
    next tracer spacing. They are used again only if exactly the same voxels
    are observed. One cache serves one region.
    """
    key, packed = _view_key(view), np.packbits(observed)
    if key not in cache or not np.array_equal(cache[key][0], packed):
        d = boundary_distances(region, observed, footprint_mask, view, box, observer)
        cache[key] = packed, {k: d[k][region] for k in ("outer", "gap", "nearest")}
    return cache[key][1]


def _view_counts(y: np.ndarray, pred: np.ndarray, observed: np.ndarray, region: np.ndarray, dist: dict | None):
    """(confusion matrix, {subset: (its confusion matrix, share of the scored voxels)}) of one view.

    ``dist``: from :func:`_region_distances`; None for no subsets. Only the region's voxels are counted.
    """
    from .evaluate import confusion_matrix
    scored, y = observed[region], y[region]
    pred = np.where(scored, pred[region], 0)
    subsets = {key: (confusion_matrix(y, pred, mask=m), float(m.sum() / max(scored.sum(), 1)))
               for key, m in (boundary_subsets(scored, dist).items() if dist is not None else ())}
    return confusion_matrix(y, pred, mask=scored), subsets


MAX_VIEW_MISMATCH = 1e-3         # share of voxels on a view's edges that float32 rounding may put on the other side


def _prediction_settings(sv: dict, tile: int, margin: int, view, thin_seed: int) -> dict:
    """What a saved prediction depends on besides the weights and the input."""
    return {"fill": sv["fill"], "coverage_channel": sv["coverage_channel"], "crop": tile, "margin": margin,
            "mask": view.mask, "rotation": np.asarray(view.rotation).tolist(), "r_max": view.r_max,
            "thin_seed": thin_seed}


def _save_prediction(path: Path, pred: np.ndarray, region: np.ndarray, settings: dict) -> None:
    """The predicted classes on the region's bounding box (uint8, IGNORE where not observed), compressed."""
    lo, hi = _bounding_box(region)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, classes=pred[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], origin=np.array(lo),
                        shape=np.array(pred.shape), settings=json.dumps(settings))


def _view_observed(region: np.ndarray, tile: int, margin: int, masks: dict, view, box: float, observer) -> np.ndarray:
    """The voxels ``view`` observes (bool, n^3) in the tiles that :func:`predict_view` keeps."""
    from .survey_inputs import _grid_points, observed_voxels
    kept = [slice(t[0][1], t[-1][2]) for t in _region_tiles(region, tile, margin)]
    size = [k.stop - k.start for k in kept]
    observed = np.zeros(region.shape, bool)
    for x in range(kept[0].start, kept[0].stop, 16):
        d = min(16, kept[0].stop - x)
        pts = _grid_points((x, kept[1].start, kept[2].start), (d, size[1], size[2]), box / region.shape[0])
        observed[x:x + d, kept[1], kept[2]] = observed_voxels(pts, masks, view, box, observer)
    return observed


def _load_prediction(path: Path, weights: Path, region: np.ndarray, settings: dict, masks: dict, view,
                     box: float, observer=(0.0, 0.0, 0.0), cache: dict | None = None):
    """(classes, observed) as from :func:`predict_view`, read from a saved file; None if it can't be used.

    The file has to be newer than ``weights``, cover the same bounding box,
    observe the same voxels as ``view`` (up to ``MAX_VIEW_MISMATCH``) and have
    been saved with the same ``settings``. Files written before the settings
    were saved are judged on the rest. The file stops at the bounding box, so
    beyond it the classes are IGNORE and ``observed`` comes from the view.
    ``cache``: keeps the view's observed voxels for the next call with the same region.
    """
    from .labels import IGNORE

    def no(why):
        print(f"{path.name}: not reused, {why}", flush=True)

    if not path.exists():
        return None
    if path.stat().st_mtime <= weights.stat().st_mtime:
        return no("older than the model's weights")
    try:
        with np.load(path) as f:
            classes, origin, shape = f["classes"], f["origin"].tolist(), tuple(f["shape"].tolist())
            saved = json.loads(str(f["settings"])) if "settings" in f.files else None
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile, zlib.error) as err:
        return no(f"unreadable ({type(err).__name__})")
    lo, hi = _bounding_box(region)
    if shape != region.shape or origin != lo or classes.shape != tuple(h - l for l, h in zip(lo, hi)):
        return no("saved for another region")
    if saved is not None and saved != settings:
        return no("saved with other settings: " + ", ".join(k for k in settings if saved.get(k) != settings[k]))
    cache, key = {} if cache is None else cache, _view_key(view)
    if key not in cache:
        cache[key] = np.packbits(_view_observed(region, settings["crop"], settings["margin"], masks, view, box,
                                                observer))
    observed = np.unpackbits(cache[key], count=region.size).reshape(region.shape).astype(bool)
    inside = tuple(slice(l, h) for l, h in zip(lo, hi))
    if (observed[inside] != (classes != IGNORE)).mean() > MAX_VIEW_MISMATCH:
        return no("saved for another view")
    observed[inside] = classes != IGNORE
    pred = np.full(region.shape, IGNORE, np.uint8)
    pred[inside] = classes
    return pred, observed


def _scores(cm) -> dict:
    """``evaluate.scores``, quiet for an empty subset (no voxels: every score is NaN)."""
    from .evaluate import scores
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return scores(cm)


def score_survey(out, split: str = "test", catalog=None, model=None, inputs: list[str] | None = None,
                 cfg: dict | None = None, save_predictions: bool = True,
                 reuse_predictions: bool = False, curves: dict | None = None, by_distance: bool = True) -> dict:
    """Score a survey run on ``split`` ("test" or "val") through its fixed scoring views.

    For each input and view: the region's voxels that the view observes are
    predicted (tiles of ``evaluate.crop`` cells, ``evaluate.margin`` cut from
    each side) and scored, also on subsets by distance to the survey
    boundaries (:func:`boundary_subsets`). Per input, the views are also
    pooled. Returns {input: {view label or "all views": result}};
    ``evaluate_run`` writes it to ``test_scores.json``. ``cfg``: the run's
    config with any overrides (default: read from the run folder).
    ``save_predictions``: also save each view's predicted classes to
    ``predictions/<split>_<input>_<view>.npz`` in the run folder.
    ``reuse_predictions``: read those files instead of predicting, where they
    are newer than ``best.keras`` and match the view and settings
    (:func:`_load_prediction`); the other views are predicted.
    ``curves``: a dict that gets, per input, the precision-recall and ROC
    curves of every class over the observed voxels of all views
    (``evaluate.class_threshold_curves``). They need the class scores, which
    are not saved, so this can't be combined with ``reuse_predictions``.
    ``by_distance=False`` leaves out the subsets, which take most of the time.
    """
    from .catalog import Catalog
    from .config import input_label, load_config
    from .inputs import shifted_labels
    from .evaluate import class_threshold_counts, curve_from_counts
    from .labels import CLASS_NAMES, IGNORE
    from .models import load_model
    from .split import load_split
    from .survey_sampler import SurveySampler
    from .run_setup import _line_of_sight, _rolled, _shift, _spacing
    if reuse_predictions and model is not None:
        raise ValueError("reuse_predictions compares the files with best.keras, so it can't be used with model")
    if reuse_predictions and curves is not None:
        raise ValueError("curves need class scores, and saved predictions only have classes")
    out = Path(out)
    cfg = cfg or load_config(out / "config.yaml")
    catalog = Catalog.for_config(cfg, catalog)
    sv, ev = cfg["data"]["survey"], cfg["evaluate"]
    model = model or load_model(out / "best.keras")
    names = inputs or ev["inputs"] or cfg["data"]["inputs"]
    labels = catalog.load(cfg["data"]["labels"])
    n, box = labels.n, labels.box_size
    tile = min(ev["crop"], n)
    regions = load_split(json.loads((out / "split.json").read_text()))
    norms = json.loads((out / "normalization.json").read_text())
    masks, groups = load_masks(cfg, catalog)
    footprints = {name: fill_enclosed_gaps(m) for name, m in masks.items()}
    stars = {name: star_fraction(m) for name, m in masks.items()}
    indexes, norm_list, rho_bar, sigma = tracer_parts(cfg, catalog, names, norms, n, box)
    los = _line_of_sight(cfg, out)
    observer = cfg["data"]["line_of_sight"]["observer"]
    conditioned = cfg["model"]["conditioning"] is not None
    results, shift = {}, None
    for i, name in enumerate(names):
        if shift is None or tuple(_shift(catalog, name)) != shift:      # another region: other distances
            shift, distances, view_observed = tuple(_shift(catalog, name)), {}, {}
        region = _rolled(regions[split].mask(n), shift)
        y = shifted_labels(catalog, [name], [labels.data])[0]
        views = scoring_views(masks, groups[split], region, box, sv["r_max"], sv["score_views"],
                              seed=cfg["seed"] + (1 if split == "val" else 2), observer=observer)
        sampler = SurveySampler([indexes[i]], [y], None, masks=masks, mask_groups=groups[split],
                                mask_mix={"dr7": 1.0}, norms=[norm_list[i]], rho_bar=[rho_bar[i]],
                                sigma_cells=[sigma[i]], n=n, box=box, fill=sv["fill"],
                                coverage_channel=sv["coverage_channel"], r_max=sv["r_max"],
                                min_observed=0.0, crop=tile, batch_size=ev["batch_size"],
                                steps_per_epoch=1, rotate=False, seed=0,
                                spacings=[_spacing(catalog, name)] if conditioned else None,
                                line_of_sight=los, shifts=[_shift(catalog, name)], observer=observer,
                                star_fractions=stars)
        per_view, total, total_bands = {}, 0, {}
        counts = [0] * len(CLASS_NAMES)

        def count(scores, truth, counts=counts):
            called = scores.argmax(-1)
            for c in range(len(counts)):
                counts[c] = counts[c] + class_threshold_counts(scores[:, c].astype(np.float32), truth, called, c)

        for label, view, thin_seed in views:
            path = out / "predictions" / f"{split}_{input_label(name)}_{label}.npz"
            settings = _prediction_settings(sv, tile, ev["margin"], view, thin_seed)
            saved = (_load_prediction(path, out / "best.keras", region, settings, masks, view, box, observer,
                                      view_observed)
                     if reuse_predictions else None)
            if saved is not None:
                pred, observed = saved
            else:
                pred = predict_view(model, sampler, view, thin_seed, region, tile, ev["margin"], ev["batch_size"],
                                    on_scores=count if curves is not None else None)
                observed = pred != IGNORE
            dist = (_region_distances(region, observed, footprints[view.mask], view, box, observer, distances)
                    if by_distance else None)
            cm, subsets = _view_counts(y, pred, observed, region, dist)
            bands = {}
            for key, (bcm, share) in subsets.items():
                bands[key] = {**_scores(bcm), "confusion_matrix": bcm.tolist(), "share_of_scored_voxels": share}
                total_bands[key] = total_bands.get(key, 0) + bcm
            if save_predictions and saved is None:
                _save_prediction(path, pred, region, settings)
            per_view[label] = {**_scores(cm), "confusion_matrix": cm.tolist(),
                               "observed_share_of_region": float(cm.sum() / region.sum()),
                               "mask": view.mask, "rotation": np.asarray(view.rotation).tolist(),
                               "r_max": view.r_max, "subsets": bands}
            total = total + cm
            print(f"{name}, {label}: MCC {per_view[label]['mcc']:.3f} on "
                  f"{per_view[label]['observed_share_of_region']:.0%} of the {split} region"
                  + (" (saved prediction)" if saved is not None else ""), flush=True)
        per_view["all views"] = {**_scores(total), "confusion_matrix": total.tolist(),
                                 "subsets": {k: {**_scores(v), "confusion_matrix": v.tolist()}
                                             for k, v in total_bands.items()}}
        results[name] = per_view
        if curves is not None:
            curves[name] = {c: curve_from_counts(k) for c, k in zip(CLASS_NAMES, counts)}
    return results


def survey_curves(out, split: str = "test", catalog=None, inputs: list[str] | None = None) -> dict:
    """Precision-recall and ROC curves of a finished survey run, without scoring it again in full.

    Every input is predicted through the scoring views of :func:`score_survey`
    and its curves are added to ``class_curves.json`` in the run folder as soon
    as they are done, as {input: {split: {class: curve}}}. Inputs already there
    and newer than ``best.keras`` are skipped. ``test_scores.json`` and the saved
    predictions are left as they are; the MCC is printed next to the one in
    ``test_scores.json``, and the two should agree.
    """
    from .config import load_config
    from .models import load_model
    from .report import plain
    out = Path(out)
    cfg = load_config(out / "config.yaml")
    names = inputs or cfg["evaluate"]["inputs"] or cfg["data"]["inputs"]
    path, weights = out / "class_curves.json", out / "best.keras"
    fresh = path.exists() and path.stat().st_mtime > weights.stat().st_mtime
    saved = json.loads(path.read_text()) if fresh else {}
    todo = [name for name in names if split not in saved.get(name, {})]
    scores = out / "test_scores.json"
    before = json.loads(scores.read_text()) if split == "test" and scores.exists() else {}
    model, start = load_model(weights) if todo else None, time.time()
    for i, name in enumerate(todo, 1):
        got = {}
        result = score_survey(out, split, catalog, model=model, inputs=[name], save_predictions=False, curves=got,
                              by_distance=False)[name]["all views"]
        saved.setdefault(name, {})[split] = plain(got[name])
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(saved))
        tmp.replace(path)
        old = before.get(name, {}).get("all views")
        minutes = (time.time() - start) / 60
        print(f"{name}: curves saved, MCC {result['mcc']:.4f}"
              + (f" ({old['mcc']:.4f} in test_scores.json)" if old else "")
              + f"; {i} of {len(todo)}, about {minutes / i * (len(todo) - i):.0f} min left", flush=True)
    return saved
