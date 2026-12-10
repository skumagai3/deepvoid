"""Pieces of a training run through survey masks (``data.survey``): masks, tracers, samplers.

The masks come from ``data.survey.mask_dir`` under the catalog root
(notebook 30): ``dr7.npz`` and ``synthetic_{train,val,test}_NN.npz``. DR7
serves every split, each with its own rotations; each synthetic set serves
one split only.

Requires TensorFlow (through ``survey_sampler``).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .inputs import smoothing_cells
from .observe.sky_mask import SkyMask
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
    """Per input: TracerIndex, channel normalizers {"raw", "smooth"}, box mean density, sigma in cells.

    The box mean is the tracers' total mass over n^3 cells, the mean of the
    unmasked grid. A tracer catalog must match its grid's box.
    """
    smoothing = cfg["data"]["smoothing"]
    keep_raw = not smoothing or smoothing.get("keep_raw", True)
    indexes, norm_list, rho_bar, sigma = [], [], [], []
    for name in names:
        t = catalog.load_tracers(catalog.tracers_for(name))
        if abs(t.box_size - box) > 1e-6:
            raise ValueError(f"{name}: tracer box {t.box_size} differs from the grid's {box}")
        mass = t.mass if t.mass is not None else np.ones(len(t.pos))
        indexes.append(TracerIndex(np.asarray(t.pos, np.float64), np.asarray(mass, np.float64), box))
        rho_bar.append(float(np.sum(mass, dtype=np.float64)) / n ** 3)
        entry = {}
        if keep_raw:
            entry["raw"] = norms[name]
        if smoothing:
            entry["smooth"] = norms[f"{name}#smooth"]
            sigma.append(smoothing_cells(smoothing, catalog.info(name).get("spacing"), box / n))
        else:
            sigma.append(None)
        norm_list.append(entry)
    return indexes, norm_list, rho_bar, sigma


def samplers(cfg: dict, catalog, out: Path, regions: dict, names: list[str], labels: list[np.ndarray],
             spacings, los: dict | None, label_copies: int, n: int, box: float):
    """The training sampler and the fixed validation batches (label -> list of (x, y))."""
    from .config import input_label
    from .survey_sampler import SurveySampler
    from .train import _shift, _to_numpy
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
                          shifts=[_shift(catalog, nm) for nm in names], **common)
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


# ----------------------------------------------------------------------------- scoring

SCORE_MIN_SHARE = 0.2            # a scoring view observes at least this share of the scored region
EDGE_BANDS = (0, 10, 20)         # h^-1 Mpc, bands of distance to the nearest unobserved point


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


def predict_view(model, sampler, view, thin_seed: int, region_mask: np.ndarray, tile: int, margin: int,
                 batch_size: int, fill_seed: int = 0):
    """Classes (uint8, IGNORE where not predicted or not observed) over the region's bounding box.

    ``sampler`` is a one-input :class:`SurveySampler` with crop = ``tile``;
    tiles are built by its GPU path, the same thinning seed in every tile.
    """
    from .labels import IGNORE
    from .survey_inputs import gather_tracers
    n = region_mask.shape[0]
    pred = np.full((n, n, n), IGNORE, np.uint8)
    lo = [np.flatnonzero(region_mask.any(axis=tuple(b for b in range(3) if b != a))) for a in range(3)]
    axes = [[t for t in tile_starts(n, tile, margin) if t[2] > lo[a][0] and t[1] <= lo[a][-1]] for a in range(3)]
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
        cls = np.asarray(out).argmax(-1).astype(np.uint8)
        cls[np.asarray(y) == IGNORE] = IGNORE
        for k, (tx, ty, tz) in enumerate(group):
            sl = tuple(slice(t[1], t[2]) for t in (tx, ty, tz))
            inner = tuple(slice(t[1] - t[0], t[2] - t[0]) for t in (tx, ty, tz))
            pred[sl] = cls[k][inner]
    return pred


def edge_distance(observed: np.ndarray, cell: float) -> np.ndarray:
    """Distance (h^-1 Mpc) from each grid point to the nearest unobserved one; outside the box counts as unobserved."""
    from scipy import ndimage
    padded = np.pad(observed, 1, constant_values=False)
    return ndimage.distance_transform_edt(padded)[1:-1, 1:-1, 1:-1] * cell


def score_survey(out, split: str = "test", catalog=None, model=None, inputs: list[str] | None = None,
                 cfg: dict | None = None) -> dict:
    """Score a survey run on ``split`` ("test" or "val") through its fixed scoring views.

    For each input and view: the region's voxels that the view observes are
    predicted (tiles of ``evaluate.crop`` cells, ``evaluate.margin`` cut from
    each side) and scored, also by distance to the nearest unobserved point
    (``EDGE_BANDS``). Per input, the views are also pooled. Returns
    {input: {view label or "all views": result}}; ``evaluate_run`` writes it
    to ``test_scores.json``. ``cfg``: the run's config with any overrides
    (default: read from the run folder).
    """
    from .catalog import Catalog
    from .config import load_config
    from .evaluate import confusion_matrix, scores
    from .inputs import shifted_labels
    from .labels import IGNORE
    from .models import load_model
    from .split import load_split
    from .survey_sampler import SurveySampler
    from .train import _line_of_sight, _rolled, _shift, _spacing
    out = Path(out)
    cfg = cfg or load_config(out / "config.yaml")
    catalog = Catalog.for_config(cfg, catalog)
    sv, ev = cfg["data"]["survey"], cfg["evaluate"]
    model = model or load_model(out / "best.keras")
    names = inputs or ev["inputs"] or cfg["data"]["inputs"]
    labels = catalog.load(cfg["data"]["labels"])
    n, box = labels.n, labels.box_size
    regions = load_split(json.loads((out / "split.json").read_text()))
    norms = json.loads((out / "normalization.json").read_text())
    masks, groups = load_masks(cfg, catalog)
    stars = {name: star_fraction(m) for name, m in masks.items()}
    indexes, norm_list, rho_bar, sigma = tracer_parts(cfg, catalog, names, norms, n, box)
    los = _line_of_sight(cfg, out)
    observer = cfg["data"]["line_of_sight"]["observer"]
    conditioned = cfg["model"]["conditioning"] is not None
    results = {}
    for i, name in enumerate(names):
        region = _rolled(regions[split].mask(n), _shift(catalog, name))
        y = shifted_labels(catalog, [name], [labels.data])[0]
        views = scoring_views(masks, groups[split], region, box, sv["r_max"], sv["score_views"],
                              seed=cfg["seed"] + (1 if split == "val" else 2), observer=observer)
        sampler = SurveySampler([indexes[i]], [y], None, masks=masks, mask_groups=groups[split],
                                mask_mix={"dr7": 1.0}, norms=[norm_list[i]], rho_bar=[rho_bar[i]],
                                sigma_cells=[sigma[i]], n=n, box=box, fill=sv["fill"],
                                coverage_channel=sv["coverage_channel"], r_max=sv["r_max"],
                                min_observed=0.0, crop=min(ev["crop"], n), batch_size=ev["batch_size"],
                                steps_per_epoch=1, rotate=False, seed=0,
                                spacings=[_spacing(catalog, name)] if conditioned else None,
                                line_of_sight=los, shifts=[_shift(catalog, name)], observer=observer,
                                star_fractions=stars)
        per_view, total, total_bands = {}, 0, {}
        for label, view, thin_seed in views:
            pred = predict_view(model, sampler, view, thin_seed, region, min(ev["crop"], n), ev["margin"],
                                ev["batch_size"])
            observed = pred != IGNORE
            scored = region & observed
            cm = confusion_matrix(y, np.where(observed, pred, 0), mask=scored)
            dist = edge_distance(observed, box / n)
            bands = {}
            edges = list(EDGE_BANDS) + [np.inf]
            for a, b in zip(edges[:-1], edges[1:]):
                key = f"survey_edge_{a}-{b}" if np.isfinite(b) else f"survey_edge_>={a}"
                m = scored & (dist >= a) & (dist < b)
                bcm = confusion_matrix(y, np.where(observed, pred, 0), mask=m)
                bands[key] = {**scores(bcm), "confusion_matrix": bcm.tolist(),
                              "share_of_scored_voxels": float(m.sum() / max(scored.sum(), 1))}
                total_bands[key] = total_bands.get(key, 0) + bcm
            per_view[label] = {**scores(cm), "confusion_matrix": cm.tolist(),
                               "observed_share_of_region": float(scored.sum() / region.sum()),
                               "mask": view.mask, "rotation": np.asarray(view.rotation).tolist(),
                               "r_max": view.r_max, "subsets": bands}
            total = total + cm
            print(f"{name}, {label}: MCC {per_view[label]['mcc']:.3f} on "
                  f"{per_view[label]['observed_share_of_region']:.0%} of the {split} region", flush=True)
        per_view["all views"] = {**scores(total), "confusion_matrix": total.tolist(),
                                 "subsets": {k: {**scores(v), "confusion_matrix": v.tolist()}
                                             for k, v in total_bands.items()}}
        results[name] = per_view
    return results
