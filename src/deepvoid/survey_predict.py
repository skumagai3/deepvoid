"""Predict the cosmic web from the galaxies of a real survey.

:func:`predict_survey` runs a model trained through survey masks
(``data.survey``) on galaxies that come with a sky mask and a distance range,
and no labels. It differs from scoring on a simulation in four ways:

- the volume is the survey's own bounding box, not a cubic simulation box.
  The observer sits where the survey puts it, usually inside that box with
  galaxies on several sides, so directions are not wrapped around the box;
- the galaxies are already thinned by the survey's incompleteness, so all of
  them are kept and weighted by one over the completeness, as the galaxies
  that survive the thinning are in training;
- the mean density, the unit of the model's input, is measured from the
  survey: the weighted galaxies over the observed volume;
- voxels closer than the near limit count as unobserved.

Voxels have the size the model was trained on. The model's smoothing lengths
follow the survey's mean galaxy spacing, and the input is standardized with the
saved statistics of the nearest trained spacing.

The tiling and the class shares need NumPy only; :func:`predict_survey` needs TensorFlow.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .labels import CLASS_NAMES, IGNORE
from .observe.sky_mask import SkyMask, unit_vectors
from .survey_inputs import View, observe_tracers, observed_voxels, star_fraction

IDENTITY = np.eye(3)
SAVED_SCORES = CLASS_NAMES[:3]        # void, wall, filament; the halo score is what is missing to 1


@dataclass
class SurveyClasses:
    """Predicted classes on a survey's bounding box (uint8, IGNORE where nothing was observed).

    Voxel (i, j, k) sits at ``(first + (i, j, k)) * cell`` h^-1 Mpc from the
    observer, along the axes of the sky mask. ``scores`` holds the model's score for
    the classes in ``SAVED_SCORES`` that were kept or loaded, by name, in steps of
    1/255 (uint8, 0 where nothing was observed).
    """

    classes: np.ndarray
    first: np.ndarray
    cell: float
    info: dict = field(default_factory=dict)
    scores: dict = field(default_factory=dict)

    def save(self, path) -> None:
        extra = {f"score_{name}": score for name, score in self.scores.items()}
        np.savez_compressed(path, classes=self.classes, first=np.asarray(self.first), cell=self.cell,
                            info=np.array(json.dumps(self.info)), **extra)

    @classmethod
    def load(cls, path, scores=()) -> "SurveyClasses":
        """Read a saved prediction with the scores named in ``scores`` (each as large as the classes)."""
        with np.load(path) as f:
            return cls(f["classes"], f["first"], float(f["cell"]), json.loads(str(f["info"])),
                       {name: f[f"score_{name}"] for name in scores})

    @staticmethod
    def saved_scores(path) -> tuple:
        """Names of the scores in a file, without reading them."""
        with np.load(path) as f:
            return tuple(k[len("score_"):] for k in f.files if k.startswith("score_"))

    def at(self, pos: np.ndarray) -> np.ndarray:
        """Class of the voxel nearest each position (h^-1 Mpc from the observer); IGNORE off the box."""
        i = np.rint(np.asarray(pos, np.float64) / self.cell).astype(np.int64) - self.first
        ok = np.all((i >= 0) & (i < self.classes.shape), axis=-1)
        i = np.where(ok[..., None], i, 0)
        return np.where(ok, self.classes[i[..., 0], i[..., 1], i[..., 2]], IGNORE).astype(np.uint8)

    def counts_by_distance(self, edges) -> np.ndarray:
        """Observed voxels per distance bin and class, shape (len(edges) - 1, classes)."""
        n_class = len(CLASS_NAMES)
        out = np.zeros((len(edges) + 1) * n_class, np.int64)
        for i, on, k in self._bins(edges):
            out += np.bincount(k * n_class + self.classes[i][on], minlength=out.size)
        return out.reshape(-1, n_class)[1:-1]

    def score_by_distance(self, name: str, edges) -> np.ndarray:
        """Sum of a class's score over the observed voxels in each distance bin.

        Divided by the voxels in the bin (:meth:`counts_by_distance`) it is the
        mean score.
        """
        if name not in self.scores:
            raise ValueError(f"the {name} score was not saved with this prediction or not loaded")
        out = np.zeros(len(edges) + 1)
        for i, on, k in self._bins(edges):
            out += np.bincount(k, weights=self.scores[name][i][on], minlength=out.size)
        return out[1:-1] / 255

    def _bins(self, edges):
        """For each plane: its index, the observed voxels, and their distance bins (0: before the first edge)."""
        edges = np.asarray(edges, np.float64)
        axes = [((self.first[a] + np.arange(s)) * self.cell) ** 2 for a, s in enumerate(self.classes.shape)]
        for i, plane in enumerate(self.classes):
            on = plane != IGNORE
            r = np.sqrt((axes[0][i] + axes[1][:, None] + axes[2][None, :])[on])
            yield i, on, np.searchsorted(edges, r, side="right")


def survey_extent(mask: SkyMask, r_max: float, cell: float, every: int = 8, pad: float = 2.0):
    """Bounding box of the observed volume in voxels: (first voxel, shape), counted from the observer.

    From every ``every``-th covered cell of the map in longitude and latitude,
    widened by ``pad`` h^-1 Mpc, which has to exceed ``every`` map cells at ``r_max``.
    """
    if np.radians(every * mask.step) * r_max > pad:
        raise ValueError(f"every {every}th cell of {mask.step:g} deg is wider than {pad} h^-1 Mpc at {r_max:g}")
    i, j = np.nonzero(mask.values[::every, ::every])
    u = unit_vectors(mask.lon0 + (i * every + 0.5) * mask.step, mask.lat0 + (j * every + 0.5) * mask.step) * r_max
    lo = np.floor((np.minimum(u.min(axis=0), 0) - pad) / cell).astype(np.int64)
    hi = np.ceil((np.maximum(u.max(axis=0), 0) + pad) / cell).astype(np.int64)
    return lo, tuple(int(s) for s in hi - lo + 1)


def mean_density(pos, weight, mask: SkyMask, r_range) -> tuple[float, float]:
    """(weighted galaxies per (h^-1 Mpc)^3, observed volume), with the weights of :func:`observe_tracers`."""
    view = View("survey", IDENTITY, r_range[1], r_min=r_range[0], thinned=True)
    _, w = observe_tracers(pos, np.asarray(weight, np.float64), np.zeros(len(pos)), {"survey": mask}, view, np.inf,
                           {"survey": star_fraction(mask)})
    volume = mask.area()["covered"] * (np.pi / 180) ** 2 * (r_range[1] ** 3 - r_range[0] ** 3) / 3
    return float(w.sum() / volume), volume


def observed_tiles(shape, tile: int, margin: int, observed, stride: int = 2) -> tuple[list, list]:
    """The tiles whose kept part has an observed voxel, and the observed share of each kept part.

    Checked on every ``stride``-th voxel along each axis. ``observed``: function
    of voxel indices (..., 3) giving True where observed. Tiles as in
    ``survey_run.tile_starts``, one (start, first kept, end kept) per axis.
    """
    from .survey_run import tile_starts
    axes = [tile_starts(s, tile, margin) for s in shape]
    tiles, shares = [], []
    for tx in axes[0]:
        for ty in axes[1]:
            for tz in axes[2]:
                idx = np.stack(np.meshgrid(*(np.arange(t[1], t[2], stride) for t in (tx, ty, tz)), indexing="ij"), -1)
                share = float(observed(idx).mean())
                if share > 0:
                    tiles.append((tx, ty, tz))
                    shares.append(share)
    return tiles, shares


def classify_tiles(shape, tiles, classify, batch_size: int, label: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Classes (uint8, IGNORE elsewhere) and scores (uint8, steps of 1/255, 0 elsewhere), with an ETA.

    ``classify(origins)`` gives both for a batch of tiles: classes (batch, tile, tile, tile)
    and scores (batch, tile, tile, tile, len(SAVED_SCORES)). Scores returned: one box per class, first axis.
    """
    out, scores = np.full(shape, IGNORE, np.uint8), np.zeros((len(SAVED_SCORES), *shape), np.uint8)
    t0, next_print = time.time(), 0
    for b in range(0, len(tiles), batch_size):
        group = tiles[b:b + batch_size]
        cls, score = classify([np.array([t[0] for t in g], np.int64) for g in group])
        for c, p, g in zip(cls, score, group):
            kept, inner = tuple(slice(t[1], t[2]) for t in g), tuple(slice(t[1] - t[0], t[2] - t[0]) for t in g)
            out[kept], scores[(slice(None), *kept)] = c[inner], np.moveaxis(p[inner], -1, 0)
        if b == 0:
            t0 = time.time()                       # the first batch also builds the graph
        elif time.time() - t0 > next_print:
            el, done, left = time.time() - t0, b, len(tiles) - b - len(group)
            print(f"  {label}: {b + len(group)} of {len(tiles)} tiles, about {el * left / done / 60:.1f} min left",
                  flush=True)
            next_print = el + 60
    return out, scores


def predict_survey(run, pos, weight, mask: SkyMask, r_range, spacing: float, catalog=None, model=None,
                   label: str = "survey") -> SurveyClasses:
    """Classes and scores for a survey's galaxies from a run trained with ``data.survey``.

    ``pos``: (N, 3) h^-1 Mpc from the observer along the mask's axes, in
    redshift space. ``weight``: what the run's tracers are weighted by
    (luminosity for the ``lum-light`` inputs), without the completeness.
    ``mask``: the survey's completeness, 0 outside the part of the sky the
    galaxies were taken from. ``r_range``: near and far limit, h^-1 Mpc.
    ``spacing``: mean galaxy separation after the completeness correction.
    The first tile is compared with the NumPy reference before anything else.
    """
    from .catalog import Catalog
    from .config import load_config
    from .inputs import smoothing_cells
    from .models import load_model
    from .survey_inputs import TracerIndex, gather_tracers
    from .survey_run import channel_norms, compare_crop
    from .survey_sampler import SurveySampler
    from .run_setup import _line_of_sight

    run = Path(run)
    cfg = load_config(run / "config.yaml")
    if not cfg["data"]["survey"]:
        raise ValueError(f"{run.name} was not trained through survey masks (data.survey)")
    catalog = Catalog.for_config(cfg, catalog)
    sv, ev, tile = cfg["data"]["survey"], cfg["evaluate"], cfg["evaluate"]["crop"]
    if sv["fill"] != "empty":
        raise ValueError("predict_survey is written for fill: empty")
    norms = json.loads((run / "normalization.json").read_text())
    spacings = {name: float(catalog.info(name)["spacing"]) for name in cfg["data"]["inputs"]}
    if not min(spacings.values()) <= spacing <= max(spacings.values()):
        raise ValueError(f"spacing {spacing:.2f} is outside the trained range "
                         f"{min(spacings.values()):g} to {max(spacings.values()):g} h^-1 Mpc")
    nearest = min(spacings, key=lambda name: abs(spacings[name] - spacing))
    los = _line_of_sight(cfg, run)
    cell = float(los["box_size"]) / int(los["n"]) if los else _grid_cell(catalog, nearest)

    first, shape = survey_extent(mask, r_range[1], cell)
    n = max(shape)                                   # the sampler wants a cube; tiles are placed inside ``shape``
    observer, box = -first * cell, n * cell
    masks, stars = {"survey": mask}, {"survey": star_fraction(mask)}
    view = View("survey", IDENTITY, float(r_range[1]), r_min=float(r_range[0]), thinned=True)
    density, volume = mean_density(pos, weight, mask, r_range)
    smoothing = cfg["data"]["smoothing"]
    sampler = SurveySampler(
        [TracerIndex(np.asarray(pos, np.float64) + observer, np.asarray(weight, np.float64), box)], [None], None,
        masks=masks, mask_groups={"survey": ["survey"]}, mask_mix={"survey": 1.0},
        norms=[channel_norms(cfg, norms, nearest)], rho_bar=[density * cell ** 3],
        sigma_cells=[smoothing_cells(smoothing, spacing, cell) if smoothing else None], n=n, box=box, fill="empty",
        coverage_channel=sv["coverage_channel"], min_observed=0.0, crop=tile, batch_size=ev["batch_size"],
        steps_per_epoch=1, rotate=False, spacings=[spacing] if cfg["model"]["conditioning"] is not None else None,
        line_of_sight={**los, "n": n, "box_size": box, "observer": observer.tolist(), "wrap": False} if los else None,
        observer=observer, star_fractions=stars)

    t0 = time.time()
    tiles, shares = observed_tiles(shape, tile, ev["margin"],
                                   lambda idx: observed_voxels(idx * cell, masks, view, box, observer))
    print(f"{label}: {len(pos):,} galaxies, {volume / 1e6:.1f} million (h^-1 Mpc)^3 observed, spacing {spacing:.2f} "
          f"(input statistics of {nearest}); box of {' x '.join(map(str, shape))} voxels, {len(tiles)} tiles with "
          f"something observed ({time.time() - t0:.0f} s)", flush=True)
    model = model or load_model(run / "best.keras")
    rng = np.random.default_rng(0)                   # unused with an empty fill

    def crop(origin):
        p, w, o, g = gather_tracers(sampler.indexes[0], origin, tile, sampler.rad[0], cell, box, masks, view, "empty",
                                    0, rng, stars, observer)
        return {"input": 0, "origin": origin, "view": view, "thin_seed": 0, "block_origin": o, "block": g,
                "pos_cells": (p / cell - o).astype(np.float32), "weights": w.astype(np.float32)}

    # checked on a tile about half observed, so the survey's edge is part of the comparison
    half = int(np.argmin(np.abs(np.array(shares) - 0.5)))
    check = crop(np.array([t[0] for t in tiles[half]], np.int64))
    diffs = compare_crop(sampler, check)
    if los:
        x = sampler.build({"crops": [check], "symmetry": None})[0]
        _check_directions(np.asarray(x["density"] if isinstance(x, dict) else x), check["origin"], cell, observer,
                          sampler.n_density)
    print(f"{label}: one tile matches the NumPy reference (share of voxels that differ: "
          + ", ".join(f"{k} {d:.1e}" for k, d in diffs.items()) + ")", flush=True)

    def classify(origins):
        x, y = sampler.build({"crops": [crop(o) for o in origins], "symmetry": None})
        out = model.predict_on_batch(x)
        out, hidden = np.asarray(out[0] if isinstance(out, (list, tuple)) else out), np.asarray(y) == IGNORE
        cls, part = out.argmax(-1).astype(np.uint8), np.rint(255 * out[..., :len(SAVED_SCORES)]).astype(np.uint8)
        cls[hidden], part[hidden] = IGNORE, 0
        return cls, part

    classes, scores = classify_tiles(shape, tiles, classify, ev["batch_size"], label)
    return SurveyClasses(classes, first, cell, {
        "run": run.name, "galaxies": len(pos), "spacing": float(spacing), "r_range": [float(r) for r in r_range],
        "volume": volume, "mean_density": density, "input_statistics": nearest, "tile": tile, "margin": ev["margin"]},
        dict(zip(SAVED_SCORES, scores)))


def _grid_cell(catalog, name: str) -> float:
    vol = catalog.load(name)
    return float(vol.box_size) / vol.n


def _check_directions(x: np.ndarray, origin, cell: float, observer, first_channel: int) -> None:
    """The tile's direction channels against unit vectors computed in NumPy."""
    axes = [(origin[a] + np.arange(x.shape[1 + a])) * cell - observer[a] for a in range(3)]
    d = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    r = np.linalg.norm(d, axis=-1, keepdims=True)
    want = np.divide(d, r, out=np.zeros_like(d), where=r > 0)
    far = r[..., 0] > 5 * cell                       # float32 positions blur the direction within a few voxels
    err = np.abs(x[0, ..., first_channel:first_channel + 3] - want)[far].max()
    if err > 1e-3:
        raise RuntimeError(f"the direction channels are off by up to {err:.3g}")
