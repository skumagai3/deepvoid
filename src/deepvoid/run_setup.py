"""Run setup shared by every framework: data, split, normalization and targets.

:func:`prepare` does the part of a training run that comes before the
model: it reads the config's data, splits the box, fits the normalization on
the training region and builds the targets. The helpers below are used by
training, scoring and prediction alike. Nothing here imports TensorFlow,
Keras or PyTorch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .catalog import Catalog
from .config import DISTANCE_SUFFIX, EIGENVALUE_SUFFIXES, input_label, load_config, los_swap
from .geometry import distance_stats, face_distance_masks, line_of_sight_channels
from .inputs import align_line_of_sight, shifted_labels, smoothing_edges
from .inputs import build as build_input
from .labels import VOID
from .preprocess import auto_class_weights
from .split import Region, make_split, split_to_dict


@dataclass
class Setup:
    """What :func:`prepare` returns; see there."""
    labels: Any                 # the label volume (catalog entry)
    regions: dict               # "train", "val", "test" regions
    inputs: list                # normalized inputs, one (n, n, n, channels) array each
    y: list                     # labels per input (turned and shifted as the input is)
    los: dict | None            # saved line-of-sight settings, if the run has the channels
    names: list                 # input names
    conditioned: bool           # model conditioned on spacing
    spacings: list | None       # spacing of each input, for a conditioned model
    class_weights: Any          # None or one weight per class
    thin_wall: dict | None      # thin-wall weight, classes and thickness in cells
    cell: float | None          # cell size (h^-1 Mpc), set with thin_wall
    n_outputs: int              # 1, or the depth with deep supervision
    distance: list | None       # signed-distance targets per input
    dist_cfg: dict | None       # training.loss.distance
    instances: list | None      # instance targets per input
    ins_cfg: dict | None        # training.loss.instances
    eigenvalues: list | None = None   # arcsinh of the tidal eigenvalues per input, (n, n, n, 3)
    eig_cfg: dict | None = None       # training.loss.eigenvalues


def prepare(cfg: dict, catalog: Catalog, out: Path, resuming: bool) -> Setup:
    """Everything a run trains on, before any model exists.

    Loads the labels, makes the split and the normalized inputs (normalization
    fit on the training slab or wedge only), resolves the class weights, the
    thin-wall settings, the spacings of a conditioned model, the line of
    sight, and the distance, eigenvalue and instance targets if the loss asks for them.
    Writes ``split.json``, ``normalization.json``, ``class_weights.json`` and,
    with instance targets, ``instances.json`` to the run folder ``out``.
    Framework-free: the Keras and PyTorch training loops both start here.
    """
    tr = cfg["training"]
    cell = None
    labels = catalog.load(cfg["data"]["labels"])
    regions = make_split(labels.n, cfg["data"]["split"])
    train_mask = regions["train"].mask(labels.n)
    inputs = _normalized_inputs(cfg, catalog, train_mask, out, resuming,
                                regions["train"], labels)
    los = _line_of_sight(cfg, out)
    (out / "split.json").write_text(json.dumps(split_to_dict(regions)))

    class_weights = tr["loss"]["class_weights"]
    if class_weights == "auto":
        class_weights = auto_class_weights(labels.data[train_mask])
    (out / "class_weights.json").write_text(json.dumps(class_weights))
    thin_wall = None
    if tr["loss"]["thin_wall"]:
        # Thin walls and filaments weighted more (thin.py); the thickness in cells of this grid.
        from .thin import class_ids, thickness_cells
        tw = tr["loss"]["thin_wall"]
        cell = float(labels.box_size) / labels.n
        thin_wall = {"weight": float(tw["weight"]), "classes": class_ids(tw["classes"]),
                     "thickness_cells": thickness_cells(tw["thickness_mpc"], cell)}

    names = cfg["data"]["inputs"]
    conditioned = cfg["model"]["conditioning"] is not None
    spacings = [_spacing(catalog, n) for n in names] if conditioned else None
    # Redshift-space inputs with the line of sight along x or y are turned so it
    # lies along z, and their labels with them (one swapped copy per axis).
    inputs, y = align_line_of_sight(cfg, catalog, names, inputs, labels.data)
    # Views of a shifted box (observe.radial_view) are scored against shifted labels.
    y = shifted_labels(catalog, names, y)
    n_outputs = cfg["model"]["depth"] if cfg["model"]["deep_supervision"] else 1
    distance, dist_cfg = None, tr["loss"].get("distance")
    if dist_cfg:
        # Signed distance to the void boundary, precomputed from these labels (notebook 33),
        # shifted with them for shifted views.
        if any(los_swap(cfg, catalog, n) is not None for n in names):
            raise ValueError("training.loss.distance does not handle inputs turned onto z yet")
        target = catalog.load(cfg["data"]["labels"] + DISTANCE_SUFFIX).data
        if target.shape != labels.data.shape or not np.array_equal(target > 0, labels.data == VOID):
            raise ValueError("the signed distance does not match the labels (its sign must be the void mask)")
        distance = shifted_labels(catalog, names, [target] * len(names))
        del target
    eigenvalues, eig_cfg = None, tr["loss"].get("eigenvalues")
    if eig_cfg:
        # Tidal eigenvalues of the matter that these labels count (notebook 33 section 12),
        # shifted with them for shifted views; scalars, so they do not change under a shift.
        if any(los_swap(cfg, catalog, n) is not None for n in names):
            raise ValueError("training.loss.eigenvalues does not handle inputs turned onto z yet")
        target = eigenvalue_targets(catalog, cfg["data"]["labels"], labels.data)
        eigenvalues = shifted_labels(catalog, names, [target] * len(names))
        del target
    instances, ins_cfg = None, tr["loss"].get("instances")
    if ins_cfg:
        # Center and offset targets made from the void class of these labels
        # (instances.py), shifted with them for shifted views (offsets do not
        # change under a shift).
        if any(los_swap(cfg, catalog, n) is not None for n in names):
            raise ValueError("training.loss.instances does not handle inputs turned onto z yet")
        from .instances import flow_targets, instance_targets, target_stack
        cell_mpc = float(labels.box_size) / labels.n
        if ins_cfg["head"] == "flow":
            t = flow_targets(labels.data == VOID, cell_mpc, ins_cfg["min_radius_mpc"],
                             ins_cfg["smooth_cells"])
        else:
            t = instance_targets(labels.data == VOID, cell_mpc, ins_cfg["min_radius_mpc"],
                                 ins_cfg["sigma_mpc"])
        (out / "instances.json").write_text(json.dumps({
            **ins_cfg, "cell_mpc": cell_mpc, "cores": int(len(t["r_eff"])),
            "void_share_with_target": float(t["mask"].mean() / max((labels.data == VOID).mean(), 1e-12)),
            "r_eff_mpc": [float(r) for r in np.round(t["r_eff"], 3)]}, indent=1))
        instances = shifted_labels(catalog, names, [target_stack(t)] * len(names))
        del t
    return Setup(labels=labels, regions=regions, inputs=inputs, y=y, los=los, names=names,
                 conditioned=conditioned, spacings=spacings, class_weights=class_weights,
                 thin_wall=thin_wall, cell=cell, n_outputs=n_outputs, distance=distance,
                 dist_cfg=dist_cfg, instances=instances, ins_cfg=ins_cfg,
                 eigenvalues=eigenvalues, eig_cfg=eig_cfg)


def eigenvalue_targets(catalog: Catalog, labels_name: str, labels: np.ndarray) -> np.ndarray:
    """arcsinh of the three tidal eigenvalues behind the T-web ``labels``, (n, n, n, 3), smallest first.

    Refuses grids that don't belong to the labels: counting the eigenvalues
    above the labels' threshold has to give back the classes (on at least
    99.99% of the voxels, to allow for rounding at the threshold).
    """
    grids = [catalog.load(labels_name + suffix) for suffix in EIGENVALUE_SUFFIXES]
    if any(g.data.shape != labels.shape for g in grids):
        raise ValueError("the eigenvalue grids and the labels have different shapes")
    threshold = float(grids[0].meta.get("threshold", 0.65))
    agree = np.mean(sum((g.data > threshold).astype(np.uint8) for g in grids) == labels)
    if agree < 0.9999:
        raise ValueError(f"the eigenvalues do not match the labels: cut at {threshold} they give the same "
                         f"class on {agree:.2%} of the voxels")
    return np.arcsinh(np.stack([g.data for g in grids], axis=-1)).astype(np.float32)


def _normalized_inputs(cfg, catalog, train_mask, out, resuming, train_region=None,
                       labels=None):
    """One (n, n, n, channels) array per input; normalization saved to the run folder.

    With ``data.line_of_sight``, the mean and standard deviation of the
    distance from the observer over the training slab are saved too (key
    ``"#line_of_sight"``), and used unchanged wherever the model predicts.
    They are saved even without the channels (``channels: false``), since
    the observer and grid there also give the distance to the box edge for scoring.
    """
    path = out / "normalization.json"
    norms = json.loads(path.read_text()) if resuming and path.exists() else {}
    arrays = [build_input(catalog, name, cfg["data"]["smoothing"], norms,
                          _rolled(train_mask, _shift(catalog, name)), cfg["data"]["normalization"],
                          cfg["data"].get("extra_channels"))
              for name in cfg["data"]["inputs"]]
    los = cfg["data"]["line_of_sight"]
    if los and "#line_of_sight" not in norms:
        r = train_region
        if isinstance(r, Region):
            sl = tuple(slice(r.start, r.stop) if a == r.axis else slice(None) for a in range(3))
            stats = distance_stats(labels.n, labels.box_size, sl, los["observer"])
        else:
            stats = distance_stats(labels.n, labels.box_size, observer=los["observer"],
                                   mask=train_mask)
        norms["#line_of_sight"] = {"observer": los["observer"], "n": labels.n,
                                   "box_size": labels.box_size, **stats,
                                   "channels": los.get("channels", True),
                                   "distance": los.get("distance", True)}
    path.write_text(json.dumps(norms, indent=2))
    return arrays


def _line_of_sight(cfg, out, channels_only=True):
    """The run's saved line-of-sight settings (observer, grid, distance statistics), or None.

    With ``channels_only`` (for the sampler and the extra input channels),
    None also when the run has no line-of-sight channels; without it, the
    settings of any run on radial inputs (for the distance to the box edge).
    """
    los = cfg["data"]["line_of_sight"]
    if not los or (channels_only and not los.get("channels", True)):
        return None
    return json.loads((Path(out) / "normalization.json").read_text())["#line_of_sight"]



# Distances (h^-1 Mpc, box units) bounding the subsets of test voxels scored by
# their distance to the box edge (nearest box face), for runs with a line of sight. 20 is
# about the depth-5 model's 90% receptive-field radius (notebook 08).
FACE_BANDS = (0, 10, 20)


def _face_subsets(los, test_mask):
    """Test-voxel subsets by distance to the box edge, or None without a line of sight.

    Every input of a line-of-sight run is a view with the observer at
    ``los["observer"]`` in its own grid (a shifted view's labels are shifted
    to match), so one set of masks serves all inputs.
    """
    if los is None:
        return None
    bands = face_distance_masks(los["n"], los["box_size"], FACE_BANDS, los["observer"])
    return {f"box_edge_{k}": m & test_mask for k, m in bands.items()}


def _extra_channels(los, factor=1):
    """``predict_volume``'s extra-channel function for the run's observer, or None."""
    if los is None:
        return None
    if factor != 1:
        raise ValueError("evaluate.labels on a finer grid is not supported with line_of_sight")

    def extra(i, j, k):
        return line_of_sight_channels(i, j, k, los["n"], los["box_size"], los["r_mean"],
                                      los["r_std"], los["observer"], los.get("distance", True))
    return extra


def _spacing(catalog, name):
    spacing = catalog.info(name).get("spacing")
    if spacing is None:
        raise ValueError(f"{name} has no 'spacing' in the catalog, which conditioning needs")
    return float(spacing)


def _label(name):
    return input_label(name)


def _to_numpy(x):
    if isinstance(x, dict):
        return {k: np.asarray(v) for k, v in x.items()}
    return np.asarray(x)


def _shift(catalog, name) -> tuple:
    """An input's ``grid_shift_cells`` (catalog): (0, 0, 0) unless it is a shifted view."""
    return tuple(int(c) for c in catalog.info(name).get("grid_shift_cells", (0, 0, 0)))


def _rolled(mask, shift, factor=1):
    """``mask`` rolled by a shifted view's ``grid_shift_cells`` (times ``factor`` on a finer grid).

    A slab is never shifted along its axis (``config.check_line_of_sight``), so
    rolling it changes nothing; a wedge moves with the view's labels.
    """
    if not any(shift):
        return mask
    return np.roll(mask, tuple(int(c) * factor for c in shift), axis=(0, 1, 2))


def _periodic(catalog, name) -> bool:
    """Whether input ``name`` is a periodic box (False for radial views: crops stay inside)."""
    return smoothing_edges(catalog.info(name)) == "wrap"


def _check_same_config(cfg, saved_path):
    """Refuse to resume with different settings, except the epoch count and evaluation."""
    saved = load_config(saved_path)
    a, b = json.loads(json.dumps(cfg)), json.loads(json.dumps(saved))
    for c in (a, b):
        c["training"].pop("epochs")
        c["training"].pop("resume")
        c.pop("evaluate")
    if a != b:
        raise ValueError(f"settings differ from the run being resumed in {saved_path.parent}; "
                         "use a new name for a new run")
