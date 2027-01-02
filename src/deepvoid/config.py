"""Run configuration.

A config is a nested dict, usually read from YAML. Anything left out falls
back to ``DEFAULTS``, and the fully resolved config is saved with each run,
so a run folder always records every setting that produced it. See
``docs/training.md`` for what each setting does.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "name": None,
    "output": "runs",
    "catalog": None,       # path of a catalog.yaml; None uses the packaged catalog
    "seed": 12,
    "data": {
        "inputs": [],
        "labels": None,
        # method "slabs" (default) or "wedges" (radial views, observer at the
        # corner; split.py), with layout "middle" (default) or "edges" for
        # wedges. axis and train_fraction apply to slabs only; train_part ("one_side" or
        # "z_layers", with z_layer cells per layer) to wedges only. Or "rotated_subcubes":
        # some subcubes held out completely, and some orientations of all the others.
        "split": {"method": "slabs", "layout": None, "fractions": [0.7, 0.15, 0.15], "buffer": 16,
                  "axis": 0, "train_fraction": 1.0,   # < 1: train on the first part of the training slab only
                  "train_part": None, "z_layer": 128,
                  # method "rotated_subcubes" only: {size, fold, val_orientations, test_orientations,
                  # seed}, see split.rotated_subcube_split.
                  "subcubes": None},
        "smoothing": None,
        # Extra channels from grids of the same galaxies, named in each input's
        # catalog entry under "extra": a list of "counts", "color", "color_wide", "wide", "red",
        # "tidal", "tidal_rolled" (see inputs.py).
        "extra_channels": None,
        "normalization": "log_standard",
        "subcubes": None,
        # Inputs seen in redshift space from one observer (catalog rsd: radial):
        # {observer: [x, y, z]} adds four line-of-sight channels, see geometry.py;
        # {observer: [...], channels: false} trains on the same inputs without them
        # (the no-line-of-sight baseline).
        "line_of_sight": None,
        # Training through survey masks, each crop gridded from the inputs' tracer
        # catalogs (catalog setting "tracers"); see survey_inputs.py and
        # survey_sampler.py. null, or a dict filled from SURVEY_DEFAULTS.
        "survey": None,
    },
    "model": {
        "arch": "unet",        # "unet" or "unetr" (vision transformer encoder, see models.unetr)
        "depth": 4,
        "base_filters": 16,
        "batch_norm": True,
        "bn_momentum": 0.99,
        "dropout": 0.0,
        "conditioning": None,
        # Line-of-sight conditioning: {blocks: all | [enc0, bottom, ...], units: 32};
        # needs data.line_of_sight with channels. See models.unet.
        "los_conditioning": None,
        "deep_supervision": False,
        "strip_pool": None,    # e.g. {axes: [z], length: 5}; see models.unet._strip_context
        # Shortcut around the two convolutions of every block; see models.unet._conv_block.
        "residual": False,
        # Attention gates on skip connections: null, or {levels, gates_per_skip, output_transform},
        # filled from ATTENTION_GATE_DEFAULTS; see models.unet._attention_gate and check_architecture.
        "attention_gates": None,
        # Transformer blocks after the bottleneck: null, or {blocks, heads, mlp_ratio}, filled from
        # BOTTLENECK_ATTENTION_DEFAULTS; see models.unet.unet3d and check_architecture.
        "bottleneck_attention": None,
        # External attention after the bottleneck: null, or {memory}, filled from
        # EXTERNAL_ATTENTION_DEFAULTS; see models.unet._external_attention and check_architecture.
        "external_attention": None,
        # Read only when arch is "unetr"; depth is then set by the patch size.
        "vit": {"patch": 8, "dim": 240, "blocks": 9, "heads": 8, "mlp_ratio": 4,
                "stem": "patch"},       # "patch" or "conv" (stride-2 convolutions)
    },
    "training": {
        "crop": 96,
        "batch_size": 8,
        "steps_per_epoch": 200,
        "val_crop": 64,
        "val_batches": 32,
        "epochs": 80,
        "rotate": True,
        "init_from": None,
        # Distillation: also learn a teacher run's class scores, see losses.DistillLoss.
        # e.g. {teacher: dm_smooth2ch_depth5, alpha: 0.5, temperature: 2.0}
        "distill": None,
        "curriculum": None,
        "optimizer": {"name": "adamw", "learning_rate": 1.0e-3,
                      "weight_decay": 1.0e-4, "clipnorm": 1.0},
        "schedule": {"name": "cosine", "warmup_epochs": 3, "min_lr_ratio": 0.01,
                     # read only by the "plateau" schedule (data.subcubes runs)
                     "factor": 0.25, "patience": 10, "min_lr": 1.0e-7},
        "ema": 0.999,
        # thin_wall: null, or {thickness_mpc, weight, classes}: thin walls and filaments
        # weighted more in the loss (see thin.py and check_thin_wall).
        "loss": {"name": "scce", "class_weights": None, "dice_weight": 1.0, "void_weight": 0.0,
                 "thin_wall": None,
                 # distance: null, or {weight, scale_mpc, delta}: a second output predicting the
                 # signed distance to the void boundary (see check_distance).
                 "distance": None,
                 # eigenvalues: null, or {weight, delta}: a second output predicting the three tidal
                 # eigenvalues of the matter that the labels are made from (see check_eigenvalues).
                 "eigenvalues": None,
                 # instances: null, or {head: flow | offset, weight, ...}: outputs that split
                 # the void into voids (instances.py, check_instances).
                 "instances": None,
                 # cldice: null, or {weight, iterations}: a clDice term on the not-void mask
                 # (losses.ClDiceSCCE, check_cldice).
                 "cldice": None},
        "early_stopping": {"monitor": "val_void_mcc", "patience": 15, "min_delta": 0.002},
        "mixed_precision": True,
        "xla": True,
        # Where the stacked training data is kept: "auto" (on the GPU if it takes
        # at most 20% of its memory, else in ordinary memory), "gpu" or "cpu".
        "data_device": "auto",
        "resume": True,
    },
    "evaluate": {"crop": 128, "margin": 32, "batch_size": 4, "tta": "none", "inputs": None,
                 "labels": None, "void_threshold": None, "void_objective": "mcc"},
}


SURVEY_DEFAULTS: dict[str, Any] = {
    "mask_dir": "SDSS/training_masks",      # under the catalog root; written by notebook 30
    "mask_mix": {"dr7": 0.5, "synthetic": 0.5},        # training: group -> probability
    "validation_mix": {"dr7": 0.5, "synthetic": 0.5},  # validation crops (synthetic: the validation set)
    "fill": "empty",                         # "empty" or "random" (Poisson tracers where unobserved)
    "coverage_channel": True,                # add a channel: 1 where observed, 0 elsewhere
    "r_max": [100.0, 355.0],                 # h^-1 Mpc, survey depth drawn uniformly per crop
    "min_observed": 0.1,                     # redraw a crop's view until this share of it is observed
    # Fixed views scored after training (survey_run.evaluate_survey): DR7 rotations and
    # synthetic masks of the split's own set, each with at least 20% of the region observed.
    "score_views": {"dr7": 2, "synthetic": 2},
}


def load_config(source: str | Path | dict) -> dict[str, Any]:
    """Read a config from a YAML path or a dict and fill in the defaults."""
    if isinstance(source, dict):
        user = copy.deepcopy(source)
    else:
        with open(source) as f:
            user = yaml.safe_load(f) or {}
    cfg = merge(DEFAULTS, user)
    if not cfg["name"]:
        raise ValueError("the config needs a 'name'")
    if not cfg["data"]["inputs"] or not cfg["data"]["labels"]:
        raise ValueError("the config needs data.inputs and data.labels")
    if cfg["training"]["rotate"] not in (True, False, "z"):
        raise ValueError("training.rotate must be true, false or 'z'")
    check_strip_pool(cfg["model"]["strip_pool"])
    check_split(cfg)
    if cfg["training"]["data_device"] not in ("auto", "gpu", "cpu"):
        raise ValueError("training.data_device must be 'auto', 'gpu' or 'cpu'")
    check_arch(cfg)
    check_architecture(cfg)
    check_distill(cfg)
    check_line_of_sight_setting(cfg)
    check_los_conditioning(cfg)
    check_survey(cfg)
    check_extra_channels(cfg)
    check_thin_wall(cfg)
    check_distance(cfg)
    check_eigenvalues(cfg)
    check_instances(cfg)
    check_cldice(cfg)
    return cfg


THIN_WALL_DEFAULTS = {"weight": 3.0, "classes": ["wall", "filament"]}
DISTANCE_DEFAULTS = {"scale_mpc": 2.4, "delta": 1.0}
DISTANCE_SUFFIX = "/signed-distance"     # catalog name of the target: data.labels + this
EIGENVALUE_DEFAULTS = {"delta": 1.0}
EIGENVALUE_SUFFIXES = ("/eigenvalue1", "/eigenvalue2", "/eigenvalue3")   # data.labels + these, smallest first
CLDICE_DEFAULTS = {"iterations": 5}
INSTANCE_DEFAULTS = {"head": "flow", "min_radius_mpc": 3.0, "smooth_cells": 1.0, "sigma_mpc": 2.0,
                     "scale_mpc": 5.0, "freeze_backbone": False}


def check_instances(cfg: dict) -> None:
    """Validate ``training.loss.instances`` and fill in its defaults.

    None, or a dict: the model gets outputs that tell which void each void
    voxel belongs to (``models.unet``, ``instance_heads``; ``instances.py``).
    The targets are made from the void class of ``data.labels`` when training
    starts, for the cores (connected void regions) with R_eff >=
    ``min_radius_mpc`` h^-1 Mpc. Two kinds, by ``head``:

    - ``"flow"`` (default): one output, the unit vector along the gradient of
      the distance to structure (smoothed by ``smooth_cells`` cells), trained
      with ``weight`` times its L1 error over core voxels
      (``instances.flow_targets``, ``losses.OffsetLoss`` with scale 1).
    - ``"offset"``: a center heatmap (Gaussians of width ``sigma_mpc`` at each
      core's deepest voxel) trained with ``center_weight`` times its MSE, and
      the offset to the center divided by ``scale_mpc``, trained with
      ``weight`` times its L1 error (``instances.instance_targets``).
      ``center_weight`` may be 0 (centers from the offsets alone).

    ``weight`` (and ``center_weight`` for offsets) have no default. With
    ``freeze_backbone``, only the new heads train, on a model copied from
    ``training.init_from``, so the class output stays that model's; the class
    scores then do not change, so ``training.early_stopping.monitor`` must be
    ``val_flow_error`` (flow) or ``val_offset_epe`` (offset).
    """
    ins = cfg["training"]["loss"].get("instances")
    if ins is None:
        return
    known = {"weight", "center_weight", *INSTANCE_DEFAULTS}
    if not isinstance(ins, dict) or set(ins) - known:
        raise ValueError(f"training.loss.instances must be null or a dict with keys {sorted(known)}")
    for key, value in INSTANCE_DEFAULTS.items():
        ins.setdefault(key, value)
    if ins["head"] not in ("flow", "offset"):
        raise ValueError("training.loss.instances.head must be 'flow' or 'offset'")

    def number(key, positive):
        v = ins.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not (v > 0 if positive else v >= 0):
            raise ValueError(f"training.loss.instances.{key} must be a "
                             + ("positive number" if positive else "number >= 0")
                             + ("; it has no default" if key in ("weight", "center_weight") else ""))

    number("weight", True)
    if ins["head"] == "offset":
        number("center_weight", False)
    elif "center_weight" in ins:
        raise ValueError("training.loss.instances.center_weight is for head 'offset' only")
    for key in ("min_radius_mpc", "sigma_mpc", "scale_mpc"):
        number(key, True)
    number("smooth_cells", False)
    if not isinstance(ins["freeze_backbone"], bool):
        raise ValueError("training.loss.instances.freeze_backbone must be true or false")
    if ins["freeze_backbone"]:
        monitor = "val_flow_error" if ins["head"] == "flow" else "val_offset_epe"
        if not cfg["training"]["init_from"]:
            raise ValueError("training.loss.instances.freeze_backbone needs training.init_from")
        if cfg["training"]["early_stopping"]["monitor"] != monitor:
            raise ValueError("with training.loss.instances.freeze_backbone the class scores do not "
                             f"change: set training.early_stopping.monitor to {monitor}")
    if cfg["model"].get("arch", "unet") != "unet":
        raise ValueError("training.loss.instances needs model.arch 'unet'")
    for flag, what in ((cfg["model"]["deep_supervision"], "model.deep_supervision"),
                       (cfg["training"]["loss"].get("distance"), "training.loss.distance"),
                       (cfg["training"]["distill"], "training.distill"),
                       (cfg["data"].get("survey"), "data.survey"),
                       (cfg["data"].get("subcubes"), "data.subcubes")):
        if flag:
            raise ValueError(f"training.loss.instances does not work with {what}")


def check_cldice(cfg: dict) -> None:
    """Validate ``training.loss.cldice`` and fill in its defaults.

    None, or {weight: a, iterations: k}: the loss gets ``a`` times the clDice loss
    (Shit et al. 2021) between the predicted not-void mask (1 minus the void score)
    and the true one, with soft skeletons from ``k`` erosions (``losses.ClDiceSCCE``).
    ``weight`` has no default. Builds on ``training.loss.name: scce``.
    """
    cl = cfg["training"]["loss"].get("cldice")
    if cl is None:
        return
    known = {"weight", "iterations"}
    if not isinstance(cl, dict) or set(cl) - known:
        raise ValueError("training.loss.cldice must be null or {weight: a, iterations: k}")
    for key, value in CLDICE_DEFAULTS.items():
        cl.setdefault(key, value)
    w = cl.get("weight")
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not w > 0:
        raise ValueError("training.loss.cldice.weight must be a positive number; it has no default")
    k = cl["iterations"]
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("training.loss.cldice.iterations must be a whole number of at least 1")
    if cfg["training"]["loss"]["name"] != "scce":
        raise ValueError("training.loss.cldice builds on training.loss.name 'scce'")
    for flag, what in ((cfg["model"]["deep_supervision"], "model.deep_supervision"),
                       (cfg["training"]["distill"], "training.distill")):
        if flag:
            raise ValueError(f"training.loss.cldice does not work with {what}")


def check_distance(cfg: dict) -> None:
    """Validate ``training.loss.distance`` and fill in its defaults.

    None, or {weight: a, scale_mpc: L, delta: d}: the model gets a second output
    trained with ``a`` times a Huber loss (switch at ``d``) on the signed distance
    to the void boundary divided by L (``losses.DistanceLoss``). The target is the
    catalog entry ``data.labels`` + ``DISTANCE_SUFFIX`` (notebook 33). ``weight``
    has no default.
    """
    ds = cfg["training"]["loss"].get("distance")
    if ds is None:
        return
    known = {"weight", "scale_mpc", "delta"}
    if not isinstance(ds, dict) or set(ds) - known:
        raise ValueError("training.loss.distance must be null or {weight: a, scale_mpc: L, delta: d}")
    for key, value in DISTANCE_DEFAULTS.items():
        ds.setdefault(key, value)
    for key in ("weight", "scale_mpc", "delta"):
        v = ds.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            raise ValueError(f"training.loss.distance.{key} must be a positive number"
                             + ("; it has no default" if key == "weight" else ""))
    if cfg["model"].get("arch", "unet") != "unet":
        raise ValueError("training.loss.distance needs model.arch 'unet'")
    for flag, what in ((cfg["model"]["deep_supervision"], "model.deep_supervision"),
                       (cfg["training"]["distill"], "training.distill"),
                       (cfg["data"].get("survey"), "data.survey"),
                       (cfg["data"].get("subcubes"), "data.subcubes")):
        if flag:
            raise ValueError(f"training.loss.distance does not work with {what} yet")


def check_eigenvalues(cfg: dict) -> None:
    """Validate ``training.loss.eigenvalues`` and fill in its defaults.

    None, or {weight: a, delta: d}: the model gets a second output trained with
    ``a`` times a Huber loss (switch at ``d``) on arcsinh of the three tidal
    eigenvalues of the matter field (``losses.EigenvalueLoss``). The targets are
    the catalog entries ``data.labels`` + ``EIGENVALUE_SUFFIXES`` (notebook 33
    section 12), smallest eigenvalue first. ``weight`` has no default.
    """
    eg = cfg["training"]["loss"].get("eigenvalues")
    if eg is None:
        return
    if not isinstance(eg, dict) or set(eg) - {"weight", "delta"}:
        raise ValueError("training.loss.eigenvalues must be null or {weight: a, delta: d}")
    for key, value in EIGENVALUE_DEFAULTS.items():
        eg.setdefault(key, value)
    for key in ("weight", "delta"):
        v = eg.get(key)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            raise ValueError(f"training.loss.eigenvalues.{key} must be a positive number"
                             + ("; it has no default" if key == "weight" else ""))
    if cfg["model"].get("arch", "unet") != "unet":
        raise ValueError("training.loss.eigenvalues needs model.arch 'unet'")
    for flag, what in ((cfg["model"]["deep_supervision"], "model.deep_supervision"),
                       (cfg["training"]["loss"].get("distance"), "training.loss.distance"),
                       (cfg["training"]["loss"].get("instances"), "training.loss.instances"),
                       (cfg["training"]["distill"], "training.distill"),
                       (cfg["data"].get("survey"), "data.survey"),
                       (cfg["data"].get("subcubes"), "data.subcubes")):
        if flag:
            raise ValueError(f"training.loss.eigenvalues does not work with {what} yet")


def check_thin_wall(cfg: dict) -> None:
    """Validate ``training.loss.thin_wall`` and fill in its defaults.

    None, or {thickness_mpc: T, weight: w, classes: [...]}: voxels of ``classes``
    in a run of non-void voxels at most T h^-1 Mpc long along some axis
    (``thin.py``) get loss weight w times their class weight; every other
    voxel keeps its class weight. T has no default.
    """
    tw = cfg["training"]["loss"]["thin_wall"]
    if tw is None:
        return
    known = {"thickness_mpc", "weight", "classes"}
    if not isinstance(tw, dict) or set(tw) - known:
        raise ValueError("training.loss.thin_wall must be null or {thickness_mpc: T, weight: w, "
                         "classes: [wall, filament]}")
    for key, value in THIN_WALL_DEFAULTS.items():
        tw.setdefault(key, copy.deepcopy(value))
    t = tw.get("thickness_mpc")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not t > 0:
        raise ValueError("training.loss.thin_wall.thickness_mpc must be a positive number "
                         "(h^-1 Mpc); it has no default")
    w = tw["weight"]
    if isinstance(w, bool) or not isinstance(w, (int, float)) or not w > 0:
        raise ValueError("training.loss.thin_wall.weight must be a positive number")
    classes = tw["classes"]
    if not isinstance(classes, (list, tuple)) or not classes or len(set(classes)) != len(classes):
        raise ValueError("training.loss.thin_wall.classes must be a non-empty list of distinct names")
    if any(c not in ("wall", "filament", "halo") for c in classes):
        raise ValueError("training.loss.thin_wall.classes may hold wall, filament and halo only")
    if cfg["training"]["distill"]:
        raise ValueError("training.loss.thin_wall does not work with training.distill yet")
    if cfg["model"]["deep_supervision"]:
        raise ValueError("training.loss.thin_wall does not work with model.deep_supervision yet")
    if cfg["data"]["subcubes"] is not None:
        raise ValueError("training.loss.thin_wall does not work with data.subcubes")


def check_extra_channels(cfg: dict) -> None:
    """Validate ``data.extra_channels``: None or a list of distinct kinds from ``inputs.EXTRA_CHANNELS``."""
    extra = cfg["data"]["extra_channels"]
    if extra is None:
        return
    if not isinstance(extra, (list, tuple)) or not extra:
        raise ValueError("data.extra_channels must be null or a non-empty list")
    known = ("counts", "color", "color_wide", "wide", "red", "tidal", "tidal_rolled")   # inputs.EXTRA_CHANNELS
    bad = [k for k in extra if k not in known]
    if bad:
        raise ValueError(f"unknown data.extra_channels {bad}; known: {list(known)}")
    if len(set(extra)) != len(extra):
        raise ValueError("data.extra_channels lists a channel twice")
    needs = [k for k in extra if k in ("color", "color_wide", "wide")]
    if needs and not cfg["data"]["smoothing"]:
        raise ValueError(f"data.extra_channels {needs} need data.smoothing (smoothed grids)")
    if cfg["data"]["survey"] and list(extra) != ["wide"]:
        raise ValueError("with data.survey, data.extra_channels can only be [wide] for now "
                         "(survey crops are gridded from one tracer catalog per input)")
    if cfg["data"]["subcubes"]:
        raise ValueError("data.extra_channels does not work with data.subcubes")
    if cfg["model"].get("conditioning"):
        raise ValueError("data.extra_channels does not work with model.conditioning (FiLM)")


def check_survey(cfg: dict) -> None:
    """Validate ``data.survey`` and fill in its defaults (``SURVEY_DEFAULTS``)."""
    sv = cfg["data"]["survey"]
    if sv is None:
        return
    if not isinstance(sv, dict) or set(sv) - set(SURVEY_DEFAULTS):
        raise ValueError(f"data.survey must be null or a dict with keys from {sorted(SURVEY_DEFAULTS)}")
    for k, v in SURVEY_DEFAULTS.items():
        sv.setdefault(k, copy.deepcopy(v))
    for key in ("mask_mix", "validation_mix"):
        mix = sv[key]
        if not isinstance(mix, dict) or set(mix) - {"dr7", "synthetic"} or not mix:
            raise ValueError(f"data.survey.{key} maps 'dr7' and/or 'synthetic' to probabilities")
        if any(float(p) < 0 for p in mix.values()) or sum(float(p) for p in mix.values()) <= 0:
            raise ValueError(f"data.survey.{key}: probabilities must be >= 0 and not all 0")
    if sv["fill"] not in ("empty", "random"):
        raise ValueError("data.survey.fill must be 'empty' or 'random'")
    if not isinstance(sv["coverage_channel"], bool):
        raise ValueError("data.survey.coverage_channel must be true or false")
    lo, hi = (float(r) for r in sv["r_max"])
    if not 0 < lo <= hi:
        raise ValueError("data.survey.r_max must be [low, high] with 0 < low <= high (h^-1 Mpc)")
    sv["r_max"] = [lo, hi]
    if not 0 <= float(sv["min_observed"]) < 1:
        raise ValueError("data.survey.min_observed must be in [0, 1)")
    views = sv["score_views"]
    if (not isinstance(views, dict) or set(views) - {"dr7", "synthetic"}
            or any(not isinstance(v, int) or v < 0 for v in views.values()) or not sum(views.values())):
        raise ValueError("data.survey.score_views maps 'dr7' and 'synthetic' to view counts (>= 0, not all 0)")
    los = cfg["data"]["line_of_sight"]
    if not los:
        raise ValueError("data.survey needs data.line_of_sight (radial inputs seen by one observer)")
    if cfg["data"]["normalization"] != "log_standard":
        raise ValueError("data.survey needs data.normalization: log_standard")
    if cfg["data"]["subcubes"] is not None:
        raise ValueError("data.survey does not work with data.subcubes")
    if cfg["training"]["distill"]:
        raise ValueError("data.survey does not work with training.distill")
    if cfg["training"]["loss"]["name"] not in ("scce", "dice_scce"):
        raise ValueError("data.survey needs training.loss.name scce or dice_scce")


def check_line_of_sight_setting(cfg: dict) -> None:
    """Validate ``data.line_of_sight``: None, or {observer: [x, y, z], channels: bool, distance: bool}.

    ``observer`` defaults to the corner. ``channels`` (default true) adds the
    line-of-sight input channels; false trains on the same radial inputs
    without them, everything else unchanged. ``distance`` (default true)
    includes the standardized distance from the observer as the fourth
    channel; false gives the three unit-vector channels only.
    """
    los = cfg["data"]["line_of_sight"]
    if los is None:
        return
    if not isinstance(los, dict) or set(los) - {"observer", "channels", "distance"}:
        raise ValueError("data.line_of_sight must be null or "
                         "{observer: [x, y, z], channels: bool, distance: bool}")
    if not isinstance(los.setdefault("channels", True), bool):
        raise ValueError("data.line_of_sight.channels must be true or false")
    if not isinstance(los.setdefault("distance", True), bool):
        raise ValueError("data.line_of_sight.distance must be true or false")
    if not los["channels"] and not los["distance"]:
        raise ValueError("data.line_of_sight.distance: false needs channels: true")
    obs = los.setdefault("observer", [0.0, 0.0, 0.0])
    if len(obs) != 3:
        raise ValueError("data.line_of_sight.observer needs three coordinates (h^-1 Mpc)")
    los["observer"] = [float(o) for o in obs]
    if min(los["observer"]) < 0:
        raise ValueError("data.line_of_sight.observer outside the box (negative coordinates) is for "
                         "scoring only for now (observe.outside_view); training wraps positions "
                         "around the box")
    if cfg["data"]["subcubes"] is not None:
        raise ValueError("data.line_of_sight does not work with data.subcubes")
    if cfg["training"]["distill"]:
        raise ValueError("data.line_of_sight does not work with training.distill")


def los_channels(cfg: dict) -> bool:
    """Whether the run's inputs carry line-of-sight channels."""
    los = cfg["data"]["line_of_sight"]
    return bool(los) and los.get("channels", True)


def n_los_channels(line_of_sight: dict | None) -> int:
    """Line-of-sight channels for a ``data.line_of_sight`` setting (or a run's saved one): 0, 3 or 4."""
    if not line_of_sight or not line_of_sight.get("channels", True):
        return 0
    return 4 if line_of_sight.get("distance", True) else 3


def check_los_conditioning(cfg: dict) -> None:
    """Validate ``model.los_conditioning``: None, or {blocks: all | [names], units: int}.

    Block names are ``enc0`` ... ``enc{depth-2}``, ``bottom``, ``dec0`` ...
    ``dec{depth-2}``. Needs the line-of-sight channels, and is not combined
    with the spacing conditioning (``model.conditioning``).
    """
    c = cfg["model"]["los_conditioning"]
    if c is None:
        return
    if not isinstance(c, dict) or set(c) - {"blocks", "units"} or "blocks" not in c:
        raise ValueError("model.los_conditioning must be null or {blocks: all | [names], units: n}")
    if not los_channels(cfg):
        raise ValueError("model.los_conditioning needs data.line_of_sight with channels")
    if cfg["model"]["conditioning"] is not None:
        raise ValueError("model.los_conditioning and model.conditioning cannot be combined")
    depth = cfg["model"]["depth"]
    names = ([f"enc{i}" for i in range(depth - 1)] + ["bottom"]
             + [f"dec{i}" for i in range(depth - 1)])
    if c["blocks"] == "all":
        c["blocks"] = names
    blocks = c["blocks"]
    if not isinstance(blocks, list) or not blocks or set(blocks) - set(names):
        raise ValueError(f"model.los_conditioning.blocks must be 'all' or a list from {names}")
    c["units"] = int(c.setdefault("units", 32))
    if c["units"] < 1:
        raise ValueError("model.los_conditioning.units must be positive")


def check_split(cfg: dict) -> None:
    """Validate ``data.split.method``: "slabs", "wedges" or "rotated_subcubes".

    Wedges are cut by azimuth around the z axis through the observer, so they
    need ``data.line_of_sight`` with the observer at (0, 0, 0); ``axis`` and
    ``train_fraction`` do not apply to them. ``train_part`` ("one_side" or
    "z_layers", with ``z_layer`` cells) needs layout "middle"
    (``split.wedge_split``).
    """
    split = cfg["data"]["split"]
    method = split.setdefault("method", "slabs")
    if method not in ("slabs", "wedges", "rotated_subcubes"):
        raise ValueError("data.split.method must be 'slabs', 'wedges' or 'rotated_subcubes'")
    if method == "rotated_subcubes":
        return check_rotated_subcubes(cfg)
    if split.get("subcubes") is not None:
        raise ValueError("data.split.subcubes applies to method 'rotated_subcubes' only")
    if method == "slabs":
        if split.get("layout") is not None:
            raise ValueError("data.split.layout applies to wedges only")
        if split.get("train_part") is not None:
            raise ValueError("data.split.train_part applies to wedges only")
        return
    if split.get("layout") is None:
        split["layout"] = "middle"
    if split["layout"] not in ("middle", "edges"):
        raise ValueError("data.split.layout must be 'middle' or 'edges'")
    los = cfg["data"]["line_of_sight"]
    if not los:
        raise ValueError("data.split.method: wedges needs data.line_of_sight (radial views)")
    if [float(o) for o in los.get("observer", (0, 0, 0))] != [0.0, 0.0, 0.0]:
        raise ValueError("data.split.method: wedges needs the observer at the corner [0, 0, 0]")
    if float(split.get("train_fraction", 1.0)) != 1.0:
        raise ValueError("data.split.train_fraction applies to slabs only (wedges: train_part)")
    part = split.get("train_part")
    if part not in (None, "one_side", "z_layers"):
        raise ValueError("data.split.train_part must be null, 'one_side' or 'z_layers'")
    if part is not None and split["layout"] != "middle":
        raise ValueError("data.split.train_part needs layout 'middle'")
    if part == "z_layers":
        z_layer = int(split["z_layer"])
        if z_layer < int(cfg["training"]["crop"]):
            raise ValueError("data.split.z_layer must be at least training.crop cells")
    if cfg["data"]["subcubes"] is not None:
        raise ValueError("data.split.method: wedges does not work with data.subcubes")


ROTATED_SUBCUBES = {"size": 64, "fold": 0, "val_orientations": 4, "test_orientations": 4, "seed": 12}


def check_rotated_subcubes(cfg: dict) -> None:
    """Validate and fill in ``data.split`` for method "rotated_subcubes" (``split.py``).

    The sampler turns every crop to one of its subcube's allowed orientations,
    so ``training.rotate`` must be true. Features whose evaluation needs
    whole-box predictions are refused.
    """
    data, tr, split = cfg["data"], cfg["training"], cfg["data"]["split"]
    if split.get("layout") is not None or split.get("train_part") is not None:
        raise ValueError("data.split.layout and train_part apply to wedges only")
    if float(split.get("train_fraction", 1.0)) != 1.0:
        raise ValueError("data.split.train_fraction applies to slabs only")
    user = split.get("subcubes") or {}
    unknown = set(user) - set(ROTATED_SUBCUBES)
    if unknown:
        raise KeyError(f"unknown data.split.subcubes setting(s): {sorted(unknown)}")
    split["subcubes"] = {**ROTATED_SUBCUBES, **user}
    if tr["rotate"] is not True:
        raise ValueError("data.split.method: rotated_subcubes needs training.rotate: true")
    size = int(split["subcubes"]["size"])
    if max(int(tr["crop"]), int(tr["val_crop"])) > size:
        raise ValueError(f"training.crop and val_crop must fit inside the {size}-cell subcubes")
    for used, what in ((data["subcubes"], "data.subcubes"), (data["survey"], "data.survey"),
                       (tr["distill"], "training.distill"),
                       (cfg["evaluate"]["labels"], "evaluate.labels"),
                       (cfg["evaluate"]["void_threshold"], "evaluate.void_threshold")):
        if used is not None:
            raise ValueError(f"data.split.method: rotated_subcubes does not work with {what}")


def check_distill(cfg: dict) -> None:
    """Validate ``training.distill``: None, or {teacher, alpha in [0, 1], temperature > 0}."""
    d = cfg["training"]["distill"]
    if d is None:
        return
    if not isinstance(d, dict) or not d.get("teacher") or set(d) - {"teacher", "alpha",
                                                                     "temperature"}:
        raise ValueError("training.distill must be null or {teacher: <run>, alpha: a, "
                         "temperature: T}")
    d.setdefault("alpha", 0.5)
    d.setdefault("temperature", 2.0)
    if not 0.0 <= float(d["alpha"]) <= 1.0:
        raise ValueError("training.distill.alpha must be between 0 and 1")
    if not float(d["temperature"]) > 0:
        raise ValueError("training.distill.temperature must be positive")
    if cfg["model"]["deep_supervision"]:
        raise ValueError("training.distill does not work with model.deep_supervision yet")
    if cfg["data"]["subcubes"] is not None:
        raise ValueError("training.distill does not work with data.subcubes")


def check_arch(cfg: dict) -> None:
    """Validate ``model.arch`` and, for "unetr", the crop sizes and the U-Net-only options.

    Every crop side must be a multiple of the patch size. The prediction crop
    may not exceed the training crop: the position embedding is defined for
    any grid, but the model has only learned to use the token positions of
    the training crop.
    """
    model, arch = cfg["model"], cfg["model"]["arch"]
    if arch not in ("unet", "unetr"):
        raise ValueError("model.arch must be 'unet' or 'unetr'")
    if arch == "unet":
        return
    for key in ("conditioning", "strip_pool", "los_conditioning", "attention_gates", "bottleneck_attention",
                "external_attention"):
        if model[key] is not None:
            raise ValueError(f"model.{key} is not available with model.arch: unetr")
    if model["residual"]:
        raise ValueError("model.residual is not available with model.arch: unetr")
    if model["deep_supervision"]:
        raise ValueError("model.deep_supervision is not available with model.arch: unetr")
    patch = model["vit"]["patch"]
    tr, ev = cfg["training"], cfg["evaluate"]
    for name, side in (("training.crop", tr["crop"]), ("training.val_crop", tr["val_crop"]),
                       ("evaluate.crop", ev["crop"])):
        if side % patch:
            raise ValueError(f"{name} ({side}) must be a multiple of model.vit.patch ({patch})")
    if ev["crop"] > tr["crop"]:
        raise ValueError(f"evaluate.crop ({ev['crop']}) must not exceed training.crop "
                         f"({tr['crop']}) with model.arch: unetr")


ATTENTION_GATE_DEFAULTS = {"gates_per_skip": 1, "output_transform": False}
BOTTLENECK_ATTENTION_DEFAULTS = {"blocks": 1, "heads": 4, "mlp_ratio": 4}
EXTERNAL_ATTENTION_DEFAULTS = {"memory": 64}


def check_architecture(cfg: dict) -> None:
    """Validate ``model.residual``, ``model.attention_gates``, ``model.bottleneck_attention``
    and ``model.external_attention``.

    ``attention_gates``: null, or {levels: [...], gates_per_skip: n, output_transform: bool}.
    ``levels`` is required (skip levels, 0 = full resolution, up to depth - 2); the
    others are filled from ATTENTION_GATE_DEFAULTS. ``bottleneck_attention``: null,
    or {blocks, heads, mlp_ratio}, filled from BOTTLENECK_ATTENTION_DEFAULTS; the
    bottleneck width (base_filters * 2^(depth - 1)) must be divisible by ``heads``.
    ``external_attention``: null, or {memory: n}, filled from EXTERNAL_ATTENTION_DEFAULTS.
    """
    model = cfg["model"]
    if not isinstance(model["residual"], bool):
        raise ValueError("model.residual must be true or false")

    def count(value, what, low):
        if isinstance(value, bool) or not isinstance(value, int) or value < low:
            raise ValueError(f"{what} must be a whole number of at least {low}")

    gates = model["attention_gates"]
    if gates is not None:
        if not isinstance(gates, dict) or "levels" not in gates:
            raise ValueError("model.attention_gates must be null or {levels: [...], gates_per_skip: n, "
                             "output_transform: true | false}")
        unknown = set(gates) - {"levels", *ATTENTION_GATE_DEFAULTS}
        if unknown:
            raise KeyError(f"unknown model.attention_gates setting(s): {sorted(unknown)}")
        for key, value in ATTENTION_GATE_DEFAULTS.items():
            gates.setdefault(key, value)
        levels, top = gates["levels"], model["depth"] - 2
        if (not isinstance(levels, list) or not levels or len(set(levels)) != len(levels)
                or any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v <= top for v in levels)):
            raise ValueError(f"model.attention_gates.levels must be a list of distinct skip levels from 0 to {top}")
        count(gates["gates_per_skip"], "model.attention_gates.gates_per_skip", 1)
        if not isinstance(gates["output_transform"], bool):
            raise ValueError("model.attention_gates.output_transform must be true or false")

    attn = model["bottleneck_attention"]
    if attn is not None:
        if not isinstance(attn, dict):
            raise ValueError("model.bottleneck_attention must be null or {blocks, heads, mlp_ratio}")
        unknown = set(attn) - set(BOTTLENECK_ATTENTION_DEFAULTS)
        if unknown:
            raise KeyError(f"unknown model.bottleneck_attention setting(s): {sorted(unknown)}")
        for key, value in BOTTLENECK_ATTENTION_DEFAULTS.items():
            attn.setdefault(key, value)
        for key in BOTTLENECK_ATTENTION_DEFAULTS:
            count(attn[key], f"model.bottleneck_attention.{key}", 1)
        width = model["base_filters"] * 2 ** (model["depth"] - 1)
        if width % attn["heads"]:
            raise ValueError(f"the bottleneck width ({width}) must be divisible by "
                             f"model.bottleneck_attention.heads ({attn['heads']})")

    ext = model["external_attention"]
    if ext is not None:
        if not isinstance(ext, dict):
            raise ValueError("model.external_attention must be null or {memory: n}")
        unknown = set(ext) - set(EXTERNAL_ATTENTION_DEFAULTS)
        if unknown:
            raise KeyError(f"unknown model.external_attention setting(s): {sorted(unknown)}")
        for key, value in EXTERNAL_ATTENTION_DEFAULTS.items():
            ext.setdefault(key, value)
        count(ext["memory"], "model.external_attention.memory", 1)


def check_strip_pool(strip: dict | None) -> None:
    """Validate ``model.strip_pool``: None, or {axes: [x|y|z, ...], length: odd int >= 3}."""
    if strip is None:
        return
    if not isinstance(strip, dict) or set(strip) != {"axes", "length"}:
        raise ValueError("model.strip_pool must be null or {axes: [...], length: n}")
    axes = strip["axes"]
    if not axes or len(set(axes)) != len(axes) or not set(axes) <= {"x", "y", "z"}:
        raise ValueError("model.strip_pool.axes must be distinct axes from x, y, z")
    n = strip["length"]
    if not isinstance(n, int) or isinstance(n, bool) or n < 3 or n % 2 == 0:
        raise ValueError("model.strip_pool.length must be an odd integer >= 3 "
                         "(bottleneck cells, centered on each voxel)")


def merge(base: dict, override: dict) -> dict:
    """Recursively merge ``override`` into a copy of ``base``.

    Unknown keys are refused, so a typo in a config fails loudly instead of
    being ignored.
    """
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key not in base:
            raise KeyError(f"unknown config setting {key!r}")
        if isinstance(base[key], dict) and isinstance(value, dict):
            out[key] = merge(base[key], value)
        else:
            out[key] = value
    return out


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

def check_line_of_sight(cfg: dict, catalog) -> None:
    """Refuse augmentation or splits that would mix up a redshift-space line of sight.

    Inputs marked ``rsd: true`` in the catalog are stretched along their
    line of sight (``los_axis``, default 2). Rotating them freely would put
    that stretch along other axes, which no real survey shows, so they need
    ``training.rotate: z`` (or no rotation). An input with its line of sight
    along x or y is turned so it lies along z (see :func:`los_swap`), which
    the split must allow.
    """
    names = cfg["data"]["inputs"]
    radial = [n for n in names if catalog.info(n).get("rsd") == "radial"]
    los = cfg["data"]["line_of_sight"]
    if radial or los:
        # One observer, a radial line of sight given as input channels: all 48
        # symmetries are allowed, since the channels are turned with the crop.
        if not los:
            raise ValueError(f"{radial} are seen by one observer (rsd: radial); "
                             "set data.line_of_sight")
        if len(radial) != len(names):
            raise ValueError("with data.line_of_sight every input must be rsd: radial; "
                             f"these are not: {sorted(set(names) - set(radial))}")
        split = cfg["data"]["split"]["axis"]
        for name in radial:
            info = catalog.info(name)
            obs = [float(o) for o in info.get("observer", (0.0, 0.0, 0.0))]
            if obs != los["observer"]:
                raise ValueError(f"{name} was made for observer {obs}, not "
                                 f"{los['observer']}")
            shift = info.get("grid_shift_cells", (0, 0, 0))
            if cfg["data"]["split"].get("method", "slabs") == "slabs" and shift[split]:
                raise ValueError(f"{name} is shifted along the split axis: the slabs would "
                                 "not line up with its labels")
        return
    rsd = [n for n in names if catalog.info(n).get("rsd")]
    if not rsd:
        return
    if cfg["data"]["split"].get("method") == "rotated_subcubes":
        raise ValueError("data.split.method: rotated_subcubes needs real-space inputs or radial "
                         "views (all 48 orientations)")
    if cfg["training"]["rotate"] is True:
        raise ValueError(f"{rsd} are in redshift space; set training.rotate to 'z' so "
                         "rotations keep the line of sight along z")
    for name in rsd:
        los_swap(cfg, catalog, name)


def los_swap(cfg: dict, catalog, name: str) -> int | None:
    """The axis to swap with z so input ``name`` has its line of sight along z.

    None for real-space inputs and for a line of sight already along z.
    For a line of sight along x or y, the input and its labels are swapped
    with z (``observe.los_to_z``) for training and scoring. Refused when the
    line of sight is the split axis (tracers would move between the
    training, validation and test slabs) or when the swap would move the
    split axis (the slabs would no longer line up).
    """
    info = catalog.info(name)
    if not info.get("rsd") or info.get("rsd") == "radial":
        return None
    los = info.get("los_axis", 2)
    split = cfg["data"]["split"]["axis"]
    if los == split:
        raise ValueError(f"{name} has its line of sight along the split axis "
                         f"({'xyz'[split]}): tracers would move between the training, "
                         "validation and test slabs")
    if los == 2:
        return None
    if split == 2:
        raise ValueError(f"{name}: turning its line of sight ({'xyz'[los]}) onto z would "
                         "move the split axis (z)")
    return los


def input_label(name: str) -> str:
    """Short label for a dataset name, used in metric names and plot titles.

    'tng300-3/subhalos/L10' -> 'L10'; a variant such as
    'tng300-3/subhalos/L10/rsd-z' keeps its spacing: 'L10_rsd-z'.
    """
    parts = name.split("/")
    if len(parts) > 1 and not re.fullmatch(r"L[\d.]+", parts[-1]) and re.fullmatch(r"L[\d.]+", parts[-2]):
        return f"{parts[-2]}_{parts[-1]}"
    return parts[-1]


def check_unique_labels(names: list[str]) -> None:
    """Refuse inputs whose short labels collide, so no metric overwrites another."""
    labels = [input_label(n) for n in names]
    dupes = sorted({l for l in labels if labels.count(l) > 1})
    if dupes:
        raise ValueError(f"inputs share the labels {dupes}; rename them in the catalog")

