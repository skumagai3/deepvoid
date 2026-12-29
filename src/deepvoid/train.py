"""Train and evaluate a model from a config.

    python -m deepvoid.train configs/research/tng_dm_baseline.yaml
    python -m deepvoid.train configs/research/tng_dm_baseline.yaml --seeds 1 2 3

or in a notebook, ``run("configs/research/tng_dm_baseline.yaml")``.

Each run gets its own folder, ``<output>/<name>`` (``<name>_seed<n>`` when
seeds are given), holding:

- ``config.yaml``: every setting used, defaults included
- ``normalization.json``, ``split.json``, ``class_weights.json``
- ``log.csv``: one row per epoch, rewritten in full each epoch
- ``tensorboard/``: losses, scores and a validation slice per epoch
- ``best.keras``: the model at the best validation score
- ``best_distance.keras``: with ``training.loss.distance``, the distance output of
  the same model (saved together with ``best.keras``)
- ``best_instances.keras``: with ``training.loss.instances``, the instance outputs
  of the same model, saved together with ``best.keras``: the flow (3 channels), or
  for offset heads the heatmap and offset / scale_mpc as one 4-channel output;
  ``instances.json``: the cores the targets were made from
- ``last.keras``, ``ema.npz``, ``state.json``: what a resumed run needs
- ``test_scores.json``: scores on the held-out test slab, written at the end
  (one entry per input scored)
- ``test_figure.png``: a slice through the test slab and the confusion matrix
  for each input scored

Running the same config again continues an interrupted run from its last
completed epoch (set ``training.resume: false`` to refuse instead). See
``docs/training.md`` for the settings. Requires TensorFlow.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import keras
import numpy as np

from .callbacks import EMA, RunState, TimeLeft, Validation, read_log
from .catalog import Catalog
from .config import (DISTANCE_SUFFIX, check_line_of_sight, check_unique_labels, input_label, load_config,
                     los_swap, n_los_channels, save_config)
from .evaluate import (best_void_threshold, class_threshold_curve, confusion_matrix, decide, scores,
                       void_reliability, void_threshold_curve)
from .inputs import build as build_input
from .inputs import align_line_of_sight, n_channels, shifted_labels, smoothing_edges
from .geometry import distance_stats, face_distance_masks, line_of_sight_channels
from .labels import CLASS_NAMES, IGNORE, VOID
from .losses import (CenterLoss, DeepSupervisionLoss, DistanceLoss, DistillLoss, OffsetLoss, build_loss,
                     deep_supervision_weights, label_accuracy, observed_accuracy)
from .models import build_model, copy_weights, is_conditioned, load_model, main_output
from .observe import los_to_z
from .pipeline import CropSampler
from .predict import predict_volume
from .report import plain
from .resample import upsample
from .preprocess import auto_class_weights
from .split import Region, load_split, make_split, split_to_dict


def run(config, seed: int | None = None, catalog: Catalog | None = None) -> Path:
    """Train (or resume) one run, score it on the test slab, return its folder."""
    cfg = load_config(config)
    if seed is not None:
        cfg["seed"] = seed
        cfg["name"] = f"{cfg['name']}_seed{seed}"
    tr = cfg["training"]
    catalog = Catalog.for_config(cfg, catalog)
    check_line_of_sight(cfg, catalog)
    check_unique_labels(cfg["data"]["inputs"])
    out = Path(cfg["output"]) / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    resuming = tr["resume"] and (out / "state.json").exists() and (out / "last.keras").exists()
    if resuming:
        _check_same_config(cfg, out / "config.yaml")
        print(f"resuming {out}")
    elif (out / "state.json").exists():
        raise FileExistsError(f"{out} already has a run; use a new name or resume: true")
    save_config(cfg, out / "config.yaml")
    record_environment(out)

    keras.utils.set_random_seed(cfg["seed"])
    if tr["mixed_precision"]:
        keras.mixed_precision.set_global_policy("mixed_float16")

    if cfg["data"]["subcubes"] is not None:      # the first paper's protocol, see subcubes.py
        from .subcubes import run_subcubes
        return run_subcubes(cfg, catalog, out, resuming)
    if tr["schedule"]["name"] == "plateau":
        raise ValueError("schedule 'plateau' is only available with data.subcubes")

    # Data, split and normalization (fit on the training slab or wedge only).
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
    soft = None
    if tr["distill"]:
        if any(los_swap(cfg, catalog, n) is not None for n in names):
            raise ValueError("training.distill does not handle inputs turned onto z yet")
        soft = teacher_scores(tr["distill"]["teacher"], cfg["output"], cfg["data"]["labels"],
                              catalog)
    survey = cfg["data"]["survey"]
    if survey:
        # Crops gridded from tracers through survey masks (survey_sampler.py); the
        # full inputs above only fit the normalization.
        from .survey_run import samplers as survey_samplers
        del inputs, soft
        train_data, val_batches = survey_samplers(cfg, catalog, out, regions, names, y, spacings, los,
                                                  n_outputs, labels.n, labels.box_size, thin_wall=thin_wall)
    else:
        train_data = CropSampler(inputs, y, regions["train"], crop=tr["crop"],
                                 batch_size=tr["batch_size"], steps_per_epoch=tr["steps_per_epoch"],
                                 rotate=tr["rotate"], seed=cfg["seed"], spacings=spacings,
                                 curriculum=tr["curriculum"], label_copies=n_outputs, soft=soft,
                                 line_of_sight=los, shifts=[_shift(catalog, n) for n in names],
                                 data_device=tr["data_device"], thin_wall=thin_wall, distance=distance,
                                 instances=instances,
                                 instance_head=ins_cfg["head"] if ins_cfg else "offset")
        del soft
        # Fixed validation crops, the same number for each input, scored per input.
        # They can be smaller than training crops: the validation slab is thinner
        # than the training slab, and the network takes any size.
        val_batches = {}
        for i, name in enumerate(names):
            source = CropSampler([inputs[i]], [y[i]], regions["val"], crop=tr["val_crop"],
                                 batch_size=tr["batch_size"], steps_per_epoch=tr["val_batches"],
                                 rotate=False, seed=cfg["seed"] + 1,
                                 spacings=[spacings[i]] if conditioned else None,
                                 line_of_sight=los, shifts=[_shift(catalog, name)],
                                 data_device=tr["data_device"],
                                 distance=[distance[i]] if distance is not None else None,
                                 instances=[instances[i]] if instances is not None else None,
                                 instance_head=ins_cfg["head"] if ins_cfg else "offset")
            if instances is not None and ins_cfg["head"] == "flow":   # targets (y, flow and mask)
                val_batches[_label(name)] = [(_to_numpy(x), np.asarray(t[0], np.uint8),
                                              np.asarray(t[1], np.float16))
                                             for x, t in (source[j] for j in range(len(source)))]
            elif instances is not None:   # targets (y, heatmap, offsets and mask)
                val_batches[_label(name)] = [(_to_numpy(x), np.asarray(t[0], np.uint8),
                                              np.asarray(t[1], np.float16)[..., 0],
                                              np.asarray(t[2], np.float16))
                                             for x, t in (source[j] for j in range(len(source)))]
            elif distance is None:
                val_batches[_label(name)] = [(_to_numpy(x), np.asarray(t, np.uint8))
                                             for x, t in (source[j] for j in range(len(source)))]
            else:                         # targets (y, d): the true signed distance kept for scoring
                val_batches[_label(name)] = [(_to_numpy(x), np.asarray(t[0], np.uint8),
                                              np.asarray(t[1], np.float16)[..., 0])
                                             for x, t in (source[j] for j in range(len(source)))]
            del source
        del distance, instances
    if thin_wall is not None:
        (out / "thin_wall.json").write_text(json.dumps({
            **tr["loss"]["thin_wall"], "cell_mpc": cell,
            "thickness_cells": thin_wall["thickness_cells"],
            "share_tagged": {CLASS_NAMES[c]: v for c, v in train_data.thin_share.items()}},
            indent=1))

    # Model and optimizer: restored, started from a trained model, or fresh.
    if tr["distill"]:
        if tr["loss"]["name"] != "scce" or tr["loss"]["void_weight"]:
            raise ValueError("training.distill builds on the plain 'scce' loss")
        loss = DistillLoss(class_weights, alpha=tr["distill"]["alpha"],
                           temperature=tr["distill"]["temperature"])
    else:
        loss = build_loss(tr["loss"], class_weights, ignore_label=IGNORE if survey else None)
    if resuming:
        model = keras.models.load_model(out / "last.keras")
        optimizer = model.optimizer
    else:
        model = build_model(cfg["model"], in_channels=n_channels(cfg["data"]["smoothing"],
                                                                 cfg["data"]["line_of_sight"], survey,
                                                                 cfg["data"].get("extra_channels")),
                            n_los=n_los_channels(cfg["data"]["line_of_sight"]),
                            distance_head=bool(dist_cfg),
                            instance_heads=ins_cfg["head"] if ins_cfg else None)
        if tr["init_from"]:
            _init_from(model, tr["init_from"], cfg["output"])
        optimizer = _optimizer(tr)
    if ins_cfg and ins_cfg["freeze_backbone"]:
        # Only the two heads train; the class output stays the init_from model's.
        for layer in model.layers:
            layer.trainable = layer.name.startswith(("center_", "offset_", "flow_"))
        print("training the instance heads only: "
              + ", ".join(l.name for l in model.layers if l.trainable and l.weights))
    if ins_cfg and ins_cfg["head"] == "flow":
        # Class loss plus the L1 error of the flow (unit vectors, scale 1) on the second
        # output (thin-wall weights, if any, act on the class loss only: pipeline.CropSampler).
        model.compile(optimizer=optimizer, loss=[loss, OffsetLoss(1.0, name="flow")],
                      loss_weights=[1.0, float(ins_cfg["weight"])],
                      metrics=[["sparse_categorical_accuracy"], []], jit_compile=tr["xla"])
    elif ins_cfg:
        # Class loss plus the heatmap and offset losses on the second and third outputs.
        model.compile(optimizer=optimizer,
                      loss=[loss, CenterLoss(), OffsetLoss(ins_cfg["scale_mpc"])],
                      loss_weights=[1.0, float(ins_cfg["center_weight"]), float(ins_cfg["weight"])],
                      metrics=[["sparse_categorical_accuracy"], [], []], jit_compile=tr["xla"])
    elif dist_cfg:
        # Class loss plus the distance loss on the second output (thin-wall weights, if
        # any, act on the class loss only: pipeline.CropSampler).
        model.compile(optimizer=optimizer,
                      loss=[loss, DistanceLoss(dist_cfg["scale_mpc"], dist_cfg["delta"])],
                      loss_weights=[1.0, float(dist_cfg["weight"])],
                      metrics=[["sparse_categorical_accuracy"], []], jit_compile=tr["xla"])
    elif n_outputs == 1:
        # With distillation the targets also carry the teacher's scores, so the
        # accuracy reads the label from channel 0 (same name in the logs).
        accuracy = (keras.metrics.MeanMetricWrapper(label_accuracy,
                                                    name="sparse_categorical_accuracy")
                    if tr["distill"] else
                    keras.metrics.MeanMetricWrapper(observed_accuracy, name="sparse_categorical_accuracy")
                    if survey else "sparse_categorical_accuracy")
        model.compile(optimizer=optimizer, loss=loss, metrics=[accuracy],
                      jit_compile=tr["xla"])
    else:
        # Deep supervision: the full-resolution loss plus one coarse loss per
        # extra output, weighted 1, 1/2, 1/4, ... (normalized to sum to 1).
        losses = [loss] + [DeepSupervisionLoss(2 ** level, class_weights)
                           for level in range(1, n_outputs)]
        model.compile(optimizer=optimizer, loss=losses,
                      loss_weights=deep_supervision_weights(n_outputs),
                      metrics=[[keras.metrics.MeanMetricWrapper(observed_accuracy,
                                                                name="sparse_categorical_accuracy")
                                if survey else "sparse_categorical_accuracy"]] + [[]] * (n_outputs - 1),
                      jit_compile=tr["xla"])
    predictor = main_output(model)            # what validation scores and best.keras holds

    state = json.loads((out / "state.json").read_text()) if resuming else {}
    first_epoch = state.get("epoch", -1) + 1
    patience = tr["early_stopping"]["patience"]

    tb_local = Path(tempfile.gettempdir()) / "deepvoid_tensorboard" / cfg["name"]
    if resuming and (out / "tensorboard").exists() and not tb_local.exists():
        shutil.copytree(out / "tensorboard", tb_local)
    ema = EMA(tr["ema"]) if tr["ema"] else None
    if ema and resuming and (out / "ema.npz").exists():
        ema.load(out / "ema.npz")

    callbacks = ([ema] if ema else []) + [
        Validation(val_batches, tb_local, ema, predictor=predictor,
                   distance_scale=float(dist_cfg["scale_mpc"]) if dist_cfg else None,
                   instance_scale=(1.0 if ins_cfg["head"] == "flow" else float(ins_cfg["scale_mpc"]))
                   if ins_cfg else None,
                   instance_head=ins_cfg["head"] if ins_cfg else None),
        keras.callbacks.TensorBoard(str(tb_local), write_graph=False),
        RunState(out, train_data, monitor=tr["early_stopping"]["monitor"], patience=patience,
                 min_delta=tr["early_stopping"]["min_delta"],
                 ema=ema, tb_local=tb_local, state=state, rows=read_log(out / "log.csv"),
                 best_model=predictor,
                 also_best=({"best_distance.keras": keras.Model(model.input, model.outputs[1],
                                                                 name="distance")}
                            if dist_cfg else
                            {"best_instances.keras": keras.Model(
                                model.input, model.outputs[1] if ins_cfg["head"] == "flow" else
                                keras.layers.Concatenate(name="heads", dtype="float32")(model.outputs[1:]),
                                name="instances")}
                            if ins_cfg else None)),
        TimeLeft(tr["epochs"]),
    ]
    if first_epoch < tr["epochs"] and state.get("wait", 0) < patience:
        # Batches by global step (pipeline.CropSampler.batches); Keras prefetches them.
        steps = len(train_data)
        batches = train_data.batches(first_epoch * steps, tr["epochs"] * steps)
        model.fit(batches, steps_per_epoch=steps, epochs=tr["epochs"], initial_epoch=first_epoch,
                  callbacks=callbacks, verbose=2)
        batches.close()
    else:
        print("training already finished")

    evaluate_run(out, catalog)
    return out


def evaluate_run(out: str | Path, catalog: Catalog | None = None, **overrides) -> dict:
    """Predict each input's full box with ``best.keras`` and score the test slab.

    Scores the inputs in ``evaluate.inputs`` (default: the training inputs).
    An input the model was not trained on gets its own normalization, fit
    on the training slab like the others. A model conditioned on spacing is
    given each input's spacing from the catalog. If ``evaluate.labels`` names
    a mask on a finer grid than the training data, predictions are
    upsampled to it and scored on the same test slab at that resolution.

    Writes ``test_scores.json`` (scores and confusion matrix per input) and
    ``test_figure.png`` (a slice through the test slab and the confusion
    matrix for each input), and returns the scores. The precision-recall and
    ROC curves of every class on the validation and test slabs go to
    ``class_curves.json``. Keyword arguments override the run's
    ``evaluate`` settings, e.g. ``evaluate_run(out, margin=32)`` to re-score
    a finished run; the results then go to ``test_scores_margin32.json`` and
    ``test_figure_margin32.png`` so the originals are kept.
    """
    out = Path(out)
    cfg = load_config(out / "config.yaml")
    unknown = set(overrides) - set(cfg["evaluate"])
    if unknown:
        raise KeyError(f"unknown evaluate settings {sorted(unknown)}")
    cfg["evaluate"].update(overrides)
    catalog = Catalog.for_config(cfg, catalog)
    if cfg["data"]["subcubes"] is not None:      # scored per subcube, see subcubes.py
        from .subcubes import evaluate_subcubes
        return evaluate_subcubes(out, cfg, catalog)
    if cfg["data"]["split"].get("method") == "rotated_subcubes":     # scored per subcube
        from .rotated_subcubes import evaluate_rotated_subcubes
        return evaluate_rotated_subcubes(out, cfg, catalog)
    if cfg["data"]["survey"]:                    # scored through fixed survey views, see survey_run.py
        from .survey_run import score_survey
        curves = {}
        results = score_survey(out, "test", catalog, cfg=cfg, curves=curves)
        suffix = "".join(f"_{k}{v}" for k, v in sorted(overrides.items()) if not isinstance(v, (list, dict)))
        (out / f"class_curves{suffix}.json").write_text(json.dumps(plain({k: {"test": v} for k, v in curves.items()})))
        (out / f"test_scores{suffix}.json").write_text(json.dumps(results, indent=2))
        return results
    names = cfg["evaluate"]["inputs"] or cfg["data"]["inputs"]
    model = load_model(out / "best.keras")
    labels, masks, make_x, factor = _test_setup(out, cfg, catalog)
    los = _line_of_sight(cfg, out)
    extra = _extra_channels(los, factor)
    los_all = _line_of_sight(cfg, out, channels_only=False)
    # Slice for the figure: the middle of the test slab, on the scoring grid;
    # for wedges (which span all z), the middle z plane.
    test = load_split(json.loads((out / "split.json").read_text()))["test"]
    if isinstance(test, Region):
        mid, axis = (test.start + test.size // 2) * factor, test.axis
    else:
        mid, axis = labels.shape[0] // 2, 2

    results, rows = {}, []
    for name in names:
        x = make_x(name)
        # A line of sight along x or y is turned onto z, as in training; the
        # labels are turned with it (the slabs are unchanged by the swap).
        swap = los_swap(cfg, catalog, name)
        y = labels
        if swap is not None:
            x, y = los_to_z(x, swap), los_to_z(labels, swap)
        y = shifted_labels(catalog, [name], [y])[0]
        spacing = _spacing(catalog, name) if is_conditioned(model) else None
        # A shifted view's labels are rolled; a wedge is rolled with them.
        m = {k: _rolled(v, _shift(catalog, name), factor) for k, v in masks.items()}
        subsets = _face_subsets(los_all, m["test"])
        results[name], pred = _score(model, x, y, m, cfg["evaluate"], spacing, factor,
                                     keep=(axis, mid), extra=extra, subsets=subsets,
                                     periodic=_periodic(catalog, name))
        smooth = cfg["data"]["smoothing"]
        shown = 1 if smooth and smooth.get("keep_raw", True) else 0     # the input's own smoothed channel
        rows.append(dict(name=name, result=results[name], pred=pred,
                         input_label=_input_label(catalog.info(name), smooth),
                         truth=np.take(y, mid, axis=axis),
                         input=np.take(x[..., shown], mid // factor, axis=axis)))
        _print_scores(name, results[name])
    # Settings that change the argmax scores get their own file; the optional void
    # threshold only adds results, so it does not.
    suffix = "".join(f"_{k}{v}" for k, v in sorted(overrides.items())
                     if k not in ("void_threshold", "void_objective")
                     and not isinstance(v, (list, dict)))
    # The curves are long, so they get a file of their own.
    curves = {name: r.pop("class_curves") for name, r in results.items()}
    (out / f"class_curves{suffix}.json").write_text(json.dumps(curves))
    (out / f"test_scores{suffix}.json").write_text(json.dumps(results, indent=2))
    _figure(out, rows, suffix, catalog.info(names[0]).get("box_size"), (axis, mid))
    return results


def teacher_scores(teacher: str | Path, output: str | Path, labels: str,
                   catalog: Catalog | None = None) -> np.ndarray:
    """A trained run's class scores over its whole box, for distillation.

    ``teacher`` is a run folder, or a run name under ``output``. The run
    predicts its (first) input's full box with ``best.keras`` and its own
    normalization and evaluation settings; the scores, (n, n, n, classes) in
    float16, are cached in the run folder as ``teacher_scores_<label>.npy``
    and reused. ``labels`` must be the teacher's labels too, so both models
    learn the same classes on the same grid.
    """
    folder = Path(teacher)
    if not folder.is_absolute() and not folder.exists():
        folder = Path(output) / teacher
    tcfg = load_config(folder / "config.yaml")
    if tcfg["data"]["labels"] != labels:
        raise ValueError(f"teacher {folder.name} was trained on {tcfg['data']['labels']}, "
                         f"not {labels}")
    name = tcfg["data"]["inputs"][0]
    cache = folder / f"teacher_scores_{_label(name)}.npy"
    if cache.exists():
        return np.load(cache)
    catalog = Catalog.for_config(tcfg, catalog)
    model = load_model(folder / "best.keras")
    if is_conditioned(model):
        raise ValueError("a teacher conditioned on spacing is not supported")
    _, _, make_x, _ = _test_setup(folder, tcfg, catalog)
    ev = tcfg["evaluate"]
    scores_ = predict_volume(model.predict_on_batch, make_x(name), crop=ev["crop"],
                             margin=ev["margin"], batch_size=ev["batch_size"], tta=ev["tta"],
                             out_dtype=np.float16, periodic=_periodic(catalog, name))
    np.save(cache, scores_)
    print(f"teacher scores from {folder.name} ({name}) saved to {cache.name}")
    return scores_


def spacing_sweep(out: str | Path, name: str, spacings: list[float],
                  catalog: Catalog | None = None) -> dict:
    """Score one input while telling a conditioned model a range of spacings.

    A check that the model uses its spacing input: if the scores barely
    change when it is told the wrong spacing, the conditioning is doing
    nothing. Writes ``spacing_sweep_<label>.json`` and returns
    ``{spacing: scores}``.
    """
    out = Path(out)
    cfg = load_config(out / "config.yaml")
    catalog = Catalog.for_config(cfg, catalog)
    model = load_model(out / "best.keras")
    if not is_conditioned(model):
        raise ValueError(f"{out.name} is not conditioned on spacing")
    labels, masks, make_x, factor = _test_setup(out, cfg, catalog)
    x = make_x(name)
    results = {}
    for s in spacings:
        results[str(s)], _ = _score(model, x, labels, masks, cfg["evaluate"], s, factor,
                                    periodic=_periodic(catalog, name))
        results[str(s)].pop("class_curves")      # long; the sweep only needs the scores
        _print_scores(f"{name} told {s}", results[str(s)])
    (out / f"spacing_sweep_{_label(name)}.json").write_text(json.dumps(results, indent=2))
    return results


def _test_setup(out, cfg, catalog):
    """Scoring labels, validation and test masks, an input builder, and the upsampling factor.

    The builder uses the run's saved normalization; an input the run never
    saw is normalized from its own training slab.
    """
    norms = json.loads((out / "normalization.json").read_text())
    regions = load_split(json.loads((out / "split.json").read_text()))
    labels = catalog.load(cfg["data"]["labels"]).data
    n = labels.shape[0]

    def make_x(name):
        train_mask = _rolled(regions["train"].mask(n), _shift(catalog, name))
        return build_input(catalog, name, cfg["data"]["smoothing"], norms, train_mask,
                           cfg["data"]["normalization"], cfg["data"].get("extra_channels"))

    factor = 1
    if cfg["evaluate"]["labels"]:
        labels = catalog.load(cfg["evaluate"]["labels"]).data
        factor, rest = divmod(labels.shape[0], n)
        if rest or factor < 1:
            raise ValueError(f"evaluate.labels grid ({labels.shape[0]}) is not a multiple "
                             f"of the training grid ({n})")
    masks = {}
    for key in ("val", "test"):
        r = regions[key]
        if isinstance(r, Region):
            masks[key] = Region(r.name, r.axis, r.start * factor,
                                r.stop * factor).mask(labels.shape[0])
        else:
            masks[key] = r.mask(labels.shape[0])
    return labels, masks, make_x, factor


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


def _figure(out, rows, suffix, box_size, where):
    """Test-slab figure for evaluate_run; a failure here never loses the scores."""
    try:
        from .figures import evaluation_figure, save_and_display
        axis, index = where
        title = (f"{out.name}: test-slab predictions, slice {'xyz'[axis]} = {index} "
                 f"(one row per tracer spacing)")
        fig = evaluation_figure(rows, title, box_size)
        save_and_display(fig, out / f"test_figure{suffix}.png")
    except Exception as err:                      # noqa: BLE001
        print(f"could not draw the test figure: {err}")


def environment() -> dict:
    """The machine a run is on: GPU model(s), library versions, time (UTC)."""
    import datetime
    import platform

    import tensorflow as tf

    gpus = []
    for device in tf.config.list_physical_devices("GPU"):
        try:
            gpus.append(tf.config.experimental.get_device_details(device).get("device_name", device.name))
        except Exception:       # no details on some platforms
            gpus.append(device.name)
    try:
        from importlib.metadata import version
        deepvoid_version = version("deepvoid")
    except Exception:
        deepvoid_version = None
    return {"started": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "gpu": gpus, "python": platform.python_version(), "tensorflow": tf.__version__,
            "keras": keras.__version__, "deepvoid": deepvoid_version}


def record_environment(out: Path) -> dict:
    """Append this session's :func:`environment` to ``env.json`` in the run folder.

    A list, one entry per session: a run resumed on another machine keeps
    the record of each.
    """
    path = out / "env.json"
    sessions = json.loads(path.read_text()) if path.exists() else []
    entry = environment()
    sessions.append(entry)
    path.write_text(json.dumps(sessions, indent=1))
    print(f"GPU: {', '.join(entry['gpu']) or 'none'}")
    return entry


def _periodic(catalog, name) -> bool:
    """Whether input ``name`` is a periodic box (False for radial views: crops stay inside)."""
    return smoothing_edges(catalog.info(name)) == "wrap"


def _score(model, x, labels, masks, ev, spacing=None, factor=1, keep=None, extra=None,
           subsets=None, periodic=True):
    """Test-slab scores, and the predicted slice ``keep = (axis, index)`` if given.

    The model's output per voxel is four class scores (softmax, summing to
    1); the predicted class is the one with the highest score (argmax), as is
    standard for multi-class segmentation. Also recorded: void precision,
    recall and MCC against a void-score threshold on the validation and test
    slabs (``"void_curve"``), and the void-score reliability on the test slab
    (``"void_reliability"``); neither changes the prediction. Optionally, if
    ``evaluate.void_threshold`` is set ("tune": chosen on the validation slab
    to maximize ``evaluate.void_objective``; or a number), the test slab is
    also scored with that void threshold, under ``"tuned"``. The returned
    slice is always the argmax prediction. ``subsets`` (name -> mask within
    the test slab) adds scores on those subsets of test voxels from the same
    prediction, under ``"subsets"``; the scores over all test voxels do not
    depend on them. ``periodic=False`` (radial views): prediction crops stay
    inside the box (``predict_volume``).
    """
    if spacing is None:
        fn = model.predict_on_batch
    else:
        def fn(b):
            s = np.full((len(b), 1, 1, 1, 1), spacing, np.float32)
            return model.predict_on_batch({"density": b, "spacing": s})
    class_scores = predict_volume(fn, x, crop=ev["crop"], margin=ev["margin"],
                                  batch_size=ev["batch_size"], tta=ev["tta"],
                                  extra_channels=extra, periodic=periodic)
    pred = upsample(decide(class_scores), factor)
    cm = confusion_matrix(labels, pred, mask=masks["test"])
    result = {**scores(cm), "confusion_matrix": cm.tolist()}
    if subsets:
        n_test = int(masks["test"].sum())
        result["subsets"] = {}
        for key, m in subsets.items():
            sub = confusion_matrix(labels, pred, mask=m)
            result["subsets"][key] = {**scores(sub), "confusion_matrix": sub.tolist(),
                                      "share_of_test_voxels": float(m.sum()) / n_test}

    void_score = upsample(class_scores[..., 0], factor)
    rel = void_reliability(void_score, labels, masks["test"])
    result["void_reliability"] = plain(rel)
    # Void precision, recall and MCC at every threshold on both slabs. These
    # describe the scores; they do not change the predicted classes.
    curves = {k: void_threshold_curve(void_score, labels, masks[k]) for k in ("val", "test")}
    result["void_curve"] = plain(curves)
    # Precision-recall and ROC curves of every class, on both slabs (class_curves.json).
    class_curves = {k: {} for k in curves}
    for c, class_name in enumerate(CLASS_NAMES):
        p = void_score if c == 0 else upsample(class_scores[..., c], factor)
        for k, by_class in class_curves.items():
            by_class[class_name] = class_threshold_curve(p[masks[k]], labels[masks[k]], pred[masks[k]], c)
        del p
    result["class_curves"] = plain(class_curves)
    kept = np.take(pred, keep[1], axis=keep[0]) if keep else None   # argmax prediction

    # Optional: also score a void-threshold decision (evaluate.void_threshold).
    setting = ev["void_threshold"]
    if setting is not None:
        if setting == "tune":       # chosen on the validation slab, never the test slab
            threshold = best_void_threshold(curves["val"], ev["void_objective"])
        else:
            threshold = float(setting)
        pred_t = upsample(decide(class_scores, threshold), factor)
        cm_t = confusion_matrix(labels, pred_t, mask=masks["test"])
        result["tuned"] = {**scores(cm_t), "confusion_matrix": cm_t.tolist(),
                           "void_threshold": threshold,
                           "chosen_by": f"validation {ev['void_objective']}" if setting == "tune"
                           else "fixed"}
        del pred_t
    del class_scores, void_score
    return result, kept


WEIGHT_WORDS = {"mass": "weighted by subhalo mass", "count": "galaxy counts",
                "luminosity": "weighted by r-band luminosity"}


def _input_label(info: dict, smoothing: dict | None) -> str:
    """Figure title for an input panel: what the tracers are, how they are weighted, smoothing."""
    tracer = {"dm": "dark matter"}.get(info.get("tracer"), info.get("tracer", "tracers"))
    weights = info.get("weights") or ("mass" if info.get("tracer") in ("subhalos", "halos") else None)
    text = f"{tracer}, {WEIGHT_WORDS.get(weights, weights)}" if weights else tracer
    if smoothing:
        sigma = (f"σ = {smoothing['sigma_spacing']} λ" if "sigma_spacing" in smoothing
                 else f"σ = {smoothing.get('sigma_mpc')} h⁻¹ Mpc")
        text += f", smoothed ({sigma})"
    return text + "; log, standardized"


def _print_scores(name, result):
    keys = ("mcc", "void_mcc", "void_f1", "void_precision", "void_recall")
    line = {k: round(result[k], 3) for k in keys}
    if "tuned" in result:
        t = result["tuned"]
        line["tuned"] = {"threshold": t["void_threshold"],
                         **{k: round(t[k], 3) for k in keys}}
    print(name, line)
    for key, sub in result.get("subsets", {}).items():
        print(f"  {key}: mcc {sub['mcc']:.3f}, void_mcc {sub['void_mcc']:.3f}, "
              f"{sub['share_of_test_voxels']:.0%} of test voxels")


def run_seeds(config, seeds: list[int], catalog: Catalog | None = None) -> dict:
    """Run one config with several seeds; return mean and std of each test score."""
    outs = [run(config, seed=s, catalog=catalog) for s in seeds]
    per_seed = [json.loads((o / "test_scores.json").read_text()) for o in outs]
    summary = {}
    for name in per_seed[0]:
        keys = [k for k in per_seed[0][name] if k != "confusion_matrix"]
        values = {k: np.array([r[name][k] for r in per_seed]) for k in keys}
        summary[name] = {k: {"mean": float(v.mean()),
                             "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}
                         for k, v in values.items()}
    return summary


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


def _init_from(model, source, output):
    """Copy weights from a saved model (a .keras file or a run folder's best.keras)."""
    path = Path(source)
    if not path.is_absolute():
        path = Path(output) / path
    if path.is_dir():
        path = path / "best.keras"
    copied, skipped = copy_weights(load_model(path), model)
    print(f"initialized {len(copied)} layers from {path}"
          + (f"; left {len(skipped)} as built: {', '.join(skipped)}" if skipped else ""))
    if not copied:
        raise ValueError(f"no layers of {path} match this model")


def _optimizer(tr):
    opt, sched = tr["optimizer"], tr["schedule"]
    lr = opt["learning_rate"]
    if sched["name"] == "cosine":
        total = tr["epochs"] * tr["steps_per_epoch"]
        warmup = sched["warmup_epochs"] * tr["steps_per_epoch"]
        lr = keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=0.0, decay_steps=max(total - warmup, 1),
            alpha=sched["min_lr_ratio"], warmup_target=opt["learning_rate"],
            warmup_steps=warmup)
    elif sched["name"] not in ("constant", "plateau"):
        raise ValueError("schedule must be 'cosine', 'constant' or 'plateau'")
    if opt["name"] == "adamw":
        return keras.optimizers.AdamW(learning_rate=lr, weight_decay=opt["weight_decay"],
                                      clipnorm=opt["clipnorm"])
    if opt["name"] == "adam":
        return keras.optimizers.Adam(learning_rate=lr, clipnorm=opt["clipnorm"])
    raise ValueError("optimizer must be 'adamw' or 'adam'")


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


def main():
    parser = argparse.ArgumentParser(description="Train a DeepVoid model from a config.")
    parser.add_argument("config")
    parser.add_argument("--seeds", type=int, nargs="*")
    args = parser.parse_args()
    if args.seeds:
        print(json.dumps(run_seeds(args.config, args.seeds), indent=2))
    else:
        print(run(args.config))


if __name__ == "__main__":
    main()

