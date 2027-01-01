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
- ``best_eigenvalues.keras``: with ``training.loss.eigenvalues``, both outputs of the
  same model as one 7-channel output: the four class scores, then arcsinh of the
  three tidal eigenvalues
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
from .config import (EIGENVALUE_SUFFIXES, check_line_of_sight, check_unique_labels, load_config, los_swap,
                     n_los_channels, save_config)
from .inputs import n_channels
from .labels import CLASS_NAMES, IGNORE
from .losses import (CenterLoss, DeepSupervisionLoss, DistanceLoss, DistillLoss, EigenvalueLoss, OffsetLoss, build_loss,
                     deep_supervision_weights, label_accuracy, observed_accuracy)
from .models import build_model, copy_weights, is_conditioned, load_model, main_output
from .pipeline import CropSampler
from .predict import predict_volume
from .report import plain
# Framework-free parts, moved to run_setup.py and scoring.py; re-exported here so
# imports from deepvoid.train keep working.
from .run_setup import (FACE_BANDS, Setup, _check_same_config, _extra_channels, _face_subsets,  # noqa: F401
                        _label, _line_of_sight, _normalized_inputs, _periodic, _rolled, _shift, _spacing,
                        _to_numpy, prepare)
from .scoring import (WEIGHT_WORDS, _figure, _input_label, _print_scores, _score, _test_setup,  # noqa: F401
                      evaluate_box)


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

    # Data, split, normalization and targets (run_setup.py, shared with deepvoid-torch).
    setup = prepare(cfg, catalog, out, resuming)
    labels, regions, inputs, y, los = setup.labels, setup.regions, setup.inputs, setup.y, setup.los
    names, conditioned, spacings = setup.names, setup.conditioned, setup.spacings
    class_weights, thin_wall, cell, n_outputs = (setup.class_weights, setup.thin_wall, setup.cell,
                                                 setup.n_outputs)
    distance, dist_cfg = setup.distance, setup.dist_cfg
    instances, ins_cfg = setup.instances, setup.ins_cfg
    eigenvalues, eig_cfg = setup.eigenvalues, setup.eig_cfg
    del setup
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
                                 instances=instances, eigenvalues=eigenvalues,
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
                                 eigenvalues=[eigenvalues[i]] if eigenvalues is not None else None,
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
            elif eigenvalues is not None:   # targets (y, arcsinh of the eigenvalues)
                val_batches[_label(name)] = [(_to_numpy(x), np.asarray(t[0], np.uint8),
                                              np.asarray(t[1], np.float16))
                                             for x, t in (source[j] for j in range(len(source)))]
            elif distance is None:
                val_batches[_label(name)] = [(_to_numpy(x), np.asarray(t, np.uint8))
                                             for x, t in (source[j] for j in range(len(source)))]
            else:                         # targets (y, d): the true signed distance kept for scoring
                val_batches[_label(name)] = [(_to_numpy(x), np.asarray(t[0], np.uint8),
                                              np.asarray(t[1], np.float16)[..., 0])
                                             for x, t in (source[j] for j in range(len(source)))]
            del source
        del distance, instances, eigenvalues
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
                            distance_head=bool(dist_cfg), eigenvalue_head=bool(eig_cfg),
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
    elif eig_cfg:
        # Class loss plus the eigenvalue loss on the second output (thin-wall weights, if
        # any, act on the class loss only: pipeline.CropSampler).
        model.compile(optimizer=optimizer, loss=[loss, EigenvalueLoss(eig_cfg["delta"])],
                      loss_weights=[1.0, float(eig_cfg["weight"])],
                      metrics=[["sparse_categorical_accuracy"], []], jit_compile=tr["xla"])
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
                   instance_head=ins_cfg["head"] if ins_cfg else None,
                   eigenvalue_threshold=_label_threshold(catalog, cfg["data"]["labels"]) if eig_cfg else None),
        keras.callbacks.TensorBoard(str(tb_local), write_graph=False),
        RunState(out, train_data, monitor=tr["early_stopping"]["monitor"], patience=patience,
                 min_delta=tr["early_stopping"]["min_delta"],
                 ema=ema, tb_local=tb_local, state=state, rows=read_log(out / "log.csv"),
                 best_model=predictor,
                 also_best=({"best_distance.keras": keras.Model(model.input, model.outputs[1],
                                                                 name="distance")}
                            if dist_cfg else
                            {"best_eigenvalues.keras": keras.Model(
                                model.input, keras.layers.Concatenate(name="scores_and_eigenvalues",
                                                                      dtype="float32")(model.outputs),
                                name="eigenvalues")}
                            if eig_cfg else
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


def _label_threshold(catalog, labels: str) -> float:
    """The T-web threshold of a run's labels (0.65 unless the eigenvalue grids say otherwise)."""
    return float(catalog.info(labels + EIGENVALUE_SUFFIXES[0]).get("threshold", 0.65))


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
    model = load_model(out / "best.keras")
    return evaluate_box(out, cfg, catalog, keras_predict(model), is_conditioned(model), overrides)


def keras_predict(model):
    """``predict(batch, spacing)`` for a Keras model, as ``scoring.evaluate_box`` takes it.

    A model conditioned on spacing gets the spacing as its second input.
    """
    def predict(batch, spacing=None):
        if spacing is None:
            return model.predict_on_batch(batch)
        s = np.full((len(batch), 1, 1, 1, 1), spacing, np.float32)
        return model.predict_on_batch({"density": batch, "spacing": s})
    return predict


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
        results[str(s)], _ = _score(keras_predict(model), x, labels, masks, cfg["evaluate"], s, factor,
                                    periodic=_periodic(catalog, name))
        results[str(s)].pop("class_curves")      # long; the sweep only needs the scores
        _print_scores(f"{name} told {s}", results[str(s)])
    (out / f"spacing_sweep_{_label(name)}.json").write_text(json.dumps(results, indent=2))
    return results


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

