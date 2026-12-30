"""Scoring a box run on its test slab or wedge, for any framework.

:func:`evaluate_box` predicts each input's whole box through a prediction
function and scores the test region; ``train.evaluate_run`` (Keras) and
deepvoid-torch both call it. Nothing here imports TensorFlow, Keras or
PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .catalog import Catalog
from .config import los_swap
from .evaluate import (best_void_threshold, class_threshold_curve, confusion_matrix, decide, scores,
                       void_reliability, void_threshold_curve)
from .inputs import build as build_input
from .inputs import shifted_labels
from .labels import CLASS_NAMES
from .observe import los_to_z
from .predict import predict_volume
from .report import plain
from .resample import upsample
from .run_setup import (_extra_channels, _face_subsets, _line_of_sight, _periodic, _rolled, _shift,
                        _spacing)
from .split import Region, load_split


def evaluate_box(out: Path, cfg: dict, catalog: Catalog, predict, conditioned: bool,
                 overrides: dict | None = None) -> dict:
    """Score a box run's test slab or wedge: the box part of ``train.evaluate_run``.

    ``predict(batch, spacing)`` returns class scores (softmax outputs, channels
    last) for a batch of crops (batch, c, c, c, channels); ``spacing`` is None,
    or the tracer spacing for a model conditioned on it (``conditioned``).
    ``cfg`` is the run's config with any evaluate ``overrides`` already applied;
    the overrides only name the output files. Writes ``test_scores.json``,
    ``class_curves.json`` and ``test_figure.png`` (see ``train.evaluate_run``)
    and returns the scores.
    """
    overrides = overrides or {}
    names = cfg["evaluate"]["inputs"] or cfg["data"]["inputs"]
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
        spacing = _spacing(catalog, name) if conditioned else None
        # A shifted view's labels are rolled; a wedge is rolled with them.
        m = {k: _rolled(v, _shift(catalog, name), factor) for k, v in masks.items()}
        subsets = _face_subsets(los_all, m["test"])
        results[name], pred = _score(predict, x, y, m, cfg["evaluate"], spacing, factor,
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


def _score(predict, x, labels, masks, ev, spacing=None, factor=1, keep=None, extra=None,
           subsets=None, periodic=True):
    """Test-slab scores, and the predicted slice ``keep = (axis, index)`` if given.

    ``predict(batch, spacing)``: see :func:`evaluate_box`.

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
    def fn(b):
        return predict(b, spacing)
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
