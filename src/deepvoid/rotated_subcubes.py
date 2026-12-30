"""Scores for models trained with ``data.split.method: rotated_subcubes``.

The question is whether a subcube turned to an orientation the model never saw
is as good a test as a subcube it never saw at all. Three sets are scored, all
with the same model (``split.rotated_subcube_split``):

    trained   training subcubes in some of their training orientations
    rotated   training subcubes in their test orientations
    unseen    held-out subcubes in their test orientations

Each subcube is predicted on its own, whole, with nothing outside it visible,
so a held-out subcube is not helped by context the model was trained on. If the
model remembers subcubes, "rotated" scores above "unseen". Subcubes differ in how
hard they are, so the clean comparison is between runs with different folds: the
same subcube, in the same orientations, held out by one and trained on by
another (:func:`paired_difference`).

Neighboring subcubes touch, and the smoothed input channels are made from the
whole box, so voxels near a held-out subcube's faces lie next to training
data. Each subcube is therefore also scored on its center alone: the voxels at
least a quarter of its side from every face.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .evaluate import confusion_matrix, scores
from .geometry import line_of_sight_channels
from .report import plain
from .split import Subcubes, load_split, turn

SETS = {"trained": "train", "rotated": "rotated", "unseen": "test"}     # set -> region in split.json


def score_subcubes(predict_fn, x: np.ndarray, labels: np.ndarray, region: Subcubes,
                   shift=(0, 0, 0), los: dict | None = None, max_orientations: int | None = None,
                   batch_size: int = 4) -> list[dict]:
    """Confusion matrices per subcube of ``region``, summed over its orientations.

    ``confusion_matrix`` counts the whole subcube and ``center`` only the voxels at
    least size / 4 cells from its faces.

    ``x`` is a normalized input (n, n, n, channels) and ``labels`` the labels of
    the same view (rolled by ``shift`` for a shifted view). ``los`` adds the
    line-of-sight channels, turned with the subcube. ``max_orientations`` scores only
    the first few of each subcube's orientations. ``origin`` in the result is the
    subcube's place in the unshifted box, the same in every view.
    """
    s, rows = region.size, []
    middle = (slice(None),) + (slice(s // 4, s - s // 4),) * 3
    for base, at, turns in zip(region.origins, region.shifted_origins(shift), region.orientations):
        turns = turns[:max_orientations]
        cut = tuple(slice(int(a), int(a) + s) for a in at)
        cube, first = np.asarray(x[cut], np.float32), None
        if los is not None:
            first = cube.shape[-1]
            idx = [np.arange(c.start, c.stop) for c in cut]
            g = line_of_sight_channels(*idx, los["n"], los["box_size"], los["r_mean"], los["r_std"],
                                       los["observer"], los.get("distance", True))
            cube = np.concatenate([cube, g], axis=-1)
        cm, center = 0, 0
        for b in range(0, len(turns), batch_size):
            part = turns[b:b + batch_size]
            pred = np.asarray(predict_fn(np.stack([turn(cube, t, first) for t in part]))).argmax(-1)
            truth = np.stack([turn(labels[cut], t) for t in part])
            cm = cm + confusion_matrix(truth, pred)
            center = center + confusion_matrix(truth[middle], pred[middle])
        rows.append({"origin": [int(c) for c in base], "orientations": list(turns),
                     "confusion_matrix": np.asarray(cm).tolist(), "center": np.asarray(center).tolist()})
    return rows


def evaluate_rotated_subcubes(out: str | Path, cfg: dict, catalog) -> dict:
    """Score ``best.keras`` on the three sets for every input.

    Writes ``subcube_scores.json`` (confusion matrices per input, set and
    subcube) and ``test_scores.json`` (per input: the unseen subcubes' scores, and
    all three sets' under ``"sets"``), and returns the latter.
    """
    from .inputs import build, shifted_labels
    from .models import is_conditioned, load_model
    from .run_setup import _label, _line_of_sight, _rolled, _shift, _spacing

    out = Path(out)
    model = load_model(out / "best.keras")
    regions = load_split(json.loads((out / "split.json").read_text()))
    norms = json.loads((out / "normalization.json").read_text())
    labels = catalog.load(cfg["data"]["labels"]).data
    train_mask = regions["train"].mask(labels.shape[0])
    los = _line_of_sight(cfg, out)
    n_test = len(regions["test"].orientations[0])
    results, details = {}, {}
    for name in cfg["evaluate"]["inputs"] or cfg["data"]["inputs"]:
        shift = _shift(catalog, name)
        x = build(catalog, name, cfg["data"]["smoothing"], norms, _rolled(train_mask, shift),
                  cfg["data"]["normalization"], cfg["data"].get("extra_channels"))
        y = shifted_labels(catalog, [name], [labels])[0]
        fn = model.predict_on_batch
        if is_conditioned(model):
            spacing = _spacing(catalog, name)

            def fn(b, spacing=spacing):
                return model.predict_on_batch(
                    {"density": b, "spacing": np.full((len(b), 1, 1, 1, 1), spacing, np.float32)})
        details[name] = {key: score_subcubes(fn, x, y, regions[part], shift, los, n_test,
                                             cfg["evaluate"]["batch_size"])
                         for key, part in SETS.items()}
        sets = {}
        for key, rows in details[name].items():
            cm = np.sum([r["confusion_matrix"] for r in rows], axis=0)
            sets[key] = {**scores(cm), "confusion_matrix": cm.tolist(), "subcubes": len(rows)}
        results[name] = plain({**sets["unseen"], "sets": sets})
        print(f"{_label(name)}: mcc " + ", ".join(f"{k} {v['mcc']:.3f}" for k, v in sets.items()))
        del x
    (out / "subcube_scores.json").write_text(json.dumps(plain(details)))
    (out / "test_scores.json").write_text(json.dumps(results, indent=2))
    return results


def paired_difference(runs: list[dict], metric: str = "mcc", part: str = "confusion_matrix") -> list[dict]:
    """Per subcube and input, its score when trained on (rotated) and when held out.

    ``runs`` are the ``subcube_scores.json`` contents of runs that differ in
    ``fold``. Every subcube held out by exactly one of them gives one row per input:
    ``unseen`` from that run and ``rotated``, the mean over the other runs.
    ``difference`` = rotated - unseen: above zero if having trained on a subcube in
    other orientations helps. ``part``: "confusion_matrix" (whole subcubes) or "center".
    """
    def table(run, name, key):
        return {tuple(r["origin"]): (float(scores(np.asarray(r[part]))[metric]),
                                     tuple(r["orientations"])) for r in run[name][key]}
    rows = []
    for name in runs[0]:
        unseen = [table(r, name, "unseen") for r in runs]
        rotated = [table(r, name, "rotated") for r in runs]
        for i, held in enumerate(unseen):
            for origin, (score, turns) in held.items():
                others = [t[origin] for j, t in enumerate(rotated) if j != i and origin in t]
                if len(others) != len(runs) - 1 or not others:
                    continue                          # held out by more than one run, or a single run
                if any(o[1] != turns for o in others):
                    raise ValueError("the runs score this subcube in different orientations")
                mean = float(np.mean([o[0] for o in others]))
                rows.append({"input": name, "origin": origin, "unseen": score, "rotated": mean,
                             "difference": mean - score})
    return rows
