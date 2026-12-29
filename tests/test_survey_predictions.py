"""Saved predictions of the survey scoring: what is reused, and that it gives the same scores."""

import os

import numpy as np
import pytest

from deepvoid.labels import IGNORE
from deepvoid.observe.sky_mask import SkyMask, fill_enclosed_gaps, random_rotation
from deepvoid.survey_inputs import View, _grid_points, observed_voxels
from deepvoid.survey_run import (_load_prediction, _prediction_settings, _region_tiles, _save_prediction,
                                 boundary_distances, boundary_subsets)

N, BOX, TILE, MARGIN = 32, 64.0, 16, 4
SURVEY = {"fill": "empty", "coverage_channel": True}


@pytest.fixture
def case(tmp_path):
    """A prediction as predict_view returns it (random classes), saved after the weights."""
    v = np.full((360, 181), 255, np.uint8)
    v[0:360:40, 60:120] = 0                              # strips without coverage
    masks = {"dr7": SkyMask(v, 0.0, -90.0, 1.0)}
    view = View(mask="dr7", rotation=random_rotation(np.random.default_rng(3)), r_max=55.0)
    region = np.zeros((N,) * 3, bool)
    region[3:14, 5:20, :] = True
    pred = np.full((N,) * 3, IGNORE, np.uint8)
    kept = tuple(slice(t[0][1], t[-1][2]) for t in _region_tiles(region, TILE, MARGIN))
    cover = observed_voxels(_grid_points((0, 0, 0), (N,) * 3, BOX / N), masks, view, BOX)
    classes = np.random.default_rng(0).integers(0, 4, (N,) * 3).astype(np.uint8)
    pred[kept] = np.where(cover, classes, IGNORE)[kept]
    weights, path = tmp_path / "best.keras", tmp_path / "predictions" / "val_L3_dr7#0.npz"
    weights.write_bytes(b"")
    os.utime(weights, (1, 1))
    settings = _prediction_settings(SURVEY, TILE, MARGIN, view, 7)
    _save_prediction(path, pred, region, settings)
    return dict(path=path, weights=weights, region=region, settings=settings, masks=masks, view=view, box=BOX), pred


def test_reused_prediction_gives_the_same_scored_voxels(case):
    args, pred = case
    got, observed = _load_prediction(**args)
    region, view = args["region"], args["view"]
    np.testing.assert_array_equal(got[region], pred[region])
    np.testing.assert_array_equal(observed, pred != IGNORE)      # beyond the saved bounding box too
    footprint = fill_enclosed_gaps(args["masks"]["dr7"])
    a, b = (boundary_subsets(region & o, boundary_distances(region, o, footprint, view, BOX))
            for o in (pred != IGNORE, observed))
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_older_than_the_weights_is_not_reused(case):
    args, _ = case
    later = args["path"].stat().st_mtime + 10
    os.utime(args["weights"], (later, later))
    assert _load_prediction(**args) is None


def test_other_settings_or_view_are_not_reused(case):
    args, pred = case
    assert _load_prediction(**{**args, "settings": {**args["settings"], "fill": "random"}}) is None
    other = np.roll(args["region"], 1, axis=0)
    assert _load_prediction(**{**args, "region": other}) is None
    # a file from before the settings were saved: accepted for its own view, refused for another
    with np.load(args["path"]) as f:
        old = {k: f[k] for k in ("classes", "origin", "shape")}
    np.savez_compressed(args["path"], **old)
    assert _load_prediction(**args) is not None
    turned = View(mask="dr7", rotation=random_rotation(np.random.default_rng(4)), r_max=55.0)
    assert _load_prediction(**{**args, "view": turned}) is None


def test_missing_or_cut_off_file_is_not_reused(case):
    args, _ = case
    data = args["path"].read_bytes()
    args["path"].write_bytes(data[:len(data) // 2])
    assert _load_prediction(**args) is None
    args["path"].unlink()
    assert _load_prediction(**args) is None


def test_counts_match_the_whole_grid_and_distances_are_computed_once_per_view(case, monkeypatch):
    from deepvoid import survey_run
    from deepvoid.evaluate import confusion_matrix
    args, pred = case
    region, view, observed = args["region"], args["view"], pred != IGNORE
    y = np.random.default_rng(5).integers(0, 4, (N,) * 3).astype(np.uint8)
    footprint = fill_enclosed_gaps(args["masks"]["dr7"])
    whole = boundary_distances(region, observed, footprint, view, BOX)
    calls = []
    monkeypatch.setattr(survey_run, "boundary_distances", lambda *a, **k: calls.append(1) or whole)
    cache = {}
    for _ in range(2):                                   # two tracer spacings, one view
        dist = survey_run._region_distances(region, observed, footprint, view, BOX, (0.0, 0.0, 0.0), cache)
    assert len(calls) == 1
    cm, subsets = survey_run._view_counts(y, pred, observed, region, dist)
    scored, filled = region & observed, np.where(observed, pred, 0)
    assert cm.sum() == scored.sum()
    np.testing.assert_array_equal(cm, confusion_matrix(y, filled, mask=scored))
    expected = boundary_subsets(scored, whole)
    assert set(subsets) == set(expected)
    for key, m in expected.items():
        np.testing.assert_array_equal(subsets[key][0], confusion_matrix(y, filled, mask=m))
        assert subsets[key][1] == m.sum() / scored.sum()
    other = observed.copy()
    other[tuple(np.argwhere(scored)[0])] = False         # one voxel less observed: computed again
    survey_run._region_distances(region, other, footprint, view, BOX, (0.0, 0.0, 0.0), cache)
    assert len(calls) == 2


def test_curves_from_tiles_match_the_whole_region(case, monkeypatch):
    """Scores handed out tile by tile cover every observed voxel of the region once."""
    from types import SimpleNamespace
    from deepvoid import survey_inputs, survey_run
    from deepvoid.evaluate import class_threshold_counts, class_threshold_curves, curve_from_counts
    args, pred = case
    region, observed = args["region"], pred != IGNORE
    rng = np.random.default_rng(6)
    p = rng.random((N,) * 3 + (4,)).astype(np.float32)
    p /= p.sum(-1, keepdims=True)
    y = rng.integers(0, 4, (N,) * 3).astype(np.uint8)
    monkeypatch.setattr(survey_inputs, "gather_tracers",
                        lambda *a, **k: (np.zeros((0, 3)), np.zeros(0), np.zeros(3), TILE))

    def build(draws):
        cut = [tuple(slice(o, o + TILE) for o in c["origin"]) for c in draws["crops"]]
        return np.stack([p[c] for c in cut]), np.stack([np.where(observed[c], y[c], IGNORE) for c in cut])

    sampler = SimpleNamespace(indexes=[None], rad=[0], cell=BOX / N, box=BOX, masks=args["masks"], fill="empty",
                              star_fractions={}, observer=(0, 0, 0), build=build)
    counts = [0] * 4

    def count(scores, truth):
        for c in range(4):
            counts[c] = counts[c] + class_threshold_counts(scores[:, c], truth, scores.argmax(-1), c)

    got = survey_run.predict_view(SimpleNamespace(predict_on_batch=lambda x: x), sampler, args["view"], 7, region,
                                  TILE, MARGIN, 3, on_scores=count)
    use = region & observed
    np.testing.assert_array_equal(got[use], p[use].argmax(-1))
    whole = class_threshold_curves(p[use], y[use])
    for k, curve in zip(counts, whole.values()):
        pieces = curve_from_counts(k)
        for key in ("precision", "recall", "false_positive_rate"):
            np.testing.assert_array_equal(pieces[key], curve[key])
        assert pieces["class_map"] == curve["class_map"] and pieces["class_share"] == curve["class_share"]


def test_cached_view_gives_the_same_reused_prediction(case):
    args, pred = case
    cache = {}
    for _ in range(2):
        got, observed = _load_prediction(**args, cache=cache)
        np.testing.assert_array_equal(observed, pred != IGNORE)
        np.testing.assert_array_equal(got[args["region"]], pred[args["region"]])
    assert len(cache) == 1
