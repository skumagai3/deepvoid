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
