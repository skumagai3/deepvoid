"""Tracer arrangement and matched comparisons (interpret.py), local thickness (thin.py)."""

import numpy as np
import pytest

from deepvoid.interpret import matched_rates, tracer_features
from deepvoid.thin import thickness, thin_structure


def test_features_see_the_arrangement():
    rng = np.random.default_rng(0)
    u, v = rng.uniform(-3, 3, (2, 8))
    sheet = np.stack([np.zeros(8), u, v], 1) + 20
    line = np.stack([np.zeros(8), np.zeros(8), v], 1) + 20
    here = np.full((1, 3), 20.0)
    f = tracer_features(here, sheet, radii=(1, 100), observer=(0, 20, 20))
    assert f["shape"][0, 0] == pytest.approx(0, abs=1e-5) and f["shape"][0, 1] > 0.5
    assert f["line of sight"][0, 0] == pytest.approx(1, abs=1e-5)        # sheet seen face on
    assert f["counts"][0, 1] == 8
    g = tracer_features(here, line)
    assert g["shape"][0, 1] == pytest.approx(0, abs=1e-5) and g["shape"][0, 2] > 0.5
    assert "weights" not in g and "line of sight" not in g


def test_features_wrap_only_in_a_periodic_box():
    rng = np.random.default_rng(1)
    pos = rng.uniform(0, 50, (300, 3))
    points = rng.uniform(0, 50, (40, 3))
    w = rng.uniform(1, 2, 300)
    a = tracer_features(points, pos, w, box=50.0)
    b = tracer_features(points + 17, pos + 17, w, box=50.0)
    for name in a:
        np.testing.assert_allclose(a[name], b[name], atol=2e-3)
    step = np.abs(points[:, None] - pos[None])
    wrapped = np.linalg.norm(np.minimum(step, 50 - step), axis=2)
    np.testing.assert_allclose(a["distance"][:, 0], wrapped.min(1), rtol=1e-4)
    open_box = tracer_features(points, pos, w)
    np.testing.assert_allclose(open_box["distance"][:, 0], np.linalg.norm(step, axis=2).min(1), rtol=1e-4)
    with pytest.raises(ValueError):
        tracer_features(points, pos[:5], k=8)


def test_matching_removes_a_difference_that_comes_from_the_strata():
    rng = np.random.default_rng(2)
    n = 200_000
    strata = rng.integers(0, 5, n)
    group = rng.random(n) < 0.1 + 0.18 * strata          # group True sits in the high strata
    blocks = rng.integers(0, 40, n)
    same = matched_rates(rng.random(n) < 0.1 + 0.15 * strata, group, strata, blocks)
    assert same["raw_difference"] > 0.15
    assert abs(same["matched_difference"]) < 0.01 and same["covered"] == 1
    real = matched_rates(rng.random(n) < 0.1 + 0.1 * strata + 0.2 * group, group, strata, blocks)
    assert real["matched_difference"] == pytest.approx(0.2, abs=0.01)
    assert 0 < real["matched_difference_std"] < 0.01


def test_strata_with_one_group_are_left_out():
    strata = np.repeat([0, 1], 1000)
    group = np.concatenate([np.tile([False, True], 500), np.zeros(1000, bool)])
    r = matched_rates(np.ones(2000, bool), group, strata, np.tile(np.arange(10), 200))
    assert r["covered"] == 0.5 and r["matched_difference"] == 0


def test_thickness_agrees_with_the_thin_tag():
    rng = np.random.default_rng(3)
    labels = (rng.random((14, 14, 14)) < 0.7).astype(np.uint8)
    t = thickness(labels, 5)
    assert (t[labels == 0] == 0).all() and t.max() <= 6
    for cells in (1, 3, 5):
        np.testing.assert_array_equal((t > 0) & (t <= cells), thin_structure(labels, cells, classes=(1,)))
