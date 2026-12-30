"""Tools for looking inside a model (interpret.py; NumPy parts only), local thickness (thin.py)."""

import numpy as np
import pytest

from deepvoid.interpret import (arrangement, channel_correlation, corrected_cka, crop_plan, distance_to_class,
                                linear_cka, matched_rates, point_tidal_eigenvalues, ridge_readout, swap_effects, tracer_features, tracer_field)
from deepvoid.labels import tweb_eigenvalues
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


def test_distance_to_a_class_wraps_and_is_capped():
    labels = np.zeros((12, 12, 12), np.uint8)
    labels[0, 0, 0] = 2
    d = distance_to_class(labels, (2, 3), cap=4)
    assert d[0, 0, 0] == 0 and d[11, 0, 0] == 1 and d[2, 11, 0] == pytest.approx(5 ** 0.5)
    assert d[6, 6, 6] == 4


def test_tweb_at_a_few_voxels_matches_the_whole_grid():
    rng = np.random.default_rng(4)
    field = rng.lognormal(size=(16, 16, 16))
    at = rng.integers(0, 16, (50, 3))
    np.testing.assert_allclose(tweb_eigenvalues(field, 1.5, at=at), tweb_eigenvalues(field, 1.5)[tuple(at.T)], atol=1e-5)


def test_tweb_mean_sets_the_density_that_counts_as_zero():
    field = np.random.default_rng(5).random((16, 16, 16)) + 0.5
    np.testing.assert_allclose(tweb_eigenvalues(field, 1.0, mean=field.mean()), tweb_eigenvalues(field, 1.0), atol=1e-6)
    np.testing.assert_allclose(tweb_eigenvalues(field, 1.0, mean=2 * field.mean()), tweb_eigenvalues(field, 1.0) / 2, atol=1e-6)


def test_tweb_of_a_ball_in_a_padded_box():
    # inside a uniform ball of contrast delta in empty surroundings, every eigenvalue is delta / 3
    # (a little smoothing, since the ball's sharp edge on the grid isn't round)
    n, delta = 64, 3.0
    x = np.indices((n, n, n)) - n // 2
    ball = 1 + delta * ((x ** 2).sum(0) <= 8 ** 2)
    eig = tweb_eigenvalues(ball, 1.0, at=np.array([[n // 2] * 3]), mean=1.0)[0]
    np.testing.assert_allclose(eig, (delta - (ball.mean() - 1)) / 3, atol=1e-3)


def test_swap_effects_of_a_known_function():
    from itertools import product
    # 2a + b + 3ab, c does nothing
    value = {k: 2 * k[0] + k[1] + 3 * k[0] * k[1] for k in product((0, 1), repeat=3)}
    e = swap_effects(value)
    np.testing.assert_allclose(e["alone"], [2, 1, 0])
    np.testing.assert_allclose(e["last"], [5, 4, 0])
    np.testing.assert_allclose(e["share"], [3.5, 2.5, 0], atol=1e-12)
    assert e["pair"][0, 1] == e["pair"][1, 0] == 3 and e["pair"][0, 2] == 0
    with pytest.raises(ValueError):
        swap_effects({(0, 0): 0, (1, 1): 1})


def test_crops_cover_the_region_once_with_enough_context():
    slab = np.zeros((40, 40, 40), bool)
    slab[25:32] = True
    for mask, periodic in ((slab, True), (np.random.default_rng(5).random((40,) * 3) < 0.01, False)):
        seen = np.zeros(mask.shape, int)
        plan = crop_plan(mask, (7, 16, 16), margin=6, multiple=4, periodic=periodic)
        for p in plan:
            assert all(len(i) % 4 == 0 and len(np.unique(i)) == len(i) for i in p["index"])
            box = np.arange(40 ** 3).reshape(mask.shape)
            np.testing.assert_array_equal(box[np.ix_(*p["index"])][p["inside"]], box[p["piece"]])
            for i, s in zip(p["index"], p["inside"]):
                assert s.start >= 6 or (not periodic and i[0] == 0)
                assert len(i) - s.stop >= 6 or (not periodic and i[-1] == 39)
            seen[p["piece"]] += 1
        assert (seen[mask] == 1).all()


def test_similarity_measures():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(150, 8))
    np.testing.assert_allclose(channel_correlation(x, 2 * x + 1), 1)
    assert np.isnan(channel_correlation(x, np.zeros_like(x))).all()
    # two unrelated random maps of one input look alike to CKA, less so once the input is removed
    inputs = rng.normal(size=(150, 30)) * np.linspace(3, 0.1, 30)
    a, b = (np.maximum(inputs @ rng.normal(size=(30, 200)), 0) for _ in range(2))
    assert corrected_cka(a, b, inputs, inputs) < linear_cka(a, b) - 0.1
    assert corrected_cka(a, a, inputs, inputs) == pytest.approx(1)


def test_readout_recovers_a_linear_target_elsewhere():
    rng = np.random.default_rng(7)
    x, z = rng.normal(size=(400, 5)), rng.normal(size=(100, 5))
    w = rng.normal(size=(5, 2))
    out = ridge_readout(x, x @ w + 3, z, np.repeat(np.arange(8), 50))
    np.testing.assert_allclose(out, z @ w + 3, atol=0.05)
    assert ridge_readout(x, x @ w[:, 0], z, np.repeat(np.arange(8), 50)).shape == (100,)


def test_arrangements_have_their_shape():
    rng = np.random.default_rng(8)
    for kind, flat in (("line", 2), ("disk", 1), ("ball", 0)):
        p = arrangement(kind, 4000, 5.0, rng, scatter=0.0)
        size = np.linalg.eigvalsh(np.cov(p.T))
        assert (size < 1e-9).sum() == flat and np.linalg.norm(p, axis=1).max() <= 5 + 1e-9


def test_few_tracers_gridded_like_the_rest():
    from scipy import ndimage

    from deepvoid.grid import cic
    from deepvoid.sources import Tracers
    rng = np.random.default_rng(9)
    pos, w = rng.uniform(14, 18, (5, 3)), rng.uniform(1, 2, 5)
    grid = cic(Tracers(pos, 32.0, mass=w), 32).data
    np.testing.assert_allclose(tracer_field(pos, w, 32), grid, atol=1e-6)
    np.testing.assert_allclose(tracer_field(pos, w, 32, 1.5),
                               ndimage.gaussian_filter(grid, 1.5, mode="constant", truncate=4.0), atol=1e-6)


def test_tidal_eigenvalues_of_points_match_the_grid():
    # tracers near the middle of a large box, on grid points, against the Fourier-space T-web of the same tracers
    rng = np.random.default_rng(6)
    n, sigma = 96, 2.5
    at = rng.integers(40, 57, (12, 3))
    weight = rng.uniform(50, 200, 12)
    grid = np.zeros((n, n, n))
    np.add.at(grid, tuple(at.T), weight)
    here = np.array([[48, 48, 48]])
    # beyond the tracers the grid is empty, so its zero is delta = -1 everywhere: a uniform field, which the k = 0 mode drops
    ref = tweb_eigenvalues(grid, sigma, at=here, mean=1.0)[0] + (grid.mean() - 1) / 3
    np.testing.assert_allclose(point_tidal_eigenvalues(at - here, weight, sigma), ref, atol=0.02)
    # one tracer exactly at the point: a third of its peak density along every axis
    one = point_tidal_eigenvalues(np.zeros((1, 3)), np.ones(1), sigma)
    np.testing.assert_allclose(one, (2 * np.pi * sigma ** 2) ** -1.5 / 3 - 1 / 3, rtol=1e-6)


def test_tracer_field_many_tracers_equal_the_sum_of_a_few():
    r = np.random.default_rng(3)
    points, weights = r.uniform(-1.5, 24.5, (240, 3)), r.lognormal(size=240)
    together = tracer_field(points, weights, 24, 1.7)
    few = sum(tracer_field(points[i:i + 60], weights[i:i + 60], 24, 1.7).astype(float) for i in range(0, 240, 60))
    np.testing.assert_allclose(together, few, rtol=1e-5, atol=1e-8)
