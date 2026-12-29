"""Maps drawn from class scores (draws.py)."""

import numpy as np
import pytest

from deepvoid.draws import block_sums, draw_classes, energy_score, iou_distance, ranks, uniform_field


def test_field_is_uniform_with_the_asked_correlation():
    from scipy.special import ndtri
    u = uniform_field((64, 64, 64), 4.0, 1)
    assert u.dtype == np.float32 and u.min() >= 0 and u.max() <= 1
    for q in (0.1, 0.5, 0.9):
        assert (u < q).mean() == pytest.approx(q, abs=0.03)
    g = ndtri(np.clip(u, 1e-6, 1 - 1e-6))
    for axis in range(3):
        for r in (2, 4):
            assert (g * np.roll(g, r, axis)).mean() / (g * g).mean() == pytest.approx(np.exp(-(r / 4) ** 2), abs=0.05)
    white = uniform_field((32, 32, 32), 0, 2)
    assert abs(np.corrcoef(white.ravel(), np.roll(white, 1, 0).ravel())[0, 1]) < 0.02
    np.testing.assert_array_equal(u, uniform_field((64, 64, 64), 4.0, 1))
    with pytest.raises(ValueError):
        uniform_field((8, 8, 8), -1, 0)


def test_every_voxel_keeps_its_scores():
    rng = np.random.default_rng(0)
    s = rng.random((50, 4)).astype(np.float16)
    s /= s.sum(-1, keepdims=True)
    drawn = draw_classes(np.repeat(s[:, None], 20000, 1), rng.random((50, 20000)).astype(np.float32))
    share = np.stack([(drawn == c).mean(1) for c in range(4)], -1)
    np.testing.assert_allclose(share, s, atol=0.015)
    sure = np.eye(4)[[0, 1, 2, 3]]
    for u in (1e-6, 0.5, 1 - 1e-6):
        np.testing.assert_array_equal(draw_classes(sure, np.full(4, u, np.float32)), [0, 1, 2, 3])


def test_energy_score():
    a, b = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    assert iou_distance(a, a) == 0
    assert iou_distance(a, b) == pytest.approx(1 - (1 / 2 + 2 / 3) / 2)
    assert energy_score([b], a)["score"] == pytest.approx(iou_distance(a, b))
    got = energy_score([a, b], a)
    assert got["score"] == pytest.approx(iou_distance(a, b) / 2 - iou_distance(a, b) / 2)


def test_blocks_and_ranks():
    v = np.random.default_rng(0).integers(0, 2, (8, 8, 8))
    s = block_sums(v, 4)
    assert s.shape == (2, 2, 2) and s[1, 0, 1] == v[4:, :4, 4:].sum()
    with pytest.raises(ValueError):
        block_sums(v, 3)
    rng = np.random.default_rng(1)
    x = rng.integers(0, 5, (9, 40000))                     # many ties; the truth is one more draw
    r = ranks(x[0], x[1:], 2)
    np.testing.assert_allclose(np.bincount(r, minlength=9) / 40000, 1 / 9, atol=0.01)
