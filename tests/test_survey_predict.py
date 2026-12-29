"""Prediction on a real survey's galaxies: geometry, weights, tiling, class counts (NumPy only)."""

import numpy as np
import pytest

from deepvoid.labels import IGNORE
from deepvoid.observe.sky_mask import SkyMask, unit_vectors
from deepvoid.survey_inputs import TracerIndex, View, crop_reference, observed_voxels, star_fraction
from deepvoid.survey_predict import (SAVED_SCORES, SurveyClasses, classify_tiles, mean_density, observed_tiles,
                                     survey_extent)

R_RANGE, CELL = (20.0, 60.0), 2.0


def _mask():
    """A patch around RA 185, Dec 25 with completeness from 0.5 to 1 and a few star holes."""
    v = np.zeros((720, 180), np.uint8)                    # 0.5 degree cells, Dec 0 to 90
    v[280:460, 10:110] = np.random.default_rng(0).integers(128, 256, (180, 100))
    stars = unit_vectors(np.linspace(150, 220, 20), np.linspace(10, 50, 20))
    return SkyMask(v, 0.0, 0.0, 0.5, star_centers=stars, star_radii=np.full(20, 1.5))


def _galaxies(mask, density=0.4, seed=1):
    """Uniform galaxies thinned by the completeness, as a survey would see them."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(-60, 60, (int(density * 120 ** 3), 3))
    r = np.linalg.norm(pos, axis=1)
    keep = (r > R_RANGE[0]) & (r <= R_RANGE[1]) & (rng.random(len(pos)) < mask.completeness(pos))
    return pos[keep]


def test_mean_density_corrects_for_completeness_and_star_holes():
    mask = _mask()
    pos = _galaxies(mask, density=0.8)
    density, volume = mean_density(pos, np.full(len(pos), 3.0), mask, R_RANGE)
    assert density == pytest.approx(3 * 0.8, rel=0.02)
    p = np.random.default_rng(2).uniform(-60, 60, (400_000, 3))
    view = View("m", np.eye(3), R_RANGE[1], r_min=R_RANGE[0])
    share = observed_voxels(p + 60, {"m": mask}, view, 120.0, observer=(60, 60, 60)).mean()
    assert volume == pytest.approx(share * 120 ** 3, rel=0.02)


def test_extent_holds_every_observed_voxel():
    mask = _mask()
    first, shape = survey_extent(mask, R_RANGE[1], CELL, every=2, pad=3.0)
    assert len(set(shape)) > 1 and (first <= 0).all()     # not a cube
    grid = np.stack(np.meshgrid(*[np.arange(-32, 33)] * 3, indexing="ij"), -1).reshape(-1, 3)
    view = View("m", np.eye(3), R_RANGE[1], r_min=R_RANGE[0])
    seen = grid[observed_voxels((grid + 32) * CELL, {"m": mask}, view, 65 * CELL, observer=(64, 64, 64))]
    assert len(seen) and (seen >= first).all() and (seen < first + np.array(shape)).all()
    with pytest.raises(ValueError):
        survey_extent(mask, R_RANGE[1], CELL, every=8, pad=2.0)


def test_input_of_uniform_galaxies_has_the_mean_density():
    mask = _mask()
    pos = _galaxies(mask, density=0.8)
    first, shape = survey_extent(mask, R_RANGE[1], CELL, every=2, pad=3.0)
    n, observer = max(shape), -first * CELL
    density, _ = mean_density(pos, np.ones(len(pos)), mask, R_RANGE)
    view = View("m", np.eye(3), R_RANGE[1], r_min=R_RANGE[0], thinned=True)
    raw, smooth, cover = crop_reference(TracerIndex(pos + observer, np.ones(len(pos)), n * CELL), (0, 0, 0), n, CELL,
                                        n * CELL, {"m": mask}, view, 1.5, "empty", 0, np.random.default_rng(0),
                                        {"m": star_fraction(mask)}, observer)
    assert smooth[cover].mean() / (density * CELL ** 3) == pytest.approx(1, abs=0.05)
    r = np.linalg.norm((np.argwhere(cover) + first) * CELL, axis=1)
    assert r.min() > R_RANGE[0] and r.max() <= R_RANGE[1]
    assert (raw[~cover] == 0).all()


def test_tiles_fill_a_box_that_is_not_a_cube():
    shape, tile, margin = (20, 50, 33), 16, 4
    truth = np.random.default_rng(3).integers(0, 4, shape).astype(np.uint8)
    truth[:, 30:, :] = IGNORE

    score = np.random.default_rng(5).integers(0, 256, (*shape, 3)).astype(np.uint8)
    score[truth == IGNORE] = 0

    def classify(origins):
        size = (len(origins),) + (tile,) * 3
        out = np.full(size, 9, np.uint8), np.full((*size, 3), 9, np.uint8)     # 9: must never be kept
        for filled, values in zip(out, (truth, score)):
            for c, o in zip(filled, origins):
                part = values[tuple(slice(a, a + tile) for a in o)]
                c[tuple(slice(0, s) for s in part.shape[:3])] = part
        return out

    tiles, shares = observed_tiles(shape, tile, margin, lambda i: truth[i[..., 0], i[..., 1], i[..., 2]] != IGNORE, 1)
    assert min(shares) > 0 and max(shares) == 1
    assert len(tiles) < len(observed_tiles(shape, tile, margin, lambda i: np.ones(i.shape[:-1], bool))[0])
    got, scores = classify_tiles(shape, tiles, classify, 3)
    np.testing.assert_array_equal(got, truth)
    np.testing.assert_array_equal(np.moveaxis(scores, 0, -1), score)


def test_survey_classes(tmp_path):
    rng = np.random.default_rng(4)
    classes = rng.integers(0, 4, (12, 9, 15)).astype(np.uint8)
    classes[rng.random(classes.shape) < 0.3] = IGNORE
    first = np.array([-5, -2, 1])
    SurveyClasses(classes, first, CELL, {"run": "x"}).save(tmp_path / "c.npz")
    s = SurveyClasses.load(tmp_path / "c.npz")
    assert s.info == {"run": "x"} and s.cell == CELL
    idx = np.argwhere(np.ones(classes.shape, bool))
    pos = (idx + first) * CELL
    np.testing.assert_array_equal(s.at(pos + 0.9), classes.ravel())        # still the nearest voxel
    assert s.at(np.array([[1e3, 0, 0]]))[0] == IGNORE
    edges, r = np.array([4.0, 10.5, 20.5]), np.linalg.norm(pos, axis=1)
    want = [[((r >= a) & (r < b) & (classes.ravel() == c)).sum() for c in range(4)] for a, b in zip(edges, edges[1:])]
    np.testing.assert_array_equal(s.counts_by_distance(edges), want)
    assert SurveyClasses.saved_scores(tmp_path / "c.npz") == ()            # as saved before the scores were kept
    kept = {name: rng.integers(0, 256, classes.shape).astype(np.uint8) for name in SAVED_SCORES}
    SurveyClasses(classes, first, CELL, {}, kept).save(tmp_path / "s.npz")
    assert SurveyClasses.saved_scores(tmp_path / "s.npz") == SAVED_SCORES == ("void", "wall", "filament")
    s, on = SurveyClasses.load(tmp_path / "s.npz", scores=["wall"]), classes.ravel() != IGNORE
    assert set(s.scores) == {"wall"}
    with pytest.raises(ValueError):
        s.score_by_distance("void", edges)
    score = kept["wall"]
    np.testing.assert_array_equal(s.scores["wall"], score)
    want = [score.ravel()[on & (r >= a) & (r < b)].sum() / 255 for a, b in zip(edges, edges[1:])]
    np.testing.assert_allclose(s.score_by_distance("wall", edges), want)
