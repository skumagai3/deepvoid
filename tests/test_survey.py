"""Tests for observe.survey (corner-observer mock surveys)."""

import numpy as np
import pytest
from scipy.integrate import quad

from deepvoid.observe import select_by_spacing
from deepvoid.observe.survey import (
    K_CORRECTION_CONSTANT, SDSS_LF, CornerSurvey, VolumeLimitedSpec, abundance_match,
    apparent_magnitude, comoving_distance, magnitude_at_density, redshift_at_distance,
    schechter_cumulative, top_ranked, volume_limited)
from deepvoid.sources import Cosmology, Tracers

PLANCK = Cosmology(omega_m=0.307115, h=0.6777)
rng = np.random.default_rng(3)


def test_comoving_distance_matches_quadrature_and_inverts():
    for z in (0.02, 0.114, 0.5):
        expected = 2997.92458 * quad(lambda x: 1 / np.sqrt(0.307115 * (1 + x) ** 3 + 0.692885), 0, z)[0]
        assert comoving_distance(z, PLANCK) == pytest.approx(expected, rel=1e-6)
    d = np.array([10.0, 332.6, 1000.0])
    np.testing.assert_allclose(comoving_distance(redshift_at_distance(d, PLANCK), PLANCK), d, rtol=1e-6)
    assert comoving_distance(0.114, PLANCK) == pytest.approx(332.6, abs=0.1)


def test_corner_survey_geometry():
    s = CornerSurvey(box_size=100.0, r_max=80.0, observer=(10.0, 0.0, 0.0))
    assert s.volume == pytest.approx(np.pi / 6 * 80 ** 3)
    assert s.area_deg2 == pytest.approx(5156.6, abs=0.1)
    pos = np.array([[10.0 + 3, 4, 0], [5.0, 0, 0], [10.0, 0, 50]])
    np.testing.assert_allclose(s.distance(pos), [5.0, 95.0, 50.0])     # (5 - 10) % 100 = 95
    np.testing.assert_array_equal(s.contains(pos), [True, False, True])
    ra, dec = s.sky(pos)
    np.testing.assert_allclose(ra[[0, 2]], [np.degrees(np.arctan2(4, 3)), 0.0])
    np.testing.assert_allclose(dec[[0, 2]], [0.0, 90.0])
    with pytest.raises(ValueError, match="repeated structure"):
        CornerSurvey(box_size=100.0, r_max=101.0)


def test_window_and_edge_distance():
    box, n = 100.0, 50
    s = CornerSurvey(box_size=box, r_max=60.0, r_min=5.0)
    w = s.window(n)
    # brute force over grid points
    c = np.arange(n) * box / n
    x, y, z = np.meshgrid(c, c, c, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    np.testing.assert_array_equal(w, (r >= 5) & (r <= 60))
    d = s.edge_distance(n)
    assert (d[~w] == 0).all()
    np.testing.assert_allclose(d[w], np.minimum.reduce([60 - r, r - 5, x, y, z])[w], atol=1e-4)
    # shifted grid: point i at (i + 0.5) cells
    w2 = s.window(n, shift=0.5)
    r2 = np.sqrt(sum((g + 1.0) ** 2 for g in (x, y, z)))
    np.testing.assert_array_equal(w2, (r2 >= 5) & (r2 <= 60))
    # cell-centered points: window volume close to the octant shell's
    assert w2.mean() == pytest.approx(s.volume / box ** 3, rel=0.03)


def test_schechter_cumulative_and_inverse():
    m = -20.0
    phi = lambda M: (0.4 * np.log(10) * SDSS_LF["phi_star"]
                     * 10 ** (0.4 * (SDSS_LF["m_star"] - M) * (1 + SDSS_LF["alpha"]))
                     * np.exp(-10 ** (0.4 * (SDSS_LF["m_star"] - M))))
    assert schechter_cumulative(m, **SDSS_LF) == pytest.approx(quad(phi, -30, m)[0], rel=1e-6)
    # alpha < -1 branch
    lf = {"alpha": -1.3, "phi_star": 1e-2, "m_star": -20.5}
    phi2 = lambda M: 0.4 * np.log(10) * 1e-2 * 10 ** (0.4 * (-20.5 - M) * (-0.3)) * np.exp(-10 ** (0.4 * (-20.5 - M)))
    assert schechter_cumulative(-19.0, **lf) == pytest.approx(quad(phi2, -30, -19.0)[0], rel=1e-6)
    assert magnitude_at_density(schechter_cumulative(-19.3, **SDSS_LF), **SDSS_LF)[0] == pytest.approx(-19.3, abs=1e-6)


def _box(n=20000, box=100.0):
    pos = rng.uniform(0, box, (n, 3))
    mass = rng.lognormal(25, 1.5, n)
    return Tracers(pos=pos, box_size=box, mass=mass)


def test_volume_limited_without_scatter_is_top_mass_cut_to_survey():
    t = _box()
    s = CornerSurvey(box_size=100.0, r_max=90.0)
    density = 5000 / 100.0 ** 3
    v = volume_limited(t, s, density)
    top = select_by_spacing(t, density ** (-1 / 3))
    expected = top.pos[s.contains(top.pos)]
    np.testing.assert_array_equal(np.sort(v.pos, axis=0), np.sort(expected, axis=0))
    assert v.meta["n_box"] == 5000 and v.meta["n_survey"] == len(v)
    assert v.meta["scatter"] == 0.0
    box, idx = top_ranked(t, density, return_index=True)
    np.testing.assert_array_equal(box.pos, t.pos[idx])
    np.testing.assert_array_equal(v.pos, box.pos[s.contains(box.pos)])


def test_abundance_match_keeps_lf_and_scatter_changes_selection():
    t = _box()
    m0 = abundance_match(t)
    # brightest goes to the most massive, and ranks are kept without scatter
    assert np.argmin(m0) == np.argmax(t.mass)
    assert (np.argsort(m0) == np.argsort(-t.mass, kind="stable")).all()
    m1 = abundance_match(t, scatter=0.5, seed=1)
    np.testing.assert_allclose(np.sort(m1), np.sort(m0))          # same magnitude set: LF kept
    assert not np.array_equal(m1, m0)
    np.testing.assert_array_equal(abundance_match(t, scatter=0.5, seed=1), m1)   # reproducible
    s = CornerSurvey(box_size=100.0, r_max=99.0)
    a = volume_limited(t, s, 2000 / 100.0 ** 3)
    b = volume_limited(t, s, 2000 / 100.0 ** 3, scatter=0.5, seed=1)
    assert b.meta["n_box"] == 2000
    common = len(set(map(tuple, a.pos)) & set(map(tuple, b.pos)))
    assert 0 < common < min(len(a), len(b))


def test_apparent_magnitude_constant_k():
    d = comoving_distance(0.1, PLANCK)
    m = apparent_magnitude(-20.0, d, PLANCK)
    assert m == pytest.approx(-20.0 + 5 * np.log10(d * 1.1) + 25 + K_CORRECTION_CONSTANT)
    assert K_CORRECTION_CONSTANT == pytest.approx(-0.1035, abs=1e-4)


def test_volume_limited_spec():
    spec = VolumeLimitedSpec()
    s = spec.survey(400.0, PLANCK)
    assert s.r_max == pytest.approx(332.6, abs=0.1) and s.r_min == 0.0
    assert spec.number_density ** (-1 / 3) == pytest.approx(5.46, abs=0.01)
    with pytest.raises(ValueError):
        VolumeLimitedSpec(scatter=-1)
    with pytest.raises(ValueError, match="repeated structure"):
        VolumeLimitedSpec(z_max=0.2).survey(400.0, PLANCK)


def test_normalizer_and_pretrained_inputs_accept_a_mean_density():
    from deepvoid.preprocess import FLOOR, Normalizer
    from deepvoid.pretrained import Pretrained
    x = rng.lognormal(0, 1, (8, 8, 8)).astype(np.float32)
    norm = Normalizer(mean=0.1, std=2.0)
    np.testing.assert_allclose(norm(x), (np.log10(x / x.mean() + FLOOR) - 0.1) / 2.0, rtol=1e-6)
    np.testing.assert_allclose(norm(x, mean=3.0), (np.log10(x / 3.0 + FLOOR) - 0.1) / 2.0, rtol=1e-6)
    with pytest.raises(ValueError):
        norm(x, mean=0.0)
    # a survey: tracers only in part of the box; with mean = inside mean, the inside
    # values are what the full box gives with the same mean density
    full = rng.lognormal(0, 1, (16, 16, 16)).astype(np.float32)
    mask = np.zeros(full.shape, bool); mask[:8] = True
    survey = np.where(mask, full, 0).astype(np.float32)
    info = {"cell_size": 1.0, "smoothing": None, "floor": FLOOR,
            "normalization": {"5": {"raw": {"mean": 0.0, "std": 1.0, "floor": FLOOR}}}}
    model = Pretrained(folder=None, info=info)
    inside_mean = survey.sum() / mask.sum()
    a = model.inputs(survey, 16.0, 5.0, mean=inside_mean)[..., 0]
    b = model.inputs(full, 16.0, 5.0, mean=inside_mean)[..., 0]
    np.testing.assert_allclose(a[mask], b[mask], rtol=1e-6)
    wrong = model.inputs(survey, 16.0, 5.0)[..., 0]           # box mean: inside looks denser
    assert (wrong[mask] > a[mask]).all()
    with pytest.raises(ValueError, match="stats='saved'"):
        model.inputs(survey, 16.0, 5.0, stats="refit", mean=1.0)
