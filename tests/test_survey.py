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


def _tracers(pos, vel, box=1000.0):
    return Tracers(pos=np.asarray(pos, float), box_size=box, mass=np.ones(len(pos)),
                   vel=np.asarray(vel, float), meta={"cosmology": PLANCK})


def test_radial_rsd_zero_and_tangential_velocity_leave_positions():
    from deepvoid.observe import to_redshift_space_radial
    pos = rng.uniform(10, 600, size=(200, 3))
    t = _tracers(pos, np.zeros_like(pos))
    np.testing.assert_allclose(to_redshift_space_radial(t).pos, pos, atol=1e-6)
    # velocity perpendicular to the line of sight: no shift
    rhat = pos / np.linalg.norm(pos, axis=1, keepdims=True)
    perp = np.cross(rhat, [0.0, 0.0, 1.0])
    perp *= 500 / np.linalg.norm(perp, axis=1, keepdims=True)
    out = to_redshift_space_radial(_tracers(pos, perp))
    np.testing.assert_allclose(out.pos, pos, atol=1e-6)
    assert out.meta["rsd"] == "radial"


def test_radial_rsd_matches_plane_parallel_shift_along_the_line_of_sight():
    from deepvoid.observe import to_redshift_space, to_redshift_space_radial
    # tracers on the z axis from the observer: radial = z axis, so both versions agree to first order
    r = np.array([20.0, 100.0, 300.0])
    pos = np.column_stack([np.zeros(3), np.zeros(3), r])
    vel = np.column_stack([np.zeros(3), np.zeros(3), [500.0, -800.0, 300.0]])
    radial = to_redshift_space_radial(_tracers(pos, vel)).pos[:, 2] - r
    # plane-parallel at each tracer's own cosmological redshift
    z = redshift_at_distance(r, PLANCK)
    expected = vel[:, 2] * (1 + z) / (100 * np.sqrt(PLANCK.omega_m * (1 + z) ** 3 + 1 - PLANCK.omega_m))
    np.testing.assert_allclose(radial, expected, rtol=0.01)
    # at z = 0 the snapshot version gives v / 100 exactly
    pp = to_redshift_space(_tracers(pos, vel), axis=2).pos[:, 2] - r
    np.testing.assert_allclose(pp, vel[:, 2] / 100)


def test_radial_rsd_direction_and_observer():
    from deepvoid.observe import to_redshift_space_radial
    obs = np.array([100.0, 200.0, 50.0])
    rel = np.array([[30.0, 40.0, 0.0]])           # r = 50, rhat = (0.6, 0.8, 0)
    t = _tracers(obs + rel, [[600.0, 800.0, 0.0]])  # v_los = +1000 km/s, moves away
    out = to_redshift_space_radial(t, observer=obs)
    shift = out.pos[0] - (obs + rel[0])
    np.testing.assert_allclose(shift / np.linalg.norm(shift), [0.6, 0.8, 0.0], atol=1e-9)
    assert np.linalg.norm(shift) == pytest.approx(10.0, rel=0.02)   # ~ v / 100 at z ~ 0.017


def test_volume_limited_in_redshift_space_cuts_on_observed_distance():
    s = CornerSurvey(box_size=1000.0, r_max=100.0)
    rhat = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    r = np.array([95.0, 105.0, 50.0])
    vel = np.outer([1000.0, -1000.0, 0.0], rhat)     # first moves out past r_max, second moves in
    t = _tracers(np.outer(r, rhat), vel)
    real = volume_limited(t, s, number_density=3 / 1000.0 ** 3)
    red = volume_limited(t, s, number_density=3 / 1000.0 ** 3, redshift_space=True)
    np.testing.assert_allclose(np.sort(s.distance(real.pos)), [50, 95])
    np.testing.assert_allclose(np.sort(s.distance(red.pos)), [50, 105 - 10.0], atol=0.5)
    assert red.meta["rsd"] == "radial" and red.meta["n_survey"] == 2
    spec = VolumeLimitedSpec(redshift_space=True)
    assert spec.as_dict()["redshift_space"] == "radial"


def test_radial_rsd_far_face_tracers_do_not_wrap_next_to_the_observer():
    from deepvoid.observe import to_redshift_space_radial
    box = 400.0
    # just across the plane x = 0 (octant frame x = 399), moving away from the observer along its nearest image
    pos = np.array([[399.0, 100.0, 100.0]])
    near = np.array([-1.0, 100.0, 100.0]); vel = 2000.0 * near[None] / np.linalg.norm(near)
    t = _tracers(pos, vel, box=box)
    s = CornerSurvey(box_size=box, r_max=332.6)
    naive = to_redshift_space_radial(t)            # octant image: r = 423, wraps through x = 400
    assert s.contains(naive.pos)[0]                # the artifact: lands inside the survey
    fixed = to_redshift_space_radial(t, octant_radius=0.5 * (332.6 + box))
    assert not s.contains(fixed.pos)[0]
    assert fixed.pos[0, 0] > 390                   # still just across the plane, x < 0 in the nearest image
    # tracers inside the octant radius are unchanged by the option
    inner = _tracers([[100.0, 50.0, 20.0]], [[300.0, -200.0, 100.0]], box=box)
    np.testing.assert_allclose(to_redshift_space_radial(inner, octant_radius=366.3).pos,
                               to_redshift_space_radial(inner).pos)


def test_radial_view_shift_and_corner_observer():
    from deepvoid.observe import radial_view, to_redshift_space_radial
    box, n = 100.0, 50
    pos = rng.uniform(0, box, size=(300, 3))
    vel = rng.normal(0, 300, size=(300, 3))
    t = _tracers(pos, vel, box=box)
    plain = radial_view(t)
    np.testing.assert_allclose(plain.pos, to_redshift_space_radial(t).pos)
    assert plain.meta["grid_shift_cells"] == [0, 0, 0]
    shifted = radial_view(t, (0, 25, 25), n=n)
    moved = _tracers((pos + np.array([0, 50.0, 50.0])) % box, vel, box=box)
    np.testing.assert_allclose(shifted.pos, to_redshift_space_radial(moved).pos)
    assert shifted.meta["grid_shift_cells"] == [0, 25, 25]
    with pytest.raises(ValueError, match="grid size"):
        radial_view(t, (0, 1, 0))
