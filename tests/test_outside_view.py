"""An observer outside the box: observe.outside_view and the geometry helpers it needs."""

import numpy as np
import pytest

from deepvoid.geometry import (face_distance_masks, line_of_sight_channels, observer_outside,
                               relative_positions)
from deepvoid.observe import diagonal_observer, outside_view, to_redshift_space_radial
from deepvoid.sources import Cosmology, Tracers

COSMO = Cosmology(omega_m=0.3089, h=0.6774)
BOX = 200.0


def _tracers(pos, vel):
    pos, vel = np.atleast_2d(np.asarray(pos, float)), np.atleast_2d(np.asarray(vel, float))
    return Tracers(pos=pos, box_size=BOX, mass=np.arange(1.0, len(pos) + 1), vel=vel,
                   meta={"cosmology": COSMO, "redshift": 0.0})


def test_no_velocities_leave_the_box_unchanged():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, BOX, (2000, 3))
    out = outside_view(_tracers(pos, np.zeros_like(pos)), diagonal_observer(150.0))
    assert len(out.pos) == len(pos) and out.meta["tracers_in"] == out.meta["tracers_out"] == 0
    order = np.lexsort(out.pos.T)
    np.testing.assert_allclose(out.pos[order], pos[np.lexsort(pos.T)], atol=1e-6)
    assert out.meta["max_shift"] < 1e-6
    assert out.meta["rsd"] == "radial" and out.meta["observer"] == list(diagonal_observer(150.0))
    np.testing.assert_allclose(np.linalg.norm(diagonal_observer(150.0)), 150.0)


def test_matches_the_corner_observer_of_a_bigger_box():
    """The same tracers placed in a box big enough to hold the observer at its corner."""
    rng = np.random.default_rng(1)
    pos = rng.uniform(50, 150, (3000, 3))                 # away from the faces: nothing crosses one
    vel = rng.normal(0, 400, (3000, 3))
    obs = np.array(diagonal_observer(300.0))
    out = outside_view(_tracers(pos, vel), obs)
    big = Tracers(pos=pos - obs, box_size=1000.0, mass=np.arange(1.0, 3001), vel=vel,
                  meta={"cosmology": COSMO, "redshift": 0.0})
    ref = to_redshift_space_radial(big, (0.0, 0.0, 0.0))
    assert len(out.pos) == 3000
    by_mass = np.argsort(out.mass)
    np.testing.assert_allclose(out.pos[by_mass] - obs, ref.pos, atol=1e-6)
    assert 0 < out.meta["max_shift"] < 40


def test_tracers_cross_the_faces_both_ways():
    """One tracer next to the face x = BOX, moving along +x (away from the observer, which is at x < 0).

    Its own copy leaves through the face x = BOX; its copy in the neighboring box, just
    beyond the face x = 0, comes in. The other faces are far from it.
    """
    out = outside_view(_tracers([[BOX - 0.5, 100.0, 100.0]], [[1000.0, 0.0, 0.0]]),
                       diagonal_observer(150.0))
    assert out.meta["tracers_in"] == 1 and out.meta["tracers_out"] == 1
    assert len(out.pos) == 1
    assert 0 < out.pos[0, 0] < 10 and np.all((out.pos >= 0) & (out.pos < BOX))


def test_refusals():
    t = _tracers([[10.0, 10.0, 10.0]], [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="inside the box"):
        outside_view(t, (0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="margin"):
        outside_view(_tracers([[100.0, 100.0, 100.0]], [[9000.0, 9000.0, 9000.0]]),
                     diagonal_observer(150.0), margin=40.0)
    with pytest.raises(ValueError, match="margin must"):
        outside_view(t, diagonal_observer(150.0), margin=150.0)


def test_geometry_for_an_outside_observer():
    n = 16
    obs = diagonal_observer(150.0)
    assert observer_outside(obs, BOX) and not observer_outside((0, 0, 0), BOX)
    assert observer_outside((BOX, 0, 0), BOX)
    x, y, z = relative_positions(np.arange(n), np.arange(n), np.arange(n), n, BOX, obs)
    np.testing.assert_allclose(x, np.arange(n) * BOX / n - obs[0])   # no wrap
    g = line_of_sight_channels(np.arange(n), np.arange(n), np.arange(n), n, BOX, 0.0, 1.0, obs)
    i = np.arange(n) * BOX / n
    rel = np.stack(np.meshgrid(i, i, i, indexing="ij"), -1) - np.asarray(obs)
    r = np.linalg.norm(rel, axis=-1)
    np.testing.assert_allclose(g[..., :3], rel / r[..., None], atol=1e-6)
    np.testing.assert_allclose(g[..., 3], r, rtol=1e-6)
    assert r.min() == pytest.approx(150.0)
    for k, m in face_distance_masks(n, BOX, (0, 30, 60), obs).items():   # the box faces
        np.testing.assert_array_equal(m, face_distance_masks(n, BOX, (0, 30, 60))[k])
    # an observer inside the box still wraps
    xw, _, _ = relative_positions(np.array([0]), 0, 0, n, BOX, (10.0, 0.0, 0.0))
    assert xw[0] == pytest.approx(BOX - 10.0)


def test_training_refuses_an_outside_observer():
    from deepvoid.config import load_config
    with pytest.raises(ValueError, match="scoring only"):
        load_config({"name": "t", "data": {"inputs": ["r3"], "labels": "m",
                                           "line_of_sight": {"observer": list(diagonal_observer(150.0))}}})


def test_sampler_refuses_an_outside_observer():
    pytest.importorskip("tensorflow")
    from deepvoid.geometry import distance_stats
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    n, crop = 24, 8
    obs = diagonal_observer(150.0)
    los = {"n": n, "box_size": BOX, "observer": obs, **distance_stats(n, BOX, observer=obs)}
    x = np.ones((n, n, n), np.float32)
    y = np.zeros((n, n, n), np.int32)
    with pytest.raises(ValueError, match="scoring only"):
        CropSampler([x], [y], Region("train", 0, 0, n), crop=crop, batch_size=2, rotate=False,
                    steps_per_epoch=1, line_of_sight=los)
