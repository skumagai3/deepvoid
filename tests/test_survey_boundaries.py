"""Survey scoring subsets: outer footprint, distances to each kind of boundary."""

import numpy as np

from deepvoid.observe.sky_mask import SkyMask, fill_enclosed_gaps
from deepvoid.survey_inputs import View, _grid_points, observed_voxels
from deepvoid.survey_run import EDGE_BANDS, boundary_distances, boundary_subsets


def _full_sky():
    # 181 latitude rows from -90: the pole itself (lat = 90, on the z axis) falls on the map.
    return np.full((360, 181), 255, np.uint8)


def test_fill_enclosed_gaps_fills_inner_gaps_only():
    v = np.zeros((360, 180), np.uint8)
    v[100:200, 100:150] = 200                   # footprint
    v[140:150, 120:125] = 0                     # gap inside it
    v[100:105, 100:150] = 0                     # notch open to the outside
    v[0:20, 60:70] = 200                        # second piece across the longitude seam ...
    v[340:360, 60:70] = 200
    v[358:360, 64:66] = 0                       # ... with a gap that crosses the seam
    v[0:2, 64:66] = 0
    f = fill_enclosed_gaps(SkyMask(v, 0.0, -90.0, 1.0))
    assert (f.values[140:150, 120:125] == 255).all()
    assert (f.values[100:105, 100:150] == 0).all()
    assert (f.values[358:360, 64:66] == 255).all() and (f.values[0:2, 64:66] == 255).all()
    covered = v > 0
    assert (f.values[covered] == v[covered]).all()
    assert (f.values[(v == 0) & (f.values > 0)] == 255).all()


def _observed(n, box, masks, view):
    pts = _grid_points((0, 0, 0), (n, n, n), box / n)
    return observed_voxels(pts, masks, view, box)


def test_boundary_distances_without_gaps():
    n, box = 32, 64.0
    cell = box / n
    mask = SkyMask(_full_sky(), 0.0, -90.0, 1.0)
    view = View(mask="m", rotation=np.eye(3), r_max=50.0)
    observed = _observed(n, box, {"m": mask}, view)
    region = np.zeros((n,) * 3, bool)
    region[4:28, 4:28, 4:28] = True
    d = boundary_distances(region, observed, fill_enclosed_gaps(mask), view, box, reach=100.0)
    idx = np.indices((n,) * 3).reshape(3, -1).T
    sel = region.ravel() & observed.ravel()
    r = np.linalg.norm(idx * cell, axis=1)
    face = np.minimum(idx + 1, n - idx).min(axis=1) * cell
    expect = np.minimum(50.0 - r, face)[sel]
    got = d["outer"].ravel()[sel]
    # EDT on grid points against analytic distances: within about a cell
    assert np.abs(got - expect).max() <= 1.5 * cell
    assert np.isinf(d["gap"].ravel()[sel]).all()
    nearest = d["nearest"].ravel()[sel]
    sphere_far = (50.0 - r)[sel] > face[sel] + 2 * cell
    face_far = face[sel] > (50.0 - r)[sel] + 2 * cell
    assert (nearest[sphere_far] == 1).all() and (nearest[face_far] == 0).all()
    assert not (nearest == 2).any()           # the whole sky is covered: no footprint edge


def test_boundary_distances_with_an_enclosed_gap():
    n, box = 32, 64.0
    v = _full_sky()
    v[40:50, 130:140] = 0                       # a gap at lon 40-50, lat 40-50
    mask = SkyMask(v, 0.0, -90.0, 1.0)
    view = View(mask="m", rotation=np.eye(3), r_max=1000.0)
    observed = _observed(n, box, {"m": mask}, view)
    assert not observed.all()
    region = np.ones((n,) * 3, bool)
    region[0] = region[:, 0] = region[:, :, 0] = False
    d = boundary_distances(region, observed, fill_enclosed_gaps(mask), view, box)
    gap_pts = region & ~observed
    assert (d["gap"][gap_pts] == 0).all()
    # The gap is not an outer boundary: outer distance only sees the box faces
    # (and the observer's own grid point, r = 0, which is never observed).
    idx = np.indices((n,) * 3)
    face = np.minimum(idx + 1, n - idx).min(axis=0) * (box / n)
    away = region & (np.linalg.norm(idx, axis=0) > 3)
    assert np.allclose(d["outer"][away], face[away], atol=1e-4)
    scored = region & observed
    sub = boundary_subsets(scored, d)
    last = EDGE_BANDS[-1]
    gap_keys = [k for k in sub if k.startswith("gap_")]
    near_gap = sub[f"gap_0-{EDGE_BANDS[1]}_outer>={last}"]
    assert near_gap.any() or not (scored & (d["outer"] >= last)).any()
    # Bands of each family partition their voxels.
    outer_total = sum(sub[k].sum() for k in sub if k.startswith("outer_edge_") and k.count("_") == 2)
    assert outer_total == scored.sum()
    assert sum(sub[k].sum() for k in gap_keys) == (scored & (d["outer"] >= last)).sum()
    for k in sub:
        if k.startswith("outer_edge_") and k.count("_") == 2:
            parts = sum(sub[f"{k}_{kind}"].sum() for kind in ("sphere", "box_face", "footprint_edge"))
            assert parts == sub[k].sum()
