"""The wedge split for radial views (split.py, the sampler and scoring around it)."""

import math

import numpy as np
import pytest

from deepvoid.geometry import distance_stats
from deepvoid.split import Region, Wedge, load_split, make_split, split_to_dict, wedge_split


@pytest.mark.parametrize("layout", ["middle", "edges"])
def test_wedge_fractions_angles_and_mirror(layout):
    n = 128
    w = wedge_split(n, (0.7, 0.15, 0.15), buffer=0, layout=layout)
    if layout == "edges":
        assert (w["val"].phi_min, w["test"].phi_max) == (0.0, 90.0)
        assert w["val"].phi_max == pytest.approx(math.degrees(math.atan(0.3)))
        assert w["test"].phi_min == pytest.approx(90 - math.degrees(math.atan(0.3)))
    else:
        assert w["val"].phi_max == 45.0 == w["test"].phi_min and w["train"].outside
        assert w["val"].phi_min == pytest.approx(math.degrees(math.atan(0.7)))
        assert w["test"].phi_max == pytest.approx(90 - math.degrees(math.atan(0.7)))
    share = {k: v.mask2d().mean() for k, v in w.items()}
    assert share["train"] == pytest.approx(0.70, abs=0.01)
    assert share["val"] == pytest.approx(0.15, abs=0.01)
    assert share["test"] == pytest.approx(0.15, abs=0.01)
    assert sum(v.mask2d().astype(int) for v in w.values()).max() == 1      # no overlap
    w = wedge_split(n, layout=layout)
    np.testing.assert_array_equal(w["val"].mask2d(), w["test"].mask2d().T)  # mirror images across x = y
    # without gaps, validation and test share the diagonal x = y by alternating; elsewhere mirrored
    w = wedge_split(n, layout=layout, buffer=0)
    v, t = w["val"].mask2d(), w["test"].mask2d()
    off = ~np.eye(n, dtype=bool)
    np.testing.assert_array_equal(v[off], t.T[off])
    if layout == "middle":
        d = np.arange(1, n)                           # the diagonal without the observer's z axis
        assert v[d, d].sum() + t[d, d].sum() == n - 1 and abs(int(v[d, d].sum()) - int(t[d, d].sum())) <= 1


def test_middle_wedges_stay_off_the_box_faces():
    """The reason for the middle layout: far fewer validation voxels near a box face."""
    n, near = 256, 25                       # 25 cells of a 256 grid ~ 10 h^-1 Mpc in TNG300
    d = np.minimum(np.arange(n), n - np.arange(n))
    dxy = np.minimum(d[:, None], d[None, :])

    def near_share(w):
        return (dxy[w.mask2d(n)] < near).mean()
    assert near_share(wedge_split(n, layout="middle")["val"]) < 0.5 * near_share(
        wedge_split(n, layout="edges")["val"])


def test_without_gaps_the_wedges_cover_the_box():
    w = wedge_split(64, buffer=0)
    total = sum(v.mask2d().astype(int) for v in w.values())
    assert total.max() == 1 and (total == 0).sum() == 1            # only the z axis through the observer


@pytest.mark.parametrize("layout", ["middle", "edges"])
def test_wedge_gaps_hold_across_the_periodic_box(layout):
    """Every two parts are at least ``buffer`` cells apart, also across the box faces."""
    from scipy.spatial import cKDTree
    n, buffer = 96, 8
    w = wedge_split(n, buffer=buffer, layout=layout)
    pts = {k: np.argwhere(v.mask2d()).astype(float) for k, v in w.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        d, _ = cKDTree(pts[b], boxsize=n).query(pts[a])
        assert d.min() >= buffer, (a, b, d.min())


def test_wedge_mask_scales_and_rolls():
    w = wedge_split(64, buffer=4)["val"]
    m, fine = w.mask(64), w.mask(128)
    np.testing.assert_array_equal(fine[::2, ::2, ::2], m)
    assert m.shape == (64, 64, 64) and (m == m[:, :, :1]).all()       # spans all z
    np.testing.assert_array_equal(w.mask(64, (0, 16, 16)), np.roll(m, (16, 16), axis=(1, 2)))


@pytest.mark.parametrize("shift", [(0, 0, 0), (0, 48, 48)])
@pytest.mark.parametrize("part", ["val", "train"])
def test_wedge_crop_origins_are_exactly_the_crops_inside(shift, part):
    n, crop = 96, 10
    w = wedge_split(n, buffer=2)[part]
    m2 = np.roll(w.mask2d(), shift[:2], axis=(0, 1))
    table = {tuple(o) for o in w.crop_origin_table(crop, n, shift)}
    brute = {(i, j) for i in range(n - crop + 1) for j in range(n - crop + 1)
             if m2[i:i + crop, j:j + crop].all()}
    assert table == brute and table
    with pytest.raises(ValueError, match="no 80-cell crop"):
        w.crop_origin_table(80, n)


def test_split_json_round_trip_and_slab_compatibility():
    for layout in ("middle", "edges", None):
        w = make_split(64, {"method": "wedges", "layout": layout, "fractions": [0.7, 0.15, 0.15],
                            "buffer": 4, "axis": 0, "train_fraction": 1.0})
        back = load_split(split_to_dict(w))
        assert back == w and all(isinstance(r, Wedge) for r in back.values())
        assert w["train"].outside is (layout != "edges")            # None: the default, middle
    # a split.json written before ``outside`` existed (the first wedge run) still loads
    old = {k: {f: v for f, v in r.items() if f != "outside"}
           for k, r in split_to_dict(wedge_split(64, layout="edges")).items()}
    assert load_split(old) == wedge_split(64, layout="edges")
    s = make_split(64, {"method": "slabs", "layout": None, "fractions": [0.7, 0.15, 0.15],
                        "buffer": 4, "axis": 0, "train_fraction": 1.0})
    raw = split_to_dict(s)
    assert "kind" not in raw["train"]                                  # old split.json format
    assert load_split(raw) == s and isinstance(load_split(raw)["val"], Region)


def test_distance_stats_with_a_mask_matches_slices():
    n, box = 16, 32.0
    slab = (slice(0, 6), slice(None), slice(None))
    mask = np.zeros((n, n, n), bool)
    mask[0:6] = True
    a, b = distance_stats(n, box, slab), distance_stats(n, box, mask=mask, chunk=5)
    assert a["r_mean"] == pytest.approx(b["r_mean"]) and a["r_std"] == pytest.approx(b["r_std"])


def test_config_checks_for_wedges():
    from deepvoid.config import load_config
    base = {"name": "a", "data": {"inputs": ["x"], "labels": "y",
                                  "line_of_sight": {"observer": [0, 0, 0]},
                                  "split": {"method": "wedges"}}}
    assert load_config(base)["data"]["split"]["method"] == "wedges"
    assert load_config(base)["data"]["split"]["layout"] == "middle"
    half = {**base, "data": {**base["data"], "split": {"method": "wedges", "train_part": "z_layers"}}}
    assert load_config(half)["data"]["split"]["z_layer"] == 128
    plain = load_config({"name": "a", "data": {"inputs": ["x"], "labels": "y"}})
    assert plain["data"]["split"]["method"] == "slabs"
    for change, msg in [({"split": {"method": "cones"}}, "'slabs', 'wedges' or"),
                        ({"line_of_sight": None}, "needs data.line_of_sight"),
                        ({"line_of_sight": {"observer": [10, 0, 0]}}, "corner"),
                        ({"split": {"method": "wedges", "train_fraction": 0.5}}, "slabs only"),
                        ({"split": {"method": "wedges", "layout": "edges", "train_part": "one_side"}},
                         "needs layout 'middle'"),
                        ({"split": {"method": "wedges", "train_part": "z_layers", "z_layer": 32}},
                         "at least training.crop"),
                        ({"split": {"method": "wedges", "layout": "diagonal"}}, "'middle' or 'edges'"),
                        ({"split": {"method": "slabs", "layout": "middle"}}, "wedges only")]:
        cfg = {**base, "data": {**base["data"], **change}}
        with pytest.raises(ValueError, match=msg):
            load_config(cfg)


def test_sampler_crops_stay_inside_the_wedge_in_each_view():
    """Labels mark the wedge (1 inside); every crop of every input is all 1, also for a
    shifted view whose labels and wedge are rolled."""
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    n, crop, shift = 48, 8, (0, 24, 24)
    w = wedge_split(n, buffer=2)["train"]          # middle layout: two parts, 0-33 and 57-90 degrees
    inside = w.mask(n).astype(np.uint8)
    rolled = np.roll(inside, shift, axis=(0, 1, 2))
    x = np.zeros((n, n, n, 1), np.float32)
    s = CropSampler([x, x], [inside, rolled], w, crop=crop, batch_size=8, steps_per_epoch=20,
                    rotate=True, seed=0, shifts=[(0, 0, 0), shift])
    for i in range(len(s)):
        _, y = s[i]
        assert (np.asarray(y) == 1).all()


@pytest.mark.parametrize("part", ["one_side", "z_layers"])
def test_wedge_train_parts_keep_half_and_leave_validation_and_test(part):
    n = 256
    full = wedge_split(n, (0.66, 0.17, 0.17), buffer=0)
    half = make_split(n, {"method": "wedges", "layout": "middle", "fractions": [0.66, 0.17, 0.17],
                          "buffer": 0, "train_part": part, "z_layer": 64})
    assert half["val"] == full["val"] and half["test"] == full["test"]
    m_full, m_half = full["train"].mask(), half["train"].mask()
    assert not (m_half & ~m_full).any()                      # a subset of the full training part
    assert abs(m_half.sum() / m_full.sum() - 0.5) < 0.01
    phi = np.degrees(np.arctan2(*np.meshgrid(np.arange(n), np.arange(n), indexing="ij")[::-1]))
    if part == "one_side":                                   # the side next to validation only
        assert phi[half["train"].mask2d()].max() <= full["val"].phi_min + 1e-6
    else:                                                    # both sides, alternate z layers
        assert (half["train"].mask2d() == full["train"].mask2d()).all()
        assert m_half[..., :64].any() and not m_half[..., 64:128].any() and m_half[..., 128:192].any()
    assert load_split(split_to_dict(half)) == half


def test_wedge_z_origins_are_exactly_the_crops_inside_the_layers():
    w = wedge_split(64, buffer=0, train_part="z_layers", z_layer=16)["train"]
    for shift in (0, 8, 32):
        keep = w.z_keep(64, shift)
        brute = [z for z in range(64 - 8 + 1) if keep[z:z + 8].all()]
        assert w.z_origins(8, 64, shift).tolist() == brute
    assert w.z_origins(8, 128).tolist()[:2] == [0, 1]       # scales to a finer grid (layers of 32)
    assert wedge_split(64, buffer=0)["train"].z_origins(8).tolist() == list(range(57))
    with pytest.raises(ValueError, match="z layer"):
        w.z_origins(20, 64)


def test_wedge_train_part_checks():
    with pytest.raises(ValueError, match="layout 'middle'"):
        wedge_split(64, layout="edges", train_part="one_side")
    with pytest.raises(ValueError, match="train_part must be"):
        wedge_split(64, train_part="half")


def test_sampler_crops_stay_inside_the_z_layers_in_each_view():
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    n, crop, shift = 48, 8, (0, 24, 12)
    w = wedge_split(n, buffer=2, train_part="z_layers", z_layer=12)["train"]
    inside = w.mask(n).astype(np.uint8)
    rolled = w.mask(n, shift).astype(np.uint8)
    assert (rolled == np.roll(inside, shift, axis=(0, 1, 2))).all()
    x = np.zeros((n, n, n, 1), np.float32)
    s = CropSampler([x, x], [inside, rolled], w, crop=crop, batch_size=8, steps_per_epoch=20,
                    rotate=True, seed=0, shifts=[(0, 0, 0), shift])
    for i in range(len(s)):
        _, y = s[i]
        assert (np.asarray(y) == 1).all()
