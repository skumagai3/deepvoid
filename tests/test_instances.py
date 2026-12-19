"""Instance targets and grouping (instances.py): NumPy only."""

import numpy as np
import pytest

from deepvoid.instances import (center_heatmap, core_labels, find_centers, group_instances,
                                instance_targets, merge_centers, offset_error, target_stack,
                                vote_field)

N = 32


def ball(center, radius, n=N):
    """Voxels within ``radius`` cells of ``center`` (periodic)."""
    g = np.indices((n, n, n)).astype(float)
    d2 = 0.0
    for a in range(3):
        d = np.abs(g[a] - center[a])
        d = np.minimum(d, n - d)
        d2 = d2 + d ** 2
    return d2 <= radius ** 2


def test_centers_and_offsets_of_two_balls():
    void = ball((8, 8, 8), 4) | ball((22, 20, 16), 5)
    t = instance_targets(void, cell=1.0, min_radius=1.0, sigma=1.5)
    assert len(t["centers"]) == 2
    assert {tuple(c) for c in t["centers"]} == {(8, 8, 8), (22, 20, 16)}
    assert np.isclose(t["heatmap"][8, 8, 8], 1.0) and np.isclose(t["heatmap"][22, 20, 16], 1.0)
    # every masked voxel plus its offset lands on its own center
    idx = np.argwhere(t["mask"])
    landed = (idx + np.rint(t["offsets"][t["mask"]]).astype(int)) % N
    own = t["centers"][t["labels"][t["mask"]] - 1]
    assert np.array_equal(landed, own)
    assert not t["offsets"][~t["mask"]].any()


def test_offsets_cross_the_periodic_boundary():
    void = ball((0, 0, 16), 5)              # cut by two faces
    t = instance_targets(void, cell=0.5, min_radius=0.5, sigma=1.0)
    assert len(t["centers"]) == 1 and tuple(t["centers"][0]) == (0, 0, 16)
    # minimum-image vectors: no longer than the radius, in units of cell
    length = np.linalg.norm(t["offsets"][t["mask"]], axis=-1)
    assert length.max() <= 5 * 0.5 + 1e-6
    assert t["offsets"][31, 0, 16, 0] == pytest.approx(0.5)    # one cell, across the face


def test_small_cores_get_no_target():
    void = ball((8, 8, 8), 5) | ball((24, 24, 24), 1)
    labels, r_eff = core_labels(void, 1.0, min_radius=3.0)
    assert labels.max() == 1 and len(r_eff) == 1
    t = instance_targets(void, 1.0, min_radius=3.0, sigma=1.0)
    assert t["mask"].sum() == ball((8, 8, 8), 5).sum()
    assert void[24, 24, 24] and not t["mask"][24, 24, 24]


def test_deepest_voxel_is_inside_a_curved_core():
    g = np.indices((N, N, N))
    r = np.hypot(g[0] - 16, g[1] - 16)
    void = (np.abs(r - 9) <= 2.5) & (np.abs(g[2] - 16) <= 2) & (g[1] >= 16)   # half ring
    t = instance_targets(void, 1.0, min_radius=1.0, sigma=1.0)
    assert len(t["centers"]) == 1
    assert void[tuple(t["centers"][0])]           # the centroid of a half ring is not


def test_target_stack_channels():
    t = instance_targets(ball((10, 10, 10), 4), 1.0, 1.0, 1.0)
    s = target_stack(t)
    assert s.shape == (N, N, N, 5) and s.dtype == np.float16
    assert np.array_equal(s[..., 4] > 0, t["mask"])
    assert np.allclose(s[..., 1:4], t["offsets"], atol=1e-2)


def _turn(t, perm, flips):
    """A cube symmetry applied to a target stack the way pipeline._symmetry and
    _turn_vectors apply it: axes permuted then flipped, vector components the same."""
    s = np.transpose(t, (*perm, 3))
    s = np.flip(s, [a for a in range(3) if flips[a]])
    vec = s[..., 1:4][..., list(perm)] * np.where(np.asarray(flips) > 0, -1, 1)
    return np.concatenate([s[..., :1], vec, s[..., 4:]], axis=-1)


@pytest.mark.parametrize("perm,flips", [((0, 1, 2), (1, 0, 0)), ((2, 0, 1), (0, 1, 1)),
                                        ((1, 0, 2), (1, 1, 0))])
def test_turned_targets_are_targets_of_the_turned_mask(perm, flips):
    # an ellipsoid off the box's symmetry axes, so its deepest voxel is unique
    g = np.indices((N, N, N)).astype(float)
    void = ((g[0] - 11) / 6) ** 2 + ((g[1] - 14) / 4) ** 2 + ((g[2] - 9) / 3) ** 2 <= 1
    stack = target_stack(instance_targets(void, 1.0, 1.0, 1.5), np.float32)
    turned_void = np.flip(np.transpose(void, perm), [a for a in range(3) if flips[a]])
    expect = target_stack(instance_targets(turned_void, 1.0, 1.0, 1.5), np.float32)
    assert np.allclose(_turn(stack, perm, flips), expect, atol=1e-5)


def perfect_prediction(void):
    t = instance_targets(void, 1.0, 1.0, 1.5)
    return t, t["offsets"], t["heatmap"]


@pytest.mark.parametrize("source", ["heatmap", "votes"])
def test_grouping_splits_joined_cores(source):
    a, b = ball((10, 16, 16), 5), ball((21, 16, 16), 5)
    truth = a | b                                   # two cores that touch
    t = instance_targets(a, 1.0, 1.0, 1.5)
    t2 = instance_targets(b, 1.0, 1.0, 1.5)
    offsets = t["offsets"] + t2["offsets"]
    heat = np.maximum(t["heatmap"], t2["heatmap"])
    labels, info = group_instances(truth, offsets, 1.0, heatmap=heat, source=source,
                                   threshold=0.5, kernel=5)
    assert info["components"] == 1 and labels.max() == 2
    assert len(np.unique(labels[a])) == 1 and len(np.unique(labels[b])) == 1
    assert labels[10, 16, 16] != labels[21, 16, 16]


def test_grouping_never_joins_components():
    a, b = ball((8, 8, 8), 3), ball((24, 24, 24), 3)
    void = a | b
    # every voxel points at a's center, which is the only center found
    offsets = np.zeros((N, N, N, 3), np.float32)
    idx = np.argwhere(void)
    d = (np.array([8, 8, 8]) - idx + N // 2) % N - N // 2
    offsets[tuple(idx.T)] = d
    heat = center_heatmap((N, N, N), np.array([[8, 8, 8]]), 1.5)
    labels, _ = group_instances(void, offsets, 1.0, heatmap=heat, threshold=0.5)
    assert labels.max() == 2
    assert len(np.unique(labels[a])) == 1 and len(np.unique(labels[b])) == 1


def test_merge_radius_and_small_pieces():
    centers = np.array([[0, 0, 0], [N - 2, 0, 0], [16, 16, 16]])    # first two 2 cells apart, across a face
    assert len(set(merge_centers(centers, N, 3.0))) == 2
    assert len(set(merge_centers(centers, N, None))) == 3
    # a blob whose voxels point at two centers 3 cells apart: one void with a merge radius
    void = ball((16, 16, 16), 4)
    offsets = np.zeros((N, N, N, 3), np.float32)
    idx = np.argwhere(void)
    target = np.where(idx[:, :1] < 16, [[15, 16, 16]], [[18, 16, 16]])
    offsets[tuple(idx.T)] = target - idx
    heat = center_heatmap((N, N, N), np.array([[15, 16, 16], [18, 16, 16]]), 0.7)
    split, _ = group_instances(void, offsets, 1.0, heatmap=heat, threshold=0.5, kernel=3)
    joined, _ = group_instances(void, offsets, 1.0, heatmap=heat, threshold=0.5, kernel=3,
                                merge_radius=3.5)
    assert split.max() == 2 and joined.max() == 1
    big = group_instances(void, offsets, 1.0, heatmap=heat, threshold=0.5, kernel=3,
                          min_voxels=int(void.sum()) // 2 + 1)[0]
    assert big.max() == 1


def test_votes_and_find_centers():
    void = ball((16, 16, 16), 3)
    offsets = np.zeros((N, N, N, 3), np.float32)
    idx = np.argwhere(void)
    offsets[tuple(idx.T)] = np.array([16, 16, 16]) - idx
    votes = vote_field(void, offsets, 1.0, vote_sigma=0)
    assert votes[16, 16, 16] == void.sum() and votes.sum() == void.sum()
    centers, values = find_centers(votes, 0.5)
    assert centers.tolist() == [[16, 16, 16]]


def test_offset_error():
    true = np.zeros((4, 4, 4, 3))
    pred = true.copy()
    pred[0, 0, 0] = [3, 4, 0]
    mask = np.zeros((4, 4, 4), bool)
    mask[0, 0, :2] = True
    assert offset_error(pred, true, mask) == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# Flow targets and grouping
# ---------------------------------------------------------------------------

from deepvoid.instances import absorb_small, flow_targets, follow_flow, group_flow  # noqa: E402


def test_flow_targets_are_unit_vectors_pointing_inwards():
    void = ball((16, 16, 16), 6)
    f = flow_targets(void, 1.0, 1.0, smooth_cells=1.0)
    n = np.linalg.norm(f["flow"][f["mask"]], axis=-1)
    assert np.all((np.abs(n - 1) < 1e-5) | (n == 0))
    assert not f["flow"][~f["mask"]].any()
    # off-center voxels point towards the center of the ball
    for p in ((12, 16, 16), (16, 20, 16), (16, 16, 11)):
        to_center = np.array([16, 16, 16]) - np.array(p)
        assert f["flow"][p] @ to_center / np.linalg.norm(to_center) > 0.9


@pytest.mark.parametrize("perm,flips", [((0, 1, 2), (1, 0, 0)), ((2, 0, 1), (0, 1, 1))])
def test_turned_flow_is_flow_of_the_turned_mask(perm, flips):
    g = np.indices((N, N, N)).astype(float)
    void = ((g[0] - 11) / 6) ** 2 + ((g[1] - 14) / 4) ** 2 + ((g[2] - 9) / 3) ** 2 <= 1
    stack = target_stack(flow_targets(void, 1.0, 1.0), np.float32)
    turned_void = np.flip(np.transpose(void, perm), [a for a in range(3) if flips[a]])
    expect = target_stack(flow_targets(turned_void, 1.0, 1.0), np.float32)
    assert np.allclose(_turn(stack, perm, flips), expect, atol=1e-4)


def test_flow_grouping_splits_cores_across_a_missed_wall():
    a, b = ball((10, 16, 16), 5), ball((22, 16, 16), 5)
    wall = np.zeros_like(a)
    wall[16, 12:21, 12:21] = True                 # a one-cell wall the class map missed
    truth = a | b
    f = flow_targets(truth, 1.0, 1.0)
    pred = truth | (wall & ball((16, 16, 16), 4))
    labels, info = group_flow(pred, f["flow"], steps=50, step=0.5, min_voxels=20)
    assert info["components"] == 1
    assert len(np.unique(labels[a])) == 1 and len(np.unique(labels[b])) == 1
    assert labels[10, 16, 16] != labels[22, 16, 16]


def test_flow_grouping_keeps_an_elongated_core_whole():
    g = np.indices((N, N, N)).astype(float)
    void = ((g[0] - 16) / 13) ** 2 + ((g[1] - 16) / 3.5) ** 2 + ((g[2] - 16) / 3.5) ** 2 <= 1
    f = flow_targets(void, 1.0, 1.0)
    labels, _ = group_flow(void, f["flow"], steps=50, step=0.5, min_voxels=50)
    assert labels.max() == 1


def test_follow_flow_travel_is_bounded():
    void = ball((16, 16, 16), 3)
    flow = np.zeros((N, N, N, 3), np.float32)
    flow[..., 0] = 1.0                              # everything drifts along x
    idx, pos = follow_flow(void, flow, steps=50, step=1.0)
    travel = (pos[:, 0] - idx[0]) % N
    harmonic = sum(1 / (t + 1) for t in range(50))
    assert np.allclose(travel, harmonic)


def test_absorb_small():
    labels = np.zeros((8, 8, 8), np.int32)
    labels[:4] = 1
    labels[4:7] = 2
    labels[7, 0, 0] = 3                             # touches 2 (x - 1) and 1 (x + 1, periodic)
    labels[7, 0, 1] = 3
    labels[5, 5, 5] = 0
    out = absorb_small(labels, 3)
    assert out.max() == 2
    assert out[7, 0, 0] == out[6, 0, 0] or out[7, 0, 0] == out[0, 0, 0]
    assert out[5, 5, 5] == 0
