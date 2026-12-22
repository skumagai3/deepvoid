"""The rotated-subcube split: which crops are drawn, how they are turned, and the scoring."""

import json

import numpy as np
import pytest

from deepvoid.config import load_config
from deepvoid.geometry import distance_stats, line_of_sight_channels
from deepvoid.rotated_subcubes import paired_difference, score_subcubes
from deepvoid.split import load_split, make_split, rotated_subcube_split, split_to_dict, turn


def test_orientations_and_subcubes_are_divided():
    n, size = 64, 16
    held = []
    first = None
    for fold in range(8):
        r = rotated_subcube_split(n, size, fold)
        first = first or r
        assert (len(r["train"].origins), len(r["test"].origins)) == (56, 8)
        assert {tuple(c // 32 for c in o) for o in r["test"].origins} == set(np.ndindex(2, 2, 2))
        assert not set(r["train"].origins) & set(r["test"].origins)
        assert r["train"].origins == r["val"].origins == r["rotated"].origins
        for a, b, c in zip(*(r[k].orientations for k in ("train", "val", "rotated"))):
            assert (len(a), len(b), len(c)) == (40, 4, 4) and sorted(a + b + c) == list(range(48))
        held += r["test"].origins
        # a subcube is scored in the same orientations whether held out or not
        turns = dict(zip(first["rotated"].origins + first["test"].origins,
                         first["rotated"].orientations + first["test"].orientations))
        for k in ("rotated", "test"):
            assert all(turns[o] == t for o, t in zip(r[k].origins, r[k].orientations))
        assert not (r["train"].mask() & r["test"].mask()).any()
        assert (r["train"].mask() | r["test"].mask()).all()
    assert len(set(held)) == 64                              # the folds hold out every subcube once
    assert load_split(json.loads(json.dumps(split_to_dict(first)))) == first
    assert first["test"].mask(128).sum() == 8 * 32 ** 3
    with pytest.raises(ValueError):
        first["train"].shifted_origins((0, 8, 0))
    for bad in ({"size": 32}, {"fold": 8}, {"size": 20}):
        with pytest.raises(ValueError):
            rotated_subcube_split(n, **{"size": size, **bad})


def test_turns_are_the_48_symmetries_and_carry_vectors():
    a = np.arange(27).reshape(3, 3, 3)
    assert len({turn(a, g).tobytes() for g in range(48)}) == 48
    # a field of position vectors stays a field of position vectors under every turn
    c = np.arange(3) - 1.0
    pos = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1)
    for g in range(48):
        np.testing.assert_array_equal(turn(pos, g, vector_at=0), pos)


def _tagged(n):
    """An input whose three channels are each voxel's own (scaled) position."""
    i = np.arange(n) / 64
    return np.stack(np.meshgrid(i, i, i, indexing="ij"), -1).astype(np.float32)


def test_sampler_draws_only_allowed_pairs_and_turns_the_line_of_sight():
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    n, size, crop, box = 64, 16, 12, 64.0
    regions = rotated_subcube_split(n, size, fold=1)
    labels = np.random.default_rng(0).integers(0, 4, (n, n, n)).astype(np.uint8)
    shift = (0, 32, 32)
    x, ys = _tagged(n), np.roll(labels, shift, (0, 1, 2))    # tags give positions in the view itself
    st = distance_stats(n, box)
    los = {"n": n, "box_size": box, "observer": (0, 0, 0), **st, "distance": False}
    full = line_of_sight_channels(*[np.arange(n)] * 3, n, box, 0, 1, distance=False)
    for part in ("train", "val"):
        reg = regions[part]
        allowed = dict(zip(reg.origins, reg.orientations))
        s = CropSampler([x, x], [labels, ys], reg, crop=crop, batch_size=6, seed=5, rotate=part == "train",
                        line_of_sight=los, shifts=[(0, 0, 0), shift], steps_per_epoch=40)
        seen = set()
        for b in range(len(s)):
            xb, yb = (np.asarray(t) for t in s[b])
            for cx, cy in zip(xb, yb):
                pos = np.rint(cx[..., :3] * 64).astype(int)
                lo = pos.reshape(-1, 3).min(0)
                assert (pos.reshape(-1, 3).max(0) - lo == crop - 1).all()
                cut = tuple(slice(a, a + crop) for a in lo)
                g = [g for g in range(48) if np.array_equal(turn(x[cut], g), cx[..., :3])]
                assert len(g) == 1
                shifted = not np.array_equal(turn(labels[cut], g[0]), cy)
                np.testing.assert_array_equal(turn((ys if shifted else labels)[cut], g[0]), cy)
                np.testing.assert_allclose(turn(full[cut], g[0], vector_at=0), cx[..., 3:6], atol=2e-3)
                cube = (lo - (np.array(shift) if shifted else 0)) % n // size * size
                assert ((lo % size) + crop <= size).all()    # inside one subcube
                assert g[0] in allowed[tuple(int(c) for c in cube)]
                seen.add((tuple(int(c) for c in cube), g[0]))
        assert len(seen) > (150 if part == "train" else 100)
        np.testing.assert_array_equal(np.asarray(s[3][0]), np.asarray(s[3][0]))      # stateless


def test_scoring_turns_input_labels_and_line_of_sight_together():
    n, size, box = 64, 16, 64.0
    regions = rotated_subcube_split(n, size)
    labels = np.random.default_rng(0).integers(0, 4, (n, n, n)).astype(np.uint8)
    shift = (0, 32, 32)
    view = np.roll(labels, shift, (0, 1, 2))
    los = {"n": n, "box_size": box, "observer": (0, 0, 0), "distance": False, **distance_stats(n, box)}

    def perfect(b):                                          # the input channel is the label
        assert b.shape[-1] == 4
        norm = np.linalg.norm(b[..., 1:], axis=-1)
        assert (np.isclose(norm, 1, atol=1e-5) | (norm == 0)).all()
        return np.eye(4)[b[..., 0].astype(int)]
    rows = score_subcubes(perfect, view[..., None], view, regions["test"], shift, los)
    assert [tuple(r["origin"]) for r in rows] == list(regions["test"].origins)
    cm = np.sum([r["confusion_matrix"] for r in rows], 0)
    assert cm.sum() == 8 * 4 * size ** 3 == np.trace(cm)
    center = np.sum([r["center"] for r in rows], 0)
    assert center.sum() == 8 * 4 * (size // 2) ** 3 == np.trace(center)
    base = score_subcubes(perfect, labels[..., None], labels, regions["test"], (0, 0, 0), los)
    assert [r["confusion_matrix"] for r in rows] == [r["confusion_matrix"] for r in base]


def test_paired_difference():
    def cm(p):
        return (np.eye(4) * p * 100 + (1 - p) * 25).round().astype(int).tolist()

    def row(o, p):
        return {"origin": [o, 0, 0], "orientations": [1, 2], "confusion_matrix": cm(p)}
    runs = [{"a": {"unseen": [row(0, 0.5)], "rotated": [row(1, 0.8), row(2, 0.8)]}},
            {"a": {"unseen": [row(1, 0.8)], "rotated": [row(0, 0.7), row(2, 0.8)]}}]
    d = {r["origin"][0]: r["difference"] for r in paired_difference(runs)}
    assert set(d) == {0, 1} and d[0] > 0.1 and d[1] == pytest.approx(0)


def _config(**split):
    return {"name": "t", "data": {"inputs": ["x"], "labels": "y",
                                  "split": {"method": "rotated_subcubes", **split}},
            "training": {"crop": 48, "val_crop": 32}}


def test_config_checks():
    cfg = load_config(_config(subcubes={"fold": 2}))
    assert cfg["data"]["split"]["subcubes"] == {"size": 64, "fold": 2, "val_orientations": 4,
                                                "test_orientations": 4, "seed": 12}
    assert len(make_split(256, cfg["data"]["split"])["test"].origins) == 8
    with pytest.raises(KeyError):
        load_config(_config(subcubes={"folds": 2}))
    for change in ({"crop": 96}, {"rotate": "z"}):
        bad = _config()
        bad["training"].update(change)
        with pytest.raises(ValueError):
            load_config(bad)
    with pytest.raises(ValueError):
        load_config({"name": "t", "data": {"inputs": ["x"], "labels": "y", "split": {"subcubes": {"fold": 1}}}})


def test_tiny_run_trains_resumes_and_scores(tmp_path):
    pytest.importorskip("tensorflow")
    import yaml

    from deepvoid.io import save_volume
    from deepvoid.train import run
    from deepvoid.volume import Volume
    n, rng = 32, np.random.default_rng(1)
    labels = rng.integers(0, 4, (n, n, n)).astype(np.uint8)
    save_volume(Volume(labels, 32.0, {}), tmp_path / "y.npz")
    entries = {"s/mask": {"file": "y.npz", "sim": "s", "field": "mask"}}
    for tag, shift in (("a", (0, 0, 0)), ("b", (0, 16, 16))):
        density = np.roll(4.0 ** -labels.astype(np.float32), shift, (0, 1, 2))
        save_volume(Volume(density, 32.0, {}), tmp_path / f"{tag}.npz")
        entries[f"s/{tag}"] = {"file": f"{tag}.npz", "sim": "s", "field": "density", "tracer": "subhalos",
                               "spacing": 3.0, "rsd": "radial", "observer": [0.0, 0.0, 0.0],
                               "grid_shift_cells": list(shift)}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(
        {"simulations": {"s": {"box_size": 32.0}}, "datasets": entries}))
    cfg = {"name": "tiny", "output": str(tmp_path), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["s/a", "s/b"], "labels": "s/mask",
                    "split": {"method": "rotated_subcubes", "subcubes": {"size": 8}},
                    "line_of_sight": {"observer": [0, 0, 0], "distance": False}},
           "model": {"depth": 2, "base_filters": 4, "los_conditioning": {"blocks": "all", "units": 4}},
           "training": {"crop": 8, "val_crop": 8, "batch_size": 4, "steps_per_epoch": 3, "val_batches": 2,
                        "epochs": 1, "mixed_precision": False, "xla": False},
           "evaluate": {"crop": 8, "margin": 2, "batch_size": 4}}
    out = run(cfg)
    cfg["training"]["epochs"] = 2
    assert run(cfg) == out
    res = json.loads((out / "test_scores.json").read_text())
    assert set(res) == {"s/a", "s/b"}
    sets = res["s/a"]["sets"]
    assert {k: v["subcubes"] for k, v in sets.items()} == {"trained": 56, "rotated": 56, "unseen": 8}
    assert np.sum(sets["unseen"]["confusion_matrix"]) == 8 * 4 * 8 ** 3
    assert res["s/a"]["mcc"] == sets["unseen"]["mcc"]
