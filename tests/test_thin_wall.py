"""Thin-structure tagging (thin.py) and the thin-wall loss weights (training.loss.thin_wall)."""

import copy

import numpy as np
import pytest

from deepvoid.config import DEFAULTS, check_thin_wall
from deepvoid.labels import FILAMENT, HALO, VOID, WALL
from deepvoid.thin import class_ids, thickness_cells, thin_scores, thin_structure


def _slab(n, start, thickness, cls=WALL, axis=0):
    labels = np.full((n, n, n), VOID, np.uint8)
    idx = [slice(None)] * 3
    idx[axis] = np.arange(start, start + thickness) % n
    labels[tuple(idx)] = cls
    return labels


@pytest.mark.parametrize("thickness", [1, 2, 3, 5])
def test_layer_thickness_threshold(thickness):
    """A layer up to T cells thick is tagged everywhere; a thicker one nowhere."""
    n = 24
    for t in range(1, thickness + 4):
        labels = _slab(n, 8, t)
        tag = thin_structure(labels, thickness)
        if t <= thickness:
            assert tag[labels == WALL].all(), (thickness, t)
        else:
            assert not tag.any(), (thickness, t)
        assert not tag[labels == VOID].any()


def test_run_counts_every_structure_class():
    """A 1-cell wall next to a 2-cell filament is a 3-cell run: thin at T = 3, not at T = 2."""
    labels = _slab(16, 4, 3, cls=FILAMENT)
    labels[4] = WALL
    assert thin_structure(labels, 3)[4:7].all()
    assert not thin_structure(labels, 2).any()
    assert thin_structure(labels, 3, classes=(WALL,))[4].all()
    assert not thin_structure(labels, 3, classes=(WALL,))[5:7].any()


def test_periodic_wrap():
    n = 16
    tag = thin_structure(_slab(n, n - 1, 2, axis=1), 2)     # layer at y = 15 and y = 0
    assert not thin_structure(_slab(n, n - 1, 2, axis=1), 1).any()
    assert tag[:, [15, 0], :].all() and tag.sum() == 2 * n * n


def test_rotation_equivariance():
    rng = np.random.default_rng(3)
    labels = rng.choice(4, size=(12, 12, 12), p=[0.5, 0.25, 0.2, 0.05]).astype(np.uint8)
    tag = thin_structure(labels, 2)
    for turn in (lambda a: np.transpose(a, (2, 0, 1)), lambda a: a[::-1, :, ::-1],
                 lambda a: np.rot90(a, 1, axes=(0, 2)), lambda a: np.transpose(a, (1, 0, 2))[:, ::-1]):
        assert np.array_equal(thin_structure(turn(labels), 2), turn(tag))


def test_classes_and_errors():
    labels = _slab(16, 4, 1, cls=HALO)
    assert not thin_structure(labels, 2).any()                       # halos not chosen by default
    assert thin_structure(labels, 2, classes=(HALO,))[labels == HALO].all()
    with pytest.raises(ValueError):
        thin_structure(labels, 0)
    with pytest.raises(ValueError):
        thin_structure(labels, 2, classes=(VOID, WALL))
    with pytest.raises(ValueError):
        thin_structure(labels[0], 2)
    assert class_ids(["wall", "filament"]) == [WALL, FILAMENT]
    with pytest.raises(ValueError):
        class_ids(["sheet"])


def test_thickness_cells():
    assert thickness_cells(2.0, 205 / 256) == 2              # 2.498 cells
    assert thickness_cells(2.0, 205 / 512) == 5
    assert thickness_cells(4.0, 205 / 256) == 5
    assert thickness_cells(0.1, 0.8) == 1                     # never below one cell
    with pytest.raises(ValueError):
        thickness_cells(0.0, 0.8)


def test_thin_scores_by_hand():
    labels = np.array([WALL, WALL, WALL, WALL, FILAMENT, FILAMENT, VOID])
    tag = np.array([1, 1, 0, 0, 1, 0, 0], bool)
    pred = np.array([VOID, WALL, WALL, VOID, FILAMENT, VOID, VOID])
    s = thin_scores(labels, pred, tag)
    w = s["wall"]
    assert w["thin_voxels"] == 2 and w["thin_share"] == 0.5
    assert w["thin_recall"] == 0.5 and w["other_recall"] == 0.5
    assert w["thin_to_void"] == 0.5 and w["other_to_void"] == 0.5
    assert w["to_void_thin_share"] == 0.5
    f = s["filament"]
    assert f["thin_recall"] == 1.0 and f["other_to_void"] == 1.0 and f["to_void_thin_share"] == 0.0


def _cfg(thin_wall, **training):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["training"]["loss"]["thin_wall"] = thin_wall
    cfg["training"].update(training)
    return cfg


def test_config_validation():
    cfg = _cfg({"thickness_mpc": 2.0})
    check_thin_wall(cfg)
    assert cfg["training"]["loss"]["thin_wall"] == {"thickness_mpc": 2.0, "weight": 3.0,
                                                    "classes": ["wall", "filament"]}
    check_thin_wall(_cfg(None))
    for bad in ({}, {"thickness_mpc": None}, {"thickness_mpc": -1}, {"thickness_mpc": 2, "weight": 0},
                {"thickness_mpc": 2, "classes": ["void"]}, {"thickness_mpc": 2, "classes": []},
                {"thickness_mpc": 2, "thickness": 3}, {"thickness_mpc": True}):
        with pytest.raises(ValueError):
            check_thin_wall(_cfg(bad))
    with pytest.raises(ValueError, match="distill"):
        check_thin_wall(_cfg({"thickness_mpc": 2}, distill={"teacher": "t"}))
    cfg = _cfg({"thickness_mpc": 2})
    cfg["model"]["deep_supervision"] = True
    with pytest.raises(ValueError, match="deep_supervision"):
        check_thin_wall(cfg)


def test_sampler_weights_follow_labels():
    """Weight w exactly at the thin wall voxels of every crop, whatever the turn."""
    # A 1-cell wall at x = 5 (thin at T = 2) and an 8-cell filament layer (not thin).
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    n = 32
    labels = _slab(n, 5, 1, cls=WALL)
    labels[20:28] = FILAMENT                               # 8 cells thick: not thin at R = 2
    x = np.random.default_rng(0).normal(size=(n, n, n)).astype(np.float32)
    s = CropSampler([x, x], [labels, labels], Region("train", 0, 0, n), crop=12, batch_size=4,
                    steps_per_epoch=3, rotate=True, seed=1,
                    thin_wall={"weight": 3.0, "thickness_cells": 2, "classes": [WALL, FILAMENT]})
    assert s.thin_share == {WALL: 1.0, FILAMENT: 0.0}
    for i in range(3):
        xb, yb, wb = s[i]
        yb, wb = np.asarray(yb), np.asarray(wb)
        assert wb.shape == yb.shape
        assert np.array_equal(wb == 3.0, yb == WALL) and np.all((wb == 1.0) | (wb == 3.0))
    plain = CropSampler([x], [labels], Region("train", 0, 0, n), crop=12, batch_size=4, seed=1)
    assert len(plain[0]) == 2
    with pytest.raises(ValueError):
        CropSampler([x], [labels], Region("train", 0, 0, n), crop=12, label_copies=2,
                    thin_wall={"weight": 3.0, "thickness_cells": 2, "classes": [WALL]})


def test_tiny_run_with_thin_wall(tmp_path):
    """Train one short epoch with thin-wall weights and score the test slab."""
    pytest.importorskip("tensorflow")
    import json

    import yaml
    from deepvoid.io import save_volume
    from deepvoid.train import run
    from deepvoid.volume import Volume
    n, box = 32, 64.0
    rng = np.random.default_rng(2)
    labels = rng.choice(4, size=(n, n, n), p=[0.5, 0.25, 0.2, 0.05]).astype(np.uint8)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    save_volume(Volume(rng.poisson(1.0, (n, n, n)).astype(np.float32), box, {"spacing": 3.0}),
                tmp_path / "d.npz", dtype="float32")
    spec = {"simulations": {"toy": {"box_size": box}},
            "datasets": {"m": {"file": "m.npz", "sim": "toy", "field": "mask"},
                         "d": {"file": "d.npz", "sim": "toy", "spacing": 3.0}}}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    cfg = {"name": "toy_thin", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["d"], "labels": "m", "split": {"fractions": [0.5, 0.25, 0.25], "buffer": 0}},
           "model": {"depth": 2, "base_filters": 4},
           "training": {"crop": 8, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
                        "val_batches": 1, "epochs": 1, "mixed_precision": False, "xla": False,
                        "loss": {"name": "scce", "class_weights": "auto",
                                 "thin_wall": {"thickness_mpc": 4.0, "weight": 3.0}}},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    out = run(cfg)
    info = json.loads((out / "thin_wall.json").read_text())
    assert info["thickness_cells"] == 2 and info["cell_mpc"] == 2.0
    assert set(info["share_tagged"]) == {"wall", "filament"}
    assert (out / "test_scores.json").exists()
