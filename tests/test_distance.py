"""Signed distance to the void boundary: the target, the config, the sampler and a tiny run."""

import copy

import numpy as np
import pytest
from scipy import ndimage

from deepvoid.config import DEFAULTS, check_distance
from deepvoid.labels import VOID, WALL
from deepvoid.voids import signed_distance


def test_slab_values():
    """A periodic void slab 6 cells thick: +-(k - 1/2) cells from the boundary, symmetric."""
    v = np.zeros((16, 16, 16), bool)
    v[:, :, 3:9] = True
    d = signed_distance(v, cell=2.0)
    assert np.allclose(d[0, 0, :12], [-5, -3, -1, 1, 3, 5, 5, 3, 1, -1, -3, -5])
    assert np.array_equal(d > 0, v)
    assert d.dtype == np.float32


def test_brute_force_and_periodic():
    """Against a brute-force periodic search on a random mask."""
    rng = np.random.default_rng(0)
    n = 10
    v = ndimage.gaussian_filter(rng.normal(size=(n, n, n)), 1.0, mode="wrap") > 0
    d = signed_distance(v, cell=1.0, margin=8)
    idx = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3)
    flat = v.reshape(-1)
    for p in rng.choice(n ** 3, 40, replace=False):
        other = idx[flat != flat[p]]
        delta = np.abs(other - idx[p])
        delta = np.minimum(delta, n - delta)            # periodic
        nearest = np.sqrt((delta ** 2).sum(1)).min()
        want = nearest - 0.5 if flat[p] else 0.5 - nearest
        assert np.isclose(d.reshape(-1)[p], want, atol=1e-5)


def test_needs_both_classes():
    with pytest.raises(ValueError):
        signed_distance(np.ones((4, 4, 4), bool))
    with pytest.raises(ValueError):
        signed_distance(np.zeros((4, 4, 4), bool))


def _cfg(distance, **model):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["training"]["loss"]["distance"] = distance
    cfg["model"].update(model)
    return cfg


def test_config_validation():
    cfg = _cfg({"weight": 0.3})
    check_distance(cfg)
    assert cfg["training"]["loss"]["distance"] == {"weight": 0.3, "scale_mpc": 2.4, "delta": 1.0}
    check_distance(_cfg(None))
    for bad in ({}, {"weight": 0}, {"weight": -1}, {"weight": True}, {"weight": 1, "scale_mpc": 0},
                {"weight": 1, "delta": -1}, {"weight": 1, "scale": 2}):
        with pytest.raises(ValueError):
            check_distance(_cfg(bad))
    with pytest.raises(ValueError, match="deep_supervision"):
        check_distance(_cfg({"weight": 1}, deep_supervision=True))
    with pytest.raises(ValueError, match="arch"):
        check_distance(_cfg({"weight": 1}, arch="unetr"))


def test_sampler_distance_follows_labels():
    """The distance crop is cut and turned with the labels: its sign is the crop's void mask."""
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    n = 32
    rng = np.random.default_rng(1)
    labels = np.where(ndimage.gaussian_filter(rng.normal(size=(n, n, n)), 2, mode="wrap") > 0,
                      VOID, WALL).astype(np.uint8)
    d = signed_distance(labels == VOID)
    x = rng.normal(size=(n, n, n)).astype(np.float32)
    s = CropSampler([x, x], [labels, labels], Region("train", 0, 0, n), crop=12, batch_size=4,
                    steps_per_epoch=3, rotate=True, seed=1, distance=[d, d],
                    thin_wall={"weight": 3.0, "thickness_cells": 2, "classes": [WALL]})
    for i in range(3):
        xb, (yb, db), (wb, ones) = s[i]
        assert db.shape == tuple(yb.shape) + (1,)
        assert np.array_equal(np.asarray(db)[..., 0] > 0, np.asarray(yb) == VOID)
        assert np.all(np.asarray(ones) == 1.0)


def test_tiny_run_with_distance(tmp_path):
    """Train one short epoch with the distance output, score the test slab, predict the distance."""
    pytest.importorskip("tensorflow")
    import yaml
    from deepvoid.catalog import Catalog
    from deepvoid.io import save_volume
    from deepvoid.runs import Run
    from deepvoid.train import run
    from deepvoid.volume import Volume
    n, box = 32, 64.0
    rng = np.random.default_rng(2)
    labels = rng.choice(4, size=(n, n, n), p=[0.5, 0.25, 0.2, 0.05]).astype(np.uint8)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    save_volume(Volume(signed_distance(labels == VOID, box / n), box, {}), tmp_path / "md.npz")
    save_volume(Volume(rng.poisson(1.0, (n, n, n)).astype(np.float32), box, {"spacing": 3.0}),
                tmp_path / "d.npz", dtype="float32")
    spec = {"simulations": {"toy": {"box_size": box}},
            "datasets": {"m": {"file": "m.npz", "sim": "toy", "field": "mask"},
                         "m/signed-distance": {"file": "md.npz", "sim": "toy", "field": "signed-distance"},
                         "d": {"file": "d.npz", "sim": "toy", "spacing": 3.0}}}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    cfg = {"name": "toy_distance", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["d"], "labels": "m", "split": {"fractions": [0.5, 0.25, 0.25], "buffer": 0}},
           "model": {"depth": 2, "base_filters": 4},
           "training": {"crop": 8, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
                        "val_batches": 1, "epochs": 1, "mixed_precision": False, "xla": False,
                        "loss": {"name": "scce", "class_weights": None,
                                 "thin_wall": {"thickness_mpc": 4.0, "weight": 3.0, "classes": ["wall"]},
                                 "distance": {"weight": 0.3}}},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    out = run(cfg)
    assert (out / "test_scores.json").exists() and (out / "best_distance.keras").exists()
    log = (out / "log.csv").read_text().splitlines()[0].split(",")
    assert {"val_distance_mae", "val_distance_mae_boundary", "val_distance_sign"} <= set(log)
    r = Run(out, Catalog(tmp_path / "catalog.yaml"))
    assert r.predict(output="classes").shape == (n, n, n, 4)
    assert r.predict(output="distance").shape == (n, n, n)
