"""The output that predicts the tidal eigenvalues: config, targets, sampler, loss and a tiny run."""

import copy

import numpy as np
import pytest
import yaml
from scipy import ndimage

from deepvoid import Catalog
from deepvoid.config import DEFAULTS, EIGENVALUE_SUFFIXES, check_eigenvalues
from deepvoid.io import save_volume
from deepvoid.labels import tweb_eigenvalues
from deepvoid.run_setup import eigenvalue_targets
from deepvoid.volume import Volume

N, BOX = 32, 64.0


def _cfg(eigenvalues, **loss):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["training"]["loss"].update(eigenvalues=eigenvalues, **loss)
    return cfg


def _toy(tmp_path):
    """A random field, its T-web labels and eigenvalue grids, and a catalog with two views of it."""
    rng = np.random.default_rng(3)
    f = ndimage.gaussian_filter(rng.normal(size=(N, N, N)), 2.0, mode="wrap")
    density = np.exp(1.5 * f / f.std()).astype(np.float32)
    eig = tweb_eigenvalues(density, 1.0)
    labels = (eig > 0.65).sum(-1).astype(np.uint8)
    save_volume(Volume(labels, BOX, {}), tmp_path / "m.npz")
    datasets = {"m": {"file": "m.npz", "sim": "toy", "field": "mask"}}
    for i, suffix in enumerate(EIGENVALUE_SUFFIXES):
        save_volume(Volume(eig[..., i], BOX, {}), tmp_path / f"e{i}.npz", dtype="float32")
        datasets["m" + suffix] = {"file": f"e{i}.npz", "sim": "toy", "threshold": 0.65}
    for view, file, shift in (("d/L3", "d.npz", (0, 0, 0)), ("d/L3/shift", "d_shift.npz", (0, 16, 16))):
        grid = np.roll(rng.poisson(density), shift, axis=(0, 1, 2)).astype(np.float32)
        save_volume(Volume(grid, BOX, {}), tmp_path / file, dtype="float32")
        datasets[view] = {"file": file, "sim": "toy", "spacing": 3.0, "rsd": "radial",
                          "observer": [0, 0, 0], "grid_shift_cells": list(shift)}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump({"simulations": {"toy": {"box_size": BOX}},
                                                           "datasets": datasets}))
    return Catalog(tmp_path / "catalog.yaml"), labels, eig


def test_config_validation():
    cfg = _cfg({"weight": 0.3})
    check_eigenvalues(cfg)
    assert cfg["training"]["loss"]["eigenvalues"] == {"weight": 0.3, "delta": 1.0}
    check_eigenvalues(_cfg(None))
    for bad in ({}, {"weight": 0}, {"weight": True}, {"weight": 1, "delta": -1}, {"weight": 1, "scale_mpc": 2}, 0.3):
        with pytest.raises(ValueError):
            check_eigenvalues(_cfg(bad))
    with pytest.raises(ValueError, match="distance"):
        check_eigenvalues(_cfg({"weight": 1}, distance={"weight": 1}))


def test_targets_match_labels(tmp_path):
    catalog, labels, eig = _toy(tmp_path)
    t = eigenvalue_targets(catalog, "m", labels)
    assert t.shape == (N, N, N, 3) and np.allclose(np.sinh(t), eig, rtol=1e-4, atol=1e-5)
    assert np.array_equal((t > np.arcsinh(0.65)).sum(-1), labels)
    with pytest.raises(ValueError, match="do not match"):
        eigenvalue_targets(catalog, "m", np.roll(labels, 3, axis=0))


def test_sampler_eigenvalues_follow_labels(tmp_path):
    """The eigenvalue crops are cut, turned and shifted with the labels: counting them gives the classes."""
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    catalog, labels, _ = _toy(tmp_path)
    t = eigenvalue_targets(catalog, "m", labels)
    moved = [np.roll(a, (0, 16, 16), axis=(0, 1, 2)) for a in (labels, t)]
    x = np.zeros((N, N, N), np.float32)
    s = CropSampler([x, x], [labels, moved[0]], Region("train", 0, 0, N), crop=12, batch_size=4,
                    steps_per_epoch=3, rotate=True, seed=1, eigenvalues=[t, moved[1]])
    for i in range(3):
        _, (y, e) = s[i]
        assert e.shape == tuple(y.shape) + (3,)
        # float16 on the GPU: voxels within rounding of the threshold may move
        assert np.mean((np.asarray(e) > np.arcsinh(0.65)).sum(-1) == np.asarray(y)) > 0.995


def test_loss_value():
    pytest.importorskip("tensorflow")
    from deepvoid.losses import EigenvalueLoss
    true = np.zeros((1, 1, 1, 1, 3), np.float32)
    pred = np.array([0.5, -2.0, 0.0], np.float32).reshape(true.shape)
    assert np.isclose(float(EigenvalueLoss(1.0)(true, pred)), (0.125 + 1.5 + 0.0) / 3, atol=1e-6)


def test_tiny_run_with_eigenvalues(tmp_path):
    """Train one short epoch on two views, score the test wedge, predict both outputs."""
    pytest.importorskip("tensorflow")
    from deepvoid.runs import Run
    from deepvoid.train import run
    catalog, _, _ = _toy(tmp_path)
    cfg = {"name": "toy_eigenvalues", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["d/L3", "d/L3/shift"], "labels": "m",
                    "split": {"buffer": 0, "fractions": [0.66, 0.17, 0.17], "method": "wedges"},
                    "smoothing": {"sigma_spacing": 0.5, "keep_raw": True}, "extra_channels": ["wide"],
                    "line_of_sight": {"observer": [0, 0, 0], "distance": False}},
           "model": {"depth": 2, "base_filters": 4, "los_conditioning": {"blocks": "all", "units": 4}},
           "training": {"crop": 8, "val_crop": 4, "batch_size": 2, "steps_per_epoch": 2, "val_batches": 1,
                        "epochs": 1, "early_stopping": {"monitor": "val_mcc"},
                        "loss": {"name": "scce", "class_weights": None, "eigenvalues": {"weight": 0.3}}},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    out = run(cfg)
    assert (out / "test_scores.json").exists() and (out / "best_eigenvalues.keras").exists()
    log = (out / "log.csv").read_text().splitlines()[0].split(",")
    assert {"val_mcc", "val_eigenvalue_mae", "val_eigenvalue_mcc"} <= set(log)
    r = Run(out, catalog)
    both = r.predict("d/L3", output="eigenvalues")
    assert both.shape == (N, N, N, 7) and np.isfinite(both).all()
    assert np.allclose(both[..., :4], r.predict("d/L3"), atol=1e-3)         # the same scores as best.keras
