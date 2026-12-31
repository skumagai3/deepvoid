"""Center and offset heads: the config, the sampler and tiny runs (instances.py for the targets)."""

import copy

import numpy as np
import pytest
from scipy import ndimage

from deepvoid.config import DEFAULTS, check_instances
from deepvoid.labels import VOID, WALL


def _cfg(instances, **training):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["training"]["loss"]["instances"] = instances
    cfg["training"].update(training)
    return cfg


def test_config_validation():
    cfg = _cfg({"weight": 1.0})
    check_instances(cfg)
    assert cfg["training"]["loss"]["instances"] == {
        "head": "flow", "weight": 1.0, "min_radius_mpc": 3.0, "smooth_cells": 1.0, "sigma_mpc": 2.0,
        "scale_mpc": 5.0, "freeze_backbone": False}
    check_instances(_cfg(None))
    check_instances(_cfg({"head": "offset", "center_weight": 0, "weight": 1}))   # offsets alone
    for bad in ({}, {"weight": 0}, {"weight": True}, {"weight": 1, "head": "both"},
                {"weight": 1, "center_weight": 1},                        # center weight on a flow head
                {"head": "offset", "weight": 1}, {"head": "offset", "weight": 1, "center_weight": -1},
                {"weight": 1, "sigma_mpc": 0}, {"weight": 1, "smooth_cells": -1}, {"weight": 1, "sigma": 2}):
        with pytest.raises(ValueError):
            check_instances(_cfg(bad))
    with pytest.raises(ValueError, match="init_from"):
        check_instances(_cfg({"weight": 1, "freeze_backbone": True}))
    with pytest.raises(ValueError, match="val_flow_error"):
        check_instances(_cfg({"weight": 1, "freeze_backbone": True}, init_from="some_run"))
    check_instances(_cfg({"weight": 1, "freeze_backbone": True}, init_from="some_run",
                         early_stopping={"monitor": "val_flow_error", "patience": 3, "min_delta": 0.0}))
    with pytest.raises(ValueError, match="val_offset_epe"):
        check_instances(_cfg({"head": "offset", "weight": 1, "center_weight": 1, "freeze_backbone": True},
                             init_from="some_run"))
    cfg = _cfg({"weight": 1})
    cfg["training"]["loss"]["distance"] = {"weight": 1}
    with pytest.raises(ValueError, match="distance"):
        check_instances(cfg)


def _blob_labels(n, seed, scale=2.0):
    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.normal(size=(n, n, n)), scale, mode="wrap")
    return np.where(field > 0.6 * field.std(), VOID, WALL).astype(np.uint8)


def test_sampler_cuts_and_turns_the_flow():
    """Flow crops come out turned with the labels: masked voxels are void and their
    vectors have unit length; outside the mask the flow is zero."""
    pytest.importorskip("tensorflow")
    from deepvoid.instances import flow_targets, target_stack
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    n = 32
    labels = _blob_labels(n, 3)
    stack = target_stack(flow_targets(labels == VOID, 1.0, 1.0), np.float32)
    x = np.random.default_rng(0).normal(size=(n, n, n)).astype(np.float32)
    s = CropSampler([x], [labels], Region("train", 0, 0, n), crop=16, batch_size=4,
                    steps_per_epoch=3, rotate=True, seed=2, instances=[stack], instance_head="flow")
    for i in range(3):
        xb, (yb, ob) = s[i]
        yb, ob = np.asarray(yb), np.asarray(ob)
        m = ob[..., 3] > 0
        assert np.all(yb[m] == VOID)
        length = np.linalg.norm(ob[..., :3], axis=-1)
        assert np.all(np.abs(length[m] - 1) < 2e-3) and not length[~m].any()


def test_sampler_cuts_and_turns_the_targets():
    """Crops of the targets come out turned with the labels: the mask lies inside the
    void, and a masked voxel plus its offset lands where the heatmap is 1 (when that
    point is inside the crop)."""
    pytest.importorskip("tensorflow")
    from deepvoid.instances import instance_targets, target_stack
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    n, cell = 32, 1.0
    labels = _blob_labels(n, 3)
    stack = target_stack(instance_targets(labels == VOID, cell, 1.0, 1.0), np.float32)
    x = np.random.default_rng(0).normal(size=(n, n, n)).astype(np.float32)
    s = CropSampler([x], [labels], Region("train", 0, 0, n), crop=16, batch_size=4,
                    steps_per_epoch=6, rotate=True, seed=2, instances=[stack])
    landed = 0
    for i in range(6):
        xb, (yb, cb, ob) = s[i]
        yb, cb, ob = np.asarray(yb), np.asarray(cb)[..., 0], np.asarray(ob)
        assert cb.shape == yb.shape and ob.shape == yb.shape + (4,)
        m = ob[..., 3] > 0
        assert np.all(yb[m] == VOID)
        for b, i0, j0, k0 in np.argwhere(m)[::7]:
            t = np.rint(np.array([i0, j0, k0]) + ob[b, i0, j0, k0, :3] / cell).astype(int)
            if np.all((t >= 0) & (t < 16)):
                assert cb[b, t[0], t[1], t[2]] == pytest.approx(1.0, abs=1e-3)
                landed += 1
    assert landed > 20


def _toy_catalog(tmp_path, n=32, box=64.0):
    import yaml
    from deepvoid.io import save_volume
    from deepvoid.volume import Volume
    labels = _blob_labels(n, 5)
    rng = np.random.default_rng(6)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    save_volume(Volume(rng.poisson(1.0, (n, n, n)).astype(np.float32), box, {"spacing": 3.0}),
                tmp_path / "d.npz", dtype="float32")
    spec = {"simulations": {"toy": {"box_size": box}},
            "datasets": {"m": {"file": "m.npz", "sim": "toy", "field": "mask"},
                         "d": {"file": "d.npz", "sim": "toy", "spacing": 3.0}}}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    return tmp_path / "catalog.yaml"


def _run_cfg(tmp_path, catalog, name, instances, **training):
    tr = {"crop": 8, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
          "val_batches": 1, "epochs": 1, "mixed_precision": False, "xla": False,
          "loss": {"name": "scce", "class_weights": None, "instances": instances}}
    tr.update(training)
    return {"name": name, "output": str(tmp_path / "runs"), "catalog": str(catalog),
            "data": {"inputs": ["d"], "labels": "m", "split": {"fractions": [0.5, 0.25, 0.25], "buffer": 0}},
            "model": {"depth": 2, "base_filters": 4}, "training": tr,
            "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}


def _assert_same_class_model(a, b):
    """Same weights up to float32 rounding. The scores get a looser tolerance: TensorFlow's default TF32
    convolutions on newer GPUs moved them by up to 3e-5 between two models with the same weights."""
    for x, y in zip(a.model.get_weights(), b.model.get_weights(), strict=True):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-6)
    np.testing.assert_allclose(a.predict(output="classes"), b.predict(output="classes"), rtol=0, atol=1e-3)


def test_tiny_runs_with_heads(tmp_path):
    """One short epoch with the heads, then one with the heads alone on a frozen copy;
    predict the heads and group them into voids."""
    pytest.importorskip("tensorflow")
    from deepvoid.catalog import Catalog
    from deepvoid.instances import group_instances
    from deepvoid.runs import Run
    from deepvoid.train import run
    catalog = _toy_catalog(tmp_path)
    ins = {"center_weight": 1.0, "weight": 0.5, "min_radius_mpc": 3.0, "sigma_mpc": 3.0}
    out = run(_run_cfg(tmp_path, catalog, "toy_heads", dict(ins, head="offset")))
    assert (out / "best_instances.keras").exists() and (out / "instances.json").exists()
    log = (out / "log.csv").read_text().splitlines()[0].split(",")
    assert {"val_offset_epe", "val_center_mse"} <= set(log)
    r = Run(out, Catalog(catalog))
    heads = r.predict(output="heads")
    assert heads.shape == (32, 32, 32, 4)
    void = r.predict(output="classes").argmax(-1) == VOID
    labels, info = group_instances(void, heads[..., 1:], 2.0, heatmap=heads[..., 0],
                                   threshold=-np.inf, kernel=3)
    assert labels.max() >= info["components"]
    with pytest.raises(ValueError, match="turn"):
        r.predict(output="heads", tta="flips")

    frozen = run(_run_cfg(tmp_path, catalog, "toy_heads_frozen", {**ins, "head": "offset", "freeze_backbone": True},
                          init_from=str(out),
                          early_stopping={"monitor": "val_offset_epe", "patience": 3, "min_delta": 0.0}))
    a, b = Run(out, Catalog(catalog)), Run(frozen, Catalog(catalog))
    # the class output is the init_from model's: frozen layers, copied weights
    _assert_same_class_model(a, b)


def test_tiny_runs_with_flow(tmp_path):
    """One short epoch with the flow head, one with the flow head alone on a frozen copy;
    predict the flow and group it into voids."""
    pytest.importorskip("tensorflow")
    from deepvoid.catalog import Catalog
    from deepvoid.instances import group_flow
    from deepvoid.runs import Run
    from deepvoid.train import run
    catalog = _toy_catalog(tmp_path)
    ins = {"weight": 1.0, "min_radius_mpc": 3.0}
    out = run(_run_cfg(tmp_path, catalog, "toy_flow", dict(ins)))
    assert (out / "best_instances.keras").exists()
    log = (out / "log.csv").read_text().splitlines()[0].split(",")
    assert {"val_flow_error", "val_flow_cosine"} <= set(log)
    r = Run(out, Catalog(catalog))
    flow = r.predict(output="heads")
    assert flow.shape == (32, 32, 32, 3)
    void = r.predict(output="classes").argmax(-1) == VOID
    labels, info = group_flow(void, flow, steps=10, step=0.5, min_voxels=5)
    assert labels.max() >= info["components"] or info["components"] == 0
    frozen = run(_run_cfg(tmp_path, catalog, "toy_flow_frozen", {**ins, "freeze_backbone": True},
                          init_from=str(out),
                          early_stopping={"monitor": "val_flow_error", "patience": 3, "min_delta": 0.0}))
    b = Run(frozen, Catalog(catalog))
    _assert_same_class_model(r, b)
