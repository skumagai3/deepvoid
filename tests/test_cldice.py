"""clDice term on the not-void mask: soft skeleton, the loss value, the config and a tiny run."""

import numpy as np
import pytest

from deepvoid.config import load_config
from deepvoid.labels import VOID


def _cfg(tmp_path, loss):
    import yaml
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"name": "x", "data": {"inputs": ["a"], "labels": "b"},
                                 "training": {"loss": loss}}))
    return p


def test_config_validation(tmp_path):
    cfg = load_config(_cfg(tmp_path, {"cldice": {"weight": 0.3}}))
    assert cfg["training"]["loss"]["cldice"] == {"weight": 0.3, "iterations": 5}
    assert load_config(_cfg(tmp_path, {}))["training"]["loss"]["cldice"] is None
    for bad in ({"cldice": {}}, {"cldice": {"weight": 0}}, {"cldice": {"weight": 0.3, "iterations": 0}},
                {"cldice": {"weight": 0.3, "iterations": 2.5}}, {"cldice": {"weight": 0.3, "other": 1}},
                {"name": "dice_scce", "cldice": {"weight": 0.3}}):
        with pytest.raises(ValueError):
            load_config(_cfg(tmp_path, bad))


def _wall(n=16, thickness=3, gap=False):
    """Void everywhere except one wall of the given thickness across the middle (x), optionally with a hole."""
    lab = np.zeros((n, n, n), np.int32)
    lab[n // 2 - thickness // 2: n // 2 - thickness // 2 + thickness] = 1
    if gap:
        lab[:, 6:10, 6:10] = VOID
    return lab


def test_soft_skeleton_of_a_wall_is_its_middle_plane():
    pytest.importorskip("tensorflow")
    from keras import ops
    from deepvoid.losses import soft_skeleton
    m = (_wall(thickness=3) != VOID).astype(np.float32)[None, ..., None]
    s = np.asarray(ops.convert_to_numpy(soft_skeleton(ops.convert_to_tensor(m), 5)))[0, ..., 0]
    assert np.allclose(s[8], 1.0) and np.allclose(np.delete(s, 8, axis=0), 0.0)


def test_cldice_values():
    """Zero for a perfect prediction; a thin wall left out costs far more than its share of voxels,
    because the skeleton counts a thin wall as much as a thick slab."""
    pytest.importorskip("tensorflow")
    from keras import ops
    from deepvoid.losses import cldice
    n = 24
    true = np.zeros((n, n, n), np.float32)
    true[2:9] = 1.0                    # a thick slab (7 cells)
    true[16] = 1.0                     # a thin wall (1 cell)
    pred = true.copy()
    pred[16] = 0.0                     # the thin wall missed
    t, p = ops.convert_to_tensor(true[None]), ops.convert_to_tensor(pred[None])
    assert float(ops.convert_to_numpy(cldice(t, t, 5))) == pytest.approx(0.0, abs=1e-6)
    cl = float(ops.convert_to_numpy(cldice(t, p, 5)))
    voxel = 1 - 2 * (true * pred).sum() / (true.sum() + pred.sum())
    assert voxel < 0.07 and cl > 0.25


def test_loss_gradient_and_serialization():
    pytest.importorskip("tensorflow")
    import keras
    import tensorflow as tf
    from deepvoid.losses import ClDiceSCCE, WeightedSCCE
    rng = np.random.default_rng(0)
    y = _wall()[None]
    logits = tf.Variable(rng.normal(size=(1, 16, 16, 16, 4)).astype(np.float32))
    loss = ClDiceSCCE(cldice_weight=0.5, iterations=3)
    with tf.GradientTape() as tape:
        val = loss(y, tf.nn.softmax(logits))
    g = tape.gradient(val, logits)
    assert np.isfinite(float(val)) and np.all(np.isfinite(g.numpy())) and float(tf.reduce_sum(tf.abs(g))) > 0
    base = WeightedSCCE()(y, tf.nn.softmax(logits))
    assert float(val) > float(base)
    again = keras.losses.deserialize(keras.losses.serialize(loss))
    assert again.cldice_weight == 0.5 and again.iterations == 3


def test_tiny_run_with_cldice(tmp_path):
    """Train one short epoch with clDice and thin-wall weights, score the test slab, reload."""
    pytest.importorskip("tensorflow")
    import yaml
    from deepvoid.io import save_volume
    from deepvoid.train import run
    from deepvoid.volume import Volume
    n, box = 32, 64.0
    rng = np.random.default_rng(3)
    labels = rng.choice(4, size=(n, n, n), p=[0.5, 0.25, 0.2, 0.05]).astype(np.uint8)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    save_volume(Volume(rng.poisson(1.0, (n, n, n)).astype(np.float32), box, {"spacing": 3.0}),
                tmp_path / "d.npz", dtype="float32")
    spec = {"simulations": {"toy": {"box_size": box}},
            "datasets": {"m": {"file": "m.npz", "sim": "toy", "field": "mask"},
                         "d": {"file": "d.npz", "sim": "toy", "spacing": 3.0}}}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    cfg = {"name": "toy_cldice", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["d"], "labels": "m", "split": {"fractions": [0.5, 0.25, 0.25], "buffer": 0}},
           "model": {"depth": 2, "base_filters": 4},
           "training": {"crop": 8, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
                        "val_batches": 1, "epochs": 1, "mixed_precision": False, "xla": False,
                        "loss": {"name": "scce", "class_weights": None,
                                 "thin_wall": {"thickness_mpc": 4.0, "weight": 3.0, "classes": ["wall"]},
                                 "cldice": {"weight": 0.3, "iterations": 2}}},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    out = run(cfg)
    assert (out / "test_scores.json").exists()
    import keras
    m = keras.models.load_model(out / "last.keras")
    assert m.loss.__class__.__name__ == "ClDiceSCCE"
