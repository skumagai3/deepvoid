"""Residual blocks, attention gates, bottleneck attention and external attention: config checks,
model checks and tiny runs."""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import ndimage

from deepvoid import Catalog
from deepvoid.config import load_config
from deepvoid.io import save_volume
from deepvoid.volume import Volume

N, BOX = 32, 64.0
COARSE = Path(__file__).parents[1] / "configs" / "research" / "coarse"
BASELINE = "n256_galaxies_lum_light_noweights_wide_L3to15_dense2_cond_all_nodist_wedges_middle"
# Trainable weights of each arm at 256^3 (6 input channels, 3 of them line of sight),
# counted from the layer formulas; the built models must agree.
ARMS = {"": 1_451_124, "w32": 5_699_652, "res": 1_473_428, "res_w32": 5_787_268, "deepsup": 1_452_032,
        "gates": 1_502_518, "gatesfull": 1_574_968, "gates_deepsup": 1_503_426, "bottleattn": 1_649_396,
        "extattn": 1_500_660}


def arm_config(tag):
    name = BASELINE if not tag else BASELINE.replace("_wide_L3to15", f"_wide_{tag}_L3to15")
    return COARSE / f"{name}.yaml"


def test_config_checks():
    raw = yaml.safe_load(arm_config("gates").read_text())
    assert load_config(raw)["model"]["attention_gates"] == {"levels": [1, 2], "gates_per_skip": 1,
                                                          "output_transform": False}
    for bad in ({"attention_gates": {"levels": [3]}}, {"attention_gates": {}}, {"attention_gates": {"levels": [1, 1]}},
                {"attention_gates": {"levels": [1], "gates_per_skip": 0}}, {"residual": 1},
                {"bottleneck_attention": {"heads": 3}}, {"bottleneck_attention": {"blocks": 0}},
                {"external_attention": {"memory": 0}}, {"external_attention": 64}):
        r = copy.deepcopy(raw)
        r["model"].update(bad)
        with pytest.raises(ValueError):
            load_config(r)
    for bad in ({"attention_gates": {"levels": [1], "other": 1}}, {"bottleneck_attention": {"other": 1}},
                {"external_attention": {"other": 1}}):
        r = copy.deepcopy(raw)
        r["model"].update(bad)
        with pytest.raises(KeyError):
            load_config(r)
    plain = load_config(arm_config(""))["model"]
    assert plain["residual"] is False and plain["attention_gates"] is None and plain["bottleneck_attention"] is None
    assert plain["external_attention"] is None
    assert load_config(arm_config("extattn"))["model"]["external_attention"] == {"memory": 64}


def test_upsampling_matches_trilinear():
    pytest.importorskip("keras")
    from deepvoid.models.unet import upsample2_linear
    rng = np.random.default_rng(0)
    a = rng.normal(size=(2, 3, 4, 5, 1))
    out = upsample2_linear(a, xp=np)
    ref = a
    for axis in (1, 2, 3):                          # PyTorch's align_corners=False, one axis at a time
        n = ref.shape[axis]
        src = np.clip((np.arange(2 * n) + 0.5) / 2 - 0.5, 0, n - 1)
        i0 = np.floor(src).astype(int)
        w = (src - i0).reshape([-1 if d == axis else 1 for d in range(5)])
        ref = (1 - w) * np.take(ref, i0, axis) + w * np.take(ref, np.minimum(i0 + 1, n - 1), axis)
    np.testing.assert_allclose(out, ref, atol=1e-12)


def test_built_weight_counts():
    """Each arm as configured: the trainable weights agree with the layer formulas."""
    pytest.importorskip("tensorflow")
    from deepvoid.models import build_model
    for tag, expected in ARMS.items():
        model = build_model(load_config(arm_config(tag))["model"], in_channels=6, n_los=3)
        n = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
        print(f"{tag or 'baseline'}: {n:,} trainable weights ({n / ARMS[''] :.3f} times the baseline)")
        assert n == expected, (tag, n, expected)


def test_options_off_leave_the_model_unchanged():
    """With the four options off, layer names and weight shapes are those of the plain U-Net."""
    pytest.importorskip("tensorflow")
    from deepvoid.models import unet3d
    kw = dict(depth=3, base_filters=4, in_channels=5, los_conditioning={"blocks": ["enc0", "enc1", "bottom", "dec0", "dec1"], "units": 4}, n_los=3)
    a = unet3d(**kw)
    b = unet3d(**kw, residual=False, attention_gates=None, bottleneck_attention=None, external_attention=None)
    assert [l.name for l in a.layers] == [l.name for l in b.layers]
    assert [w.shape for w in a.weights] == [w.shape for w in b.weights]


def test_starts():
    """The bottleneck blocks start as the identity; the gates start at 0.5 everywhere."""
    pytest.importorskip("tensorflow")
    import keras
    import tensorflow as tf
    from deepvoid.models import copy_weights, unet3d
    keras.utils.set_random_seed(0)
    x = tf.random.normal((2, 16, 16, 16, 2))
    plain = unet3d(depth=3, base_filters=8, in_channels=2)
    attn = unet3d(depth=3, base_filters=8, in_channels=2, bottleneck_attention={"blocks": 1, "heads": 4, "mlp_ratio": 4})
    _, skipped = copy_weights(plain, attn)
    assert skipped == ["bottom_attn1"]
    np.testing.assert_allclose(plain(x), attn(x), atol=1e-5)
    ext = unet3d(depth=3, base_filters=8, in_channels=2, external_attention={"memory": 16})
    _, skipped = copy_weights(plain, ext)
    assert skipped == ["bottom_ea_in", "bottom_ea_keys", "bottom_ea_values", "bottom_ea_out", "bottom_ea_bn"]
    np.testing.assert_allclose(plain(x), ext(x), atol=1e-5)

    gated = unet3d(depth=3, base_filters=8, in_channels=2,
                   attention_gates={"levels": [0, 1], "gates_per_skip": 2, "output_transform": True})
    for name in ("gate0a_alpha", "gate1b_alpha"):
        probe = keras.Model(gated.input, gated.get_layer(name).output)
        alpha = np.asarray(probe(x))
        assert alpha.shape[1] == (8 if name.startswith("gate0") else 4)
        np.testing.assert_allclose(alpha, 0.5, atol=1e-6)
    res = unet3d(depth=3, base_filters=8, in_channels=2, residual=True)
    assert {"enc0_short_conv", "bottom_add", "dec0_short_bn"} <= {l.name for l in res.layers}


def test_save_and_load(tmp_path):
    """A model with all four options comes back from a .keras file with the same outputs."""
    pytest.importorskip("tensorflow")
    import keras
    import tensorflow as tf
    from deepvoid.models import load_model, unet3d
    keras.utils.set_random_seed(1)
    x = tf.random.normal((1, 16, 16, 16, 2))
    model = unet3d(depth=3, base_filters=8, in_channels=2, residual=True,
                   attention_gates={"levels": [0, 1], "gates_per_skip": 1, "output_transform": False},
                   bottleneck_attention={"blocks": 1, "heads": 4, "mlp_ratio": 4},
                   external_attention={"memory": 16})
    rng = np.random.default_rng(2)
    for w in model.trainable_weights:               # move every weight off its starting value
        w.assign(w + 0.05 * rng.normal(size=w.shape).astype("float32"))
    model.save(tmp_path / "m.keras")
    again = load_model(tmp_path / "m.keras")
    np.testing.assert_allclose(model(x), again(x), atol=1e-5)
    # the gates now pass some voxels more than others
    probe = keras.Model(model.input, model.get_layer("gate0_alpha").output)
    assert np.asarray(probe(x)).std() > 1e-4


def _toy(tmp_path):
    """A random field, its classes (by density quantile) and a catalog with two views of it."""
    rng = np.random.default_rng(3)
    f = ndimage.gaussian_filter(rng.normal(size=(N, N, N)), 2.0, mode="wrap")
    density = np.exp(1.5 * f / f.std()).astype(np.float32)
    labels = np.digitize(f, np.quantile(f, [0.6, 0.85, 0.98])).astype(np.uint8)
    save_volume(Volume(labels, BOX, {}), tmp_path / "m.npz")
    datasets = {"m": {"file": "m.npz", "sim": "toy", "field": "mask"}}
    for view, file, shift in (("d/L3", "d.npz", (0, 0, 0)), ("d/L3/shift", "d_shift.npz", (0, 16, 16))):
        grid = np.roll(rng.poisson(density), shift, axis=(0, 1, 2)).astype(np.float32)
        save_volume(Volume(grid, BOX, {}), tmp_path / file, dtype="float32")
        datasets[view] = {"file": file, "sim": "toy", "spacing": 3.0, "rsd": "radial",
                          "observer": [0, 0, 0], "grid_shift_cells": list(shift)}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump({"simulations": {"toy": {"box_size": BOX}},
                                                           "datasets": datasets}))
    return Catalog(tmp_path / "catalog.yaml")


@pytest.mark.parametrize("tag, model", [
    ("gates_deepsup", {"deep_supervision": True, "attention_gates": {"levels": [0]}}),
    ("gatesfull_res", {"residual": True, "attention_gates": {"levels": [0], "gates_per_skip": 2, "output_transform": True}}),
    ("bottleattn", {"bottleneck_attention": {"blocks": 1, "heads": 4, "mlp_ratio": 4}}),
    ("extattn", {"external_attention": {"memory": 8}}),
])
def test_tiny_runs(tmp_path, tag, model):
    """One short epoch on two views in radial redshift space with line-of-sight FiLM, as the screen trains."""
    pytest.importorskip("tensorflow")
    from deepvoid.runs import Run
    from deepvoid.train import run
    catalog = _toy(tmp_path)
    cfg = {"name": f"toy_{tag}", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["d/L3", "d/L3/shift"], "labels": "m",
                    "split": {"buffer": 0, "fractions": [0.66, 0.17, 0.17], "method": "wedges"},
                    "smoothing": {"sigma_spacing": 0.5, "keep_raw": True}, "extra_channels": ["wide"],
                    "line_of_sight": {"observer": [0, 0, 0], "distance": False}},
           "model": {"depth": 2, "base_filters": 4, "los_conditioning": {"blocks": "all", "units": 4}, **model},
           "training": {"crop": 8, "val_crop": 4, "batch_size": 2, "steps_per_epoch": 2, "val_batches": 1,
                        "epochs": 1, "curriculum": {"start": [2, 1], "end": [2, 1], "epochs": 1},
                        "early_stopping": {"monitor": "val_mcc"}, "loss": {"name": "scce", "class_weights": None}},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    out = run(cfg)
    assert (out / "test_scores.json").exists() and (out / "best.keras").exists()
    probs = Run(out, catalog).predict("d/L3")
    assert probs.shape == (N, N, N, 4) and np.isfinite(probs).all()
    np.testing.assert_allclose(probs.sum(-1), 1, atol=1e-3)
