"""Line-of-sight channels: NumPy values, TensorFlow crop values, and how they turn with a crop."""

import numpy as np
import pytest

from deepvoid.geometry import distance_stats, line_of_sight_channels, relative_positions


def test_numpy_channels_and_stats():
    n, box = 16, 100.0
    g = line_of_sight_channels(np.arange(n), np.arange(n), np.arange(n), n, box, 0.0, 1.0)
    assert g.shape == (n, n, n, 4)
    norm = np.linalg.norm(g[..., :3], axis=-1)
    np.testing.assert_allclose(norm[1:, 1:, 1:], 1.0, rtol=1e-6)
    assert np.all(g[0, 0, 0, :3] == 0)                       # at the observer
    r = g[..., 3]
    np.testing.assert_allclose(r[3, 4, 0], np.hypot(3, 4) * box / n, rtol=1e-6)
    st = distance_stats(n, box)
    np.testing.assert_allclose(st["r_mean"], r.mean(), rtol=1e-6)
    np.testing.assert_allclose(st["r_std"], r.std(), rtol=1e-5)
    # a slab only, and an observer elsewhere (positions wrap into its octant)
    st2 = distance_stats(n, box, (slice(0, 5), slice(None), slice(None)), chunk=2)
    np.testing.assert_allclose(st2["r_mean"], r[:5].mean(), rtol=1e-6)
    x, _, _ = relative_positions(np.array([0]), 0, 0, n, box, observer=(10.0, 0, 0))
    assert x[0] == pytest.approx(90.0)
    with pytest.raises(ValueError):
        line_of_sight_channels([0], [0], [0], n, box, 0.0, 0.0)
    # without the distance: the same unit vectors, three channels
    g3 = line_of_sight_channels(np.arange(n), np.arange(n), np.arange(n), n, box, 0.0, 1.0,
                                distance=False)
    assert g3.shape == (n, n, n, 3)
    np.testing.assert_array_equal(g3, g[..., :3])


def test_sampler_without_distance_gives_the_unit_vectors_only():
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    n, box, crop = 24, 120.0, 8
    los = {"n": n, "box_size": box, "observer": (0, 0, 0), **distance_stats(n, box)}
    x = np.zeros((n, n, n, 2), np.float32)
    labels = np.zeros((n, n, n), np.uint8)
    region = Region("train", 0, 0, n)
    for rotate in (False, True):
        four = CropSampler([x], [labels], region, crop=crop, batch_size=4, rotate=rotate,
                           seed=3, line_of_sight=los)
        three = CropSampler([x], [labels], region, crop=crop, batch_size=4, rotate=rotate,
                            seed=3, line_of_sight={**los, "distance": False})
        a, b = np.asarray(four[0][0]), np.asarray(three[0][0])
        assert a.shape[-1] == 6 and b.shape[-1] == 5
        np.testing.assert_array_equal(a[..., :5], b)      # same crops, same turns


def test_sampler_channels_match_numpy_and_turn_with_the_crop():
    tf = pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    n, box, crop = 24, 120.0, 8
    st = distance_stats(n, box)
    los = {"n": n, "box_size": box, "observer": (0, 0, 0), **st}
    x = np.zeros((n, n, n, 2), np.float32)
    labels = np.zeros((n, n, n), np.uint8)
    region = Region("train", 0, 0, n)
    plain = CropSampler([x], [labels], region, crop=crop, batch_size=6, rotate=False,
                        seed=3, line_of_sight=los)
    xb, _ = plain[0]
    xb = np.asarray(xb)
    assert xb.shape == (6, crop, crop, crop, 6)
    # find each crop's origin from its distance channel and compare with NumPy
    full = line_of_sight_channels(np.arange(n), np.arange(n), np.arange(n), n, box,
                                  st["r_mean"], st["r_std"])
    for b in range(len(xb)):
        # channels travel as float16 in the sampler (~3 significant digits)
        hits = np.argwhere(np.all(np.isclose(full, xb[b, 0, 0, 0, 2:], atol=3e-3), axis=-1))
        ok = False
        for o in hits:
            if np.all(o + crop <= n):
                ref = full[o[0]:o[0] + crop, o[1]:o[1] + crop, o[2]:o[2] + crop]
                if np.allclose(ref, xb[b, ..., 2:], atol=2e-3):
                    ok = True
                    break
        assert ok, f"crop {b} does not match the NumPy channels"
    # after any of the 48 symmetries, r_hat is still the direction in which r grows
    turned = CropSampler([x], [labels], region, crop=crop, batch_size=8, rotate=True,
                         seed=5, line_of_sight=los)
    for idx in range(6):
        xb, _ = turned[idx]
        xb = np.asarray(xb, np.float64)
        r = xb[..., 5] * st["r_std"] + st["r_mean"]
        cell = box / n
        grad = np.stack([np.gradient(r, cell, axis=a) for a in (1, 2, 3)], axis=-1)
        gn = grad / np.linalg.norm(grad, axis=-1, keepdims=True)
        inner = (slice(None), slice(1, -1), slice(1, -1), slice(1, -1))
        far = r[inner] > 4 * cell
        cos = np.sum(gn[inner] * xb[..., 2:5][inner], axis=-1)[far]
        assert cos.min() > 0.99, f"batch {idx}: r_hat does not follow the turned crop"


def test_sampler_refuses_wrong_grid():
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    x = np.zeros((16, 16, 16), np.float32)
    with pytest.raises(ValueError, match="differs"):
        CropSampler([x], [np.zeros((16, 16, 16), np.uint8)], Region("t", 0, 0, 16), crop=8,
                    line_of_sight={"n": 32, "box_size": 1.0, "r_mean": 0.0, "r_std": 1.0})


def test_predict_volume_appends_extra_channels():
    from functools import partial
    from deepvoid.predict import predict_volume
    n, box = 16, 80.0
    x = np.random.default_rng(0).random((n, n, n, 2)).astype(np.float32)
    extra = partial(line_of_sight_channels, n=n, box_size=box, r_mean=0.0, r_std=1.0)
    seen = []

    def fn(b):            # class scores that copy the distance channel, to check placement
        seen.append(b.shape[-1])
        out = np.zeros(b.shape[:4] + (4,), np.float32)
        out[..., 0] = b[..., 5]
        return out
    scores = predict_volume(fn, x, crop=8, margin=2, batch_size=3, extra_channels=extra)
    assert set(seen) == {6}
    full = line_of_sight_channels(np.arange(n), np.arange(n), np.arange(n), n, box, 0.0, 1.0)
    np.testing.assert_allclose(scores[..., 0], full[..., 3], rtol=1e-5)
    with pytest.raises(ValueError, match="test-time"):
        predict_volume(fn, x, crop=8, margin=2, tta="flips", extra_channels=extra)


def test_normalized_smoothing_and_shifted_labels():
    from types import SimpleNamespace
    from deepvoid.inputs import shifted_labels, smooth_field, smoothing_edges
    ones = np.ones((12, 12, 12), np.float32)
    np.testing.assert_allclose(smooth_field(ones, 2.0, "normalized"), 1.0, rtol=1e-5)
    np.testing.assert_allclose(smooth_field(ones, 2.0, "wrap"), 1.0, rtol=1e-5)
    f = np.zeros((12, 12, 12), np.float32)
    f[0] = 1.0                                     # mass on one face only
    assert smooth_field(f, 1.5, "wrap")[-1].max() > 0.05        # wraps to the far face
    assert smooth_field(f, 1.5, "normalized")[-1].max() < 1e-6   # does not
    assert smoothing_edges({"rsd": "radial"}) == "normalized"
    assert smoothing_edges({"rsd": True}) == "wrap" and smoothing_edges({}) == "wrap"
    with pytest.raises(ValueError):
        smooth_field(f, 1.0, "reflect")
    y = np.arange(4 ** 3).reshape(4, 4, 4)
    infos = {"a": {}, "b": {"grid_shift_cells": [0, 2, 2]}, "c": {"grid_shift_cells": [0, 2, 2]}}
    cat = SimpleNamespace(info=lambda n: infos[n])
    out = shifted_labels(cat, ["a", "b", "c"], [y, y, y])
    assert out[0] is y and out[1] is out[2]
    np.testing.assert_array_equal(out[1], np.roll(y, (0, 2, 2), axis=(0, 1, 2)))


def test_config_line_of_sight_rules():
    from types import SimpleNamespace
    from deepvoid.config import check_line_of_sight, load_config, los_swap
    infos = {"r3": {"rsd": "radial", "observer": [0, 0, 0]},
             "r3s": {"rsd": "radial", "observer": [0, 0, 0], "grid_shift_cells": [0, 8, 8]},
             "bad": {"rsd": "radial", "grid_shift_cells": [8, 0, 0]},
             "z3": {"rsd": True, "los_axis": 2}, "real": {}}
    cat = SimpleNamespace(info=lambda n: infos[n])

    def cfg(inputs, los=None, **training):
        return load_config({"name": "t", "data": {"inputs": inputs, "labels": "m",
                                                  "line_of_sight": los},
                            "training": training})
    check_line_of_sight(cfg(["r3", "r3s"], {}), cat)                      # all 48 symmetries
    assert cfg(["r3"], {})["data"]["line_of_sight"]["observer"] == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="set data.line_of_sight"):
        check_line_of_sight(cfg(["r3"]), cat)
    with pytest.raises(ValueError, match="every input"):
        check_line_of_sight(cfg(["r3", "real"], {}), cat)
    with pytest.raises(ValueError, match="observer"):
        check_line_of_sight(cfg(["r3"], {"observer": [1, 0, 0]}), cat)
    with pytest.raises(ValueError, match="split axis"):
        check_line_of_sight(cfg(["bad"], {}), cat)
    with pytest.raises(ValueError, match="rotate"):
        check_line_of_sight(cfg(["z3"]), cat)                             # plane-parallel unchanged
    assert los_swap(cfg(["r3"], {}), cat, "r3") is None
    with pytest.raises(ValueError):
        load_config({"name": "t", "data": {"inputs": ["r3"], "labels": "m",
                                           "line_of_sight": {"distance": 3}}})


@pytest.mark.parametrize("variant", ["channels", "no channels", "conditioned",
                                     "conditioned, no distance, wedges",
                                     "conditioned, no distance"])
def test_tiny_radial_run_end_to_end(tmp_path, variant):
    """Train one short epoch on radial views, score the test slab, predict with Pretrained.

    Variants: line-of-sight channels at the input; no channels (the
    no-line-of-sight baseline, ``channels: false``); channels plus
    line-of-sight conditioning in every block; the same with the unit
    vectors only (``distance: false``); and that on the wedge split
    (``split.method: wedges``), where the test wedge is checked too.
    """
    pytest.importorskip("tensorflow")
    import json
    import yaml
    from deepvoid import Catalog
    from deepvoid.io import save_volume
    from deepvoid.pretrained import Pretrained
    from deepvoid.train import run
    from deepvoid.volume import Volume
    n, box = 64, 128.0
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, (n, n, n)).astype(np.uint8)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    for name in ("a", "b"):
        save_volume(Volume(rng.random((n, n, n)).astype(np.float32) + 0.1, box, {}),
                    tmp_path / f"{name}.npz", dtype="float32")
    spec = {"simulations": {"toy": {"box_size": box}},
            "datasets": {"m": {"file": "m.npz", "sim": "toy", "field": "mask"},
                         "t/L3/rad": {"file": "a.npz", "sim": "toy", "spacing": 3.0,
                                      "rsd": "radial", "observer": [0, 0, 0]},
                         "t/L3/rad-shift": {"file": "b.npz", "sim": "toy", "spacing": 3.0,
                                            "rsd": "radial", "observer": [0, 0, 0],
                                            "grid_shift_cells": [0, 32, 32]}}}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    cfg = {"name": "toy_radial", "output": str(tmp_path / "runs"),
           "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["t/L3/rad", "t/L3/rad-shift"], "labels": "m",
                    "split": {"buffer": 2, "fractions": [0.5, 0.25, 0.25],
                              "method": "wedges" if variant.endswith("wedges") else "slabs"},
                    "smoothing": {"sigma_spacing": 0.5},
                    "line_of_sight": {"observer": [0, 0, 0], "channels": variant != "no channels",
                                      "distance": "no distance" not in variant}},
           "model": {"depth": 2, "base_filters": 4,
                     "los_conditioning": ({"blocks": "all", "units": 4} if variant.startswith("conditioned")
                                          else None)},
           "training": {"crop": 16, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
                        "val_batches": 1, "epochs": 1, "mixed_precision": False, "xla": False},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    out = run(cfg)
    norms = json.loads((out / "normalization.json").read_text())
    los = norms["#line_of_sight"]
    assert los["n"] == n and los["box_size"] == box and los["r_std"] > 0
    scores = json.loads((out / "test_scores.json").read_text())
    assert set(scores) == {"t/L3/rad", "t/L3/rad-shift"}
    split = json.loads((out / "split.json").read_text())
    if variant.endswith("wedges"):
        from deepvoid.split import Wedge, load_split
        regions = load_split(split)
        assert all(isinstance(r, Wedge) for r in regions.values())
        test = regions["test"].mask(n)
        # every test voxel scored, in each view's own frame (the shifted view's wedge is rolled)
        assert sum(scores["t/L3/rad"]["confusion_matrix"], []) and \
            np.array(scores["t/L3/rad"]["confusion_matrix"]).sum() == test.sum()
        assert np.array(scores["t/L3/rad-shift"]["confusion_matrix"]).sum() == test.sum()
    else:
        assert "kind" not in split["test"]
    for result in scores.values():
        subsets = result["subsets"]
        assert set(subsets) == {"box_edge_0-10", "box_edge_10-20", "box_edge_>=20"}
        # The subsets partition the test slab: their confusion matrices add up.
        total = sum(np.array(v["confusion_matrix"]) for v in subsets.values())
        np.testing.assert_array_equal(total, np.array(result["confusion_matrix"]))
        assert abs(sum(v["share_of_test_voxels"] for v in subsets.values()) - 1) < 1e-9
    model = Pretrained.from_run(out, Catalog(tmp_path / "catalog.yaml"), inputs=["t/L3/rad"])
    assert model.info["smoothing_edges"] == "normalized"
    assert model.periodic_default() is False      # radial views: crops stay inside the box
    field = rng.random((n, n, n)).astype(np.float32) + 0.1
    if variant == "no channels":
        assert model.info["line_of_sight"] is None and model.model.input_shape[-1] == 2
        with pytest.raises(ValueError, match="no line-of-sight channels"):
            model.predict(field, box, 3.0, observer=(10.0, 0.0, 0.0))
        p = model.predict(field, box, 3.0)
    else:
        assert model.info["line_of_sight"]["observer"] == [0.0, 0.0, 0.0]
        with_distance = "no distance" not in variant
        assert model.info["line_of_sight"]["distance"] is with_distance
        assert los["distance"] is with_distance
        assert model.model.input_shape[-1] == (6 if with_distance else 5)
        if variant.startswith("conditioned"):
            assert {"los_embedding", "enc0_film1", "bottom_film2", "dec0_film2"} <= {
                l.name for l in model.model.layers}
        p = model.predict(field, box, 3.0, observer=(10.0, 0.0, 0.0))
    assert p.shape == (n, n, n, 4)
    np.testing.assert_allclose(p.sum(-1), 1.0, rtol=1e-3)


def test_face_distance_masks():
    """Bands partition the box; distances are to the planes through the observer."""
    from deepvoid.geometry import face_distance_masks
    n, box = 20, 20.0                      # cell 1, grid point i at i
    m = face_distance_masks(n, box, (0, 3, 6))
    assert list(m) == ["0-3", "3-6", ">=6"]
    total = sum(v.astype(int) for v in m.values())
    assert (total == 1).all()
    # Corner observer: point (10, 10, 10) is 10 from every face; (2, 10, 10) is 2 from x = 0;
    # (18, 10, 10) is 2 from x = 20 (the same plane as x = 0); (10, 10, 4) is 4 from z = 0.
    assert m[">=6"][10, 10, 10] and m["0-3"][2, 10, 10] and m["0-3"][18, 10, 10]
    assert m["3-6"][10, 10, 4]
    # Observer moved to x = 5: the plane in x is now at x = 5.
    m = face_distance_masks(n, box, (0, 3, 6), observer=(5.0, 0.0, 0.0))
    assert m["0-3"][6, 10, 10] and m[">=6"][15, 10, 10]
    # Brute force against the per-point minimum distance.
    rng = np.random.default_rng(0)
    obs = (3.0, 7.0, 11.0)
    m = face_distance_masks(n, box, (0, 2.5, 5), observer=obs)
    for _ in range(200):
        p = rng.integers(0, n, 3)
        rel = (p * 1.0 - np.array(obs)) % box
        d = np.minimum(rel, box - rel).min()
        key = "0-2.5" if d < 2.5 else ("2.5-5" if d < 5 else ">=5")
        assert m[key][tuple(p)]
    import pytest as _pytest
    with _pytest.raises(ValueError):
        face_distance_masks(n, box, (1, 3))


def test_config_los_conditioning_and_channels_rules():
    from deepvoid.config import load_config
    from deepvoid.inputs import n_channels

    def cfg(los=None, model=None):
        return load_config({"name": "t", "data": {"inputs": ["r"], "labels": "m", "line_of_sight": los},
                            "model": {"depth": 5, **(model or {})}})
    c = cfg({"channels": False})
    assert c["data"]["line_of_sight"] == {"channels": False, "distance": True,
                                          "observer": [0.0, 0.0, 0.0]}
    assert n_channels({"sigma_spacing": 0.5}, c["data"]["line_of_sight"]) == 2
    assert n_channels({"sigma_spacing": 0.5}, cfg({})["data"]["line_of_sight"]) == 6
    assert n_channels({"sigma_spacing": 0.5}, cfg({"distance": False})["data"]["line_of_sight"]) == 5
    c = cfg({}, {"los_conditioning": {"blocks": "all"}})["model"]["los_conditioning"]
    assert c["blocks"] == ["enc0", "enc1", "enc2", "enc3", "bottom", "dec0", "dec1", "dec2", "dec3"]
    assert c["units"] == 32
    assert cfg({}, {"los_conditioning": {"blocks": ["enc0", "bottom"], "units": 8}})
    for los, model, match in [({"channels": False}, {"los_conditioning": {"blocks": "all"}}, "with channels"),
                              (None, {"los_conditioning": {"blocks": "all"}}, "with channels"),
                              ({}, {"los_conditioning": {"blocks": ["enc4"]}}, "blocks"),
                              ({}, {"los_conditioning": {"units": 8}}, "null or"),
                              ({}, {"los_conditioning": {"blocks": "all"}, "conditioning": {"units": 8}},
                               "cannot be combined"),
                              ({}, {"los_conditioning": {"blocks": "all"}, "arch": "unetr"}, "unetr"),
                              ({"channels": "no"}, None, "true or false"),
                              ({"distance": "no"}, None, "true or false"),
                              ({"channels": False, "distance": False}, None, "needs channels")]:
        with pytest.raises(ValueError, match=match):
            cfg(los, model)


def test_los_conditioned_unet_starts_as_the_plain_one_and_reads_the_channels():
    pytest.importorskip("tensorflow")
    import keras
    from deepvoid.models import copy_weights, unet3d
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 16, 16, 16, 6)).astype(np.float32)
    plain = unet3d(depth=3, base_filters=4, in_channels=6)
    cond = unet3d(depth=3, base_filters=4, in_channels=6,
                  los_conditioning={"blocks": ["enc0", "bottom", "dec1"], "units": 4})
    copy_weights(plain, cond)
    np.testing.assert_allclose(cond.predict(x, verbose=0), plain.predict(x, verbose=0), atol=1e-6)
    # With a FiLM layer switched on, changing only the line-of-sight channels changes the
    # output, and the change starts at the conditioned block.
    film = cond.get_layer("bottom_film1")
    k, b = film.proj.kernel, film.proj.bias
    film.proj.kernel.assign(rng.normal(size=k.shape).astype(np.float32))
    x2 = x.copy()
    x2[..., 2:] = rng.normal(size=x2[..., 2:].shape)
    differs = np.abs(cond.predict(x, verbose=0) - cond.predict(x2, verbose=0)).max()
    assert differs > 1e-4
    # Saving and loading keep the custom layers and the output.
    path = "/tmp/los_cond_test.keras"
    cond.save(path)
    back = keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(back.predict(x, verbose=0), cond.predict(x, verbose=0), atol=1e-6)


def test_data_device_choice():
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import AUTO_GPU_SHARE, resolve_data_device
    gib = 2 ** 30
    assert resolve_data_device("auto", 1 * gib, "/GPU:0", total=15 * gib) == "/GPU:0"
    assert resolve_data_device("auto", 4 * gib, "/GPU:0", total=15 * gib) == "/CPU:0"     # T4, subhalos
    assert resolve_data_device("auto", 4 * gib, "/GPU:0", total=22 * gib) == "/GPU:0"     # L4
    assert resolve_data_device("auto", 4 * gib, "/GPU:0", total=None) == "/GPU:0"         # unknown: as before
    assert resolve_data_device("gpu", 40 * gib, "/GPU:0", total=15 * gib) == "/GPU:0"
    assert resolve_data_device("cpu", 1, "/GPU:0", total=15 * gib) == "/CPU:0"
    assert resolve_data_device("gpu", 1, "/CPU:0") == "/CPU:0"                            # no GPU
    assert 0 < AUTO_GPU_SHARE < 1
    with pytest.raises(ValueError, match="data_device"):
        resolve_data_device("disk", 1, "/GPU:0")


@pytest.mark.parametrize("with_los", [False, True])
def test_batches_do_not_depend_on_where_the_data_is(with_los):
    """Crops cut where the data lives, the rest where the model runs: the same batches."""
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import wedge_split
    n, crop = 32, 8
    rng = np.random.default_rng(0)
    x = rng.random((n, n, n, 2)).astype(np.float32)
    lab = rng.integers(0, 4, (n, n, n)).astype(np.uint8)
    los = {"n": n, "box_size": 64.0, "observer": (0, 0, 0), **distance_stats(n, 64.0), "distance": False} \
        if with_los else None
    region = wedge_split(n, buffer=0)["train"]
    a, b = (CropSampler([x, x], [lab, lab], region, crop=crop, batch_size=4, steps_per_epoch=3,
                        rotate=True, seed=5, line_of_sight=los, data_device=d) for d in ("gpu", "cpu"))
    assert b.data_device == "/CPU:0"
    for i in range(3):
        (xa, ya), (xb, yb) = a[i], b[i]
        np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))
        np.testing.assert_array_equal(np.asarray(ya), np.asarray(yb))
        import tensorflow as tf
        np.testing.assert_array_equal(np.asarray(xa), np.asarray(a.batch(tf.constant([5, i], tf.int64))[0]))


def test_batches_by_global_step_match_epoch_indexing():
    """batches(first, last) gives, in order, the batches __getitem__ gives epoch by epoch,
    including a curriculum's per-epoch input mix; a resumed run starts at the right step."""
    pytest.importorskip("tensorflow")
    from deepvoid.pipeline import CropSampler
    from deepvoid.split import Region
    n, crop, steps = 24, 8, 3
    rng = np.random.default_rng(1)
    xs = [rng.random((n, n, n, 1)).astype(np.float32) for _ in range(2)]
    lab = rng.integers(0, 4, (n, n, n)).astype(np.uint8)
    s = CropSampler(xs, [lab, lab], Region("train", 0, 0, n), crop=crop, batch_size=2,
                    steps_per_epoch=steps, rotate=True, seed=9,
                    curriculum={"start": [9.0, 1.0], "end": [1.0, 9.0], "epochs": 3})
    expected = []
    for epoch in range(4):
        s.set_epoch(epoch)
        expected += [s[i] for i in range(steps)]
    got = list(s.batches(0, 4 * steps))
    resumed = list(s.batches(2 * steps, 4 * steps))
    for (xa, ya), (xb, yb) in zip(expected, got):
        np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))
        np.testing.assert_array_equal(np.asarray(ya), np.asarray(yb))
    for (xa, _), (xb, _) in zip(expected[2 * steps:], resumed):
        np.testing.assert_array_equal(np.asarray(xa), np.asarray(xb))
