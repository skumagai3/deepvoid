"""Extra input channels from grids of the same galaxies (data.extra_channels)."""

import numpy as np
import pytest
import yaml

from deepvoid import Catalog
from deepvoid.config import DEFAULTS, check_extra_channels
from deepvoid.inputs import build, channels, n_channels, smooth_field, weighted_mean
from deepvoid.io import save_volume
from deepvoid.volume import Volume

N = 16
SMOOTH = {"sigma_spacing": 0.5, "keep_raw": True}


def _catalog(tmp_path, color=None, radial=False):
    rng = np.random.default_rng(0)
    count = rng.poisson(0.3, (N, N, N)).astype(np.float32)
    light = count * rng.uniform(0.1, 3.0, (N, N, N)).astype(np.float32)
    color = rng.uniform(0.2, 1.0, (N, N, N)) if color is None else np.full((N, N, N), color)
    grids = {"light": light, "count": count, "color": (light * color).astype(np.float32)}
    meta = {"spacing": 4.0, **({"rsd": "radial"} if radial else {})}
    for key, data in grids.items():
        save_volume(Volume(data, 64.0, dict(meta)), tmp_path / f"{key}.npz", dtype="float32")
    spec = {"datasets": {
        "light": {"file": "light.npz", "field": "density", "weights": "luminosity", **meta,
                  "extra": {"counts": "count", "color": "color"}},
        "count": {"file": "count.npz", "field": "density", "weights": "count", **meta},
        "color": {"file": "color.npz", "field": "density", "weights": "luminosity x color", **meta},
        "plain": {"file": "count.npz", "field": "density", "weights": "count", **meta},
    }}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(spec))
    return Catalog(tmp_path / "c.yaml"), grids


def test_no_extra_unchanged(tmp_path):
    c, _ = _catalog(tmp_path)
    assert list(channels(c, "light", SMOOTH)) == ["light", "light#smooth"]
    assert list(channels(c, "light", SMOOTH, [])) == ["light", "light#smooth"]
    assert n_channels(SMOOTH) == 2 and n_channels(SMOOTH, extra=None) == 2


def test_channel_order_and_count(tmp_path):
    c, grids = _catalog(tmp_path)
    ch = channels(c, "light", SMOOTH, ["counts", "color"])
    assert list(ch) == ["light", "light#smooth", "light#counts", "light#counts#smooth", "light#color"]
    assert np.array_equal(ch["light#counts"], grids["count"])
    assert n_channels(SMOOTH, extra=["counts", "color"]) == 5
    assert n_channels(SMOOTH, extra=["color"]) == 3
    assert n_channels({"sigma_spacing": 0.5, "keep_raw": False}, extra=["counts"]) == 2
    norms = {}
    x = build(c, "light", SMOOTH, norms, np.ones((N, N, N), bool), extra=["counts", "color"])
    assert x.shape == (N, N, N, 5)
    assert norms["light#color"]["kind"] == "standard"
    assert "kind" not in norms["light#counts"]                     # log-standardized like densities
    y = build(c, "light", SMOOTH, norms, None, extra=["counts", "color"])   # saved norms reused
    assert np.array_equal(x, y)


def test_uniform_color_gives_constant_channel(tmp_path):
    c, _ = _catalog(tmp_path, color=0.7)
    for radial in (False, True):
        c, _ = _catalog(tmp_path, color=0.7, radial=radial)
        col = channels(c, "light", SMOOTH, ["color"])["light#color"]
        assert np.allclose(col, 0.7, atol=1e-5)


def test_weighted_mean_matches_hand_computation(tmp_path):
    rng = np.random.default_rng(1)
    w = rng.poisson(0.5, (N, N, N)).astype(np.float32)
    v = rng.uniform(0, 1, (N, N, N))
    got = weighted_mean((w * v).astype(np.float32), w, 1.5)
    num = smooth_field((w * v).astype(np.float32), 1.5).astype(np.float64)
    den = smooth_field(w, 1.5).astype(np.float64)
    ok = den > 0
    assert np.allclose(got[ok], num[ok] / den[ok], rtol=1e-5)
    empty = np.zeros((N, N, N), np.float32)
    empty[0, 0, 0] = 2.0
    wv = empty * 0.4
    far = weighted_mean(wv, empty, 0.5)                             # kernel reaches 2 cells only
    assert np.isclose(far[8, 8, 8], 0.4)                            # filled with the overall mean


def test_errors(tmp_path):
    c, _ = _catalog(tmp_path)
    with pytest.raises(KeyError):
        channels(c, "plain", SMOOTH, ["counts"])                    # no 'extra' entry
    with pytest.raises(ValueError):
        channels(c, "light", None, ["color"])                       # color needs smoothing
    with pytest.raises(ValueError):
        channels(c, "light", SMOOTH, ["colour"])


def _cfg(**data):
    import copy
    cfg = copy.deepcopy(DEFAULTS)
    cfg["data"].update(data)
    return cfg


def test_config_validation():
    check_extra_channels(_cfg())
    check_extra_channels(_cfg(extra_channels=["counts", "color"], smoothing=SMOOTH))
    for bad in (["counts", "counts"], ["brightness"], [], "counts"):
        with pytest.raises(ValueError):
            check_extra_channels(_cfg(extra_channels=bad, smoothing=SMOOTH))
    with pytest.raises(ValueError):
        check_extra_channels(_cfg(extra_channels=["color"], smoothing=None))
    with pytest.raises(ValueError):
        check_extra_channels(_cfg(extra_channels=["counts"], smoothing=SMOOTH, survey={"fill": "empty"}))


@pytest.mark.parametrize("extra", [["counts"], ["color"], ["counts", "color"]])
def test_tiny_run_with_extra_channels(tmp_path, extra):
    """Train one short epoch with extra channels, score the test wedge, predict with runs.Run."""
    pytest.importorskip("tensorflow")
    import json
    from deepvoid.pretrained import Pretrained
    from deepvoid.runs import Run
    from deepvoid.train import run
    n, box = 64, 128.0
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, (n, n, n)).astype(np.uint8)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    radial = {"spacing": 3.0, "rsd": "radial", "observer": [0, 0, 0]}
    datasets = {"m": {"file": "m.npz", "sim": "toy", "field": "mask"}}
    for view, shift in (("rad", [0, 0, 0]), ("rad-shift", [0, 32, 32])):
        count = rng.poisson(0.3, (n, n, n)).astype(np.float32)
        light = count * rng.uniform(0.1, 3, (n, n, n)).astype(np.float32)
        for key, data in (("light", light), ("count", count),
                          ("color", light * rng.uniform(0.2, 1, (n, n, n)).astype(np.float32))):
            save_volume(Volume(data, box, {}), tmp_path / f"{key}_{view}.npz", dtype="float32")
            datasets[f"{key}/L3/{view}"] = {"file": f"{key}_{view}.npz", "sim": "toy", **radial,
                                            "grid_shift_cells": shift,
                                            "weights": "luminosity" if key == "light" else key}
        datasets[f"light/L3/{view}"]["extra"] = {"counts": f"count/L3/{view}", "color": f"color/L3/{view}"}
    spec = {"simulations": {"toy": {"box_size": box}}, "datasets": datasets}
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    cfg = {"name": "toy_extra", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["light/L3/rad", "light/L3/rad-shift"], "labels": "m",
                    "split": {"buffer": 0, "fractions": [0.66, 0.17, 0.17], "method": "wedges"},
                    "smoothing": {"sigma_spacing": 0.5, "keep_raw": True}, "extra_channels": extra,
                    "line_of_sight": {"observer": [0, 0, 0], "distance": False}},
           "model": {"depth": 2, "base_filters": 4, "los_conditioning": {"blocks": "all", "units": 4}},
           "training": {"crop": 16, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
                        "val_batches": 1, "epochs": 1, "mixed_precision": False, "xla": False},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    out = run(cfg)
    norms = json.loads((out / "normalization.json").read_text())
    for name in cfg["data"]["inputs"]:
        if "counts" in extra:
            assert f"{name}#counts" in norms and f"{name}#counts#smooth" in norms
        if "color" in extra:
            assert norms[f"{name}#color"]["kind"] == "standard"
    scores = json.loads((out / "test_scores.json").read_text())
    assert set(scores) == set(cfg["data"]["inputs"])
    r = Run(out)
    x = r.input("light/L3/rad")
    assert x.shape[-1] == 2 + (2 if "counts" in extra else 0) + (1 if "color" in extra else 0)
    probs = r.predict("light/L3/rad", out_dtype=np.float16)
    assert probs.shape == (n, n, n, 4) and probs.dtype == np.float16
    assert np.allclose(probs.astype(np.float32).sum(-1), 1, atol=1e-2)
    with pytest.raises(ValueError, match="extra_channels"):
        Pretrained.from_run(out)
