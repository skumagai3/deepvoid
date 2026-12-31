"""Extra input channels from grids of the same galaxies (data.extra_channels)."""

import numpy as np
import pytest
import yaml

from deepvoid import Catalog
from deepvoid.config import DEFAULTS, check_extra_channels
from deepvoid.inputs import (WIDE_FACTOR, build, channels, n_channels, smoothing_cells, smooth_field, tidal_eigenvalues,
                             weighted_mean)
from deepvoid.labels import tweb_eigenvalues
from deepvoid.observe.photometry import zehavi_red
from deepvoid.io import save_volume
from deepvoid.preprocess import Arcsinh, normalizer
from deepvoid.volume import Volume

N = 16
SMOOTH = {"sigma_spacing": 0.5, "keep_raw": True}


def _catalog(tmp_path, color=None, radial=False):
    rng = np.random.default_rng(0)
    count = rng.poisson(0.3, (N, N, N)).astype(np.float32)
    light = count * rng.uniform(0.1, 3.0, (N, N, N)).astype(np.float32)
    color = rng.uniform(0.2, 1.0, (N, N, N)) if color is None else np.full((N, N, N), color)
    red = rng.uniform(0, 1, (N, N, N)) < 0.4
    grids = {"light": light, "count": count, "color": (light * color).astype(np.float32),
             "red": (light * red).astype(np.float32)}
    meta = {"spacing": 4.0, **({"rsd": "radial"} if radial else {})}
    for key, data in grids.items():
        save_volume(Volume(data, 64.0, dict(meta)), tmp_path / f"{key}.npz", dtype="float32")
    spec = {"datasets": {
        "light": {"file": "light.npz", "field": "density", "weights": "luminosity", **meta,
                  "extra": {"counts": "count", "color": "color", "red": "red"}},
        "count": {"file": "count.npz", "field": "density", "weights": "count", **meta,
                  "extra": {"color": "color"}},
        "color": {"file": "color.npz", "field": "density", "weights": "luminosity x color", **meta},
        "red": {"file": "red.npz", "field": "density", "weights": "luminosity if red", **meta},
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


def test_new_kinds(tmp_path):
    """color_wide, wide and red: what each channel holds and how it is normalized."""
    c, grids = _catalog(tmp_path)
    kinds = ["counts", "color", "color_wide", "wide", "red"]
    ch = channels(c, "light", SMOOTH, kinds)
    assert list(ch) == ["light", "light#smooth", "light#counts", "light#counts#smooth", "light#color",
                        "light#color_wide", "light#wide", "light#red", "light#red#smooth"]
    sig = smoothing_cells(SMOOTH, 4.0, 64.0 / N)
    assert WIDE_FACTOR == 2.0
    assert np.array_equal(ch["light#color_wide"], weighted_mean(grids["color"], grids["light"], 2 * sig))
    assert np.array_equal(ch["light#wide"], smooth_field(grids["light"], 2 * sig))
    assert np.array_equal(ch["light#red"], grids["red"])
    assert np.array_equal(ch["light#red#smooth"], smooth_field(grids["red"], sig))
    assert not np.allclose(ch["light#color_wide"], ch["light#color"])
    assert n_channels(SMOOTH, extra=kinds) == 9
    assert n_channels(SMOOTH, extra=["red"]) == 4 and n_channels(SMOOTH, extra=["wide"]) == 3
    norms = {}
    x = build(c, "light", SMOOTH, norms, np.ones((N, N, N), bool), extra=kinds)
    assert x.shape == (N, N, N, 9)
    assert norms["light#color_wide"]["kind"] == "standard"
    for key in ("light#wide", "light#red", "light#red#smooth"):
        assert "kind" not in norms[key]                             # log-standardized like densities
    for radial in (False, True):                                    # uniform color stays uniform when wide
        c, _ = _catalog(tmp_path, color=0.7, radial=radial)
        assert np.allclose(channels(c, "light", SMOOTH, ["color_wide"])["light#color_wide"], 0.7, atol=1e-5)


def test_tidal_eigenvalues():
    """Periodic: the T-web's own. Not periodic: nothing crosses the faces, and they add up to the density contrast."""
    rng = np.random.default_rng(2)
    d = rng.poisson(0.5, (N, N, N)).astype(np.float32)
    assert np.allclose(tidal_eigenvalues(d, 1.2), tweb_eigenvalues(smooth_field(d, 1.2), 0.0), atol=1e-5)
    eig = tidal_eigenvalues(d, 1.2, "normalized", 12)
    assert eig.shape == (N, N, N, 3) and np.all(np.diff(eig, axis=-1) >= -1e-5)
    contrast = smooth_field(d, 1.2, "normalized") / d.mean() - 1
    offset = eig.sum(-1) - contrast                                 # the box's average contrast, dropped at k = 0
    assert np.ptp(offset) < 1e-3 * contrast.std()
    spike = np.full((N, N, N), 0.01, np.float32)
    spike[0, 8, 8] = 50.0                                           # next to one face
    wrapped, open_box = tidal_eigenvalues(spike, 1.2), tidal_eigenvalues(spike, 1.2, "normalized", 3 * N)
    assert abs(wrapped[-1, 8, 8]).max() > 5 * abs(open_box[-1, 8, 8]).max()
    with pytest.raises(ValueError):
        tidal_eigenvalues(np.zeros((N, N, N), np.float32), 1.2)


def test_tidal_channels(tmp_path):
    """tidal and tidal_rolled: three channels each, the second moved by half the box."""
    c, grids = _catalog(tmp_path)
    eig = tidal_eigenvalues(grids["light"], 1.0)
    links = {}
    for i in (1, 2, 3):
        save_volume(Volume(eig[..., i - 1], 64.0, {}), tmp_path / f"t{i}.npz", dtype="float32")
        c.entries[f"t{i}"] = {"file": f"t{i}.npz", "field": "tidal eigenvalue"}
        links[f"tidal{i}"] = f"t{i}"
    c.entries["light"]["extra"].update(links)
    for kind in ("tidal", "tidal_rolled"):
        ch = channels(c, "light", SMOOTH, ["wide", kind])
        assert list(ch) == ["light", "light#smooth", "light#wide"] + [f"light#{kind}#{i}" for i in (1, 2, 3)]
        want = eig if kind == "tidal" else np.roll(eig, (N // 2,) * 3, axis=(0, 1, 2))
        assert np.array_equal(np.stack([ch[f"light#{kind}#{i}"] for i in (1, 2, 3)], -1), want)
        assert n_channels(SMOOTH, extra=["wide", kind]) == 6
        norms, train = {}, np.zeros((N, N, N), bool)
        train[:10] = True
        x = build(c, "light", SMOOTH, norms, train, extra=["wide", kind])
        assert x.shape == (N, N, N, 6) and norms[f"light#{kind}#3"]["kind"] == "arcsinh"
        assert np.allclose(x[train][:, 3:].mean(0), 0, atol=1e-4) and np.allclose(x[train][:, 3:].std(0), 1, atol=1e-4)
        assert np.array_equal(x, build(c, "light", SMOOTH, norms, None, extra=["wide", kind]))
        check_extra_channels(_cfg(extra_channels=["wide", kind], smoothing=SMOOTH))
        with pytest.raises(ValueError):
            check_extra_channels(_cfg(extra_channels=["wide", kind], smoothing=SMOOTH, survey={"fill": "empty"}))
        with pytest.raises(KeyError):
            channels(c, "plain", SMOOTH, [kind])
    fit = Arcsinh.fit(eig[..., 2])
    assert np.array_equal(normalizer(fit.to_dict())(eig[..., 2]), fit(eig[..., 2]))


def test_zehavi_red_cut():
    # 0.1(g - r) > 0.21 - 0.03 M_r: at M_r = -21 the cut is 0.84
    assert zehavi_red(np.array([-21.0, -21.0]), np.array([0.85, 0.83])).tolist() == [True, False]
    assert zehavi_red(-19.0, 0.79) and not zehavi_red(-19.0, 0.77)  # cut 0.78 at M_r = -19


def test_errors(tmp_path):
    c, _ = _catalog(tmp_path)
    with pytest.raises(KeyError):
        channels(c, "plain", SMOOTH, ["counts"])                    # no 'extra' entry
    with pytest.raises(ValueError):
        channels(c, "light", None, ["color"])                       # color needs smoothing
    with pytest.raises(ValueError):
        channels(c, "light", SMOOTH, ["colour"])
    for kind in ("color_wide", "wide"):
        with pytest.raises(ValueError):
            channels(c, "light", None, [kind])                      # needs smoothing
    with pytest.raises(KeyError):
        channels(c, "plain", SMOOTH, ["red"])
    with pytest.raises(ValueError):
        channels(c, "count", SMOOTH, ["color_wide"])               # needs a luminosity-weighted input
    assert list(channels(c, "light", None, ["red"])) == ["light", "light#red"]


def _cfg(**data):
    import copy
    cfg = copy.deepcopy(DEFAULTS)
    cfg["data"].update(data)
    return cfg


def test_config_validation():
    check_extra_channels(_cfg())
    check_extra_channels(_cfg(extra_channels=["counts", "color"], smoothing=SMOOTH))
    check_extra_channels(_cfg(extra_channels=["color_wide", "wide", "red"], smoothing=SMOOTH))
    check_extra_channels(_cfg(extra_channels=["red"], smoothing=None))
    for bad in (["counts", "counts"], ["brightness"], [], "counts"):
        with pytest.raises(ValueError):
            check_extra_channels(_cfg(extra_channels=bad, smoothing=SMOOTH))
    for kind in ("color", "color_wide", "wide"):
        with pytest.raises(ValueError):
            check_extra_channels(_cfg(extra_channels=[kind], smoothing=None))
    with pytest.raises(ValueError):
        check_extra_channels(_cfg(extra_channels=["counts"], smoothing=SMOOTH, survey={"fill": "empty"}))
    with pytest.raises(ValueError):
        check_extra_channels(_cfg(extra_channels=["wide", "color"], smoothing=SMOOTH, survey={"fill": "empty"}))
    check_extra_channels(_cfg(extra_channels=["wide"], smoothing=SMOOTH, survey={"fill": "empty"}))


@pytest.mark.parametrize("extra", [["counts"], ["color"], ["counts", "color"], ["color_wide", "wide", "red"]])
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
                          ("color", light * rng.uniform(0.2, 1, (n, n, n)).astype(np.float32)),
                          ("red", light * (rng.uniform(0, 1, (n, n, n)) < 0.4).astype(np.float32))):
            save_volume(Volume(data, box, {}), tmp_path / f"{key}_{view}.npz", dtype="float32")
            datasets[f"{key}/L3/{view}"] = {"file": f"{key}_{view}.npz", "sim": "toy", **radial,
                                            "grid_shift_cells": shift,
                                            "weights": "luminosity" if key == "light" else key}
        datasets[f"light/L3/{view}"]["extra"] = {"counts": f"count/L3/{view}", "color": f"color/L3/{view}",
                                                 "red": f"red/L3/{view}"}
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
        if "color_wide" in extra:
            assert norms[f"{name}#color_wide"]["kind"] == "standard"
        if "red" in extra:
            assert f"{name}#red" in norms and f"{name}#red#smooth" in norms
    scores = json.loads((out / "test_scores.json").read_text())
    assert set(scores) == set(cfg["data"]["inputs"])
    r = Run(out)
    x = r.input("light/L3/rad")
    # with los_conditioning the line of sight reaches the model as a separate input, not as channels
    assert x.shape[-1] == n_channels(cfg["data"]["smoothing"], extra=extra)
    assert x.shape[-1] - 2 == sum(2 if k in ("counts", "red") else 1 for k in extra)
    probs = r.predict("light/L3/rad", out_dtype=np.float16)
    assert probs.shape == (n, n, n, 4) and probs.dtype == np.float16
    assert np.allclose(probs.astype(np.float32).sum(-1), 1, atol=1e-2)
    with pytest.raises(ValueError, match="extra_channels"):
        Pretrained.from_run(out)
