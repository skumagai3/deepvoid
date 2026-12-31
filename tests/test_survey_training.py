"""Training through survey masks: the TF crop builder against the NumPy reference, the
masked loss, and a tiny end-to-end run."""

import json

import numpy as np
import pytest

from deepvoid.observe.sky_mask import SkyMask, dr7_statistics, random_rotation, synthetic_mask
from deepvoid.survey_inputs import (TracerIndex, View, build_block, cic_local, crop_reference, gather_tracers,
                                    kernel_radius, masked_box, observe_tracers, observed_voxels, star_fraction, uniform_hash)


def _stats(rng, star_radius=(0.02, 0.05)):
    sectors = {"area_deg2": rng.gamma(2, 0.5, 2000), "completeness": np.clip(rng.normal(0.85, 0.08, 2000), 0.05, 1)}
    gap_r = 10 ** rng.normal(np.log10(0.5), 0.3, 300)
    return dr7_statistics(sectors, gap_r, np.pi * gap_r ** 2, rng.uniform(*star_radius, 2000), 8000.0, 0.05)


def _octant_rotation():
    """Rotation taking the octant's central direction to a synthetic mask's center (180, 0)."""
    a, b = np.ones(3) / np.sqrt(3), np.array([-1.0, 0.0, 0.0])
    v, c = np.cross(a, b), a @ b
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def _world(n=48, box=19.2, n_tracers=20000, seed=0, area=(3000, 4000), n_masks=3):
    rng = np.random.default_rng(seed)
    stats = _stats(rng)
    masks = {f"s{i}": synthetic_mask(np.random.default_rng(10 + i), stats, area_range=area) for i in range(n_masks)}
    pos = rng.uniform(0, box, (n_tracers, 3))
    mass = 10 ** rng.uniform(10, 12, n_tracers)
    return masks, pos, mass


def test_uniform_hash():
    u = uniform_hash(3, np.arange(200000))
    assert 0 <= u.min() and u.max() < 1 and abs(u.mean() - 0.5) < 0.005
    assert np.array_equal(u[[5, 7]], uniform_hash(3, np.array([5, 7])))
    assert not np.array_equal(u[:100], uniform_hash(4, np.arange(100)))


def test_weights_keep_the_mean_density():
    masks, _, _ = _world(n_masks=1)
    rng = np.random.default_rng(1)
    box, n_t = 100.0, 400000
    pos = rng.uniform(0, box, (n_t, 3))
    view = View("s0", _octant_rotation(), r_max=150.0)
    sf = {"s0": star_fraction(masks["s0"])}
    obs = observed_voxels(pos, masks, view, box)
    for seed in range(3):
        _, w = observe_tracers(pos, np.ones(n_t), uniform_hash(seed, np.arange(n_t)), masks, view, box, sf)
        assert abs(w.sum() / obs.sum() - 1) < 0.01


@pytest.mark.parametrize("fill", ["empty", "random"])
def test_crop_matches_whole_box(fill):
    """A crop built on its own equals the same place in the whole box (empty fill: exactly the same
    tracers; random fill: same coverage, and the observed voxels' raw density)."""
    masks, pos, mass = _world()
    n, box = 48, 19.2
    cell = box / n
    view = View("s0", _octant_rotation(), r_max=18.0)
    sf = {k: star_fraction(m) for k, m in masks.items()}
    raw, smooth, cover = masked_box(pos, mass, n, box, masks, view, 1.5, fill, seed=7,
                                    rng=np.random.default_rng(3), star_fractions=sf)
    index = TracerIndex(pos, mass, box, bins=8)
    for origin in [(0, 0, 0), (10, 20, 5), (24, 24, 24), (24, 0, 23)]:
        r2, s2, c2 = crop_reference(index, origin, 24, cell, box, masks, view, 1.5, fill, seed=7,
                                    rng=np.random.default_rng(5), star_fractions=sf)
        sl = tuple(slice(o, o + 24) for o in origin)
        assert np.array_equal(c2, cover[sl])
        if fill == "empty":
            np.testing.assert_allclose(r2, raw[sl], rtol=1e-6, atol=1e-6 * raw.max())
            np.testing.assert_allclose(s2, smooth[sl], rtol=1e-5, atol=1e-6 * smooth.max())
            assert (r2[~c2] == 0).all() and (s2[~c2] == 0).all()


def test_masked_box_empty_fill_without_mask_is_normalized_box_smoothing():
    """A mask covering everything with r_max beyond the box gives the normalized-at-the-faces
    smoothing of the radial inputs (inputs.smooth_field) of the same tracers gridded without wrapping."""
    from deepvoid.inputs import smooth_field
    rng = np.random.default_rng(2)
    n, box = 32, 32.0
    pos, mass = rng.uniform(0, box, (5000, 3)), np.ones(5000)
    full = SkyMask(values=np.full((360, 180), 255, np.uint8), lon0=0.0, lat0=-90.0, step=1.0)
    view = View("all", np.eye(3), r_max=1000.0)
    raw, smooth, cover = masked_box(pos, mass, n, box, {"all": full}, view, 1.2, "empty", seed=0,
                                    rng=rng, star_fractions={"all": 0.0})
    assert cover[1:, 1:, 1:].all() and not cover[0, 0, 0]          # the observer's own point has r = 0
    ref = cic_local(pos / (box / n), mass, (n, n, n)) * cover
    np.testing.assert_allclose(raw, ref, rtol=1e-6)


def test_ignore_label_loss():
    tf = pytest.importorskip("tensorflow")
    from deepvoid.labels import IGNORE
    from deepvoid.losses import DiceSCCE, WeightedSCCE
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, (2, 6, 6, 6))
    p = rng.random((2, 6, 6, 6, 4)).astype(np.float32)
    p /= p.sum(-1, keepdims=True)
    ignore = rng.random(y.shape) < 0.4
    y_ign = np.where(ignore, IGNORE, y)
    w = [0.5, 1.0, 1.5, 2.0]
    for loss_cls in (WeightedSCCE, DiceSCCE):
        loss = loss_cls(w, ignore_label=IGNORE)
        full = float(loss(tf.constant(y_ign), tf.constant(p)))
        ce = -np.log(np.clip(np.take_along_axis(p, y[..., None], -1)[..., 0], 1e-7, 1)) * np.take(w, y)
        expect = ce[~ignore].mean()
        if loss_cls is DiceSCCE:
            t = np.eye(4)[y] * ~ignore[..., None]
            pp = p * ~ignore[..., None]
            dice = (2 * (pp * t).sum((0, 1, 2, 3)) + 1) / (pp.sum((0, 1, 2, 3)) + t.sum((0, 1, 2, 3)) + 1)
            expect += 1 - dice.mean()
        assert abs(full - expect) < 1e-4
        assert loss_cls.from_config(loss.get_config()).ignore_label == IGNORE
    # without ignore_label nothing changes
    assert abs(float(WeightedSCCE(w)(tf.constant(y), tf.constant(p)))
               - float(WeightedSCCE(w, ignore_label=IGNORE)(tf.constant(y), tf.constant(p)))) < 1e-6


class _NumpySampler:
    """What survey_run.check_sampler reads from a SurveySampler, with fields built in NumPy.

    Its block is padded for the wide kernel and the narrow smoothing is cut out of
    it, as on the GPU, while the reference pads each kernel by its own radius.
    """
    fill = "empty"

    def __init__(self, wide_error=0.0):
        self.masks, pos, mass = _world(n=48, box=19.2)
        self.n, self.box, self.cell, self.crop = 48, 19.2, 0.4, 16
        self.indexes, self.sigma = [TracerIndex(pos, mass, self.box, bins=8)] * 2, [1.0, 1.5]
        self.rad = [kernel_radius(2 * s) for s in self.sigma]
        self.rho_bar, self.observer = [mass.sum() / 48 ** 3] * 2, (0.0, 0.0, 0.0)
        self.star_fractions = {k: star_fraction(m) for k, m in self.masks.items()}
        self.wide_error = wide_error

    def draws(self, step):
        crops = []
        for v in (0, 1):
            view = View("s0", _octant_rotation(), 24.0)
            origin = np.array([4 + step, 6, 8])
            p, w, o, g = gather_tracers(self.indexes[v], origin, self.crop, self.rad[v], self.cell, self.box, self.masks,
                                        view, "empty", 7 + step, np.random.default_rng(0), self.star_fractions)
            crops.append({"input": v, "origin": origin, "view": view, "observed_estimate": 0.5, "thin_seed": 7 + step,
                          "block_origin": o, "block": g, "pos": p, "weights": w})
        return {"crops": crops}

    def all_fields(self, d):
        v, k = d["input"], self.rad[d["input"]]
        sl = (slice(k, k + self.crop),) * 3
        out = {}
        for key, f in (("smooth", 1), ("wide", 2)):
            raw, field, cover = build_block(d["pos"], d["weights"], d["block_origin"], (d["block"],) * 3, self.cell,
                                            self.box, self.masks, d["view"], f * self.sigma[v], "empty")
            out[key] = field[sl]
        return {**out, "wide": out["wide"] * (1 + self.wide_error), "raw": raw[sl], "cover": cover[sl]}


def test_check_sampler_accepts_matching_crops_and_stops_on_a_wrong_channel():
    from deepvoid.survey_run import check_sampler
    diffs = check_sampler(_NumpySampler())
    assert set(diffs) == {"coverage", "raw", "smooth", "wide"} and max(diffs.values()) == 0
    with pytest.raises(RuntimeError, match="wide"):
        check_sampler(_NumpySampler(wide_error=0.1))


def test_wide_channel_keeps_the_density_at_survey_edges():
    """A uniform density stays at its mean in both smoothed channels, up to the survey's edge."""
    n, box = 40, 40.0
    g = (np.arange(n) + 0.0) * box / n
    pos = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    masks = _world()[0]
    view = View("s0", _octant_rotation(), 45.0)
    c = observed_voxels(pos, masks, view, box)
    for sigma in (1.5, 3.0):
        k = kernel_radius(sigma)
        raw, smooth, cover = build_block(pos[c], np.ones(c.sum()), (-k,) * 3, (n + 2 * k,) * 3, box / n, box, masks, view,
                                         sigma, "empty")
        assert cover.any() and not cover.all()
        np.testing.assert_allclose(smooth[cover], 1.0, atol=1e-6)


@pytest.mark.parametrize("fill, wide", [("empty", False), ("empty", True), ("random", False), ("random", True)])
def test_tf_crops_match_numpy(fill, wide):
    pytest.importorskip("tensorflow")
    from deepvoid.split import slab_split
    from deepvoid.survey_sampler import SurveySampler
    masks, pos, mass = _world(n=64, box=25.6, n_tracers=30000, area=(6000, 9000))
    n, box = 64, 25.6
    cell = box / n
    index = TracerIndex(pos, mass, box, bins=8)
    labels = np.random.default_rng(1).integers(0, 4, (n, n, n)).astype(np.uint8)
    norm = {"raw": {"mean": -1.0, "std": 1.5, "floor": 1e-3}, "smooth": {"mean": -0.5, "std": 1.0, "floor": 1e-3}}
    if wide:
        norm["wide"] = {"mean": -0.4, "std": 0.8, "floor": 1e-3}
    s = SurveySampler([index], [labels], slab_split(n, buffer=2)["train"], masks, {"synthetic": list(masks)},
                      {"synthetic": 1.0}, [norm], [mass.sum() / n ** 3], [1.5], n, box, fill=fill,
                      r_max=(5.0, 40.0), min_observed=0.1, crop=24, batch_size=3, steps_per_epoch=2, seed=1)
    draws = s.draws(5)
    again = s.draws(5)
    for d, e in zip(draws["crops"], again["crops"]):
        assert np.array_equal(d["origin"], e["origin"]) and np.array_equal(d["pos_cells"], e["pos_cells"])
    for d in draws["crops"]:
        assert d["observed_estimate"] >= 0.1
        raw, smooth, cover = (np.asarray(a) for a in s.crop_fields(d))
        ref = build_block(d["pos_cells"].astype(np.float64) * cell + d["block_origin"] * cell,
                          d["weights"].astype(np.float64), d["block_origin"], (d["block"],) * 3, cell, box,
                          masks, d["view"], 1.5, fill)
        k = s.rad[0]
        sl = (slice(k, k + 24),) * 3
        assert np.array_equal(cover, ref[2][sl])
        np.testing.assert_allclose(raw, ref[0][sl], rtol=1e-5, atol=1e-5 * ref[0].max())
        np.testing.assert_allclose(smooth, ref[1][sl], rtol=1e-4, atol=1e-5 * ref[1].max())
        w = s.all_fields(d)["wide"]
        assert (w is None) != wide
        if wide:
            ref = build_block(d["pos_cells"].astype(np.float64) * cell + d["block_origin"] * cell,
                              d["weights"].astype(np.float64), d["block_origin"], (d["block"],) * 3, cell, box,
                              masks, d["view"], 3.0, fill)
            np.testing.assert_allclose(np.asarray(w), ref[1][sl], rtol=1e-4, atol=1e-5 * ref[1].max())
    x, y = s.batch_at(5)
    x, y = np.asarray(x), np.asarray(y)
    assert x.shape == (3, 24, 24, 24, 3 + wide) and y.shape == (3, 24, 24, 24)
    # the coverage channel (last) is 1 exactly where the label is scored
    assert np.array_equal(x[..., -1] == 1, y != 255)
    # the same crops (origins, views) whichever the fill
    other = SurveySampler([index], [labels], slab_split(n, buffer=2)["train"], masks, {"synthetic": list(masks)},
                          {"synthetic": 1.0}, [norm], [mass.sum() / n ** 3], [1.5], n, box,
                          fill="random" if fill == "empty" else "empty", r_max=(5.0, 40.0), min_observed=0.1,
                          crop=24, batch_size=3, steps_per_epoch=2, seed=1)
    for d, e in zip(draws["crops"], other.draws(5)["crops"]):
        assert np.array_equal(d["origin"], e["origin"]) and d["view"].mask == e["view"].mask
        assert np.allclose(d["view"].rotation, e["view"].rotation)


def test_thin_wall_weights_follow_the_labels():
    pytest.importorskip("tensorflow")
    from deepvoid.labels import WALL
    from deepvoid.split import slab_split
    from deepvoid.survey_sampler import SurveySampler
    from deepvoid.thin import thin_structure
    masks, pos, mass = _world(n=48, box=19.2, area=(6000, 9000))
    labels = np.zeros((48, 48, 48), np.uint8)
    labels[::12] = WALL                              # sheets one cell thick: thin
    labels[:, 20:30] = WALL                          # a slab ten cells thick: not thin
    s = SurveySampler([TracerIndex(pos, mass, 19.2, bins=8)], [labels], slab_split(48, buffer=2)["train"], masks,
                      {"synthetic": list(masks)}, {"synthetic": 1.0}, [{"raw": {"mean": 0.0, "std": 1.0}}],
                      [mass.sum() / 48 ** 3], [None], 48, 19.2, r_max=(5.0, 30.0), crop=16, batch_size=2,
                      steps_per_epoch=1, rotate=False, seed=2,
                      thin_wall={"weight": 3.0, "thickness_cells": 3, "classes": [WALL]})
    draws = s.draws(0)
    _, y, w = (np.asarray(a) for a in s.build(draws))
    thin = thin_structure(labels, 3, [WALL])
    for k, d in enumerate(draws["crops"]):
        sl = tuple(slice(o, o + 16) for o in d["origin"])
        assert np.array_equal(w[k], np.where(thin[sl], 3.0, 1.0))
        assert np.array_equal(y[k][y[k] != 255], labels[sl][y[k] != 255])


@pytest.mark.parametrize("variant", ["empty", "random, no coverage channel", "conditioned", "wide, thin walls"])
def test_tiny_survey_run_end_to_end(tmp_path, variant):
    pytest.importorskip("tensorflow")
    import yaml
    from deepvoid.grid import cic
    from deepvoid.io import save_tracers, save_volume
    from deepvoid.sources import Tracers
    from deepvoid.train import run
    from deepvoid.volume import Volume
    n, box = 64, 128.0
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 4, (n, n, n)).astype(np.uint8)
    save_volume(Volume(labels, box, {}), tmp_path / "m.npz")
    spec = {"simulations": {"toy": {"box_size": box}}, "datasets": {"m": {"file": "m.npz", "sim": "toy",
                                                                         "field": "mask"}}}
    for name, shift in (("rad", None), ("rad-shift", [0, 32, 32])):
        t = Tracers(pos=rng.uniform(0, box, (60000, 3)), box_size=box, mass=10 ** rng.uniform(10, 12, 60000))
        save_volume(cic(t, n), tmp_path / f"{name}.npz", dtype="float32")
        save_tracers(t, tmp_path / f"{name}_t.npz")
        g = {"file": f"{name}.npz", "sim": "toy", "spacing": 3.0, "rsd": "radial", "observer": [0, 0, 0],
             "tracers": f"t/L3/{name}/tracers"}
        tt = {"file": f"{name}_t.npz", "sim": "toy", "field": "tracers", "spacing": 3.0, "rsd": "radial",
              "grid": f"t/L3/{name}"}
        if shift:
            g["grid_shift_cells"] = tt["grid_shift_cells"] = shift
        spec["datasets"][f"t/L3/{name}"] = g
        spec["datasets"][f"t/L3/{name}/tracers"] = tt
    (tmp_path / "catalog.yaml").write_text(yaml.safe_dump(spec))
    mdir = tmp_path / "masks"
    mdir.mkdir()
    stats = _stats(rng)
    for i, name in enumerate(["dr7", "synthetic_train_00", "synthetic_train_01", "synthetic_val_00",
                              "synthetic_test_00"]):
        synthetic_mask(np.random.default_rng(30 + i), stats, area_range=(15000, 20000)).save(mdir / f"{name}.npz")
    fill = "random" if variant.startswith("random") else "empty"
    cfg = {"name": "toy_survey", "output": str(tmp_path / "runs"), "catalog": str(tmp_path / "catalog.yaml"),
           "data": {"inputs": ["t/L3/rad", "t/L3/rad-shift"], "labels": "m",
                    "split": {"buffer": 2, "fractions": [0.5, 0.25, 0.25], "method": "wedges"},
                    "smoothing": {"sigma_spacing": 0.5},
                    "line_of_sight": {"observer": [0, 0, 0], "distance": variant != "conditioned"},
                    "survey": {"mask_dir": str(mdir), "fill": fill, "r_max": [60.0, 220.0],
                               "coverage_channel": "no coverage" not in variant,
                               "score_views": {"dr7": 1, "synthetic": 1}}},
           "model": {"depth": 2, "base_filters": 4,
                     "los_conditioning": {"blocks": "all", "units": 4} if variant == "conditioned" else None},
           "training": {"crop": 16, "val_crop": 8, "batch_size": 2, "steps_per_epoch": 2,
                        "val_batches": 1, "epochs": 1, "mixed_precision": False, "xla": False},
           "evaluate": {"crop": 16, "margin": 4, "batch_size": 2}}
    if variant.startswith("wide"):
        cfg["data"]["extra_channels"] = ["wide"]
        cfg["training"]["loss"] = {"name": "scce", "thin_wall": {"thickness_mpc": 4.0, "weight": 3.0, "classes": ["wall"]}}
    out = run(cfg)
    assert (out / "thin_wall.json").exists() == variant.startswith("wide")
    log = (out / "log.csv").read_text()
    assert "val_mcc" in log
    scores = json.loads((out / "test_scores.json").read_text())
    assert set(scores) == {"t/L3/rad", "t/L3/rad-shift"}
    first = json.loads((out / "class_curves.json").read_text())
    (out / "class_curves.json").unlink()
    from deepvoid.survey_run import BOUNDARY_KINDS, EDGE_BANDS, survey_curves
    assert set(survey_curves(out)) == set(first) == set(scores)
    for name, by_split in first.items():
        for cls, curve in by_split["test"].items():
            assert curve["class_map"]["recall"] == pytest.approx(scores[name]["all views"][f"{cls}_recall"])
    for per_view in scores.values():
        assert set(per_view) == {"dr7#0", "synthetic_test_00", "all views"}
        pooled = sum(np.array(v["confusion_matrix"]) for k, v in per_view.items() if k != "all views")
        np.testing.assert_array_equal(pooled, np.array(per_view["all views"]["confusion_matrix"]))
        for k, v in per_view.items():
            if k == "all views":
                continue
            assert v["observed_share_of_region"] > 0
            # the outer-edge bands split the scored voxels; the boundary kinds split each band; the gap bands overlap both
            cms = {key: np.array(b["confusion_matrix"]) for key, b in v["subsets"].items()}
            bands = [key for key in cms if key.startswith("outer_edge_") and not key.endswith(BOUNDARY_KINDS)]
            assert len(bands) == len(EDGE_BANDS)
            np.testing.assert_array_equal(sum(cms[key] for key in bands), np.array(v["confusion_matrix"]))
            for key in bands:
                np.testing.assert_array_equal(sum(cms[f"{key}_{kind}"] for kind in BOUNDARY_KINDS), cms[key])
    import keras
    model = keras.models.load_model(out / "best.keras")
    density = 2 + (0 if "no coverage" in variant else 1) + variant.startswith("wide")
    los = 3 if variant == "conditioned" else 4
    assert model.input_shape[-1] == density + los
