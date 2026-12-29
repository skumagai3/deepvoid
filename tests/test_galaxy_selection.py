"""Selection by rank and flag, and the SDSS magnitude conventions (observe.photometry)."""

import numpy as np
import pytest

from deepvoid.observe import select_by_spacing
from deepvoid.observe import photometry as ph
from deepvoid.sources import Tracers

rng = np.random.default_rng(3)


def _tracers(n=5000, box=100.0):
    return Tracers(pos=rng.uniform(0, box, (n, 3)), box_size=box, mass=rng.permutation(n).astype(float) + 1)


def test_default_selection_unchanged():
    t = _tracers()
    old = np.argsort(t.mass)[-1000:]                 # the original rule, written out
    s, idx = select_by_spacing(t, 10.0, return_index=True)
    np.testing.assert_array_equal(s.pos, t.pos[old])
    np.testing.assert_array_equal(idx, old)
    assert s.meta["selection"] == "top mass" and "selection_pool" not in s.meta


def test_rank_selects_brightest_and_keeps_masses():
    t = _tracers()
    mag = -18.0 - rng.uniform(0, 4, len(t))
    s = select_by_spacing(t, 10.0, rank=-mag, rank_name="luminosity")
    brightest = np.sort(mag)[:1000]
    assert -s.meta["selection_threshold"] == pytest.approx(brightest.max())
    chosen = np.isin(t.pos[:, 0], s.pos[:, 0])
    np.testing.assert_array_equal(np.sort(mag[chosen]), brightest)
    np.testing.assert_array_equal(np.sort(s.mass), np.sort(t.mass[chosen]))   # weights untouched
    assert s.meta["selection"] == "top luminosity"


def test_keep_applies_before_ranking():
    t = _tracers()
    keep = np.ones(len(t), bool)
    top = np.argsort(t.mass)[-50:]
    keep[top] = False                                # the 50 most massive are flagged
    s, idx = select_by_spacing(t, 10.0, keep=keep, return_index=True)
    assert keep[idx].all() and np.array_equal(s.mass, t.mass[idx])
    assert len(s) == 1000 and s.meta["selection_pool"] == len(t) - 50
    assert s.mass.max() < t.mass[top].min()
    ref = np.argsort(np.where(keep, t.mass, -np.inf))[-1000:]
    np.testing.assert_array_equal(np.sort(s.mass), np.sort(t.mass[ref]))


def test_flag_equals_keep_and_combines_with_it():
    t = _tracers()
    flag = (rng.uniform(size=len(t)) > 0.1).astype(np.int8)
    mag = -18.0 - rng.uniform(0, 4, len(t))
    stars = rng.uniform(size=len(t)) > 0.05
    _, by_flag = select_by_spacing(t, 10.0, rank=-mag, keep=stars, flag=flag, return_index=True)
    _, by_keep = select_by_spacing(t, 10.0, rank=-mag, keep=stars & (flag == 1), return_index=True)
    np.testing.assert_array_equal(by_flag, by_keep)
    s, idx = select_by_spacing(t, 10.0, flag=flag, return_index=True)     # mass ranking, flag only
    assert (flag[idx] == 1).all() and s.meta["flag"] == "SubhaloFlag == 1"
    with pytest.raises(ValueError):
        select_by_spacing(t, 10.0, flag=flag[:10])


def test_rank_must_be_finite_where_selectable():
    t = _tracers()
    mag = np.full(len(t), -20.0)
    mag[:10] = np.inf                                # no stars
    with pytest.raises(ValueError):
        select_by_spacing(t, 10.0, rank=-mag)
    s = select_by_spacing(t, 10.0, rank=-mag, keep=np.isfinite(mag))
    assert len(s) == 1000


def test_too_few_after_keep():
    t = _tracers()
    with pytest.raises(ValueError):
        select_by_spacing(t, 10.0, keep=np.arange(len(t)) < 500)


def test_blanton_roweis_conversion_matches_table_2():
    # Table 2 of Blanton & Roweis 2007, both directions, at and away from the pivot color
    g = np.array([10.0, 10.0, 10.0])
    r = g - np.array([0.6102, 0.3, 1.0])
    r01 = ph.r01_from_gr(g, r)
    np.testing.assert_allclose(r01, g - 0.4075 - 0.8577 * ((g - r) - 0.6102))
    assert r01[0] - r[0] == pytest.approx(0.2027, abs=1e-4)      # 0.1r is ~0.2 mag fainter
    # the inverse row, r = 0.1r - 0.2026 - 0.3810[(0.1r - 0.1i) - 0.3530], at its pivot color
    assert (r01[0] - 0.2026) - r[0] == pytest.approx(0.0, abs=2e-3)
    gr01 = ph.gr01_from_gr(g, r)
    assert gr01[0] == pytest.approx(0.7187, abs=2e-4)                  # the table's own 0.1(g - r) pivot


def test_h_shift_and_sdss_tables():
    assert ph.to_h1(-20.0, 0.6774) == pytest.approx(-20.0 + 0.846, abs=1e-3)
    lam = ph.sdss_spacings("uchuu_sdss")
    assert lam[-20.0] == pytest.approx(5.46, abs=0.01) and lam[-18.0] == pytest.approx(3.15, abs=0.01)
    assert ph.sdss_magnitude_for_spacing(lam[-20.5]) == pytest.approx(-20.5)
    assert -20.5 > ph.sdss_magnitude_for_spacing(7.0) > -21.0     # lambda 7 is a bit sparser than the -20.5 sample
    assert ph.sdss_magnitude_for_spacing(2.5) > -18.0             # extrapolated, fainter than -18


def test_schechter_and_luminosity_function():
    p = ph.BLANTON2003_R01
    m = np.linspace(-23, -17, 601)
    phi = ph.schechter_magnitude(m, p["phi_star"], p["m_star"], p["alpha"])
    n_brighter_20 = np.trapezoid(phi[m < -20], m[m < -20]) if hasattr(np, "trapezoid") \
        else np.trapz(phi[m < -20], m[m < -20])
    assert 4e-3 < n_brighter_20 < 8e-3                           # near the measured 6e-3
    centers, lf, err = ph.luminosity_function(np.array([-20.1, -20.2, -21.5, np.inf]), 1000.0,
                                              np.array([-22.0, -21.0, -20.0]))
    np.testing.assert_allclose(lf, [1e-3, 2e-3])


def test_fetch_stellar_photometry_reads_one_projection(tmp_path, monkeypatch):
    h5py = pytest.importorskip("h5py")
    from deepvoid.sources import tng
    n = 7
    full = rng.normal(-20, 1, (n, 8, 12)).astype(np.float32)
    src = tmp_path / "TNG300-1_stellar_photometry_099.hdf5"
    with h5py.File(src, "w") as h:
        h["subhaloIDs"] = np.arange(n)
        h[tng.DUST_PHOTOMETRY] = full
    out = tng.fetch_stellar_photometry(tmp_path / "k.npz", api_key="x", url="unused",
                                       projection=2, tmp_dir=tmp_path, chunk=3)
    with np.load(out) as f:
        np.testing.assert_array_equal(f["mag_r"], full[:, 2, 2])
        np.testing.assert_array_equal(f["mag_z"], full[:, 4, 2])
        assert int(f["projection"]) == 2 and len(f["subhalo_ids"]) == n
    assert not src.exists()


def test_survey_configs_on_3_to_15():
    """The two survey runs on lambda = 3 to 15 differ only in the thin-wall weighting, and their inputs exist."""
    from pathlib import Path

    from deepvoid import Catalog
    from deepvoid.config import load_config
    from deepvoid.curriculum import input_probabilities
    folder = Path(__file__).resolve().parents[1] / "configs/research/survey"
    old, thin, plain = (load_config(folder / f"galaxies_lum_light_wide{name}_survey_empty_coverage.yaml")
                        for name in ("_thinwall", "_thinwall_L3to15_dense2", "_L3to15_dense2"))
    assert thin["training"]["loss"].pop("thin_wall") and not plain["training"]["loss"].pop("thin_wall", None)
    assert thin.pop("name") != plain.pop("name") and thin == plain
    names, catalog = plain["data"]["inputs"], Catalog()
    assert [catalog.info(n)["spacing"] for n in names] == 2 * [3, 5, 7, 10, 12, 15]
    for name in names:
        info, tracers = catalog.info(name), catalog.info(catalog.tracers_for(name))
        assert info["spacing"] == tracers["spacing"] and info["field"] == "density"
        assert info.get("grid_shift_cells") == tracers.get("grid_shift_cells") == (
            [0, 256, 256] if name.endswith("-shift") else None)
    # 3, 5 and 7 get as many steps per epoch as in the 3 to 10 run
    p = input_probabilities(plain["training"]["curriculum"], len(names), 5) * plain["training"]["steps_per_epoch"]
    np.testing.assert_allclose(p[:6], [25, 25, 25, 12.5, 12.5, 12.5])
    assert old["training"]["steps_per_epoch"] / len(old["data"]["inputs"]) == 25
