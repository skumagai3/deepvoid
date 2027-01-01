"""Block grid against grid.cic on a small periodic box, and tiled T-web eigenvalues."""

import numpy as np
import pytest

from deepvoid.blockgrid import BlockGrid
from deepvoid.grid import cic
from deepvoid.labels import periodic_window, tile_eigenvalues, tweb_eigenvalues
from deepvoid.sources import Tracers


def files_by_cell(pos, box, n_cells, rng):
    # split particles into "files" of one or two whole cells, as MDPL2's
    cell = np.floor(pos / (box / n_cells)).astype(int) % n_cells
    key = (cell[:, 0] * n_cells + cell[:, 1]) * n_cells + cell[:, 2]
    cells = rng.permutation(n_cells ** 3)
    cuts = np.cumsum(rng.integers(1, 3, len(cells)))
    groups = np.split(cells, cuts[cuts < len(cells)])
    return [pos[np.isin(key, g)] for g in groups]


@pytest.mark.parametrize("seed", [0, 1])
def test_blocks_match_cic(tmp_path, seed):
    rng = np.random.default_rng(seed)
    box, n_cells, block = 8.0, 4, 4
    pos = rng.uniform(0, box, (3000, 3))
    pos[:10] = np.array([[0.0, 0.0, 0.0], [box - 1e-9, 1.0, 2.0]] * 5)      # edges of the box
    files = files_by_cell(pos, box, n_cells, rng)
    grid = BlockGrid(tmp_path, box, n_cells, block)
    for i in rng.permutation(len(files)):
        rec = grid.add_file(f"f{i}", files[i])
        assert rec["weight"] == pytest.approx(len(files[i]), rel=1e-5)
    assert grid.add_file("f0", files[0])["particles"] == len(files[0])          # already done: skipped
    n = n_cells * block
    ref = cic(Tracers(pos=pos, mass=np.ones(len(pos)), box_size=box, meta={}), n, weights=None).data
    whole = grid.read((0, 0, 0), n)
    np.testing.assert_allclose(whole, ref, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(grid.read((n - 3, 5, n - 1), 7), periodic_window(ref, (n - 3, 5, n - 1), 7),
                               rtol=1e-5, atol=1e-5)


def test_incomplete_cell_is_refused(tmp_path):
    rng = np.random.default_rng(2)
    grid = BlockGrid(tmp_path, 8.0, 4, 4)
    pos = rng.uniform(0, 2, (200, 3))                                          # cell (0, 0, 0) only
    grid.add_file("a", pos)
    with pytest.raises(KeyError):
        grid.read_block((1, 0, 0))
    with pytest.raises(KeyError):
        grid.read_block((0, 0, 0))                                             # its lower neighbours are missing
    assert grid.read_block((0, 0, 0), strict=False).sum() > 0


def test_file_stopped_partway_can_be_added_again(tmp_path, monkeypatch):
    import deepvoid.blockgrid as bg
    rng = np.random.default_rng(4)
    box, n_cells, block = 8.0, 4, 4
    pos = rng.uniform(0, box, (3000, 3))
    files = files_by_cell(pos, box, n_cells, rng)
    big = max(range(len(files)), key=lambda i: len(np.unique(np.floor(files[i] / 2), axis=0)))
    grid = BlockGrid(tmp_path, box, n_cells, block)
    real_save, calls = bg._save, []

    def failing_save(path, array):
        calls.append(path)
        if len(calls) > 1:
            raise OSError("session ended")
        real_save(path, array)

    monkeypatch.setattr(bg, "_save", failing_save)
    with pytest.raises(OSError):
        grid.add_file(f"f{big}", files[big])
    monkeypatch.setattr(bg, "_save", real_save)
    assert not grid.is_done(f"f{big}")
    for i in range(len(files)):
        grid.add_file(f"f{i}", files[i])
    assert not list((tmp_path / "done").glob("*.started"))
    ref = cic(Tracers(pos=pos, mass=np.ones(len(pos)), box_size=box, meta={}), n_cells * block, weights=None).data
    np.testing.assert_allclose(grid.read((0, 0, 0), n_cells * block), ref, rtol=1e-5, atol=1e-5)


def test_cell_of_two_files_is_refused(tmp_path):
    grid = BlockGrid(tmp_path, 8.0, 4, 4)
    pos = np.random.default_rng(5).uniform(0, 2, (100, 3))
    grid.add_file("a", pos)
    with pytest.raises(RuntimeError):
        grid.add_file("b", pos)


def test_tile_covering_the_box_matches_the_full_fft():
    rng = np.random.default_rng(3)
    dens = rng.gamma(2.0, 1.0, (32, 32, 32)).astype(np.float32)
    full = tweb_eigenvalues(dens, 1.5)
    pad, core = 8, 16
    lo = (5, 20, 30)
    tile = periodic_window(dens, [l - pad for l in lo], core + 2 * pad)       # 32 voxels: the whole box, shifted
    got = tile_eigenvalues(tile, pad, 1.5, mean=float(dens.mean()))
    np.testing.assert_allclose(got, periodic_window(full, lo, core), atol=2e-4)
    small = tile_eigenvalues(periodic_window(dens, [l - 2 for l in lo], core + 4), 2, 1.5, mean=float(dens.mean()))
    assert small.shape == (core, core, core, 3)


def test_split_tidal_matches_the_full_fft():
    from scipy import ndimage
    from deepvoid.labels import block_sums, long_range_coefficients, long_range_tidal, split_tile_eigenvalues
    rng = np.random.default_rng(4)
    n, sig = 64, 2.0
    g = ndimage.gaussian_filter(rng.normal(size=(n, n, n)), 2, mode="wrap")
    dens = np.exp(g / g.std()).astype(np.float32)
    mean = float(dens.mean())
    full = tweb_eigenvalues(dens, sig)
    coeffs = long_range_coefficients(long_range_tidal(block_sums(dens, 4), 4, sig, 6.0, mean))
    lo, core, pad = np.array([10, 50, 3]), 16, 24
    got = split_tile_eigenvalues(periodic_window(dens, lo - pad, core + 2 * pad), pad, lo, sig, 6.0, mean, coeffs, 4)
    want = periodic_window(full, lo, core)
    assert np.sqrt(np.mean((got - want) ** 2)) < 0.02 * np.sqrt(np.mean(want ** 2))


def test_split_labels_of_whole_grid_match_one_fft():
    from deepvoid.labels import split_tweb_labels, tweb_eigenvalues
    from scipy import ndimage
    rng = np.random.default_rng(6)
    g = ndimage.gaussian_filter(rng.normal(0, 1, (64, 64, 64)), 1.5, mode="wrap")
    dens = np.exp(1.5 * g / g.std()).astype(np.float32)
    ref = (tweb_eigenvalues(dens, 1.5) > 0.65).sum(axis=-1)
    assert np.mean(ref > 0) > 0.05                                  # structure, not all void
    split = split_tweb_labels(dens, 1.5, r_s=4, pad=16, core=32, factor=4)
    assert np.mean(split != ref) < 0.005


def test_labels_from_block_grid_match_in_memory(tmp_path):
    from deepvoid.labels import long_range_coefficients_from_coarse, split_tile_labels, split_tweb_labels
    rng = np.random.default_rng(7)
    box, n_cells, block = 16.0, 4, 8
    pos = rng.uniform(0, box, (40000, 3))
    grid = BlockGrid(tmp_path, box, n_cells, block, cache_blocks=30)
    for i, f in enumerate(files_by_cell(pos, box, n_cells, rng)):
        grid.add_file(f"f{i}", f)
    dens = grid.read((0, 0, 0), grid.n)
    mean, pad, r_s, factor, sigma = len(pos) / grid.n ** 3, 8, 2.0, 2, 1.0
    ref = split_tweb_labels(dens, sigma, r_s, pad, block, factor, mean=mean)
    np.testing.assert_allclose(grid.block_sums(factor), dens.reshape(16, 2, 16, 2, 16, 2).sum(axis=(1, 3, 5)),
                               rtol=1e-5)
    coeff = long_range_coefficients_from_coarse(grid.block_sums(factor), factor, sigma, r_s, mean)
    for cell in [(0, 0, 0), (3, 1, 2)]:
        lo = [c * block for c in cell]
        padded = grid.read([l - pad for l in lo], block + 2 * pad)
        lab = split_tile_labels(padded, pad, lo, sigma, r_s, mean, coeff, factor)
        np.testing.assert_array_equal(lab, ref[lo[0]:lo[0] + block, lo[1]:lo[1] + block, lo[2]:lo[2] + block])
