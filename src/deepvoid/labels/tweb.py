"""Tidal-tensor (T-web) classification, following Hahn et al. (2007) with a
nonzero eigenvalue threshold (Forero-Romero et al. 2009).

The convention matches the DeepVoid dissertation (Sec. 5.3):

1. Density on an N^3 grid, as rho / rho_bar.
2. Gaussian smoothing with width sigma, chosen so that the effective
   smoothing sigma_eff^2 = sigma^2 + sigma_G^2 equals 1 h^-1 Mpc, where
   sigma_G = L_box / N is the grid size.
3. Tidal tensor T_ij = d_i d_j phi with the normalized Poisson equation
   del^2 phi = delta, computed in Fourier space as k_i k_j / k^2 delta_k.
4. Class = number of eigenvalues above lambda_th (0.65 by default):
   0 void, 1 wall, 2 filament, 3 halo.

Smoothing the density or the potential gives the same result, since both
are linear filters that commute.
"""

from __future__ import annotations

import numpy as np
import scipy.fft as sfft
from scipy import ndimage

from ..volume import Volume
from .tensor import symmetric_eigenvalues


def smoothing_sigma(box_size: float, n: int, sigma_eff: float = 1.0) -> float:
    """Gaussian sigma (in cells) that gives an effective smoothing ``sigma_eff``.

    Raises if the grid is too coarse to reach ``sigma_eff`` at all.
    """
    cell = box_size / n
    if cell >= sigma_eff:
        raise ValueError(f"cell size {cell:.3g} h^-1 Mpc is not below sigma_eff "
                         f"{sigma_eff} h^-1 Mpc; use a finer grid")
    return float(np.sqrt(sigma_eff ** 2 - cell ** 2) / cell)


def tweb_eigenvalues(density: np.ndarray, sigma_cells: float, slab: int = 32,
                     shift=(0.0, 0.0, 0.0), at: np.ndarray | None = None,
                     mean: float | None = None) -> np.ndarray:
    """Eigenvalues of the tidal tensor, ascending, shape (n, n, n, 3), float32.

    ``shift`` (cells, per axis) evaluates the tensor on grid points moved by
    that much: output voxel i is the point i + shift. Done as a Fourier
    phase, so a sub-cell shift interpolates the smoothed field exactly (up
    to the Nyquist plane, which the smoothing has already suppressed). An
    integer shift equals ``np.roll`` by minus that shift.

    ``at``, voxel indices (m, 3), returns the eigenvalues of those voxels
    only, shape (m, 3). Much faster for a sample of a large grid, since the
    3x3 eigenvalue problems take most of the time.

    ``mean`` is the density that counts as delta = 0, by default the mean of
    the grid. A survey padded with empty space needs it given: the grid's own
    mean is then not the mean density of the tracers. The k = 0 mode is
    dropped either way, so the eigenvalues at a voxel add up to delta there
    minus the grid's average delta.

    Memory peaks at about 12 times the size of the float32 grid
    (roughly 6 GB for 512^3, 13 GB for 640^3).
    """
    d = (density / (density.mean() if mean is None else mean)).astype(np.float32)
    if sigma_cells > 0:
        d = ndimage.gaussian_filter(d, sigma_cells, mode="wrap")
    n = d.shape[0]

    d_k = sfft.rfftn(d, workers=-1)
    del d
    k = (sfft.fftfreq(n) * n).astype(np.float32)
    kx, ky = k[:, None, None], k[None, :, None]
    kz = (sfft.rfftfreq(n) * n).astype(np.float32)[None, None, :]
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0  # the mean drops out: delta_k(0) * 0 / 1
    if any(shift):
        sx, sy, sz = (float(v) for v in shift)
        d_k *= np.exp(2j * np.pi * (kx * sx + ky * sy + kz * sz) / n).astype(np.complex64)

    # Six independent components of the symmetric tensor, each (n, n, n).
    pairs = {(0, 0): (kx, kx), (1, 0): (kx, ky), (1, 1): (ky, ky),
             (2, 0): (kx, kz), (2, 1): (ky, kz), (2, 2): (kz, kz)}
    here = ... if at is None else tuple(np.asarray(at).T)
    comps = {ij: sfft.irfftn(d_k * (a * b / k2), s=(n, n, n), workers=-1).astype(np.float32, copy=False)[here]
             for ij, (a, b) in pairs.items()}
    del d_k
    if at is not None:
        t = np.zeros((len(at), 3, 3), dtype=np.float32)
        for (i, j), c in comps.items():
            t[:, i, j] = c
        return np.linalg.eigvalsh(t).astype(np.float32)
    return symmetric_eigenvalues(comps, slab)


def periodic_window(array: np.ndarray, lo, size: int) -> np.ndarray:
    """The cube of side ``size`` starting at voxel ``lo`` of a periodic grid, wrapping at the edges."""
    out = array
    for axis, start in enumerate(lo):
        out = np.take(out, np.arange(start, start + size) % array.shape[axis], axis=axis)
    return out


def tile_eigenvalues(padded: np.ndarray, pad: int, sigma_cells: float, mean: float,
                     add_mean: bool = True, slab: int = 32) -> np.ndarray:
    """Tidal eigenvalues in the core of a tile, for grids too large for one FFT.

    ``padded`` is the core with ``pad`` voxels of the surrounding density on
    every side; ``mean`` the mean density of the whole box, which sets
    delta = 0. The FFT treats the padded tile as periodic, so the core sees
    the tile's own periodic images beyond the padding instead of the real
    density there; how much that changes the labels depends on the padding
    and has to be measured against a full-box FFT.

    The FFT also drops the tile's mean overdensity. ``add_mean`` puts it back
    as the tide of a uniform overdensity, an isotropic delta_tile / 3 added to
    each eigenvalue, so the eigenvalues of a voxel again add up to its delta.

    Returns shape (core, core, core, 3), ascending, float32.
    """
    core = padded.shape[0] - 2 * pad
    if pad:
        idx = np.indices((core,) * 3, dtype=np.int32).reshape(3, -1).T + pad
        eig = tweb_eigenvalues(padded, sigma_cells, slab=slab, at=idx, mean=mean).reshape(core, core, core, 3)
    else:
        eig = tweb_eigenvalues(padded, sigma_cells, slab=slab, mean=mean)
    if add_mean:
        eig += np.float32((float(padded.mean()) / mean - 1.0) / 3.0)
    return eig


def tweb_labels(density: Volume, sigma_eff: float = 1.0, threshold: float = 0.65,
                sigma_cells: float | None = None, shift=(0.0, 0.0, 0.0)) -> Volume:
    """T-web class labels (uint8) for a density volume.

    ``sigma_cells`` overrides the smoothing computed from ``sigma_eff``, for
    reproducing legacy masks made with a fixed sigma in cells. ``shift``
    moves the grid points by that many cells (see :func:`tweb_eigenvalues`),
    to test how much the labels depend on where the grid points fall.
    """
    if sigma_cells is None:
        sigma_cells = smoothing_sigma(density.box_size, density.n, sigma_eff)
    eig = tweb_eigenvalues(density.data, sigma_cells, shift=shift)
    labels = (eig > threshold).sum(axis=-1).astype(np.uint8)
    meta = {k: v for k, v in density.meta.items() if k not in ("field", "name")}
    meta.update(field="mask", labels="tweb", threshold=threshold,
                sigma_cells=sigma_cells, grid_shift_cells=[float(v) for v in shift],
                sigma_eff=float(np.hypot(sigma_cells * density.cell_size, density.cell_size)))
    return Volume(data=labels, box_size=density.box_size, meta=meta)

# ---- split of the tidal field into large- and small-scale parts (for grids too large for one FFT)
#
# As the TreePM force split of GADGET-2 (Springel 2005, section 3.2): in Fourier space the field is
# multiplied by exp(-k^2 r_s^2) for the large-scale part and by 1 - exp(-k^2 r_s^2) for the small-scale
# part, which add up to the whole. The large-scale part is smooth on scales of r_s and can be computed
# once from a coarse grid of the whole box; the small-scale part only depends on matter within a few
# r_s (the short-range force falls to about 1% at 4.5 r_s), so tiles with a padding of a few r_s give
# it accurately. The tile's mean doesn't enter the small-scale part (its factor is 0 at k = 0).

_PAIRS = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))


def _wavenumbers(n: int):
    k = (sfft.fftfreq(n) * n).astype(np.float32)
    return k[:, None, None], k[None, :, None], (sfft.rfftfreq(n) * n).astype(np.float32)[None, None, :]


def _long_range_spectrum(coarse: np.ndarray, factor: int, sigma_cells: float, r_s: float, mean: float):
    # smoothed, window-corrected, shifted large-scale density of the coarse grid in Fourier space
    n, f = coarse.shape[0], int(factor)
    d = (coarse / (mean * f ** 3) - 1.0).astype(np.float32)
    d_k = sfft.rfftn(d, workers=-1)
    del d
    kx, ky, kz = _wavenumbers(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        win = [np.where(k == 0, 1.0, np.sin(np.pi * k / n) / (f * np.sin(np.pi * k / (n * f)))).astype(np.float32)
               for k in (kx, ky, kz)]
    q2 = (2 * np.pi / (n * f)) ** 2 * (kx ** 2 + ky ** 2 + kz ** 2)          # per fine voxel, squared
    s = -(f - 1) / (2 * f)                                                    # coarse cells
    d_k *= (np.exp(-0.5 * q2 * sigma_cells ** 2 - q2 * r_s ** 2) / (win[0] * win[1] * win[2])).astype(np.float32)
    d_k *= np.exp(2j * np.pi * (kx + ky + kz) * s / n).astype(np.complex64)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    return d_k, (kx, ky, kz), k2


def long_range_tidal(coarse: np.ndarray, factor: int, sigma_cells: float, r_s: float, mean: float) -> dict:
    """Large-scale part of the tidal tensor, from a coarse grid of the whole periodic box.

    ``coarse`` holds the sums of ``factor``^3 fine voxels (n_c^3 cells);
    ``mean`` is the mean density of a fine voxel; ``sigma_cells`` (the T-web
    smoothing) and ``r_s`` are in fine voxels. The window of the block sum is
    divided out, the Gaussian smoothing and exp(-k^2 r_s^2) applied, and the
    result moved by half a block so that coarse point i sits on fine voxel
    factor * i. Returns the six components, (n_c^3) float32 each, keyed (i, j).
    """
    n = coarse.shape[0]
    d_k, ks, k2 = _long_range_spectrum(coarse, factor, sigma_cells, r_s, mean)
    return {(i, j): sfft.irfftn(d_k * (ks[i] * ks[j] / k2), s=(n, n, n), workers=-1).astype(np.float32)
            for i, j in _PAIRS}


def long_range_coefficients_from_coarse(coarse: np.ndarray, factor: int, sigma_cells: float, r_s: float,
                                        mean: float) -> dict:
    """``long_range_coefficients(long_range_tidal(...))``, one component at a time to keep memory low.

    Peak memory about 3 component arrays plus the six results (for a 640^3
    coarse grid: about 9 GB).
    """
    n = coarse.shape[0]
    d_k, ks, k2 = _long_range_spectrum(coarse, factor, sigma_cells, r_s, mean)
    out = {}
    for i, j in _PAIRS:
        c = sfft.irfftn(d_k * (ks[i] * ks[j] / k2), s=(n, n, n), workers=-1).astype(np.float32)
        out[(i, j)] = ndimage.spline_filter(c, order=3, mode="grid-wrap", output=np.float32)
        del c
    return out


def long_range_coefficients(components: dict) -> dict:
    """Cubic spline coefficients of the large-scale components, computed once for ``interpolate_long``."""
    return {ij: ndimage.spline_filter(c, order=3, mode="grid-wrap").astype(np.float32) for ij, c in components.items()}


def interpolate_long(coefficients: dict, lo, size: int, factor: int, planes: int = 16) -> dict:
    """The large-scale components on the fine voxels of the cube of ``size`` starting at fine voxel ``lo``.

    Cubic spline interpolation of the coarse components (periodic), done a
    few x-planes at a time to keep memory low.
    """
    out = {ij: np.empty((size,) * 3, np.float32) for ij in coefficients}
    yz = np.indices((size, size), dtype=np.float32).reshape(2, -1)
    for x0 in range(0, size, planes):
        nx = min(planes, size - x0)
        xs = np.repeat(np.arange(x0, x0 + nx, dtype=np.float32), size * size)
        coords = np.stack([(xs + lo[0]) / factor,
                           (np.tile(yz[0], nx) + lo[1]) / factor,
                           (np.tile(yz[1], nx) + lo[2]) / factor])
        for ij, c in coefficients.items():
            out[ij][x0:x0 + nx] = ndimage.map_coordinates(c, coords, order=3, mode="grid-wrap",
                                                          prefilter=False).reshape(nx, size, size)
    return out


def short_range_tidal(padded: np.ndarray, pad: int, sigma_cells: float, r_s: float, mean: float) -> dict:
    """Small-scale part of the tidal tensor in the core of a padded tile (fine voxels).

    ``mean`` is the mean density of the whole box. Returns the six components
    on the core, (core^3) float32 each.
    """
    d = (padded / mean).astype(np.float32)
    if sigma_cells > 0:
        d = ndimage.gaussian_filter(d, sigma_cells, mode="wrap")
    n = d.shape[0]
    d_k = sfft.rfftn(d, workers=-1)
    del d
    kx, ky, kz = _wavenumbers(n)
    q2 = (2 * np.pi / n) ** 2 * (kx ** 2 + ky ** 2 + kz ** 2)
    d_k *= (1.0 - np.exp(-q2 * r_s ** 2)).astype(np.float32)
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    k2[0, 0, 0] = 1.0
    ks = (kx, ky, kz)
    core = slice(pad, n - pad)
    return {(i, j): sfft.irfftn(d_k * (ks[i] * ks[j] / k2), s=(n, n, n), workers=-1)[core, core, core].astype(np.float32)
            for i, j in _PAIRS}


def split_tile_eigenvalues(padded: np.ndarray, pad: int, lo, sigma_cells: float, r_s: float, mean: float,
                           coefficients: dict, factor: int, slab: int = 32) -> np.ndarray:
    """Tidal eigenvalues in the core of a tile, from the small-scale part of the padded tile plus the
    large-scale part interpolated from the whole box. ``lo`` is the core's first fine voxel.

    Returns shape (core, core, core, 3), ascending, float32.
    """
    core = padded.shape[0] - 2 * pad
    comps = short_range_tidal(padded, pad, sigma_cells, r_s, mean)
    for ij, c in interpolate_long(coefficients, lo, core, factor).items():
        comps[ij] += c
    return symmetric_eigenvalues(comps, slab)


def block_sums(density: np.ndarray, factor: int) -> np.ndarray:
    """Sums of factor^3 blocks of a grid whose side is a multiple of ``factor``."""
    n = density.shape[0] // factor
    return density.reshape(n, factor, n, factor, n, factor).sum(axis=(1, 3, 5), dtype=np.float64).astype(np.float32)


def split_tile_labels(padded: np.ndarray, pad: int, lo, sigma_cells: float, r_s: float, mean: float,
                      coefficients: dict, factor: int, threshold: float = 0.65) -> np.ndarray:
    """T-web classes (uint8, number of eigenvalues above ``threshold``) in the core of a padded tile."""
    eig = split_tile_eigenvalues(padded, pad, lo, sigma_cells, r_s, mean, coefficients, factor)
    return (eig > threshold).sum(axis=-1).astype(np.uint8)


def split_tweb_labels(density: np.ndarray, sigma_cells: float, r_s: float, pad: int, core: int, factor: int,
                      threshold: float = 0.65, mean: float | None = None, log=None) -> np.ndarray:
    """T-web classes of a whole periodic grid held in memory, computed tile by tile with the split.

    The same steps a grid too large for one FFT goes through (doc 30 section
    12), for comparison with ``tweb_labels`` on grids where one FFT works.
    ``core`` and ``factor`` must divide the grid side; ``r_s`` and ``pad`` are
    in voxels. ``log``, if given, is called with a line per tile.
    """
    n = density.shape[0]
    if n % core or n % factor:
        raise ValueError(f"core {core} and factor {factor} must divide the grid side {n}")
    mean = float(density.mean()) if mean is None else float(mean)
    coefficients = long_range_coefficients_from_coarse(block_sums(density, factor), factor, sigma_cells, r_s, mean)
    out = np.empty(density.shape, np.uint8)
    starts = range(0, n, core)
    for x in starts:
        for y in starts:
            for z in starts:
                padded = periodic_window(density, (x - pad, y - pad, z - pad), core + 2 * pad)
                out[x:x + core, y:y + core, z:z + core] = split_tile_labels(
                    padded, pad, (x, y, z), sigma_cells, r_s, mean, coefficients, factor, threshold)
                if log:
                    log(f"tile ({x}, {y}, {z}) done")
    return out
