"""Turning catalog volumes into network inputs.

An input is one or more channels built from a single density field:

- the field itself (the raw channel);
- optionally, the same field Gaussian-smoothed (the smoothed channel),
  set by ``data.smoothing`` in the config.

At low tracer density a gridded tracer field is almost all empty cells (at
spacing 10 h^-1 Mpc on a 512^3 grid, 99.95% of them), so the first layers of
the network see little but zeros. The smoothed channel fills in the space
between tracers; keeping the raw channel beside it means nothing is lost,
and the network can weigh the two.

Each channel is normalized separately (``preprocess.Normalizer``), with
statistics from the training slab only. Smoothing is applied to the whole
periodic box, so near a slab edge it mixes in tracers from the next slab.
Only inputs mix this way, never labels, and at test time the network sees
the whole box anyway.

Inputs seen in redshift space by an observer at the box corner
(``rsd: radial`` in the catalog, ``observe.radial_view``) are not periodic:
the box faces are the edges of the observed volume, and material across a
face (in the periodic box) is seen from far away. Their smoothed channel is
"normalized": the field is smoothed with zeros beyond the box faces and
divided by the smoothed all-ones box, so near a face the average uses only
the tracers on the near side, with the right weight, instead of wrapping in
the far side or reading the outside as empty.

Extra channels (``data.extra_channels`` in the config) add grids of the same
galaxies next to an input, named in the input's catalog entry under ``extra``:

- ``counts``: the galaxies counted (weight 1 each), handled like the input
  itself (raw and smoothed channels, log-standardized);
- ``color``: the luminosity-weighted mean color around each cell, the
  smoothed grid of luminosity x color divided by the smoothed luminosity
  grid (the input itself, which must be luminosity-weighted). Smoothing
  before dividing keeps it defined between galaxies; where the smoothed
  luminosity is exactly zero (beyond the kernel's 4 sigma from any galaxy) it
  takes the sample's luminosity-weighted mean color. Standardized without a
  logarithm (``preprocess.Standard``). The face correction of radial views
  is the same in both smoothed grids and cancels in the ratio.
- ``color_wide``: the same luminosity-weighted color with twice the smoothing
  (``WIDE_FACTOR``; sigma = lambda with ``sigma_spacing: 0.5``), which averages
  over more galaxies, so fewer cells are set by one galaxy.
- ``wide``: the input itself smoothed with twice the smoothing, handled like a
  density (log-standardized). It is the control for ``color_wide``: a field
  smoothed wider also carries environment on larger scales, whatever it is a
  field of.
- ``red``: the luminosity of red galaxies only (catalog link ``red``, the
  input's galaxies weighted by luminosity if red, else 0; red by
  ``observe.photometry.zehavi_red``), handled like the input (raw and smoothed
  channels, log-standardized).
- ``tidal``: the three eigenvalues of the tidal tensor of the input's own
  galaxies, smallest first, from three saved grids (catalog links ``tidal1``,
  ``tidal2``, ``tidal3``; :func:`tidal_eigenvalues`, notebook 25 section 6i).
  Scaled with arcsinh, then standardized (``preprocess.Arcsinh``).
- ``tidal_rolled``: the same three grids moved by half the box along every
  axis (``np.roll``). It is the control for ``tidal``: channels with the same
  values and texture that say nothing about the voxel they are attached to.
"""

from __future__ import annotations

import numpy as np
import scipy.fft as sfft
from scipy import ndimage

from .catalog import Catalog
from .config import los_swap, n_los_channels
from .labels import tweb_eigenvalues
from .observe import los_to_z
from .preprocess import Arcsinh, MinMax, Normalizer, Standard, normalizer


def smoothing_cells(smoothing: dict, spacing: float | None, cell_size: float) -> float:
    """Gaussian sigma in cells from ``{"sigma_mpc": s}`` or ``{"sigma_spacing": f}``."""
    if "sigma_mpc" in smoothing:
        sigma = float(smoothing["sigma_mpc"])
    elif "sigma_spacing" in smoothing:
        if spacing is None:
            raise ValueError("sigma_spacing needs the input's 'spacing' in the catalog")
        sigma = float(smoothing["sigma_spacing"]) * spacing
    else:
        raise ValueError("data.smoothing needs 'sigma_mpc' or 'sigma_spacing'")
    return sigma / cell_size


def smooth_field(data: np.ndarray, sigma_cells: float, edges: str = "wrap") -> np.ndarray:
    """Gaussian smoothing (truncated at 4 sigma), periodic or normalized at the box faces.

    ``edges="wrap"``: the box is periodic. ``edges="normalized"``: zeros
    beyond the faces, divided by the same smoothing of an all-ones box (the
    product of three 1-D profiles, so it costs no extra box).
    """
    data = np.asarray(data, np.float32)
    if edges == "wrap":
        return ndimage.gaussian_filter(data, sigma_cells, mode="wrap", truncate=4.0)
    if edges != "normalized":
        raise ValueError("edges must be 'wrap' or 'normalized'")
    out = ndimage.gaussian_filter(data, sigma_cells, mode="constant", cval=0.0, truncate=4.0)
    for axis, size in enumerate(data.shape):
        w = ndimage.gaussian_filter1d(np.ones(size, np.float64), sigma_cells, mode="constant",
                                      cval=0.0, truncate=4.0).astype(np.float32)
        shape = [1, 1, 1]
        shape[axis] = size
        out /= w.reshape(shape)
    return out


def smoothing_edges(meta: dict) -> str:
    """'normalized' for inputs seen by a corner observer in redshift space, else 'wrap'."""
    return "normalized" if meta.get("rsd") == "radial" else "wrap"


EXTRA_CHANNELS = ("counts", "color", "color_wide", "wide", "red", "tidal", "tidal_rolled")
# kinds handled like the input (raw and smoothed channels), each with its own catalog grid
DENSITY_EXTRAS = ("counts", "red")
# kinds standardized without a logarithm
RATIO_EXTRAS = ("color", "color_wide")
# three channels each, from the catalog links in TIDAL_LINKS (smallest eigenvalue first)
TIDAL_EXTRAS = ("tidal", "tidal_rolled")
TIDAL_LINKS = ("tidal1", "tidal2", "tidal3")
WIDE_FACTOR = 2.0       # color_wide and wide: this many times the data.smoothing sigma


def tidal_eigenvalues(density: np.ndarray, sigma_cells: float, edges: str = "wrap",
                      pad_cells: float = 0.0) -> np.ndarray:
    """Eigenvalues of the tidal tensor of a smoothed tracer field, ascending, (n, n, n, 3).

    The steps are those of the T-web labels, on tracers instead of the dark
    matter: smooth with a Gaussian, divide by the mean, solve the Poisson
    equation, take the eigenvalues of the second derivatives of the potential.

    ``edges="wrap"``: a periodic box. ``edges="normalized"`` (radial redshift
    space): smoothed as in :func:`smooth_field`, then surrounded by at least
    ``pad_cells`` cells at the mean density, so the Fourier transform doesn't
    connect opposite faces.
    """
    density = np.asarray(density, np.float32)
    mean = float(density.mean(dtype=np.float64))
    if not mean > 0:
        raise ValueError("the density grid is empty")
    smooth = smooth_field(density, sigma_cells, edges)
    if edges == "wrap":
        return tweb_eigenvalues(smooth, 0.0, mean=mean)
    n = density.shape[0]
    side = sfft.next_fast_len(n + int(np.ceil(pad_cells)), real=True)
    padded = np.full((side,) * 3, mean, np.float32)
    padded[:n, :n, :n] = smooth
    return tweb_eigenvalues(padded, 0.0, mean=mean)[:n, :n, :n].copy()


def _density_channels(key: str, data: np.ndarray, smoothing: dict | None, sigma, edges) -> dict:
    out = {key: data}
    if smoothing:
        out[f"{key}#smooth"] = smooth_field(data, sigma, edges)
        if not smoothing.get("keep_raw", True):
            del out[key]
    return out


def channels(catalog: Catalog, name: str, smoothing: dict | None,
             extra: list[str] | None = None) -> dict[str, np.ndarray]:
    """The un-normalized channels for one input, keyed by channel name.

    ``extra``: extra channels from ``data.extra_channels`` (see the module
    docstring), in the order given; keys ``<name>#counts`` and ``<name>#red``
    (each with ``#smooth``), ``<name>#color``, ``<name>#color_wide``,
    ``<name>#wide``, and ``<name>#tidal#1`` to ``#3`` (or ``#tidal_rolled#1``
    to ``#3``).
    """
    vol = catalog.load(name)
    sigma, edges = None, smoothing_edges(vol.meta)
    if smoothing:
        unknown = set(smoothing) - {"sigma_mpc", "sigma_spacing", "keep_raw"}
        if unknown:
            raise KeyError(f"unknown data.smoothing settings {sorted(unknown)}")
        sigma = smoothing_cells(smoothing, vol.meta.get("spacing"), vol.cell_size)
    out = _density_channels(name, vol.data, smoothing, sigma, edges)
    if not extra:
        return out
    info = catalog.info(name)
    links = info.get("extra") or {}
    for kind in extra:
        if kind not in EXTRA_CHANNELS:
            raise ValueError(f"unknown extra channel {kind!r}; known: {EXTRA_CHANNELS}")
        if kind in TIDAL_EXTRAS:
            for i, link in enumerate(TIDAL_LINKS, start=1):
                if link not in links:
                    raise KeyError(f"{name} has no extra grid {link!r} in the catalog (its 'extra' entry)")
                grid = catalog.load(links[link]).data
                if grid.shape != vol.data.shape:
                    raise ValueError(f"{links[link]} has shape {grid.shape}, {name} has {vol.data.shape}")
                if kind == "tidal_rolled":
                    grid = np.roll(grid, [size // 2 for size in grid.shape], axis=(0, 1, 2))
                out[f"{name}#{kind}#{i}"] = grid
            continue
        if kind != "wide" and not smoothing and kind not in DENSITY_EXTRAS:
            raise ValueError(f"the {kind} channel needs data.smoothing")
        if kind == "wide":
            if not smoothing:
                raise ValueError("the wide channel needs data.smoothing")
            out[f"{name}#wide"] = smooth_field(vol.data, WIDE_FACTOR * sigma, edges)
            continue
        link = "color" if kind == "color_wide" else kind
        if link not in links:
            raise KeyError(f"{name} has no extra grid {link!r} in the catalog (its 'extra' entry)")
        grid = catalog.load(links[link]).data
        if grid.shape != vol.data.shape:
            raise ValueError(f"{links[link]} has shape {grid.shape}, {name} has {vol.data.shape}")
        if kind in DENSITY_EXTRAS:
            out.update(_density_channels(f"{name}#{kind}", grid, smoothing, sigma, edges))
        else:
            if info.get("weights") != "luminosity":
                raise ValueError(f"the {kind} channel needs a luminosity-weighted input; {name} has "
                                 f"weights {info.get('weights')!r}")
            scale = WIDE_FACTOR if kind == "color_wide" else 1.0
            out[f"{name}#{kind}"] = weighted_mean(grid, vol.data, scale * sigma, edges)
        del grid
    return out


def weighted_mean(weighted: np.ndarray, weights: np.ndarray, sigma_cells: float,
                  edges: str = "wrap") -> np.ndarray:
    """smooth(weighted) / smooth(weights); where smooth(weights) is 0, the overall mean.

    ``weighted`` is the grid of weight x value (e.g. luminosity x color) and
    ``weights`` the grid of the weights, so the result is the weighted mean
    value within about ``sigma_cells`` of each cell.
    """
    num = smooth_field(weighted, sigma_cells, edges).astype(np.float64)
    den = smooth_field(weights, sigma_cells, edges).astype(np.float64)
    total = float(np.sum(weights, dtype=np.float64))
    if not total > 0:
        raise ValueError("the weights grid is empty")
    fill = float(np.sum(weighted, dtype=np.float64)) / total
    out = np.full(den.shape, fill, np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out.astype(np.float32)


def build(catalog: Catalog, name: str, smoothing: dict | None, norms: dict,
          train_mask: np.ndarray | None = None, kind: str = "log_standard",
          extra: list[str] | None = None) -> np.ndarray:
    """Normalized input of shape (n, n, n, channels).

    ``norms`` maps channel names to saved :class:`Normalizer` settings (as
    dicts); a channel missing from it is fit on ``train_mask`` and added.
    ``kind`` chooses what is fit: ``"log_standard"`` (:class:`Normalizer`) or
    ``"minmax"`` (:class:`MinMax`, the first paper's scaling). A color
    or color_wide channel (``extra``) is always fit with :class:`Standard`,
    and tidal channels with :class:`Arcsinh`.
    """
    if kind not in ("log_standard", "minmax"):
        raise ValueError("data.normalization must be 'log_standard' or 'minmax'")
    parts = []
    for key, data in channels(catalog, name, smoothing, extra).items():
        if key not in norms:
            if train_mask is None:
                raise ValueError(f"no saved normalization for {key!r}")
            if key.rsplit("#", 1)[-1] in RATIO_EXTRAS:
                fit = Standard.fit
            elif key.split("#")[1:2] and key.split("#")[1] in TIDAL_EXTRAS:
                fit = Arcsinh.fit
            else:
                fit = MinMax.fit if kind == "minmax" else Normalizer.fit
            norms[key] = fit(data, train_mask).to_dict()
        parts.append(normalizer(norms[key])(data))
    return np.stack(parts, axis=-1)


def n_channels(smoothing: dict | None, line_of_sight: dict | None = None, survey: dict | None = None,
               extra: list[str] | None = None) -> int:
    """Input channels: density (raw and/or smoothed), extra channels, coverage, line of sight.

    ``line_of_sight`` is the config's ``data.line_of_sight``: 4 channels,
    3 with ``distance: false``, none with ``channels: false``. ``survey`` is
    ``data.survey``: one coverage channel with ``coverage_channel: true``.
    ``extra`` is ``data.extra_channels``: ``counts`` and ``red`` add as many
    channels as the density, ``tidal`` and ``tidal_rolled`` three, the others
    one each.
    """
    density = 1 if not smoothing else (2 if smoothing.get("keep_raw", True) else 1)
    extras = sum(density if k in DENSITY_EXTRAS else len(TIDAL_LINKS) if k in TIDAL_EXTRAS else 1
                 for k in (extra or ()))
    coverage = 1 if survey and survey.get("coverage_channel", True) else 0
    return density + extras + coverage + n_los_channels(line_of_sight)


def shifted_labels(catalog: Catalog, names, labels_list):
    """Labels rolled by each input's ``grid_shift_cells`` (catalog), one copy per shift.

    A view built from a shifted box (``observe.radial_view``) is scored
    against labels shifted the same way.
    """
    cache, out = {}, []
    for name, y in zip(names, labels_list):
        shift = tuple(int(c) for c in catalog.info(name).get("grid_shift_cells", (0, 0, 0)))
        if not any(shift):
            out.append(y)
            continue
        key = (shift, id(y))
        if key not in cache:
            cache[key] = np.roll(y, shift, axis=(0, 1, 2))
        out.append(cache[key])
    return out


def align_line_of_sight(cfg, catalog, names, inputs, labels):
    """Inputs and per-input labels with every line of sight along z.

    Real-space inputs and inputs already seen along z are returned as they
    are, sharing one label array. An input seen along x or y is swapped with
    z (a contiguous copy), and gets a swapped copy of the labels, made once
    per axis. ``check_line_of_sight`` has already refused swaps that would
    move the split axis, so the slabs are the same in every frame.
    """
    swapped_labels = {}
    out_x, out_y = [], []
    for name, x in zip(names, inputs):
        swap = los_swap(cfg, catalog, name)
        if swap is None:
            out_x.append(x)
            out_y.append(labels)
            continue
        if swap not in swapped_labels:
            swapped_labels[swap] = np.ascontiguousarray(los_to_z(labels, swap))
        out_x.append(np.ascontiguousarray(los_to_z(x, swap)))
        out_y.append(swapped_labels[swap])
    return out_x, out_y
