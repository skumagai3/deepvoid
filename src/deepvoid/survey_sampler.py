"""Training crops seen through survey masks, gridded from tracers per crop.

For each crop of a batch (``survey_inputs`` describes what is observed):

1. On the CPU, with NumPy: draw the input (curriculum weights), the crop
   origin (inside the training slab or wedge), then the view: a mask (by
   ``mask_mix``, then uniformly within the group), a uniformly random
   rotation and r_max uniform in ``r_max``; the view is drawn again until at
   least ``min_observed`` of the crop is observed (estimated on 8^3 points),
   and after ``MAX_VIEW_TRIES`` failures the origin is drawn again. Then
   the tracers that reach the crop padded by the smoothing kernel's radius
   are thinned by completeness and weighted, and the fill is added.
2. On the GPU, with TensorFlow: cloud-in-cell gridding of the padded block,
   the coverage of every grid point (mask lookup), the smoothing (separable
   Gaussian convolutions with no padding, so the block shrinks to the crop),
   normalization, the coverage channel, the labels (``IGNORE`` where not
   observed), then the line-of-sight channels and the symmetry, as in
   ``pipeline.CropSampler``.

With the ``wide`` extra channel the same tracers are also smoothed with
``inputs.WIDE_FACTOR`` times the sigma, corrected at the survey's edges the same
way, and the padding grows to that kernel's radius. Channels: raw, smooth, wide,
coverage, then the line of sight. With ``thin_wall`` the batches carry loss
weights: walls are tagged as thin on the full label box, before the mask, and
unobserved voxels stay out of the loss whatever their weight (``IGNORE``).

Every draw for global step ``s`` comes from ``np.random.default_rng((seed,
s))``, so a batch depends only on its step, as with ``CropSampler``.

Requires TensorFlow.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
import keras

from .curriculum import input_probabilities
from .inputs import WIDE_FACTOR
from .labels import IGNORE
from .observe.sky_mask import SkyMask, random_rotation
from .pipeline import PERMUTATIONS, Z_PERMUTATIONS, _line_of_sight, _symmetry, _turn_vectors
from .preprocess import FLOOR
from .survey_inputs import (TracerIndex, View, gather_tracers, gaussian_kernel, kernel_radius,
                            observed_fraction)

MAX_VIEW_TRIES = 200     # views drawn for one origin before a new origin is drawn
MAX_ORIGIN_TRIES = 50


class SurveySampler(keras.utils.PyDataset):
    """Random crops seen through survey masks, for ``model.fit``.

    Parameters
    ----------
    indexes:
        One :class:`TracerIndex` per input (redshift-space tracers of one view,
        positions in the view's frame, observer at ``observer``).
    labels:
        One integer label array (n, n, n) per input, already shifted to the
        input's view (``inputs.shifted_labels``). None where there are no
        labels (a real survey): the batches then hold 0 where observed.
    region:
        The training slab or wedge; with a wedge, ``shifts`` gives each
        input's ``grid_shift_cells`` as for ``CropSampler``. None for a
        sampler that only builds crops placed by the caller (scoring).
    masks:
        Mask name -> :class:`SkyMask`. ``mask_groups`` maps a group name
        ("dr7", "synthetic") to its mask names; ``mask_mix`` maps a group name
        to its probability.
    norms:
        Per input, the normalizers of its channels as saved by the run (dicts
        with ``mean``, ``std``, ``floor``): ``{"raw": ..., "smooth": ...}``,
        either may be missing (``keep_raw: false``, no smoothing). With
        ``"wide"`` the wide channel is made (every input or none).
    rho_bar:
        Per input, the box mean of its unmasked grid (the density unit).
    sigma_cells:
        Per input, the smoothing sigma in cells (None: no smoothed channel).
    fill, coverage_channel, r_max, min_observed:
        See ``config.py`` (``data.survey``).
    thin_wall:
        None, or {"weight", "thickness_cells", "classes"} as for
        ``pipeline.CropSampler``: batches become (x, y, w).
    Others as for ``pipeline.CropSampler``.
    """

    def __init__(self, indexes: list[TracerIndex], labels: list[np.ndarray], region, masks: dict[str, SkyMask],
                 mask_groups: dict[str, list[str]], mask_mix: dict[str, float], norms: list[dict],
                 rho_bar: list[float], sigma_cells: list[float | None], n: int, box: float,
                 fill: str = "empty", coverage_channel: bool = True, r_max=(100.0, 355.0),
                 min_observed: float = 0.1, crop: int = 96, batch_size: int = 8, steps_per_epoch: int = 200,
                 rotate=True, seed: int = 0, spacings: list[float] | None = None, curriculum: dict | None = None,
                 label_copies: int = 1, line_of_sight: dict | None = None, shifts: list | None = None,
                 observer=(0.0, 0.0, 0.0), star_fractions: dict | None = None,
                 thin_wall: dict | None = None, **kwargs):
        super().__init__(**kwargs)
        k = len(indexes)
        if not (len(labels) == len(norms) == len(rho_bar) == len(sigma_cells) == k):
            raise ValueError("need one label array, normalization, rho_bar and sigma per input")
        if spacings is not None and len(spacings) != k:
            raise ValueError("need one spacing per input")
        if fill not in ("empty", "random"):
            raise ValueError("fill must be 'empty' or 'random'")
        if len({"wide" in nm for nm in norms}) != 1:
            raise ValueError("the wide channel must be on for every input or for none")
        if "wide" in norms[0] and not all(sigma_cells):
            raise ValueError("the wide channel needs a smoothing sigma for every input")
        if thin_wall is not None and label_copies > 1:
            raise ValueError("thin_wall weights do not work with several outputs")
        groups = [g for g, p in mask_mix.items() if p > 0]
        if not groups or any(g not in mask_groups or not mask_groups[g] for g in groups):
            raise ValueError(f"mask_mix {mask_mix} needs masks in each group used: {mask_groups}")
        self.indexes, self.labels = indexes, [None if y is None else np.asarray(y, np.uint8) for y in labels]
        self.masks, self.groups = masks, groups
        self.group_members = {g: list(mask_groups[g]) for g in groups}
        p = np.array([mask_mix[g] for g in groups], float)
        self.group_p = p / p.sum()
        self.norms, self.rho_bar, self.sigma = norms, [float(r) for r in rho_bar], sigma_cells
        self.wide = "wide" in norms[0]
        self.rad_smooth = [kernel_radius(s) if s else 0 for s in sigma_cells]
        self.rad = [kernel_radius(WIDE_FACTOR * s) for s in sigma_cells] if self.wide else self.rad_smooth
        self.n, self.box, self.cell = int(n), float(box), float(box) / int(n)
        self.fill, self.coverage_channel = fill, bool(coverage_channel)
        self.r_max, self.min_observed = (float(r_max[0]), float(r_max[1])), float(min_observed)
        self.crop, self.batch_size, self.steps = int(crop), int(batch_size), int(steps_per_epoch)
        self.rotate, self.seed, self.spacings, self.curriculum = rotate, int(seed), spacings, curriculum
        self.label_copies, self.observer = label_copies, np.asarray(observer, np.float64)
        if star_fractions is None:
            from .survey_inputs import star_fraction
            star_fractions = {name: star_fraction(m) for name, m in masks.items()}
        self.star_fractions = star_fractions
        self.device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
        self.n_inputs = k
        # crop origins: as CropSampler (wedge tables per input shift, or slab ranges)
        shifts = shifts or [(0, 0, 0)] * k
        self.tables = self.z_tables = self.ranges = None
        if region is None:            # crops placed by the caller only (scoring), no random origins
            pass
        elif hasattr(region, "crop_origin_table"):
            self.tables = [region.crop_origin_table(crop, n, tuple(sh)) for sh in shifts]
            self.z_tables = [region.z_origins(crop, n, int(sh[2])) if hasattr(region, "z_origins")
                             else np.arange(n - crop + 1, dtype=np.int32) for sh in shifts]
            self.ranges = None
        else:
            self.ranges = region.crop_origins(crop, n)
        used = sorted({name for g in self.groups for name in self.group_members[g]})
        with tf.device(self.device):
            self.rasters = {name: _raster_tensors(masks[name], self.device) for name in used}
            self.kernels = [tf.constant(gaussian_kernel(s), tf.float32) if s else None for s in sigma_cells]
            self.wide_kernels = [tf.constant(gaussian_kernel(WIDE_FACTOR * s), tf.float32) if self.wide else None
                                 for s in sigma_cells]
        self.thin = self.thin_weight = self.thin_share = None
        if thin_wall is not None:             # one tag array per distinct label array
            from .thin import thin_structure
            by_id = {}
            for y in labels:
                if id(y) not in by_id:
                    by_id[id(y)] = thin_structure(np.asarray(y), thin_wall["thickness_cells"], thin_wall["classes"])
            self.thin = [by_id[id(y)] for y in labels]
            first = np.asarray(labels[0])
            self.thin_share = {int(c): float(self.thin[0][first == c].mean()) if (first == c).any()
                               else float("nan") for c in thin_wall["classes"]}
            self.thin_weight = float(thin_wall["weight"])
        self.offsets = tf.range(crop, dtype=tf.int32)
        self.n_density = (sum(1 for key in ("raw", "smooth", "wide") if key in norms[0])
                          + (1 if self.coverage_channel else 0))
        self.los = None
        if line_of_sight is not None:
            los = dict(line_of_sight)
            if int(los["n"]) != n:
                raise ValueError(f"line_of_sight n ({los['n']}) differs from the grid ({n})")
            self.los = {"observer": tf.constant(np.asarray(los.get("observer", (0, 0, 0)), np.float32)),
                        "r_mean": float(los["r_mean"]), "r_std": float(los["r_std"]),
                        "distance": bool(los.get("distance", True)),
                        "box": self.box if los.get("wrap", True) else None}
        self.set_epoch(0)

    # -- PyDataset interface, as CropSampler
    def __len__(self) -> int:
        return self.steps

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index):
        return self.batch_at(self.epoch * self.steps + index)

    def batches(self, first_step: int, last_step: int):
        for step in range(first_step, last_step):
            yield self.batch_at(step)

    def batch_at(self, step: int):
        return self.build(self.draws(step))

    # -- the CPU part
    def _origin(self, rng, v):
        if self.ranges is None and self.tables is None:
            raise ValueError("this sampler has no region to draw crop origins from")
        if self.ranges is not None:
            return np.array([r.start + rng.integers(len(r)) for r in self.ranges], np.int64)
        xy = self.tables[v][rng.integers(len(self.tables[v]))]
        return np.array([xy[0], xy[1], self.z_tables[v][rng.integers(len(self.z_tables[v]))]], np.int64)

    def _view(self, rng):
        g = self.groups[rng.choice(len(self.groups), p=self.group_p)]
        name = self.group_members[g][rng.integers(len(self.group_members[g]))]
        return View(mask=name, rotation=random_rotation(rng), r_max=float(rng.uniform(*self.r_max)))

    def draws(self, step: int) -> list[dict]:
        """Everything random about the batch of global step ``step``, and the crops' tracers."""
        rng = np.random.default_rng((self.seed, int(step)))
        p = input_probabilities(self.curriculum, self.n_inputs, int(step) // self.steps)
        out = []
        for _ in range(self.batch_size):
            v = int(rng.choice(self.n_inputs, p=p))
            for _ in range(MAX_ORIGIN_TRIES):
                origin = self._origin(rng, v)
                for tries in range(1, MAX_VIEW_TRIES + 1):
                    view = self._view(rng)
                    f = observed_fraction(origin, self.crop, self.cell, self.box, self.masks, view,
                                          observer=self.observer)
                    if f >= self.min_observed:
                        break
                else:
                    continue
                break
            else:
                raise RuntimeError(f"no view observes {self.min_observed:.0%} of a crop after "
                                   f"{MAX_ORIGIN_TRIES} origins; check r_max and the masks")
            thin_seed = int(rng.integers(2 ** 62))
            fill_rng = np.random.default_rng(int(rng.integers(2 ** 62)))   # drawn either way: same crops for both fills
            pos, w, o, g = gather_tracers(self.indexes[v], origin, self.crop, self.rad[v], self.cell, self.box,
                                          self.masks, view, self.fill, thin_seed, fill_rng, self.star_fractions,
                                          self.observer)
            out.append({"input": v, "origin": origin, "view": view, "view_tries": tries,
                        "observed_estimate": f, "thin_seed": thin_seed, "block_origin": o, "block": g,
                        "pos_cells": (pos / self.cell - o).astype(np.float32), "weights": w.astype(np.float32)})
        sym = None
        if self.rotate:
            perm = (int(Z_PERMUTATIONS.numpy()[rng.integers(2)]) if self.rotate == "z"
                    else int(rng.integers(6)))
            sym = (perm, rng.integers(0, 2, 3).astype(np.int32))
        return {"crops": out, "symmetry": sym}

    # -- the GPU part
    def crop_fields(self, d: dict):
        """(raw, smooth, coverage) of one crop as tensors (crop,) * 3: unnormalized densities, bool."""
        f = self.all_fields(d)
        return f["raw"], f["smooth"], f["cover"]

    def all_fields(self, d: dict) -> dict:
        """As :meth:`crop_fields`, by name, with ``wide`` (None without the wide channel)."""
        v, view = d["input"], d["view"]
        if view.mask not in self.rasters:
            with tf.device(self.device):
                self.rasters[view.mask] = _raster_tensors(self.masks[view.mask], self.device)
        r = self.rasters[view.mask]
        with tf.device(self.device):
            raw, smooth, wide, cover = _crop_fields(
                tf.constant(d["pos_cells"]), tf.constant(d["weights"]),
                tf.constant(d["block_origin"], tf.int32), tf.constant(d["block"], tf.int32),
                tf.constant(self.rad[v], tf.int32), tf.constant(self.rad_smooth[v], tf.int32),
                tf.constant(self.crop, tf.int32),
                self.kernels[v] if self.kernels[v] is not None else tf.ones([1], tf.float32),
                tf.constant(self.cell, tf.float64), tf.constant(self.n, tf.int32),
                tf.constant(self.observer, tf.float64), tf.constant(view.rotation, tf.float64),
                tf.constant(view.r_max, tf.float64), *r, tf.constant(self.fill == "random"),
                wide_kernel=self.wide_kernels[v], r_min=tf.constant(view.r_min, tf.float64))
        return {"raw": raw, "smooth": smooth, "wide": wide if self.wide else None, "cover": cover}

    def build(self, draws: dict):
        xs, ys, ws, origins, vs = [], [], [], [], []
        for d in draws["crops"]:
            v = d["input"]
            fields = self.all_fields(d)
            cover = fields["cover"]
            with tf.device(self.device):
                chans = []
                for key in ("raw", "smooth", "wide"):
                    if key in self.norms[v]:
                        nm, field = self.norms[v][key], fields[key]
                        x = tf.math.log(field / self.rho_bar[v] + nm.get("floor", FLOOR)) / np.log(10.0)
                        chans.append((x - nm["mean"]) / nm["std"])
                if self.coverage_channel:
                    chans.append(tf.cast(cover, tf.float32))
                xs.append(tf.stack(chans, axis=-1))
                o = d["origin"]
                y = (0 if self.labels[v] is None else
                     self.labels[v][o[0]:o[0] + self.crop, o[1]:o[1] + self.crop, o[2]:o[2] + self.crop])
                ys.append(tf.where(cover, tf.constant(y, tf.int32), IGNORE))
                if self.thin is not None:
                    t = self.thin[v][o[0]:o[0] + self.crop, o[1]:o[1] + self.crop, o[2]:o[2] + self.crop]
                    ws.append(tf.constant(1.0 + (self.thin_weight - 1.0) * t.astype(np.float32), tf.float32))
            origins.append(o)
            vs.append(v)
        with tf.device(self.device):
            x, y = tf.stack(xs), tf.stack(ys)
            w = tf.stack(ws) if ws else None
            if self.los is not None:
                g = _line_of_sight(tf.constant(np.array(origins), tf.int32), self.offsets, self.cell, self.los["box"],
                                   self.los["observer"], self.los["r_mean"], self.los["r_std"])
                if not self.los["distance"]:
                    g = g[..., :3]
                x = tf.concat([x, g], axis=-1)
            if draws["symmetry"] is not None:
                p, flips = tf.constant(draws["symmetry"][0], tf.int32), tf.constant(draws["symmetry"][1])
                x, y = _symmetry(x, p, flips), _symmetry(y, p, flips)
                w = _symmetry(w, p, flips) if w is not None else None
                if self.los is not None:
                    x = _turn_vectors(x, p, flips, self.n_density)
            x, y = tf.cast(x, tf.float32), tf.cast(y, tf.int32)
        if self.label_copies > 1:
            y = (y,) * self.label_copies
        if self.spacings is not None:
            s = tf.reshape(tf.constant([self.spacings[v] for v in vs], tf.float32), [-1, 1, 1, 1, 1])
            x = {"density": x, "spacing": s}
        return (x, y) if w is None else (x, y, w)


_RASTERS: dict = {}      # (id of the SkyMask, device) -> tensors, shared by every sampler


def _raster_tensors(m: SkyMask, device: str):
    """A mask's map and its layout as tensors, for :func:`_crop_fields`, made once per device.

    The map is stored as float16 holding the integers 0-255 (exact): TensorFlow
    has no GPU gather for uint8.
    """
    key = (id(m), device)
    if key not in _RASTERS:
        nlon, nlat = m.values.shape
        _RASTERS[key] = (m, (tf.constant(m.values.reshape(-1).astype(np.float16)), tf.constant(nlon, tf.int64),
                             tf.constant(nlat, tf.int64), tf.constant(m.lon0, tf.float64),
                             tf.constant(m.lat0, tf.float64), tf.constant(m.step, tf.float64),
                             tf.constant(m.full_lon)))
    return _RASTERS[key][1]


def _mod360(x):
    """x modulo 360 in [0, 360), as NumPy's % (floormod written out: no GPU kernel needed)."""
    return x - 360.0 * tf.floor(x / 360.0)


@tf.function(reduce_retracing=True)
def _crop_fields(pos, w, block_origin, g, rad, rad_smooth, crop, kernel, cell, n, observer, rotation, r_max,
                 values, nlon, nlat, lon0, lat0, step, full_lon, random_fill, wide_kernel=None, r_min=0.0):
    """Grid, observe and smooth one padded block; return the crop (raw, smooth, wide, coverage).

    ``pos`` are local cell coordinates in the block (grid point i at i).
    Same results as ``survey_inputs.build_block`` cut to the crop. The block is
    padded by ``rad``, the radius of the widest kernel; ``rad_smooth`` is that of
    ``kernel``. Without ``wide_kernel`` the wide field is an empty tensor.
    """
    # cloud-in-cell onto (g + 2)^3 (index shifted by one), then the block's g^3
    i0 = tf.floor(pos)
    d = pos - i0
    i0 = tf.cast(i0, tf.int32) + 1
    size = g + 2
    grid = tf.zeros(tf.stack([size, size, size]), tf.float32)
    for dx in (0, 1):
        wx = d[:, 0] if dx else 1 - d[:, 0]
        for dy in (0, 1):
            wy = d[:, 1] if dy else 1 - d[:, 1]
            for dz in (0, 1):
                wz = d[:, 2] if dz else 1 - d[:, 2]
                idx = i0 + tf.constant([dx, dy, dz], tf.int32)
                ok = tf.reduce_all((idx >= 0) & (idx < size), axis=1)
                grid = tf.tensor_scatter_nd_add(grid, tf.boolean_mask(idx, ok),
                                                tf.boolean_mask(w * wx * wy * wz, ok))
    raw = grid[1:g + 1, 1:g + 1, 1:g + 1]

    # coverage of every grid point of the block
    ax = tf.cast(block_origin[:, None] + tf.range(g)[None, :], tf.float64)        # (3, g) cell indices
    inside_axis = (ax >= 0) & (ax < tf.cast(n, tf.float64))
    pts = ax * cell - observer[:, None]
    x, y, z = pts[0][:, None, None], pts[1][None, :, None], pts[2][None, None, :]
    shape = tf.stack([g, g, g])
    x, y, z = (tf.broadcast_to(a, shape) for a in (x, y, z))
    r = tf.sqrt(x * x + y * y + z * z)
    mx = rotation[0, 0] * x + rotation[0, 1] * y + rotation[0, 2] * z
    my = rotation[1, 0] * x + rotation[1, 1] * y + rotation[1, 2] * z
    mz = rotation[2, 0] * x + rotation[2, 1] * y + rotation[2, 2] * z
    deg = 180.0 / np.pi
    lon = _mod360(tf.math.atan2(my, mx) * deg)
    lat = tf.math.asin(tf.clip_by_value(tf.math.divide_no_nan(mz, r), -1.0, 1.0)) * deg
    i = tf.cast(tf.floor(_mod360(lon - lon0) / step), tf.int64)
    j = tf.cast(tf.floor((lat - lat0) / step), tf.int64)
    i = tf.where(full_lon & (i >= nlon), i - nlon, i)          # lon - lon0 rounded up to 360
    on_map = (i >= 0) & (i < nlon) & (j >= 0) & (j < nlat)
    flat = tf.where(on_map, i * nlat + j, tf.zeros_like(i))
    c = tf.gather(values, flat)
    in_box = (inside_axis[0][:, None, None] & inside_axis[1][None, :, None] & inside_axis[2][None, None, :])
    cover = in_box & (r > tf.cast(r_min, tf.float64)) & (r <= r_max) & on_map & (c > 0)

    if not random_fill:
        raw = raw * tf.cast(cover, tf.float32)
    s = tf.stack([rad, rad, rad])
    size_c = tf.stack([crop, crop, crop])
    cover_c = tf.slice(cover, s, size_c)
    raw_c = tf.slice(raw, s, size_c)
    stack = tf.stack([raw, tf.cast(cover, tf.float32)])[..., None]          # (2, g, g, g, 1)
    # the narrow kernel needs only the crop and its own radius around it
    e = rad - rad_smooth
    side = crop + 2 * rad_smooth
    inner = tf.slice(stack, tf.stack([0, e, e, e, 0]), tf.stack([2, side, side, side, 1]))
    inner.set_shape([2, None, None, None, 1])
    smooth = _smooth(inner, kernel, cover_c, random_fill)
    wide = _smooth(stack, wide_kernel, cover_c, random_fill) if wide_kernel is not None else tf.zeros([0])
    return raw_c, smooth, wide, cover_c


def _smooth(stack, kernel, cover_c, random_fill):
    """Gaussian smoothing of (density, coverage), (2, m, m, m, 1), cut to the crop by the kernel's radius.

    Separable, no padding: each axis goes from m to m - 2 radius. With empty
    fill the density is divided by the smoothed coverage and is 0 where the
    crop is not observed.
    """
    for shape_k in ([-1, 1, 1, 1, 1], [1, -1, 1, 1, 1], [1, 1, -1, 1, 1]):
        stack = tf.nn.conv3d(stack, tf.reshape(kernel, shape_k), strides=[1, 1, 1, 1, 1], padding="VALID")
    num, den = stack[0, ..., 0], stack[1, ..., 0]
    return tf.where(random_fill, num, tf.math.divide_no_nan(num, den) * tf.cast(cover_c, tf.float32))
