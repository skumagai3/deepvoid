"""Angular survey masks: which directions on the sky a survey observed, and how completely.

A :class:`SkyMask` holds

- a completeness map: a grid of cells of ``step`` degrees in longitude and
  latitude of the mask's own frame, each with the fraction of targets that
  got a redshift (0 where nothing was observed: outside the footprint and in
  gaps), stored as uint8 (value / 255);
- a list of bright-star holes (center, radius), too small for the map's cells.

The SDSS DR7 mask comes from the NYU-VAGC dr72 mangle polygons (Blanton et
al. 2005): :func:`read_polygons`, :func:`rasterize` and :func:`star_holes`;
its frame is equatorial (longitude = RA, latitude = Dec). Synthetic masks
(:func:`synthetic_mask`) are drawn from DR7's measured statistics
(:func:`dr7_statistics`).

Rotations. A training crop sees a mask through a rotation ``R``: a direction
``d`` from the observer (box frame) looks up the mask at ``R @ d``.
:func:`random_rotation` draws ``R`` uniformly over all rotations.

Mangle conventions: a polygon is the intersection of caps. A cap (x, cm)
holds a point p if 1 - x.p <= cm for cm > 0, and its complement
(1 - x.p > |cm|) for cm < 0. Only caps set in ``USE_CAPS`` count.

NumPy only (astropy is imported inside :func:`read_polygons`).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

SR_TO_DEG2 = (180 / np.pi) ** 2


def unit_vectors(lon, lat) -> np.ndarray:
    """Unit vectors toward (longitude, latitude) in degrees, shape (..., 3)."""
    lon, lat = np.broadcast_arrays(np.radians(lon), np.radians(lat))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def lon_lat(xyz) -> tuple[np.ndarray, np.ndarray]:
    """Longitude in [0, 360) and latitude in degrees of (not necessarily unit) vectors."""
    xyz = np.asarray(xyz, dtype=np.float64)
    lon = np.degrees(np.arctan2(xyz[..., 1], xyz[..., 0])) % 360.0
    r = np.linalg.norm(xyz, axis=-1)
    lat = np.degrees(np.arcsin(np.clip(np.divide(xyz[..., 2], r, out=np.zeros_like(r), where=r > 0), -1, 1)))
    return lon, lat


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """A rotation matrix drawn uniformly over SO(3) (a normalized Gaussian quaternion)."""
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass
class SkyMask:
    """A completeness map (uint8, value / 255) and a list of star holes.

    ``values[i, j]`` covers longitude ``lon0 + i * step`` to ``lon0 + (i + 1) * step``
    (wrapping at 360 if the map spans all longitudes) and latitude
    ``lat0 + j * step`` to ``lat0 + (j + 1) * step``; directions off the map
    have completeness 0.
    """

    values: np.ndarray
    lon0: float
    lat0: float
    step: float
    star_centers: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    star_radii: np.ndarray = field(default_factory=lambda: np.zeros(0))
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.values = np.asarray(self.values, np.uint8)
        self.star_centers = np.asarray(self.star_centers, np.float64).reshape(-1, 3)
        self.star_radii = np.asarray(self.star_radii, np.float64).ravel()
        self._tree = None

    @property
    def full_lon(self) -> bool:
        """True if the map spans all longitudes (indices wrap)."""
        return abs(self.values.shape[0] * self.step - 360.0) < 1e-9

    def cells(self, xyz) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map cell (i, j) of each direction, and whether it is on the map."""
        lon, lat = lon_lat(xyz)
        nlon, nlat = self.values.shape
        i = np.floor(((lon - self.lon0) % 360.0) / self.step).astype(np.int64)
        j = np.floor((lat - self.lat0) / self.step).astype(np.int64)
        if self.full_lon:
            i %= nlon
        on = (i >= 0) & (i < nlon) & (j >= 0) & (j < nlat)
        return np.where(on, i, 0), np.where(on, j, 0), on

    def map_completeness(self, xyz) -> np.ndarray:
        """Completeness from the map alone (star holes ignored), float32 in [0, 1]."""
        i, j, on = self.cells(xyz)
        return np.where(on, self.values[i, j], 0).astype(np.float32) / 255.0

    def in_star_hole(self, xyz) -> np.ndarray:
        """True for directions inside a bright-star hole.

        Tests the 8 hole centers nearest each direction within the largest
        hole radius (DR7 has about 25 holes per deg² and radii up to about
        5 arcmin, so a direction has well under one such center on average).
        """
        xyz = np.asarray(xyz, np.float64)
        shape = xyz.shape[:-1]
        if len(self.star_radii) == 0 or xyz.size == 0:
            return np.zeros(shape, bool)
        if self._tree is None:
            self._tree = cKDTree(self.star_centers)
            self._chord_max = 2 * np.sin(np.radians(self.star_radii.max()) / 2) * (1 + 1e-9)
        u = xyz.reshape(-1, 3)
        u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-300)
        k = min(8, len(self.star_radii))
        d, idx = self._tree.query(u, k=k, distance_upper_bound=self._chord_max)
        d, idx = d.reshape(len(u), k), idx.reshape(len(u), k)
        hit = np.isfinite(d)
        chord = np.full(d.shape, np.inf)
        chord[hit] = 2 * np.sin(np.radians(self.star_radii[idx[hit]]) / 2)
        return (hit & (d <= chord)).any(axis=1).reshape(shape)

    def completeness(self, xyz, stars: bool = True) -> np.ndarray:
        """Completeness of each direction: the map's, 0 inside a star hole if ``stars``."""
        c = self.map_completeness(xyz)
        if stars:
            c = np.where(self.in_star_hole(xyz), 0.0, c).astype(np.float32)
        return c

    def area(self) -> dict:
        """Area (deg²) of the map with completeness > 0, and that area times completeness."""
        nlon, nlat = self.values.shape
        lat_edges = self.lat0 + self.step * np.arange(nlat + 1)
        cell = np.radians(self.step) * np.diff(np.sin(np.radians(lat_edges))) * SR_TO_DEG2
        on = (self.values > 0).sum(axis=0)
        weighted = (self.values.astype(np.float64) / 255).sum(axis=0)
        return {"covered": float(on @ cell), "covered_times_completeness": float(weighted @ cell)}

    def save(self, path: str | os.PathLike) -> None:
        header = json.dumps({"lon0": self.lon0, "lat0": self.lat0, "step": self.step, "meta": self.meta})
        np.savez_compressed(path, values=self.values, star_centers=self.star_centers,
                            star_radii=self.star_radii, header=np.array(header))

    @classmethod
    def load(cls, path: str | os.PathLike) -> "SkyMask":
        with np.load(path) as f:
            h = json.loads(str(f["header"]))
            return cls(values=f["values"], lon0=h["lon0"], lat0=h["lat0"], step=h["step"],
                       star_centers=f["star_centers"], star_radii=f["star_radii"], meta=h["meta"])


# ----------------------------------------------------------------------------- mangle polygons

def fill_enclosed_gaps(mask: SkyMask) -> SkyMask:
    """The mask with every gap enclosed by the footprint filled: its outer footprint.

    A gap is a connected set of unobserved map cells (completeness 0) that
    does not reach the edge of the map; on a map spanning all longitudes the
    longitude seam is not an edge. Filled cells get completeness 1; star
    holes are dropped. Used to measure distances to the footprint's outer
    edge separately from distances to gaps inside it.
    """
    from scipy import ndimage
    covered = mask.values > 0
    if mask.full_lon:
        # Put the seam at a longitude column with no coverage, if there is one,
        # so a gap crossing the seam is not mistaken for one touching the edge.
        empty = np.flatnonzero(~covered.any(axis=1))
        shift = -int(empty[0]) if len(empty) else 0
        if len(empty):
            filled = np.roll(ndimage.binary_fill_holes(np.roll(covered, shift, axis=0)), -shift, axis=0)
        else:
            nlon = covered.shape[0]
            filled = ndimage.binary_fill_holes(np.concatenate([covered] * 3))[nlon:2 * nlon]
    else:
        filled = ndimage.binary_fill_holes(covered)
    values = np.where(filled & ~covered, 255, mask.values).astype(np.uint8)
    return SkyMask(values, mask.lon0, mask.lat0, mask.step, meta={**mask.meta, "enclosed_gaps_filled": True})


def read_polygons(path: str | os.PathLike, columns=()) -> dict:
    """Caps, weights, areas and centers of a mangle polygon file in FITS form (NYU-VAGC / idlutils).

    ``columns``: extra per-polygon columns to read (e.g. "FGOTMAIN", "SECTOR",
    "ITYCHO"); those missing from the file are left out of the result.
    """
    from astropy.io import fits
    with fits.open(path, memmap=True) as h:
        d = h[1].data
        names = set(d.columns.names)
        x = np.asarray(d["XCAPS"], dtype=np.float64)
        cm = np.asarray(d["CMCAPS"], dtype=np.float64)
        ncaps = np.asarray(d["NCAPS"], dtype=np.int64)
        if x.ndim == 2:                        # one cap per polygon, stored without the cap axis
            x = x[:, None, :]
        if cm.ndim == 1:
            cm = cm[:, None]
        use = (np.asarray(d["USE_CAPS"], dtype=np.int64) if "USE_CAPS" in names
               else np.full(len(ncaps), -1, dtype=np.int64))
        k = np.arange(cm.shape[1])
        used = ((use[:, None] >> k) & 1).astype(bool) & (k[None, :] < ncaps[:, None])
        center = (unit_vectors(np.asarray(d["RA"], dtype=np.float64), np.asarray(d["DEC"], dtype=np.float64))
                  if {"RA", "DEC"} <= names else None)
        out = {"x": x, "cm": cm, "used": used, "ncaps": ncaps, "center": center,
               "weight": np.asarray(d["WEIGHT"], dtype=np.float64) if "WEIGHT" in names else np.ones(len(ncaps)),
               "str": np.asarray(d["STR"], dtype=np.float64) if "STR" in names else np.full(len(ncaps), np.nan),
               "columns": sorted(names)}
        for c in columns:
            if c in names:
                out[c] = np.asarray(d[c])
    return out


def _bounds(poly, center_radius):
    """Bounding circle (center, 1 - cos radius) of each polygon.

    The smaller of its 0.36 degree circle around RA, DEC (NYU-VAGC polygons
    lie inside it, Blanton et al. 2005, section 4.8) and its smallest used
    cap with cm > 0. inf where there is neither.
    """
    cm_pos = np.where(poly["used"] & (poly["cm"] > 0), poly["cm"], np.inf)
    j = np.argmin(cm_pos, axis=1)
    bound_cm = cm_pos[np.arange(len(j)), j]
    bound_x = poly["x"][np.arange(len(j)), j]
    if poly.get("center") is not None:
        cm_c = 1 - np.cos(np.radians(center_radius))
        use_c = cm_c < bound_cm
        bound_cm = np.where(use_c, cm_c, bound_cm)
        bound_x = np.where(use_c[:, None], poly["center"], bound_x)
    return bound_x, bound_cm


def _inside(poly, p, xyz):
    inside = np.ones(xyz.shape[:-1], dtype=bool)
    for k in np.flatnonzero(poly["used"][p]):
        d = 1.0 - xyz @ poly["x"][p, k]
        c = poly["cm"][p, k]
        inside &= (d <= c) if c >= 0 else (d > -c)
    return inside


def polygon_of(poly, xyz, center_radius: float = 0.36, label: str | None = None):
    """Index of the polygon containing each point (-1: none) and that polygon's weight.

    Only the points near each polygon (k-d tree on the points, within the
    polygon's bounding circle, :func:`_bounds`) are tested against its caps.
    A polygon with no bounding circle is tested against every point.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    out = np.full(len(xyz), -1, dtype=np.int64)
    tree = cKDTree(xyz)
    bound_x, bound_cm = _bounds(poly, center_radius)
    t0, every = time.time(), max(1, len(bound_cm) // 10)
    for p in range(len(bound_cm)):
        if label and p and p % every == 0:
            _progress(label, p, len(bound_cm), t0)
        if not np.isfinite(bound_cm[p]) or bound_cm[p] >= 2:
            cand = np.arange(len(xyz))
        else:
            cand = np.asarray(tree.query_ball_point(bound_x[p], np.sqrt(2 * bound_cm[p]) + 1e-9), dtype=np.int64)
        cand = cand[out[cand] < 0]
        if len(cand):
            out[cand[_inside(poly, p, xyz[cand])]] = p
    w = np.where(out >= 0, poly["weight"][np.maximum(out, 0)], 0.0)
    return out, w


def rasterize(poly, values, step: float = 1 / 60, lat_range=(-15.0, 75.0), center_radius: float = 0.36,
              label: str | None = None) -> np.ndarray:
    """Per-polygon values painted onto an all-longitude grid (cell centers tested).

    Returns float32 (360 / step, (lat_range[1] - lat_range[0]) / step), cell
    (i, j) at longitude (i + 0.5) step and latitude lat_range[0] + (j + 0.5)
    step, with ``values[p]`` in the cells whose centers lie in polygon p and
    0 elsewhere. Each polygon is tested only on the cells in the box of
    longitudes and latitudes around its bounding circle.
    """
    nlon = int(round(360.0 / step))
    nlat = int(round((lat_range[1] - lat_range[0]) / step))
    lon_c = (np.arange(nlon) + 0.5) * step
    lat_c = lat_range[0] + (np.arange(nlat) + 0.5) * step
    clon, slon = np.cos(np.radians(lon_c)), np.sin(np.radians(lon_c))
    clat, slat = np.cos(np.radians(lat_c)), np.sin(np.radians(lat_c))
    out = np.zeros((nlon, nlat), np.float32)
    bound_x, bound_cm = _bounds(poly, center_radius)
    if (~np.isfinite(bound_cm) | (bound_cm >= 2)).any():
        raise ValueError("a polygon has no bounding circle; rasterize needs one for every polygon")
    radius = np.degrees(np.arccos(1 - bound_cm))
    blon, blat = lon_lat(bound_x)
    values = np.asarray(values, np.float32)
    t0, every = time.time(), max(1, len(radius) // 20)
    for p in range(len(radius)):
        if label and p and p % every == 0:
            _progress(label, p, len(radius), t0)
        if values[p] == 0:
            continue
        r = radius[p] + step
        j0 = max(int(np.floor((blat[p] - r - lat_range[0]) / step)), 0)
        j1 = min(int(np.ceil((blat[p] + r - lat_range[0]) / step)) + 1, nlat)
        if j1 <= j0:
            continue
        s_r, c_lat = np.sin(np.radians(min(r, 90.0))), np.cos(np.radians(blat[p]))
        if s_r >= c_lat:                       # the circle reaches a pole: all longitudes
            ii = np.arange(nlon)
        else:
            dlon = np.degrees(np.arcsin(s_r / c_lat)) + step
            i0 = int(np.floor((blon[p] - dlon) / step))
            ii = np.arange(i0, i0 + int(np.ceil(2 * dlon / step)) + 2) % nlon
        jj = np.arange(j0, j1)
        xyz = np.stack([clat[None, jj] * clon[ii, None], clat[None, jj] * slon[ii, None],
                        np.broadcast_to(slat[None, jj], (len(ii), len(jj)))], axis=-1)
        inside = _inside(poly, p, xyz)
        if inside.any():
            ia, ja = np.nonzero(inside)
            out[ii[ia], jj[ja]] = values[p]
    return out


def star_holes(poly, itycho=None) -> tuple[np.ndarray, np.ndarray]:
    """Bright-star holes from a bright star mask: one per star.

    Polygons of the same star (``itycho`` >= 0; a hole split at window
    polygon edges) are joined; others count on their own. Each hole is a
    circle of the same total area (radius arccos(1 - A / 2 pi)), centered
    on the area-weighted mean of its polygons' centers (RA, DEC; without
    them, the axis of each polygon's smallest cap). Returns (centers (S, 3),
    radii in degrees (S,)).
    """
    n = len(poly["str"])
    itycho = np.full(n, -1) if itycho is None else np.asarray(itycho, np.int64)
    key = np.where(itycho >= 0, itycho, -1 - np.arange(n))
    _, group = np.unique(key, return_inverse=True)
    area = np.bincount(group, weights=poly["str"])
    centers = poly["center"] if poly.get("center") is not None else _bounds(poly, 0.36)[0]
    c = np.stack([np.bincount(group, weights=centers[:, a] * poly["str"]) for a in range(3)], axis=1)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    radius = np.degrees(np.arccos(np.clip(1 - area / (2 * np.pi), -1, 1)))
    return c, radius


def sector_table(poly, sector, completeness) -> dict:
    """Area (deg²) and completeness of each sector, from the window's polygons."""
    sector = np.asarray(sector, np.int64)
    ids, group = np.unique(sector, return_inverse=True)
    area = np.bincount(group, weights=poly["str"] * (poly["weight"] > 0)) * SR_TO_DEG2
    comp = np.bincount(group, weights=np.asarray(completeness, float) * poly["str"]) / np.maximum(
        np.bincount(group, weights=poly["str"]), 1e-300)
    keep = area > 0
    return {"sector": ids[keep], "area_deg2": area[keep], "completeness": comp[keep]}


def _progress(label, done, total, t0):
    el = time.time() - t0
    print(f"  {label}: {done / total:.0%} of {total:,}, {el:.0f} s, about {el * (total - done) / done:.0f} s left",
          flush=True)


# ----------------------------------------------------------------------------- synthetic masks

def dr7_statistics(sectors: dict, gap_radius_deg, gap_area_deg2, star_radius_deg, window_area_deg2: float,
                   gap_step_deg: float) -> dict:
    """The DR7 numbers a synthetic mask is drawn from.

    ``sectors`` from :func:`sector_table` (window sectors with completeness
    > 0 count for the sector sizes and completeness draws; sectors with
    completeness 0 are gaps), the gaps found in notebook 29 (equivalent radii
    and areas), the star-hole radii, the window area. Rates are per deg² of
    the window.
    """
    on = sectors["completeness"] > 0
    return {"sector_area_deg2": np.asarray(sectors["area_deg2"])[on],
            "sector_completeness": np.asarray(sectors["completeness"])[on],
            "gap_radius_deg": np.asarray(gap_radius_deg, float),
            "gap_rate": len(gap_radius_deg) / window_area_deg2,
            "gap_step_deg": float(gap_step_deg),
            "star_radius_deg": np.asarray(star_radius_deg, float),
            "star_rate": len(star_radius_deg) / window_area_deg2,
            "window_area_deg2": float(window_area_deg2)}


def synthetic_mask(rng: np.random.Generator, stats: dict, area_range=(3000.0, 10000.0), max_cuts: int = 3,
                   step: float = 1 / 60, sector_step: float = 4 / 60) -> SkyMask:
    """A survey mask drawn from DR7's statistics, in its own frame centered at (180°, 0°).

    - Footprint: a cap whose area is uniform in ``area_range`` (deg²), cut by
      0 to ``max_cuts`` random great circles, each passing at a uniformly
      random 0.3 to 1 cap radius from the center on a random side.
    - Sectors: Voronoi cells of random points, one per mean DR7 sector area,
      each with a completeness drawn from the DR7 sectors (cells assigned on a
      ``sector_step`` grid, then copied to the finer map).
    - Gaps: circles of radii drawn from the DR7 gaps, at the DR7 rate per deg²,
      completeness 0 (DR7's gaps are often strips; circles of the same area).
    - Star holes: circles of radii drawn from DR7's, at DR7's rate per deg².
    """
    area = rng.uniform(*area_range)
    theta = np.degrees(np.arccos(1 - area / SR_TO_DEG2 / (2 * np.pi)))
    center = np.array([-1.0, 0.0, 0.0])                       # (lon, lat) = (180, 0)
    span = 2 * theta + 2 * step
    lon0, lat0 = 180.0 - span / 2, -span / 2
    n = int(np.ceil(span / step))
    lon_c = lon0 + (np.arange(n) + 0.5) * step
    lat_c = lat0 + (np.arange(n) + 0.5) * step

    def grid_xyz(lon, lat):
        return unit_vectors(lon[:, None], lat[None, :])

    # footprint: the cap and the cuts, on the fine grid (in chunks of longitude)
    normals = []
    e1, e2 = np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])   # tangent directions at the center
    for _ in range(rng.integers(0, max_cuts + 1)):
        psi = rng.uniform(0, 2 * np.pi)
        t = np.cos(psi) * e1 + np.sin(psi) * e2
        delta = np.radians(rng.uniform(0.3, 1.0) * theta)
        normals.append(np.cos(delta) * t - np.sin(delta) * center)   # the great circle n.p = 0; n.c < 0
    foot = np.zeros((n, n), bool)
    for i in range(0, n, 256):
        xyz = grid_xyz(lon_c[i:i + 256], lat_c)
        f = xyz @ center >= np.cos(np.radians(theta))
        for normal in normals:
            f &= xyz @ normal <= 0
        foot[i:i + 256] = f
    cuts = [v.tolist() for v in normals]

    # sectors on a coarser grid
    mean_area = float(np.mean(stats["sector_area_deg2"]))
    n_seeds = max(1, rng.poisson(area / mean_area))
    seeds = _random_in_cap(rng, center, theta + 1.0, n_seeds)
    seed_comp = rng.choice(stats["sector_completeness"], size=len(seeds))
    m = int(np.ceil(span / sector_step))
    coarse = grid_xyz(lon0 + (np.arange(m) + 0.5) * sector_step, lat0 + (np.arange(m) + 0.5) * sector_step)
    _, owner = cKDTree(seeds).query(coarse.reshape(-1, 3))
    comp_coarse = seed_comp[owner].reshape(m, m)
    k = np.minimum((np.arange(n) * step / sector_step).astype(np.int64), m - 1)
    comp = comp_coarse[np.ix_(k, k)].astype(np.float32)
    comp[~foot] = 0.0

    # gaps: circles of completeness 0
    n_gaps = rng.poisson(stats["gap_rate"] * area)
    gap_c = _random_in_cap(rng, center, theta, n_gaps)
    gap_r = rng.choice(stats["gap_radius_deg"], size=n_gaps)
    for c, r in zip(gap_c, gap_r):
        lo, la = lon_lat(c)
        dl = r / max(np.cos(np.radians(min(abs(la) + r, 89.0))), 1e-3)
        i0, i1 = np.searchsorted(lon_c, [lo - dl, lo + dl])
        j0, j1 = np.searchsorted(lat_c, [la - r, la + r])
        if i1 <= i0 or j1 <= j0:
            continue
        sub = grid_xyz(lon_c[i0:i1], lat_c[j0:j1]) @ c >= np.cos(np.radians(r))
        comp[i0:i1, j0:j1][sub] = 0.0

    # star holes
    n_stars = rng.poisson(stats["star_rate"] * area)
    star_c = _random_in_cap(rng, center, theta, n_stars)
    star_r = rng.choice(stats["star_radius_deg"], size=n_stars)
    values = np.round(np.clip(comp, 0, 1) * 255).astype(np.uint8)
    values[(comp > 0) & (values == 0)] = 1
    meta = {"kind": "synthetic", "area_deg2": float(area), "cap_radius_deg": float(theta), "cuts": cuts,
            "sectors": int(len(seeds)), "gaps": int(n_gaps), "stars": int(n_stars)}
    return SkyMask(values=values, lon0=lon0, lat0=lat0, step=step, star_centers=star_c, star_radii=star_r,
                   meta=meta)


def _random_in_cap(rng, center, theta_deg, n) -> np.ndarray:
    """n directions uniform on the sphere within theta_deg of center."""
    if n == 0:
        return np.zeros((0, 3))
    cos_t = rng.uniform(np.cos(np.radians(min(theta_deg, 180.0))), 1.0, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    sin_t = np.sqrt(1 - cos_t ** 2)
    a = np.array([0.0, 0.0, 1.0]) if abs(center[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(center, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(center, e1)
    return cos_t[:, None] * center + sin_t[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2)
