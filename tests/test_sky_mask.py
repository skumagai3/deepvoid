import numpy as np
import pytest

from deepvoid.observe.sky_mask import (SkyMask, dr7_statistics, lon_lat, polygon_of, random_rotation,
                                       rasterize, sector_table, star_holes, synthetic_mask, unit_vectors)

TILE = 0.3   # degrees; tiles fit inside the 0.36 degree center circle the readers assume


def _tiles(lon_range=(100.0, 103.0), lat_range=(29.1, 30.9)):
    """Non-overlapping lon-lat boxes as mangle polygons (4 caps each), like a balkanized mask."""
    l0s = np.arange(*lon_range, TILE)
    b0s = np.arange(*lat_range, TILE)
    x, cm, center, box = [], [], [], []
    for l0 in l0s:
        for b0 in b0s:
            l1, b1 = l0 + TILE, b0 + TILE
            r0, r1 = np.radians(l0), np.radians(l1)
            x.append([[0, 0, 1], [0, 0, 1], [-np.sin(r0), np.cos(r0), 0], [np.sin(r1), -np.cos(r1), 0]])
            cm.append([1 - np.sin(np.radians(b0)), -(1 - np.sin(np.radians(b1))), 1.0, 1.0])
            center.append(unit_vectors(l0 + TILE / 2, b0 + TILE / 2))
            box.append((l0, l1, b0, b1))
    n = len(x)
    poly = {"x": np.array(x, float), "cm": np.array(cm, float), "used": np.ones((n, 4), bool),
            "ncaps": np.full(n, 4), "center": np.array(center), "weight": np.ones(n),
            "str": np.full(n, np.radians(TILE) ** 2 * np.cos(np.radians(30)))}
    return poly, np.array(box)


def test_rasterize_tiles():
    poly, box = _tiles()
    values = np.linspace(0.1, 1.0, len(box)).astype(np.float32)
    values[3] = 0                                     # a gap
    step = 1 / 60
    r = rasterize(poly, values, step=step, lat_range=(28.0, 32.0))
    assert r.shape == (21600, 240)
    lon = (np.arange(r.shape[0]) + 0.5) * step
    lat = 28.0 + (np.arange(r.shape[1]) + 0.5) * step
    expect = np.zeros_like(r)
    for (l0, l1, b0, b1), v in zip(box, values):
        expect[np.ix_((lon > l0) & (lon < l1), (lat > b0) & (lat < b1))] = v
    assert np.allclose(r, expect)
    # the same membership as testing the points against the polygons directly
    i = np.flatnonzero((lon > 99.5) & (lon < 103.5))
    pts = unit_vectors(lon[i][:, None], lat[None, :]).reshape(-1, 3)
    idx, _ = polygon_of(poly, pts)
    direct = np.where(idx >= 0, values[np.maximum(idx, 0)], 0).reshape(len(i), -1)
    assert np.allclose(direct, r[i])


def test_skymask_lookup_and_wrap():
    step = 1.0
    v = np.zeros((360, 10), np.uint8)
    v[0, :] = 255
    v[359, :] = 128
    m = SkyMask(values=v, lon0=0.0, lat0=-5.0, step=step)
    pts = unit_vectors(np.array([0.5, 359.5, 180.0, 0.5]), np.array([0.0, 0.0, 0.0, 10.0]))
    c = m.map_completeness(pts)
    assert c[0] == 1.0 and abs(c[1] - 128 / 255) < 1e-6 and c[2] == 0 and c[3] == 0   # last: off the map


def test_partial_map_off_map_is_zero():
    m = SkyMask(values=np.full((10, 10), 255, np.uint8), lon0=175.0, lat0=-5.0, step=1.0)
    c = m.map_completeness(unit_vectors(np.array([176.0, 190.0, 170.0]), np.zeros(3)))
    assert list(c) == [1.0, 0.0, 0.0]


def test_star_holes_and_lookup():
    rng = np.random.default_rng(0)
    centers = unit_vectors(rng.uniform(0, 10, 500), rng.uniform(-5, 5, 500))
    radii = rng.uniform(0.01, 0.08, 500)
    m = SkyMask(values=np.full((360, 20), 255, np.uint8), lon0=0, lat0=-10, step=1.0,
                star_centers=centers, star_radii=radii)
    pts = unit_vectors(rng.uniform(0, 10, 20000), rng.uniform(-5, 5, 20000))
    ang = np.degrees(np.arccos(np.clip(pts @ centers.T, -1, 1)))
    expect = (ang <= radii[None]).any(axis=1)
    assert np.array_equal(m.in_star_hole(pts), expect)
    assert np.array_equal(m.completeness(pts) == 0, expect)
    assert (m.completeness(pts, stars=False) == 1).all()


def test_star_holes_join_pieces():
    poly, box = _tiles()
    itycho = np.full(len(box), -1)
    itycho[:2] = 7                                     # one star split over two polygons
    c, r = star_holes(poly, itycho)
    assert len(r) == len(box) - 1
    area = poly["str"][0] * 2
    assert np.isclose(r.max(), np.degrees(np.arccos(1 - area / (2 * np.pi))))


def test_sector_table():
    poly, box = _tiles()
    sector = np.arange(len(box)) // 2
    comp = np.linspace(0, 1, len(box))
    t = sector_table(poly, sector, comp)
    assert len(t["sector"]) == len(np.unique(sector))
    assert np.allclose(t["area_deg2"], 2 * poly["str"][0] * (180 / np.pi) ** 2)


def test_random_rotation():
    rng = np.random.default_rng(1)
    rs = np.array([random_rotation(rng) for _ in range(4000)])
    assert np.allclose(rs @ rs.transpose(0, 2, 1), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(rs), 1.0)
    z = rs @ np.array([0, 0, 1.0])
    assert np.abs(z.mean(axis=0)).max() < 0.05                 # uniform directions
    assert abs((z[:, 2] > 0).mean() - 0.5) < 0.03


def _stats(rng):
    sectors = {"area_deg2": rng.gamma(2, 0.5, 2000), "completeness": np.clip(rng.normal(0.9, 0.05, 2000), 0.01, 1)}
    gap_r = 10 ** rng.normal(np.log10(0.044), 0.3, 3000)
    star_r = rng.uniform(0.01, 0.05, 20000)
    return dr7_statistics(sectors, gap_r, np.pi * gap_r ** 2, star_r, 8000.0, 0.05)


def test_synthetic_mask():
    stats = _stats(np.random.default_rng(2))
    m = synthetic_mask(np.random.default_rng(3), stats, area_range=(1000, 1500))
    a = m.area()
    assert a["covered"] <= m.meta["area_deg2"] * 1.01
    assert a["covered"] > 0.3 * m.meta["area_deg2"]
    vals = m.values[m.values > 0] / 255
    assert 0.8 < np.median(vals) < 1.0
    # star rate per deg² close to DR7's
    assert abs(m.meta["stars"] / m.meta["area_deg2"] - stats["star_rate"]) < 0.1 * stats["star_rate"]
    # the same seed gives the same mask
    m2 = synthetic_mask(np.random.default_rng(3), stats, area_range=(1000, 1500))
    assert np.array_equal(m.values, m2.values) and np.array_equal(m.star_radii, m2.star_radii)
    # the cap center is covered (unless a gap or star sits there), the opposite direction is not
    assert m.map_completeness(unit_vectors(0.0, 0.0)) == 0


def test_save_load(tmp_path):
    stats = _stats(np.random.default_rng(4))
    m = synthetic_mask(np.random.default_rng(5), stats, area_range=(1000, 1200))
    m.save(tmp_path / "m.npz")
    n = SkyMask.load(tmp_path / "m.npz")
    assert np.array_equal(n.values, m.values) and n.meta == m.meta and n.step == m.step


def test_lon_lat_round_trip():
    lon, lat = np.array([0.0, 90.0, 359.0, 180.0]), np.array([0.0, 45.0, -30.0, 89.0])
    lo, la = lon_lat(unit_vectors(lon, lat) * 3.0)
    assert np.allclose(lo, lon) and np.allclose(la, lat)
