"""MDPL2 dbid arithmetic and the SAG reader (no network)."""

import numpy as np
import pandas as pd
import pytest

from deepvoid.sources import mdpl2


def test_sag_dbid_matches_the_table():
    # rows read off mdpl2.sag (2026-12-30): dbid, snapnum, filenum, ninfile
    for dbid, snap, filenum, row in ((941281359962, 94, 94128, 1359962), (720050778252, 72, 72005, 778252),
                                     (1250010000001, 125, 125001, 1)):
        assert mdpl2.sag_dbid(snap, filenum % 1000, row) == dbid
        assert mdpl2.sag_file(dbid) == (snap, filenum % 1000)
    assert mdpl2.sag_snapshot_range(125) == (1250000000000, 1260000000000)
    with pytest.raises(ValueError):
        mdpl2.sag_dbid(125, 1000)


def test_sag_ranges_cover_every_file_once():
    first, last = mdpl2.sag_dbid(125, 1, 1), mdpl2.sag_dbid(125, 130, 5)
    ranges = mdpl2.sag_ranges(first, last, 50)
    assert ranges[0][0] <= first and ranges[-1][1] > last
    assert all(a[1] == b[0] for a, b in zip(ranges, ranges[1:]))          # no gaps, no overlaps
    files = [mdpl2.sag_file(lo)[1] for lo, _ in ranges]
    assert files == [1, 51, 101]
    assert mdpl2.sag_ranges(first, last, 1000) == [(mdpl2.sag_dbid(125, 1), mdpl2.sag_dbid(125, 131))]
    with pytest.raises(ValueError):
        mdpl2.sag_ranges(first, mdpl2.sag_dbid(124, 3), 10)


def test_read_sag(tmp_path):
    a = pd.DataFrame({"DBID": [1, 2], "x": [1001.0, 5.0], "y": [1.0, 2.0], "z": [-1.0, 3.0],
                      "mstardisk": [1e9, 2e9], "mstarspheroid": [1e9, 0.0]})
    b = a.assign(DBID=[3, 4])
    a.to_parquet(tmp_path / "a.parquet")
    b.to_parquet(tmp_path / "b.parquet")
    df = mdpl2.read_sag([tmp_path / "a.parquet", tmp_path / "b.parquet"])
    assert len(df) == 4 and df["x"].iloc[0] == pytest.approx(1.0) and df["z"].iloc[0] == pytest.approx(999.0)
    np.testing.assert_allclose(df["mstar"].to_numpy()[:2], [2e9, 2e9])
    with pytest.raises(ValueError, match="repeated"):
        mdpl2.read_sag([tmp_path / "a.parquet", tmp_path / "a.parquet"])


def test_probe_particle_file(tmp_path, monkeypatch):
    from deepvoid.sources import cosmosim, gadget

    rng = np.random.default_rng(1)
    n = 1000
    pos = rng.uniform(0, 1000, (n, 3)).astype(np.float32)
    path = gadget.write_file(tmp_path / "snap_130.5", pos, np.zeros_like(pos), np.arange(n, dtype=np.int64),
                             box_size=1000.0, mass=0.151, total=mdpl2.N_PARTICLES, high_word=mdpl2.HIGH_WORD,
                             extra=(b"\0" * 8,))
    raw = path.read_bytes()
    calls = []

    def fetch_range(url, token, start, stop, timeout=120.0):
        calls.append((start, stop))
        return raw[start:stop]

    monkeypatch.setattr(cosmosim, "fetch_range", fetch_range)
    out = mdpl2.probe_particle_file("u", "tok", chunks=4, points_per_chunk=10)
    assert out["header"]["total"][1] == mdpl2.N_PARTICLES and len(calls) == 4
    starts = np.linspace(0, n - 10, 4).astype(int)
    want = np.concatenate([pos[s:s + 10] for s in starts])
    np.testing.assert_array_equal(out["pos"], want)
    assert mdpl2.particle_header(path)["total"][1] == mdpl2.N_PARTICLES
