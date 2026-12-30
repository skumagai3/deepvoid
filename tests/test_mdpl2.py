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
