"""CosmoSim download helpers, against a fake TAP service (no network)."""

import re

import numpy as np
import pandas as pd
import pytest

from deepvoid.sources import cosmosim


class FakeJob:
    def __init__(self, df):
        self.df, self.phase, self.deleted = df, "PENDING", False

    def run(self):
        self.phase = "COMPLETED"

    def raise_if_error(self):
        pass

    def fetch_result(self):
        df = self.df

        class Result:
            def to_table(self):
                class Table:
                    def to_pandas(self):
                        return df
                return Table()
        return Result()

    def delete(self):
        self.deleted = True


class FakeGridTap:
    """Serves a grid table: rows ix, iy, iz, value for ix in the queried range."""

    def __init__(self, grid, index_start=0, upper=False):
        self.grid, self.start, self.upper, self.queries = grid, index_start, upper, []

    def submit_job(self, query, language=None, queue=None, runid=None):
        self.queries.append(query)
        lo, hi = map(int, re.search(r"BETWEEN (\d+) AND (\d+)", query).groups())
        n = self.grid.shape[0]
        ix, iy, iz = np.meshgrid(np.arange(lo, hi + 1) - self.start, np.arange(n), np.arange(n), indexing="ij")
        df = pd.DataFrame({"ix": ix.ravel() + self.start, "iy": iy.ravel() + self.start,
                           "iz": iz.ravel() + self.start, "value": self.grid[ix, iy, iz].ravel()})
        if self.upper:
            df.columns = [c.upper() for c in df.columns]
        return FakeJob(df)


def test_grid_chunks():
    assert cosmosim.grid_chunks(512) == [(a, min(a + 18, 511)) for a in range(0, 512, 19)]
    assert len(cosmosim.grid_chunks(512)) == 27          # as the SMDPL density download has always used
    assert cosmosim.grid_chunks(256) == [(0, 75), (76, 151), (152, 227), (228, 255)]
    with pytest.raises(ValueError):
        cosmosim.grid_chunks(4000)


@pytest.mark.parametrize("start", [0, 1])
def test_fetch_and_assemble_grid(tmp_path, start):
    n = 8
    grid = np.random.default_rng(0).random((n, n, n)).astype(np.float32)
    tap = FakeGridTap(grid, start, upper=True)
    paths = cosmosim.fetch_grid(tap, "postgresql", "sim.dens8", n, tmp_path, index_start=start,
                                max_rows=3 * n * n, log=lambda *a: None)
    assert len(paths) == 3 and len(tap.queries) == 3
    np.testing.assert_array_equal(cosmosim.assemble_grid(paths, n, start), grid)
    # A second call finds every chunk on disk and queries nothing.
    cosmosim.fetch_grid(tap, "postgresql", "sim.dens8", n, tmp_path, index_start=start,
                        max_rows=3 * n * n, log=lambda *a: None)
    assert len(tap.queries) == 3


def test_assemble_grid_refuses_gaps(tmp_path):
    n = 4
    grid = np.zeros((n, n, n), np.float32)
    paths = cosmosim.fetch_grid(FakeGridTap(grid), "pg", "s.t", n, tmp_path, max_rows=2 * n * n,
                                log=lambda *a: None)
    with pytest.raises(ValueError, match="missing"):
        cosmosim.assemble_grid(paths[:1], n)
    with pytest.raises(ValueError, match="repeated"):
        cosmosim.assemble_grid(paths + paths[:1], n)


def test_fetch_grid_checks_row_count(tmp_path):
    class Short(FakeGridTap):
        def submit_job(self, *a, **k):
            job = super().submit_job(*a, **k)
            job.df = job.df.iloc[:-1]
            return job
    with pytest.raises(RuntimeError, match="rows"):
        cosmosim.fetch_grid(Short(np.zeros((4, 4, 4), np.float32)), "pg", "s.t", 4, tmp_path,
                            log=lambda *a: None)
    assert not list(tmp_path.glob("*.parquet"))           # nothing half-saved


def test_fetch_top_halos(tmp_path):
    rows = 5
    df = pd.DataFrame({"X": np.arange(rows, dtype=float), "y": 0.0, "z": 0.0, "vx": 1.0, "vy": 1.0,
                       "vz": 1.0, "mvir": np.arange(rows, 0, -1) * 1e12, "upid": -1})
    seen = []

    class Tap:
        def submit_job(self, query, **k):
            seen.append(query)
            return FakeJob(df.copy())

    path = cosmosim.fetch_top_halos(Tap(), "pg", "smdpl.rockstar", 116, rows, "x, y, z, vx, vy, vz, mvir, upid",
                                    tmp_path / "h.parquet", log=lambda *a: None)
    out = pd.read_parquet(path)
    assert list(out.columns) == ["x", "y", "z", "vx", "vy", "vz", "mvir", "upid"]
    assert out["x"].dtype == np.float32 and out["mvir"].dtype == np.float32
    assert "snapnum = 116" in seen[0] and "ORDER BY mvir DESC LIMIT 5" in seen[0]
    cosmosim.fetch_top_halos(Tap(), "pg", "smdpl.rockstar", 116, rows, "x", path, log=lambda *a: None)
    assert len(seen) == 1                                  # existing file: no query
    with pytest.raises(RuntimeError, match="expected 6"):
        cosmosim.fetch_top_halos(Tap(), "pg", "smdpl.rockstar", 116, 6, "x", tmp_path / "g.parquet",
                                 log=lambda *a: None)
