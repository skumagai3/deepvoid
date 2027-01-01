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


class FakeIdTap:
    """Serves a table with an ``id`` column: rows with lo <= id < hi, and MIN/MAX queries."""

    def __init__(self, df):
        self.df, self.queries = df, []

    def submit_job(self, query, language=None, queue=None, runid=None):
        self.queries.append(query)
        lo, hi = map(int, re.search(r"id >= (\d+) AND id < (\d+)", query).groups())
        rows = self.df[(self.df["id"] >= lo) & (self.df["id"] < hi)]
        if "MIN(" in query:
            return FakeJob(pd.DataFrame({"ID_MIN": [rows["id"].min() if len(rows) else None],
                                         "ID_MAX": [rows["id"].max() if len(rows) else None]}))
        m = re.search(r"AND \(mag < (-?[\d.]+)\)", query)
        if m:
            rows = rows[rows["mag"] < float(m.group(1))]
        return FakeJob(rows.copy())


def id_table():
    ids = np.array([5, 7, 12, 15, 21, 29, 33], dtype=np.int64)
    return pd.DataFrame({"id": ids, "x": ids * 0.5, "mag": -16.0 - ids % 5})


def test_id_extent():
    tap = FakeIdTap(id_table())
    assert cosmosim.id_extent(tap, "pg", "s.t", "id", 10, 30) == (12, 29)
    assert cosmosim.id_extent(tap, "pg", "s.t", "id", 40, 50) is None


def test_fetch_id_ranges(tmp_path):
    df = id_table()
    tap = FakeIdTap(df)
    ranges = [(0, 10), (10, 20), (20, 40)]
    paths = cosmosim.fetch_id_ranges(tap, "pg", "s.t", "id, x, mag", "id", ranges, tmp_path,
                                     where="mag < -17", dtypes={"x": "float32"}, log=lambda *a: None)
    out = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    want = df[df["mag"] < -17]
    np.testing.assert_array_equal(np.sort(out["id"].to_numpy()), np.sort(want["id"].to_numpy()))
    assert out["x"].dtype == np.float32
    assert all("AND (mag < -17)" in q for q in tap.queries)
    cosmosim.fetch_id_ranges(tap, "pg", "s.t", "id, x, mag", "id", ranges, tmp_path, log=lambda *a: None)
    assert len(tap.queries) == 3                          # every chunk on disk: no query
    with pytest.raises(ValueError, match="empty range"):
        cosmosim.fetch_id_ranges(tap, "pg", "s.t", "id", "id", [(5, 5)], tmp_path, log=lambda *a: None)


def test_fetch_id_ranges_splits_full_chunks(tmp_path):
    df = id_table()
    tap = FakeIdTap(df)
    paths = cosmosim.fetch_id_ranges(tap, "pg", "s.t", "id", "id", [(0, 40)], tmp_path, max_rows=3,
                                     log=lambda *a: None)
    out = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    np.testing.assert_array_equal(np.sort(out["id"].to_numpy()), df["id"].to_numpy())
    assert all(len(pd.read_parquet(p)) < 3 for p in paths)
    n = len(tap.queries)
    again = cosmosim.fetch_id_ranges(tap, "pg", "s.t", "id", "id", [(0, 40)], tmp_path, max_rows=3,
                                     log=lambda *a: None)
    assert again == paths and len(tap.queries) == n         # the saved halves are found: no query
    many = pd.DataFrame({"id": np.full(4, 9, dtype=np.int64), "x": 0.0, "mag": -20.0})
    with pytest.raises(RuntimeError, match="single ID"):
        cosmosim.fetch_id_ranges(FakeIdTap(many), "pg", "s.t", "id", "id", [(9, 10)], tmp_path / "m",
                                 max_rows=3, log=lambda *a: None)


class FakeResponse:
    def __init__(self, body, content_type):
        self.body, self.headers = body, {"Content-Type": content_type}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, n):
        for i in range(0, len(self.body), n):
            yield self.body[i:i + n]


def test_fetch_file(tmp_path, monkeypatch):
    import requests
    seen = []

    def get(url, headers=None, **k):
        seen.append(headers)
        if url.endswith("login"):
            return FakeResponse(b"<html>log in</html>", "text/html; charset=utf-8")
        return FakeResponse(b"x" * 10, "application/octet-stream")

    monkeypatch.setattr(requests, "get", get)
    path = cosmosim.fetch_file("https://example.org/snap_130.0", tmp_path / "snap_130.0", "tok", chunk_bytes=3)
    assert path.read_bytes() == b"x" * 10 and seen[0] == {"Authorization": "Token tok"}
    cosmosim.fetch_file("https://example.org/snap_130.0", path, "tok")
    assert len(seen) == 1                                  # existing file: no request
    with pytest.raises(PermissionError, match="HTML"):
        cosmosim.fetch_file("https://example.org/login", tmp_path / "README.txt", "tok")
    assert not (tmp_path / "README.txt").exists() and not list(tmp_path.glob("README.txt*.part"))


class FlakyJob(FakeJob):
    """A job whose result download drops the connection the first ``drops`` times."""

    def __init__(self, df, drops):
        super().__init__(df)
        self.drops, self.fetches = drops, 0

    def fetch_result(self):
        self.fetches += 1
        if self.fetches <= self.drops:
            import http.client
            raise http.client.IncompleteRead(b"partial")
        return super().fetch_result()


class OneJobTap:
    def __init__(self, job):
        self.job = job

    def submit_job(self, query, language=None, queue=None, runid=None):
        return self.job


def test_run_job_retries_a_dropped_result():
    df = pd.DataFrame({"x": [1.0, 2.0]})
    job = FlakyJob(df, drops=2)
    out = cosmosim.run_job(OneJobTap(job), "SELECT x FROM t", "pg", poll=0, retry_waits=(0, 0, 0),
                           log=lambda *a: None)
    assert list(out["x"]) == [1.0, 2.0] and job.fetches == 3 and job.deleted


def test_run_job_gives_up_after_the_last_retry():
    import http.client
    job = FlakyJob(pd.DataFrame({"x": [1.0]}), drops=5)
    with pytest.raises(http.client.IncompleteRead):
        cosmosim.run_job(OneJobTap(job), "SELECT x FROM t", "pg", poll=0, retry_waits=(0, 0),
                         log=lambda *a: None)
    assert job.fetches == 3 and not job.deleted


def test_run_job_does_not_retry_other_errors():
    class BadJob(FakeJob):
        calls = 0

        def fetch_result(self):
            BadJob.calls += 1
            raise ValueError("not a connection problem")

    with pytest.raises(ValueError):
        cosmosim.run_job(OneJobTap(BadJob(None)), "SELECT x FROM t", "pg", poll=0, retry_waits=(0, 0),
                         log=lambda *a: None)
    assert BadJob.calls == 1


def test_fetch_range(monkeypatch):
    import requests
    body = bytes(range(100))

    class RangeResponse(FakeResponse):
        def __init__(self, body, status):
            super().__init__(body, "application/octet-stream")
            self.status_code, self.content = status, body

    def get(url, headers=None, **k):
        a, b = map(int, headers["Range"][len("bytes="):].split("-"))
        if url.endswith("norange"):
            return RangeResponse(body, 200)
        return RangeResponse(body[a:b + 1], 206)

    monkeypatch.setattr(requests, "get", get)
    assert cosmosim.fetch_range("https://example.org/f", "tok", 10, 20) == body[10:20]
    with pytest.raises(cosmosim.RangeNotSupported):
        cosmosim.fetch_range("https://example.org/norange", "tok", 10, 20)


def test_rate_limit_is_waited_out(monkeypatch):
    import requests
    answers, waits = [429, 429, 206], []

    class RangeResponse(FakeResponse):
        def __init__(self, status):
            super().__init__(b"abc", "application/octet-stream")
            self.status_code, self.content = status, b"abc"
            self.headers["Retry-After"] = "90"

        def close(self):
            pass

    monkeypatch.setattr(requests, "get", lambda url, headers=None, **k: RangeResponse(answers.pop(0)))
    monkeypatch.setattr(cosmosim.time, "sleep", waits.append)
    assert cosmosim.fetch_range("https://example.org/f", "tok", 0, 3) == b"abc"
    assert waits == [90.0, 120.0]


def test_fetch_file_retries_server_errors_and_dropped_connections(tmp_path, monkeypatch):
    import requests

    class Status(FakeResponse):
        def __init__(self, code):
            super().__init__(b"", "text/html")
            self.status_code = code

        def raise_for_status(self):
            raise requests.HTTPError(f"{self.status_code} Server Error")

    class Dropped(FakeResponse):
        def iter_content(self, n):
            yield self.body[:3]
            raise requests.exceptions.ChunkedEncodingError("connection broken")

    answers = [Status(504), Dropped(b"y" * 10, "application/octet-stream"), Status(502),
               FakeResponse(b"x" * 10, "application/octet-stream")]
    monkeypatch.setattr(requests, "get", lambda url, **k: answers.pop(0))
    log = []
    path = cosmosim.fetch_file("https://example.org/snap_130.5", tmp_path / "snap_130.5", "tok",
                               waits=(0, 0, 0), log=log.append)
    assert path.read_bytes() == b"x" * 10 and len(log) == 3 and not list(tmp_path.glob("*.part"))
    answers[:] = [Status(504), Status(504)]
    with pytest.raises(requests.HTTPError, match="504"):
        cosmosim.fetch_file("https://example.org/snap_130.6", tmp_path / "snap_130.6", "tok",
                            waits=(0,), log=log.append)
    assert not list(tmp_path.glob("snap_130.6*"))
