"""Downloads from CosmoSim (https://www.cosmosim.org) through its TAP service.

CosmoSim serves the MultiDark (SMDPL) and Bolshoi catalogs and density grids
as database tables. A query returns at most 5,000,000 rows, so a grid is
downloaded in chunks of whole x-slices and assembled here. Each chunk is
saved as Parquet as soon as it arrives, so an interrupted download resumes
where it stopped.

Catalogs too large for one query (MDPL2's galaxy tables hold billions of rows
over all snapshots) are downloaded in ranges of an indexed ID column with
:func:`fetch_id_ranges`. Plain files, such as the particle snapshots, come
through :func:`fetch_file`.

The service needs an API token (CosmoSim user menu, "API Token"); pass it to
:func:`connect`, never write it into code. ``pyvo`` is needed (``pip install
pyvo``); it is imported only here.

Used by notebook ``research/27_data``.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np

TAP_URL = "https://www.cosmosim.org/tap"
MAX_ROWS = 5_000_000          # the service's limit on rows per query


def connect(token: str, url: str = TAP_URL):
    """A TAP service with the token, and the PostgreSQL query language it lists.

    Returns ``(tap, language)``. The language is the service's name for its
    PostgreSQL dialect (e.g. ``"postgresql-9.6"``), used for every query.
    """
    import pyvo
    import requests

    if not token:
        raise ValueError("no CosmoSim token given")
    session = requests.Session()
    session.headers["Authorization"] = f"Token {token}"
    tap = pyvo.dal.TAPService(url, session=session)
    langs = []
    for lang in tap.get_tap_capability().languages:
        versions = [v.content for v in lang.versions if v.content] if lang.versions else []
        langs += [f"{lang.name}-{v}" for v in versions] or [lang.name]
    language = next((x for x in langs if x.lower().startswith("postgres")), None)
    if language is None:
        raise RuntimeError(f"the service lists no PostgreSQL language: {langs}")
    return tap, language


def _connection_errors() -> tuple[type[BaseException], ...]:
    """Exception types of a dropped connection (worth retrying), as opposed to a failed query."""
    import http.client

    errors: list[type[BaseException]] = [ConnectionError, http.client.IncompleteRead]
    try:
        import requests
        errors += [requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError]
    except ImportError:
        pass
    try:
        import urllib3
        errors += [urllib3.exceptions.ProtocolError]
    except ImportError:
        pass
    return tuple(errors)


def _retry(call, what: str, waits=(30.0, 60.0, 120.0), log=print):
    """``call()``, tried again after each wait in ``waits`` if the connection drops.

    Only connection errors are retried; anything else is raised at once, and
    the last connection error is raised if every try fails.
    """
    errors = _connection_errors()
    for wait in (*waits, None):
        try:
            return call()
        except errors as err:
            if wait is None:
                raise
            log(f"{what}: connection dropped ({type(err).__name__}); trying again in {wait:.0f} s")
            time.sleep(wait)


def run_job(tap, query: str, language: str, queue: str = "1h", runid: str | None = None,
            timeout: float = 3600.0, poll: float = 30.0, retry_waits=(30.0, 60.0, 120.0), log=print):
    """Run one asynchronous query and return its result as a DataFrame (lower-case columns).

    The job is deleted from the user's CosmoSim space afterwards. ``queue``
    is one of the service's queues ("1m", "1h", "2h", "5h"); "1m" times out
    on large tables. If the connection drops while checking the job's status
    or downloading its result, the request is made again after each wait in
    ``retry_waits``: a finished job's result stays on the server, so this
    saves running the query again.
    """
    name = runid or query[:60]
    t0 = time.time()
    job = tap.submit_job(query, language=language, queue=queue, runid=runid)
    job.run()
    while (phase := _retry(lambda: job.phase, f"{name} status", retry_waits, log)) not in (
            "COMPLETED", "ERROR", "ABORTED"):
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{name}: still {phase} after {timeout:.0f} s")
        time.sleep(poll)
    if phase != "COMPLETED":
        job.raise_if_error()
        raise RuntimeError(f"{name}: job ended as {phase}")
    df = _retry(lambda: job.fetch_result().to_table().to_pandas(), f"{name} result", retry_waits, log)
    df.columns = [c.lower() for c in df.columns]
    try:
        job.delete()
    except Exception:                 # the result is safe; a leftover job only uses quota
        pass
    return df


def grid_chunks(n: int, max_rows: int = MAX_ROWS) -> list[tuple[int, int]]:
    """Inclusive x-index ranges (first, last) of whole slices with at most ``max_rows`` rows each."""
    step = max_rows // (n * n)
    if step < 1:
        raise ValueError(f"one {n} x {n} slice has more than {max_rows} rows")
    return [(a, min(a + step - 1, n - 1)) for a in range(0, n, step)]


def fetch_grid(tap, language: str, table: str, n: int, out_dir: str | os.PathLike,
               value: str = "dens", index_start: int = 0, queue: str = "1h",
               max_rows: int = MAX_ROWS, log=print) -> list[Path]:
    """Download a gridded table (columns ix, iy, iz and ``value``) in chunks of x-slices.

    ``index_start`` is the table's first index (0 or 1). Chunks already in
    ``out_dir`` are skipped. Each chunk is checked for its row count before
    it is saved. Returns the chunk files; :func:`assemble_grid` reads them.
    """
    import pandas as pd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for a, b in grid_chunks(n, max_rows):
        path = out_dir / f"{table.replace('.', '_')}_ix{a:04d}_{b:04d}.parquet"
        paths.append(path)
        if path.exists():
            continue
        lo, hi = a + index_start, b + index_start
        t0 = time.time()
        df = run_job(tap, f"SELECT ix, iy, iz, {value} AS value FROM {table} WHERE ix BETWEEN {lo} AND {hi}",
                     language, queue=queue, runid=path.stem)
        expected = (b - a + 1) * n * n
        if len(df) != expected:
            raise RuntimeError(f"{path.name}: {len(df)} rows, expected {expected}")
        df = df.astype({"ix": "int16", "iy": "int16", "iz": "int16", "value": "float32"})
        pd.DataFrame(df).to_parquet(path, index=False)
        log(f"{path.name}: {len(df):,} rows in {time.time() - t0:.0f} s")
    return paths


def assemble_grid(paths, n: int, index_start: int = 0) -> np.ndarray:
    """One (n, n, n) float32 array from chunk files; every cell must appear exactly once."""
    import pandas as pd

    grid = np.zeros((n, n, n), dtype=np.float32)
    seen = np.zeros((n, n, n), dtype=np.uint8)
    for path in paths:
        df = pd.read_parquet(path)
        ix, iy, iz = (df[c].to_numpy().astype(np.int64) - index_start for c in ("ix", "iy", "iz"))
        if min(ix.min(), iy.min(), iz.min()) < 0 or max(ix.max(), iy.max(), iz.max()) >= n:
            raise ValueError(f"{Path(path).name}: indices outside 0..{n - 1} after subtracting {index_start}")
        grid[ix, iy, iz] = df["value"].to_numpy()
        np.add.at(seen, (ix, iy, iz), 1)
    missing, repeated = int((seen == 0).sum()), int((seen > 1).sum())
    if missing or repeated:
        raise ValueError(f"{missing} cells missing, {repeated} repeated")
    return grid


def id_extent(tap, language: str, table: str, id_column: str, lo: int, hi: int,
              queue: str = "1h") -> tuple[int, int] | None:
    """Smallest and largest value of ``id_column`` with ``lo <= id < hi``, or None if there is none.

    On an indexed column the database finds both ends from the index without
    reading the rows.
    """
    df = run_job(tap, f"SELECT MIN({id_column}) AS id_min, MAX({id_column}) AS id_max FROM {table} "
                      f"WHERE {id_column} >= {lo} AND {id_column} < {hi}",
                 language, queue=queue, runid=f"{table.replace('.', '_')}_extent")
    if len(df) == 0 or df["id_min"].isna().iloc[0]:
        return None
    return int(df["id_min"].iloc[0]), int(df["id_max"].iloc[0])


def fetch_id_ranges(tap, language: str, table: str, columns: str, id_column: str,
                    ranges: list[tuple[int, int]], out_dir: str | os.PathLike, where: str = "",
                    dtypes: dict[str, str] | None = None, queue: str = "1h",
                    max_rows: int = MAX_ROWS, log=print) -> list[Path]:
    """Download rows of ``table`` in ranges of an indexed ID column, one query per range.

    Each range is half-open, ``lo <= id < hi``. A condition on an indexed column
    is answered from the index; a condition on any other column makes the
    database read the whole table, which for the MDPL2 galaxy tables (billions
    of rows) runs past every queue's time limit. ``where`` adds further
    conditions (for example a magnitude cut), applied to the rows in the range.
    ``dtypes`` sets column types before saving (for example float32 for
    positions).

    Each chunk is saved as Parquet when it arrives, named by its range, and
    chunks already in ``out_dir`` are skipped, so an interrupted download
    resumes. A query that returns ``max_rows`` rows may have been cut off by
    the service's row limit; its range is then split in two and each half
    queried in turn, down to ranges of one ID. Returns the chunk files in ID
    order.
    """
    import pandas as pd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = f" AND ({where})" if where else ""
    stem = f"{table.replace('.', '_')}_{id_column}"

    def saved_tiling(lo, hi):
        # chunk files already on disk that tile [lo, hi) exactly, or None
        found = []
        for p in out_dir.glob(f"{stem}_*_*.parquet"):
            a, b = map(int, p.stem.rsplit("_", 2)[1:])
            if lo <= a and b <= hi:
                found.append((a, b, p))
        found.sort()
        if found and found[0][0] == lo and found[-1][1] == hi and all(
                x[1] == y[0] for x, y in zip(found, found[1:])):
            return [p for _, _, p in found]
        return None

    def fetch(lo, hi):
        have = saved_tiling(lo, hi)
        if have:
            return have
        t0 = time.time()
        df = run_job(tap, f"SELECT {columns} FROM {table} WHERE {id_column} >= {lo} AND {id_column} < {hi}{extra}",
                     language, queue=queue, runid=f"{stem}_{lo}_{hi}")
        if len(df) >= max_rows:
            if hi - lo < 2:
                raise RuntimeError(f"{stem} {lo}: {len(df)} rows for a single ID, the service's limit")
            mid = (lo + hi) // 2
            log(f"{stem} {lo} to {hi}: {len(df):,} rows, the service's limit; splitting the range in two")
            return fetch(lo, mid) + fetch(mid, hi)
        if dtypes:
            df = df.astype({c: t for c, t in dtypes.items() if c in df.columns})
        path = out_dir / f"{stem}_{lo}_{hi}.parquet"
        pd.DataFrame(df).to_parquet(path, index=False)
        log(f"{path.name}: {len(df):,} rows in {time.time() - t0:.0f} s")
        return [path]

    paths = []
    for lo, hi in ranges:
        if hi <= lo:
            raise ValueError(f"empty range {lo} to {hi}")
        paths += fetch(lo, hi)
    return paths


RATE_LIMIT_WAITS = (60.0, 120.0, 300.0, 600.0)


def _get(url: str, headers: dict, timeout: float, waits=RATE_LIMIT_WAITS, log=print):
    """A streamed GET that waits and asks again while the server answers 429 (Too Many Requests).

    Each wait is the longer of the next value in ``waits`` and the server's
    Retry-After, if it gives one in seconds. After the last wait the 429 is
    raised as an HTTPError.
    """
    import requests

    for wait in (*waits, None):
        r = requests.get(url, headers=headers, stream=True, timeout=timeout)
        if getattr(r, "status_code", 200) != 429 or wait is None:
            return r
        after = r.headers.get("Retry-After", "")
        r.close()
        wait = max(wait, float(after)) if after.strip().isdigit() else wait
        log(f"{url.rsplit('/', 1)[-1]}: too many requests (429); asking again in {wait:.0f} s")
        time.sleep(wait)


SERVER_ERROR_WAITS = (30.0, 60.0, 120.0, 300.0, 600.0)
SERVER_ERRORS = (500, 502, 503, 504)


def fetch_file(url: str, path: str | os.PathLike, token: str, chunk_bytes: int = 2 ** 22,
               timeout: float = 600.0, waits=SERVER_ERROR_WAITS, log=print) -> Path:
    """Download one file from CosmoSim's file area with the API token, unless ``path`` exists.

    The file is written to ``path`` with a ``.part`` suffix first and renamed
    when complete, so a broken download never looks finished. The ``.part``
    name carries the process and thread, so two downloads of the same file at
    once (a background download left over from a stopped run, say) don't write
    into one file; whichever finishes last replaces the other's identical copy.
    If the server answers with an HTML page instead of the file (its login
    page, when the token isn't accepted for files), nothing is kept and a
    PermissionError is raised. A 429 (too many requests) is waited out as in
    ``_get``. A server error (500, 502, 503, 504) or a connection that drops
    or times out is retried from the start after each wait in ``waits``; after
    the last one the error is raised.
    """
    import requests

    path = Path(path)
    if path.exists():
        return path
    if not token:
        raise ValueError("no CosmoSim token given")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.part")
    transient = (requests.exceptions.ConnectionError, requests.exceptions.ChunkedEncodingError,
                 requests.exceptions.Timeout)
    for wait in (*waits, None):
        try:
            with _get(url, {"Authorization": f"Token {token}"}, timeout) as r:
                if getattr(r, "status_code", 200) in SERVER_ERRORS and wait is not None:
                    reason = f"server error {r.status_code}"
                else:
                    r.raise_for_status()
                    if "text/html" in r.headers.get("Content-Type", "") and not url.lower().endswith((".html", ".htm")):
                        raise PermissionError(f"{url}: the server sent an HTML page (probably its login page), "
                                              "not the file")
                    with open(part, "wb") as f:
                        for block in r.iter_content(chunk_bytes):
                            f.write(block)
                    os.replace(part, path)
                    return path
        except transient as e:
            if wait is None:
                raise
            reason = f"{type(e).__name__}"
        part.unlink(missing_ok=True)
        log(f"{path.name}: {reason}; trying again in {wait:.0f} s")
        time.sleep(wait)


class RangeNotSupported(RuntimeError):
    """The server answered a byte-range request with the whole file."""


def fetch_range(url: str, token: str, start: int, stop: int, timeout: float = 120.0) -> bytes:
    """Bytes ``start`` to ``stop - 1`` of a file in CosmoSim's file area, without the rest.

    Uses an HTTP range request. If the server ignores the range and starts
    sending the whole file, the connection is closed at once and
    RangeNotSupported is raised. A 429 (too many requests) is waited out as
    in ``_get``.
    """
    if not token:
        raise ValueError("no CosmoSim token given")
    headers = {"Authorization": f"Token {token}", "Range": f"bytes={int(start)}-{int(stop) - 1}"}
    with _get(url, headers, timeout) as r:
        r.raise_for_status()
        if "text/html" in r.headers.get("Content-Type", ""):
            raise PermissionError(f"{url}: the server sent an HTML page (probably its login page), not the file")
        if r.status_code != 206:
            raise RangeNotSupported(f"{url}: status {r.status_code} to a range request, not 206")
        data = r.content
    if len(data) != stop - start:
        raise ValueError(f"{url}: asked for {stop - start} bytes from {start}, got {len(data)}")
    return data


def fetch_top_halos(tap, language: str, table: str, snapnum: int, n_keep: int,
                    columns: str, path: str | os.PathLike, mass: str = "mvir",
                    queue: str = "1h", log=print) -> Path:
    """The ``n_keep`` most massive rows of a halo table at one snapshot, saved as Parquet.

    Skipped if ``path`` exists. Positions, velocities and masses are stored
    as float32. Fails if fewer than ``n_keep`` rows come back.
    """
    path = Path(path)
    if path.exists():
        return path
    t0 = time.time()
    df = run_job(tap, f"SELECT {columns} FROM {table} WHERE snapnum = {snapnum} "
                      f"ORDER BY {mass} DESC LIMIT {n_keep}", language, queue=queue,
                 runid=f"{table.replace('.', '_')}_top")
    if len(df) != n_keep:
        raise RuntimeError(f"{table}: {len(df)} rows, expected {n_keep}")
    df = df.astype({c: "float32" for c in ("x", "y", "z", "vx", "vy", "vz", mass) if c in df.columns})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    log(f"{path.name}: {len(df):,} rows in {time.time() - t0:.0f} s")
    return path
