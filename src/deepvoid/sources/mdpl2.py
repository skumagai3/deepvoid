"""MDPL2, the MultiDark Planck 2 simulation (Klypin et al. 2016).

1 h^-1 Gpc box, 3840^3 particles of 1.51e9 h^-1 Msun, the same Planck
cosmology as SMDPL. Galaxies come from the semi-analytic catalogs on CosmoSim
(MultiDark-Galaxies, Knebe et al. 2018); this module reads the SAG catalog,
whose stellar magnitudes are rest-frame SDSS u, g, r, i, z. (SAGE has no
photometry; Galacticus has SDSS luminosities but no valid positions for its
orphan galaxies.) Downloaded by notebook ``research/27_data`` with
``sources.cosmosim``.

Two numbering schemes for the same snapshot: the database calls z = 0
snapshot 125 (``mdpl2.redshifts``: ``snapnum`` 125, ``orig_snapnum`` 130),
while the particle files on CosmoSim's file area use the original number
(``snapdir_130/snap_130.<n>``).

The SAG table's ``dbid`` is (snapnum x 1000 + file) x 10^7 + row in the file,
read off the table's rows (2026-12-30) and consistent with its description.
``dbid`` is indexed and ``snapnum`` is not, so one snapshot is selected by a
range of ``dbid``.
"""

from __future__ import annotations

import os

import numpy as np

from . import Cosmology

BOX_SIZE = 1000.0  # h^-1 Mpc
COSMOLOGY = Cosmology(omega_m=0.307115, h=0.6777)  # Planck 2013, as SMDPL
SNAPSHOT_Z0 = 125            # database snapshot number of z = 0
PARTICLE_SNAPSHOT_Z0 = 130   # the same snapshot in the particle file names
PARTICLE_URL = "https://www.cosmosim.org/data/catalogs/NewMD_3840_Planck1/SNAPS/snapdir_130/"
PARTICLE_MASS = 1.51e9       # h^-1 Msun per particle
N_PARTICLES = 3840 ** 3
N_PARTICLE_FILES = 1920      # files in the z = 0 snapshot (header num_files, read 2026-12-31)
HIGH_WORD = "next_slot"      # where the files keep the upper 32 bits of the total (sources.gadget)

FILES_PER_SNAPSHOT = 1000    # file numbers within a snapshot, as the dbid packs them
ROWS_PER_FILE = 10 ** 7      # rows within a file, as the dbid packs them

# SAG columns kept for tracer samples: position (comoving h^-1 Mpc), peculiar
# velocity (physical km/s), galaxy type (0 central of the main halo, 1 central
# of a satellite halo, 2 orphan), rest-frame SDSS g, r, i magnitudes, stellar
# masses (h^-1 Msun), SFR (h^-1 Msun / Gyr), host halo mass M200c and Vpeak
# (km/s), and the IDs.
SAG_COLUMNS = ("dbid", "rockstarid", "galaxytype", "x", "y", "z", "vx", "vy", "vz",
               "magstarsdssg", "magstarsdssr", "magstarsdssi", "mstardisk", "mstarspheroid",
               "sfr", "halomass", "vpeak")
SAG_DTYPES = {"galaxytype": "int8", "x": "float32", "y": "float32", "z": "float32",
              "vx": "float32", "vy": "float32", "vz": "float32", "magstarsdssg": "float32",
              "magstarsdssr": "float32", "magstarsdssi": "float32", "mstardisk": "float32",
              "mstarspheroid": "float32", "sfr": "float32", "halomass": "float32", "vpeak": "float32"}


def sag_dbid(snapnum: int, file: int = 0, row: int = 0) -> int:
    """The SAG ``dbid`` of a row: (snapnum x 1000 + file) x 10^7 + row."""
    if not (0 <= file < FILES_PER_SNAPSHOT and 0 <= row < ROWS_PER_FILE):
        raise ValueError(f"file {file} or row {row} outside what the dbid can hold")
    return (snapnum * FILES_PER_SNAPSHOT + file) * ROWS_PER_FILE + row


def sag_file(dbid: int) -> tuple[int, int]:
    """(snapnum, file) of a SAG ``dbid``."""
    f = int(dbid) // ROWS_PER_FILE
    return f // FILES_PER_SNAPSHOT, f % FILES_PER_SNAPSHOT


def sag_snapshot_range(snapnum: int = SNAPSHOT_Z0) -> tuple[int, int]:
    """Half-open ``dbid`` range holding every SAG row of one snapshot."""
    return sag_dbid(snapnum), sag_dbid(snapnum + 1)


def sag_ranges(first_dbid: int, last_dbid: int, files_per_query: int) -> list[tuple[int, int]]:
    """Half-open ``dbid`` ranges of ``files_per_query`` whole files, covering first to last.

    ``first_dbid`` and ``last_dbid`` are the smallest and largest dbid of the
    snapshot (``cosmosim.id_extent``); both must be in the same snapshot.
    """
    snap, f0 = sag_file(first_dbid)
    snap1, f1 = sag_file(last_dbid)
    if snap1 != snap:
        raise ValueError(f"dbid {first_dbid} and {last_dbid} are in snapshots {snap} and {snap1}")
    if files_per_query < 1:
        raise ValueError("files_per_query must be at least 1")
    ranges = []
    for f in range(f0, f1 + 1, files_per_query):
        end = min(f + files_per_query, f1 + 1)                     # first file not in this range
        hi = (snap * FILES_PER_SNAPSHOT + end) * ROWS_PER_FILE
        ranges.append((sag_dbid(snap, f), hi))
    return ranges


def particle_file(n: int) -> str:
    """Name of the n-th z = 0 particle file (Gadget-1, read with ``sources.gadget``)."""
    return f"snap_{PARTICLE_SNAPSHOT_Z0}.{int(n)}"


def particle_header(path: str | os.PathLike) -> dict:
    """Header of one z = 0 particle file, with the total read the way MDPL2 writes it."""
    from . import gadget

    return gadget.read_header(path, high_word=HIGH_WORD)


def probe_particle_file(url: str, token: str, chunks: int = 4, points_per_chunk: int = 128) -> dict:
    """Header and a sample of particle positions of one particle file, without downloading it.

    Reads the header and ``points_per_chunk`` consecutive positions at
    ``chunks`` evenly spaced places in the file's position record, with one
    HTTP range request per place (``cosmosim.fetch_range``; the first one
    also carries the header). About 6 kB per file at the defaults. Returns
    the header and the positions (float32, h^-1 Mpc).
    """
    from . import cosmosim, gadget

    offset = gadget.HEADER_BYTES + 12              # first byte of the positions
    first = cosmosim.fetch_range(url, token, 0, offset + 12 * points_per_chunk)
    header = gadget.header_from_bytes(first, high_word=HIGH_WORD)
    endian, n = header["endian"], header["n_file"]
    marker = int(np.frombuffer(first[gadget.HEADER_BYTES + 8:offset], dtype=endian + "i4")[0])
    if marker != 12 * n:
        raise ValueError(f"{url}: position record has {marker} bytes, expected {12 * n} for {n} particles")
    m = min(points_per_chunk, n)
    starts = np.unique(np.linspace(0, n - m, chunks).astype(np.int64))
    pos = []
    for i in starts:
        i = int(i)
        if i == 0:
            buf = first[offset:offset + 12 * m]
        else:
            buf = cosmosim.fetch_range(url, token, offset + 12 * i, offset + 12 * (i + m))
        pos.append(np.frombuffer(buf, dtype=endian + "f4").reshape(m, 3))
    return {"header": header, "pos": np.concatenate(pos).astype(np.float32)}


def read_sag(paths: list[str | os.PathLike]):
    """The SAG chunks from ``cosmosim.fetch_id_ranges`` as one DataFrame.

    Adds ``mstar`` (disk + spheroid, h^-1 Msun). Positions are wrapped into
    the box. Fails if a dbid appears twice, which would mean overlapping
    chunks.
    """
    import pandas as pd

    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    df.columns = [c.lower() for c in df.columns]
    if df["dbid"].duplicated().any():
        raise ValueError(f"{int(df['dbid'].duplicated().sum())} repeated dbid values")
    for c in ("x", "y", "z"):
        df[c] = np.mod(df[c].to_numpy(np.float64), BOX_SIZE).astype(np.float32)
    df["mstar"] = (df["mstardisk"].astype(np.float64) + df["mstarspheroid"].astype(np.float64)).astype(np.float32)
    return df
