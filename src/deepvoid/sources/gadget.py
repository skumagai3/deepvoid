"""Reader for Gadget-1 snapshot files ("format 1").

A Gadget-1 file is a sequence of Fortran unformatted records, each written as
a 4-byte length, the data, and the same 4-byte length again. The first record
is the 256-byte header; the next three are positions (3 float32 per
particle), velocities (3 float32) and IDs (4- or 8-byte integers), followed
by a mass block only when some particle type has no fixed mass in the header.
Snapshots split over several files carry the particles of that file in
``npart`` and the totals of the whole snapshot in ``npart_total``. A total
above 2^32 needs a second 32-bit word. Standard Gadget keeps it in
``npart_total_high``; MDPL2 keeps the dark matter's in the next slot of
``npart_total`` (``high_word="next_slot"``, as its read_gadget_header.f reads
it: npartot1(3) * 2^32 + npartot1(2)).

Used for the MDPL2 particle files (``sources.mdpl2``); their lengths are in
h^-1 Mpc. Those files end with two short records after the IDs (8 bytes and
a few hundred bytes) that the README doesn't describe; the reader skips them.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

HEADER_BYTES = 256
_HEADER_FIELDS = [("npart", "i4", 6), ("mass", "f8", 6), ("time", "f8"), ("redshift", "f8"),
                  ("flag_sfr", "i4"), ("flag_feedback", "i4"), ("npart_total", "u4", 6),
                  ("flag_cooling", "i4"), ("num_files", "i4"), ("box_size", "f8"), ("omega0", "f8"),
                  ("omega_lambda", "f8"), ("hubble", "f8"), ("flag_stellarage", "i4"),
                  ("flag_metals", "i4"), ("npart_total_high", "u4", 6)]


def _header_dtype(endian: str) -> np.dtype:
    return np.dtype([(f[0], endian + f[1]) + tuple(f[2:]) for f in _HEADER_FIELDS])


def _endian(path: Path) -> str:
    """'<' or '>', from the length of the first record, which must be 256."""
    head = np.fromfile(path, dtype=np.uint8, count=4)
    if len(head) < 4:
        raise ValueError(f"{path}: too short to be a Gadget file")
    for endian in ("<", ">"):
        if int(head.view(endian + "i4")[0]) == HEADER_BYTES:
            return endian
    raise ValueError(f"{path}: first record is not a 256-byte Gadget-1 header")


def records(path: str | os.PathLike) -> list[tuple[int, int]]:
    """(offset of the data, length in bytes) of every record in the file.

    Fails if a record's leading and trailing lengths differ or the file ends
    inside a record, which is how a truncated download shows up.
    """
    path = Path(path)
    endian = _endian(path)
    size = path.stat().st_size
    out = []
    with open(path, "rb") as f:
        pos = 0
        while pos < size:
            f.seek(pos)
            lead = np.frombuffer(f.read(4), dtype=endian + "i4")
            if len(lead) < 1:
                raise ValueError(f"{path}: file ends inside a record marker at byte {pos}")
            n = int(lead[0])
            if n < 0 or pos + 8 + n > size:
                raise ValueError(f"{path}: record at byte {pos} claims {n} bytes, past the end of the file")
            f.seek(pos + 4 + n)
            trail = int(np.frombuffer(f.read(4), dtype=endian + "i4")[0])
            if trail != n:
                raise ValueError(f"{path}: record at byte {pos} has lengths {n} and {trail}")
            out.append((pos + 4, n))
            pos += 8 + n
    return out


def header_from_bytes(buf: bytes, high_word: str = "standard") -> dict:
    """The header of a Gadget-1 file from its first 264 bytes (or more), as ``read_header`` gives it."""
    if len(buf) < HEADER_BYTES + 8:
        raise ValueError(f"{len(buf)} bytes, need at least {HEADER_BYTES + 8} for a Gadget-1 header")
    head = np.frombuffer(buf[:4], dtype=np.uint8)
    endian = next((e for e in ("<", ">") if int(head.view(e + "i4")[0]) == HEADER_BYTES), None)
    if endian is None:
        raise ValueError("first record is not a 256-byte Gadget-1 header")
    raw = np.frombuffer(buf[4:4 + HEADER_BYTES], dtype=_header_dtype(endian), count=1)[0]
    header = {name: (raw[name].tolist() if np.ndim(raw[name]) else raw[name].item())
              for name in raw.dtype.names}
    low, high = [int(v) for v in header["npart_total"]], [int(v) for v in header["npart_total_high"]]
    if high_word == "standard":
        total = [lo + (hi << 32) for lo, hi in zip(low, high)]
    elif high_word == "next_slot":
        # dark matter (type 1) only: its upper word is npart_total[2]
        total = low[:]
        total[1], total[2] = low[1] + (low[2] << 32), 0
    else:
        raise ValueError(f"high_word must be 'standard' or 'next_slot', not {high_word!r}")
    header["total"] = total
    header["n_file"] = int(sum(header["npart"]))
    header["endian"] = endian
    return header


def read_header(path: str | os.PathLike, high_word: str = "standard") -> dict:
    """The header as a dict of plain Python values, plus ``total``, ``endian`` and ``n_file``.

    ``total`` is the number of particles of each type in the whole snapshot,
    with the upper 32 bits taken from where ``high_word`` says (see the module
    docstring); ``n_file`` the number in this file, all types together.
    """
    path = Path(path)
    with open(path, "rb") as f:
        buf = f.read(HEADER_BYTES + 8)
    try:
        return header_from_bytes(buf, high_word)
    except ValueError as err:
        raise ValueError(f"{path}: {err}") from None


def read_file(path: str | os.PathLike, fields=("pos", "vel", "ids")) -> dict[str, np.ndarray]:
    """Positions (float32, shape (N, 3)), velocities (same) and IDs of every particle in one file.

    The ID type (4 or 8 bytes) comes from the length of the ID record. Units
    are the file's own: for MDPL2, h^-1 Mpc and km/s (Gadget stores
    velocities divided by sqrt(a), which is 1 at z = 0).
    """
    path = Path(path)
    header = read_header(path)
    endian, n = header["endian"], header["n_file"]
    recs = records(path)
    if len(recs) < 4:
        raise ValueError(f"{path}: {len(recs)} records, expected header, positions, velocities and IDs")
    if recs[0][1] != HEADER_BYTES:
        raise ValueError(f"{path}: header record has {recs[0][1]} bytes")
    for name, (offset, nbytes) in zip(("pos", "vel"), recs[1:3]):
        if nbytes != 12 * n:
            raise ValueError(f"{path}: {name} record has {nbytes} bytes, expected {12 * n} for {n} particles")
    id_bytes = recs[3][1] / n if n else 8
    if id_bytes not in (4, 8):
        raise ValueError(f"{path}: ID record has {recs[3][1]} bytes for {n} particles")
    out = {}
    for name, (offset, _), dtype in (("pos", recs[1], endian + "f4"), ("vel", recs[2], endian + "f4"),
                                     ("ids", recs[3], endian + ("i8" if id_bytes == 8 else "i4"))):
        if name not in fields:
            continue
        count = n * 3 if name != "ids" else n
        data = np.fromfile(path, dtype=dtype, count=count, offset=offset)
        data = data.astype(dtype[1:], copy=False)            # native byte order
        out[name] = data.reshape(n, 3) if name != "ids" else data
    return out


def write_file(path: str | os.PathLike, pos: np.ndarray, vel: np.ndarray, ids: np.ndarray,
               box_size: float, mass: float, num_files: int = 1, total: int | None = None,
               redshift: float = 0.0, omega0: float = 0.3, omega_lambda: float = 0.7, hubble: float = 0.7,
               endian: str = "<", high_word: str = "standard", extra: tuple[bytes, ...] = ()) -> Path:
    """Write dark-matter particles (type 1) as a Gadget-1 file. Used to test the reader.

    ``extra`` records are written after the IDs, as in the MDPL2 files.
    """
    path = Path(path)
    n = len(pos)
    total = n if total is None else total
    header = np.zeros(1, dtype=_header_dtype(endian))
    header["npart"][0][1] = n
    header["mass"][0][1] = mass
    header["time"] = 1.0 / (1.0 + redshift)
    header["redshift"] = redshift
    header["npart_total"][0][1] = total & 0xFFFFFFFF
    if high_word == "next_slot":
        header["npart_total"][0][2] = total >> 32
    else:
        header["npart_total_high"][0][1] = total >> 32
    header["num_files"] = num_files
    header["box_size"] = box_size
    header["omega0"], header["omega_lambda"], header["hubble"] = omega0, omega_lambda, hubble
    raw = header.tobytes() + b"\0" * (HEADER_BYTES - header.itemsize)
    blocks = [raw, np.asarray(pos, endian + "f4").tobytes(), np.asarray(vel, endian + "f4").tobytes(),
              np.asarray(ids).astype(endian + ("i8" if np.asarray(ids).dtype.itemsize == 8 else "i4")).tobytes(),
              *extra]
    with open(path, "wb") as f:
        for block in blocks:
            marker = np.array([len(block)], dtype=endian + "i4").tobytes()
            f.write(marker + block + marker)
    return path
