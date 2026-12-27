"""The SDSS DR7 void catalogs of Douglass, Veyrat & BenZvi (2023), made with VAST.

Files from Zenodo record 11043278 (CC BY 4.0), ASCII with one commented line of
column names. Positions are comoving, h^-1 Mpc, x = s cos(ra) cos(dec),
y = s sin(ra) cos(dec), z = s sin(dec): the frame of
:meth:`deepvoid.sources.sdss.GalaxySample.positions`.

- VoidFinder: a void is a union of spheres. ``maximals`` has the largest sphere of
  each void with the void's effective radius, ``holes`` every sphere with its
  void's id.
- V²: a void is a union of Voronoi cells of galaxies. ``zobovoids`` has one row
  per void with its center and effective radius.

NumPy only.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

RECORD = "https://zenodo.org/records/11043278/files/"

#: Column names that mean the same thing in different versions of the files.
ALIASES = {"flag": "void", "reff": "r_eff", "r_eff": "r_eff"}


def read_table(path: str | os.PathLike) -> dict:
    """Columns of one of the ASCII files as arrays, by lower-case name (:data:`ALIASES` applied)."""
    path = Path(path)
    with open(path) as f:
        names = f.readline().lstrip("#").replace(",", " ").split()
        sep = "," if "," in f.readline() else None
    try:
        float(names[0])
    except (ValueError, IndexError):
        pass
    else:
        raise ValueError(f"{path.name}: the first line holds numbers, not column names")
    data = np.loadtxt(path, skiprows=1, delimiter=sep, ndmin=2)
    if data.shape[1] != len(names):
        raise ValueError(f"{path.name}: {len(names)} column names ({names}) for {data.shape[1]} columns")
    return {ALIASES.get(n.lower(), n.lower()): data[:, i] for i, n in enumerate(names)}


def _need(table: dict, columns, path) -> None:
    missing = [c for c in columns if c not in table]
    if missing:
        raise ValueError(f"{Path(path).name}: no column {missing}; it has {list(table)}")


def read_voidfinder(maximals: str | os.PathLike, holes: str | os.PathLike) -> dict:
    """``center`` (of the maximal sphere), ``r_eff``, ``edge`` per void, and its spheres.

    ``edge``: 0 for a void well inside the mask, 1 if part of it is outside the mask,
    2 if one of its spheres comes close to it. ``sphere_center``, ``sphere_radius``,
    ``sphere_void``: every sphere, with the row of its void in the arrays above.
    """
    m, h = read_table(maximals), read_table(holes)
    _need(m, ("x", "y", "z", "void", "edge", "r_eff"), maximals)
    _need(h, ("x", "y", "z", "radius", "void"), holes)
    ids = m["void"].astype(np.int64)
    order = np.argsort(ids)
    row = order[np.clip(np.searchsorted(ids[order], h["void"].astype(np.int64)), 0, len(ids) - 1)]
    known = ids[row] == h["void"].astype(np.int64)
    if not known.all():
        raise ValueError(f"{(~known).sum()} spheres belong to voids with no maximal sphere")
    return {"center": np.column_stack([m["x"], m["y"], m["z"]]), "r_eff": m["r_eff"], "edge": m["edge"].astype(int),
            "sphere_center": np.column_stack([h["x"], h["y"], h["z"]]), "sphere_radius": h["radius"],
            "sphere_void": row}


def read_v2(zobovoids: str | os.PathLike, edge_share: float = 0.1) -> dict:
    """``center`` (volume-weighted), ``r_eff`` and ``edge`` of the V² voids.

    ``edge``: 1 where more than ``edge_share`` of the void's surface lies on the survey's
    edge, the voids the catalogs' authors leave out of their statistics, else 0.
    """
    t = read_table(zobovoids)
    _need(t, ("x", "y", "z", "radius"), zobovoids)
    edge = np.zeros(len(t["x"]), int)
    if "edge" in t and "area" in t:
        edge = (t["edge"] > edge_share * t["area"]).astype(int)
    return {"center": np.column_stack([t["x"], t["y"], t["z"]]), "r_eff": t["radius"], "edge": edge}
