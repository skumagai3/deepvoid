"""A periodic density grid too large for memory, kept on disk as cubic blocks.

The box is split into ``n_cells``^3 cells of ``block``^3 voxels each, and the
grid is filled one particle file at a time with CIC, as ``grid.cic`` does
(grid point i at i * voxel size; each particle shared with the voxels at
floor(x) and floor(x) + 1 along each axis). Built for the MDPL2 snapshot,
whose files each hold the particles of whole cells (doc 30 section 11).

A particle near the upper face of its cell gives part of its weight to the
first voxels of the next cell. When that cell is in the same file the weight
is added there directly; otherwise it is saved as a separate piece for that
cell, and added when the cell is read. So each cell's own block is written
once, by the file that holds it, and every file can be added in any order,
in any session, without double counting: a file counts as added only once
its record in ``done/`` exists, and that's written last. Before any of a
file's blocks is written, a ``done/<file>.started`` note lists its cells, so
a session that stops partway through a file can add it again: those cells'
blocks are then overwritten, and any other cell that already has a block is
an error (two files would hold the same cell).

Layout under ``root``:
    blocks/c_<i>_<j>_<k>.npy      the cell's own particles, float32 (block^3)
    halo/c_<i>_<j>_<k>/<file>_<dx><dy><dz>.npy   weight from the cell at
                                   (i - dx, j - dy, k - dz) held by <file>
    done/<file>.json               cells, particle count and weight of a file
"""

from __future__ import annotations

import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

_OFFSETS = [(dx, dy, dz) for dx in (0, 1) for dy in (0, 1) for dz in (0, 1) if dx or dy or dz]


def _save(path: Path, array: np.ndarray) -> None:
    # written under a temporary name and renamed, so a broken session leaves no half-written file
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)


class BlockGrid:
    def __init__(self, root: str | os.PathLike, box_size: float, n_cells: int, block: int, cache_blocks: int = 0):
        """``cache_blocks``: how many blocks ``read_block`` keeps in memory (least recently used dropped
        first), so reading overlapping tiles doesn't read the same blocks from disk again. 0: none."""
        self.root = Path(root)
        self.cache_blocks = int(cache_blocks)
        self._cache: OrderedDict = OrderedDict()
        self.box_size, self.n_cells, self.block = float(box_size), int(n_cells), int(block)
        self.n = self.n_cells * self.block
        self.voxel = self.box_size / self.n
        for sub in ("blocks", "halo", "done"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    # ---- paths and state
    @staticmethod
    def _name(cell) -> str:
        return "c_{}_{}_{}".format(*(int(v) for v in cell))

    def block_path(self, cell) -> Path:
        return self.root / "blocks" / f"{self._name(cell)}.npy"

    def done(self) -> dict[str, dict]:
        return {p.stem: json.loads(p.read_text()) for p in (self.root / "done").glob("*.json")
                if not p.name.endswith(".tmp")}

    def is_done(self, name: str) -> bool:
        return (self.root / "done" / f"{name}.json").exists()

    def has_block(self, cell) -> bool:
        return self.block_path(cell).exists()

    def complete(self, cell) -> bool:
        """The cell's own block is written and so are those of the seven cells that can spill into it."""
        nc = self.n_cells
        return all(self.has_block(((cell[0] - dx) % nc, (cell[1] - dy) % nc, (cell[2] - dz) % nc))
                   for dx, dy, dz in [(0, 0, 0)] + _OFFSETS)

    # ---- filling
    def deposit(self, pos: np.ndarray, chunk: int = 5_000_000) -> dict[tuple, np.ndarray]:
        """CIC weights of particles at ``pos`` (N, 3) in box units, per cell, as (block + 1)^3 arrays.

        The extra layer on the upper side of each array holds the weight that
        falls in the next cell.
        """
        b, nc = self.block, self.n_cells
        out: dict[tuple, np.ndarray] = {}
        for start in range(0, len(pos), chunk):
            g = (np.asarray(pos[start:start + chunk], np.float64) / self.voxel) % self.n
            gi = np.floor(g).astype(np.int64)
            gi[gi == self.n] = self.n - 1                # g rounded up to exactly n
            d = g - gi
            cells = gi // b
            key = (cells[:, 0] * nc + cells[:, 1]) * nc + cells[:, 2]
            order = np.argsort(key, kind="stable")
            key, gi, d, cells = key[order], gi[order], d[order], cells[order]
            starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
            for s, e in zip(starts, np.r_[starts[1:], len(key)]):
                c = tuple(int(v) for v in cells[s])
                loc = gi[s:e] - np.array(c) * b
                dd = d[s:e]
                acc = np.zeros((b + 1) ** 3, np.float64)
                for dx in (0, 1):
                    wx = dd[:, 0] if dx else 1 - dd[:, 0]
                    for dy in (0, 1):
                        wy = dd[:, 1] if dy else 1 - dd[:, 1]
                        for dz in (0, 1):
                            wz = dd[:, 2] if dz else 1 - dd[:, 2]
                            flat = ((loc[:, 0] + dx) * (b + 1) + loc[:, 1] + dy) * (b + 1) + loc[:, 2] + dz
                            acc += np.bincount(flat, weights=wx * wy * wz, minlength=(b + 1) ** 3)
                acc = acc.reshape((b + 1,) * 3).astype(np.float32)
                out[c] = out[c] + acc if c in out else acc
        return out

    def add_file(self, name: str, pos: np.ndarray) -> dict:
        """Add one file's particles; skipped if the file is already in ``done/``. Returns its record."""
        rec_path = self.root / "done" / f"{name}.json"
        if rec_path.exists():
            return json.loads(rec_path.read_text())
        b, nc = self.block, self.n_cells
        local = self.deposit(pos)
        own = {c: a[:b, :b, :b].copy() for c, a in local.items()}
        pieces = {}
        for c, a in local.items():
            for dx, dy, dz in _OFFSETS:
                part = a[b if dx else slice(0, b), b if dy else slice(0, b), b if dz else slice(0, b)]
                part = part.reshape(1 if dx else b, 1 if dy else b, 1 if dz else b)
                if not part.any():
                    continue
                t = ((c[0] + dx) % nc, (c[1] + dy) % nc, (c[2] + dz) % nc)
                if t in own:                              # the next cell is in this file too
                    own[t][:part.shape[0], :part.shape[1], :part.shape[2]] += part
                else:
                    pieces[(t, (dx, dy, dz))] = part
        started = self.root / "done" / f"{name}.started"
        redo = {tuple(c) for c in json.loads(started.read_text())} if started.exists() else set()
        clash = [c for c in own if self.has_block(c) and c not in redo]
        if clash:
            raise RuntimeError(f"{name}: a cell of this file already has a block from another file: {clash}")
        tmp = started.with_suffix(".started.tmp")
        tmp.write_text(json.dumps(sorted(list(c) for c in own)))
        os.replace(tmp, started)
        for (t, d), part in pieces.items():
            folder = self.root / "halo" / self._name(t)
            folder.mkdir(exist_ok=True)
            _save(folder / f"{name}_{d[0]}{d[1]}{d[2]}.npy", part)
        for c, a in own.items():
            _save(self.block_path(c), a)
        weight = float(sum(float(a.sum()) for a in own.values()) + sum(float(p.sum()) for p in pieces.values()))
        rec = {"cells": sorted(list(c) for c in own), "particles": int(len(pos)), "weight": weight}
        tmp = rec_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, rec_path)
        started.unlink()
        return rec

    # ---- reading
    def read_block(self, cell, strict: bool = True) -> np.ndarray:
        """A cell's block with the weight spilled into it from the neighbouring cells.

        Raises if the cell isn't complete (see ``complete``). With
        ``strict=False`` only the cell's own block is required: weight from
        lower neighbours that aren't in yet is missing from the first voxel
        layer on those faces.
        """
        cell = tuple(int(v) % self.n_cells for v in cell)
        if (cell, strict) in self._cache:
            self._cache.move_to_end((cell, strict))
            return self._cache[(cell, strict)]
        if not self.has_block(cell) or (strict and not self.complete(cell)):
            raise KeyError(f"cell {cell} isn't complete: its block or a lower neighbour's is missing")
        a = np.load(self.block_path(cell))
        folder = self.root / "halo" / self._name(cell)
        if folder.exists():
            for p in folder.glob("*.npy"):
                if p.name.endswith(".tmp.npy"):
                    continue
                part = np.load(p)
                a[:part.shape[0], :part.shape[1], :part.shape[2]] += part
        if self.cache_blocks:
            a.flags.writeable = False                      # shared by later reads
            self._cache[(cell, strict)] = a
            while len(self._cache) > self.cache_blocks:
                self._cache.popitem(last=False)
        return a

    def block_sums(self, factor: int) -> np.ndarray:
        """The whole grid as sums of ``factor``^3 voxels, (n / factor)^3 float32; every cell must be complete."""
        if self.block % factor:
            raise ValueError(f"factor {factor} must divide the block side {self.block}")
        m = self.block // factor
        out = np.empty((self.n // factor,) * 3, np.float32)
        for i in range(self.n_cells):
            for j in range(self.n_cells):
                for k in range(self.n_cells):
                    a = self.read_block((i, j, k))
                    out[i * m:(i + 1) * m, j * m:(j + 1) * m, k * m:(k + 1) * m] = (
                        a.reshape(m, factor, m, factor, m, factor).sum(axis=(1, 3, 5), dtype=np.float64))
        return out

    def read(self, lo, size: int, strict: bool = True) -> np.ndarray:
        """The periodic cube of ``size`` voxels starting at voxel ``lo``, from the blocks it touches.

        ``strict`` as in ``read_block``.
        """
        b = self.block
        out = np.empty((size,) * 3, np.float32)
        lo = [int(v) % self.n for v in lo]
        firsts = [range(l // b, (l + size - 1) // b + 1) for l in lo]
        for ci in firsts[0]:
            for cj in firsts[1]:
                for ck in firsts[2]:
                    data = self.read_block((ci, cj, ck), strict)
                    sl_out, sl_blk = [], []
                    for axis, c in enumerate((ci, cj, ck)):
                        a0 = max(lo[axis], c * b)
                        a1 = min(lo[axis] + size, (c + 1) * b)
                        sl_out.append(slice(a0 - lo[axis], a1 - lo[axis]))
                        sl_blk.append(slice(a0 - c * b, a1 - c * b))
                    out[tuple(sl_out)] = data[tuple(sl_blk)]
        return out
