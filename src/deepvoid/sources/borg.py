"""The dark matter density reconstructed from SDSS DR7 by Jasche, Leclercq & Wandelt (2015).

From the BORG SDSS data release (github.com/florent-leclercq/borg_sdss_data_release,
GPLv3), package ``borg_sdss_density``. Work that uses it should cite Jasche &
Wandelt (2013) and Jasche, Leclercq & Wandelt (2015).

The reconstruction is a large set of density fields that all fit the observed
galaxies. The file has their mean and their voxel-wise standard deviation, as a
density contrast on 256^3 voxels of 2.93 h^-1 Mpc. The mean is smoother than any
one of the fields. It was fitted to galaxies at their redshift-space positions,
with the line-of-sight velocities treated as noise. The observer is at the
origin and the axes are those of
:meth:`deepvoid.sources.sdss.GalaxySample.positions`; distances were computed with
omega_m = 0.272.

NumPy only.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

URL = ("https://media.githubusercontent.com/media/florent-leclercq/borg_sdss_data_release/"
       "master/borg_sdss_density/borg_sdss_density.tar.gz")


@dataclass
class DensityMap:
    """Density over the cosmic mean and its standard deviation, indexed [x, y, z]."""

    density: np.ndarray
    std: np.ndarray
    origin: np.ndarray                     # corner of the first voxel, h^-1 Mpc from the observer
    cell: float                            # h^-1 Mpc

    def at(self, pos, field: str = "density") -> np.ndarray:
        """The voxel that holds each position (NaN outside the box)."""
        a, pos = getattr(self, field), np.asarray(pos)
        i = np.floor((pos - self.origin) / self.cell).astype(np.int64)
        on = np.all((i >= 0) & (i < a.shape), axis=-1)
        out = np.full(pos.shape[:-1], np.nan, np.float32)
        out[on] = a[tuple(i[on].T)]
        return out


def read_density(path: str | os.PathLike) -> DensityMap:
    """``borg_sdss_density.npz``: arrays indexed [z, y, x], density contrast."""
    with np.load(path) as f:
        mean, std, ranges = f["mean"], f["stdv"], np.asarray(f["ranges"], float)
    low, high = ranges[0::2], ranges[1::2]
    cell = (high - low) / np.array(mean.shape[::-1])
    if not np.allclose(cell, cell[0]):
        raise ValueError(f"voxels are not cubes: {cell}")
    return DensityMap(1 + mean.transpose(2, 1, 0), std.transpose(2, 1, 0), low, float(cell[0]))
