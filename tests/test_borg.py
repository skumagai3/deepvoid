"""The reader of the reconstructed SDSS density map."""

import numpy as np

from deepvoid.sources.borg import read_density


def test_axes_and_lookup(tmp_path):
    mean = np.zeros((4, 4, 4), np.float32)                             # [z, y, x]
    mean[3, 0, 1] = 5.0
    np.savez(tmp_path / "d.npz", mean=mean, stdv=mean + 0.1, ranges=[-8.0, 0, -4, 4, 0, 8])
    m = read_density(tmp_path / "d.npz")
    assert m.cell == 2.0
    pos = np.array([[-5.0, -3.0, 7.0], [-1.0, 3.0, 1.0], [1.0, 0.0, 1.0]])     # the marked voxel, another, outside
    np.testing.assert_allclose(m.at(pos), [6.0, 1.0, np.nan])
    np.testing.assert_allclose(m.at(pos, "std")[:2], [5.1, 0.1], rtol=1e-6)
