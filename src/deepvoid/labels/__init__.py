"""Ground-truth labels for the cosmic web.

Class ids are shared across the package:

    0 void, 1 wall, 2 filament, 3 halo
"""

VOID, WALL, FILAMENT, HALO = 0, 1, 2, 3
CLASS_NAMES = ("void", "wall", "filament", "halo")
IGNORE = 255     # voxels left out of the loss and the scores (outside a survey's observed volume)

from .tweb import (block_sums, interpolate_long, long_range_coefficients, long_range_tidal,  # noqa: E402
                   periodic_window, short_range_tidal, smoothing_sigma, split_tile_eigenvalues,
                   tile_eigenvalues, tweb_eigenvalues, tweb_labels)
from .vweb import multiscale_correction, virial_overdensity, vweb_eigenvalues, vweb_labels  # noqa: E402

__all__ = ["VOID", "WALL", "FILAMENT", "HALO", "CLASS_NAMES", "IGNORE",
           "smoothing_sigma", "tweb_eigenvalues", "tweb_labels", "periodic_window", "tile_eigenvalues", "block_sums", "long_range_tidal", "long_range_coefficients",
           "interpolate_long", "short_range_tidal", "split_tile_eigenvalues",
           "vweb_eigenvalues", "vweb_labels", "multiscale_correction", "virial_overdensity"]
