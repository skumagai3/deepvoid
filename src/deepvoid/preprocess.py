"""Input normalization and class weights.

Normalization statistics are always fit on the training region only and saved with the
model, so validation, test and new volumes are scaled exactly as the
training data were.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

FLOOR = 1e-3  # rho / rho_bar assigned to empty voxels before the log


@dataclass
class Normalizer:
    """log10(rho / rho_bar + floor), then standardized: x -> (x - mean) / std.

    Apply it to whole volumes, not crops: rho_bar is the mean of the array
    passed in, which is the box mean only for a full box. When only part of
    the array is observed (a survey cut from a box, with empty space
    outside), pass the observed region's mean as ``mean`` instead.
    """

    mean: float
    std: float
    floor: float = FLOOR

    @staticmethod
    def log_density(density: np.ndarray, floor: float = FLOOR,
                    mean: float | None = None) -> np.ndarray:
        """log10(density / rho_bar + floor); rho_bar is ``mean`` if given, else the array mean."""
        rho_bar = density.mean() if mean is None else mean
        if not rho_bar > 0:
            raise ValueError(f"mean density must be positive, got {rho_bar}")
        return np.log10(density / rho_bar + floor).astype(np.float32)

    @classmethod
    def fit(cls, density: np.ndarray, region_mask: np.ndarray | None = None,
            floor: float = FLOOR) -> "Normalizer":
        x = cls.log_density(density, floor)
        sample = x if region_mask is None else x[region_mask]
        return cls(mean=float(sample.mean()), std=float(sample.std()), floor=floor)

    def __call__(self, density: np.ndarray, mean: float | None = None) -> np.ndarray:
        """Normalized input; ``mean`` overrides rho_bar (see the class docstring)."""
        return (self.log_density(density, self.floor, mean) - self.mean) / self.std

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MinMax:
    """x -> (x - min) / (max - min), on the density itself (no logarithm).

    This is the first paper's scaling. The minimum and maximum are taken
    over the whole array passed to ``fit``, as the paper did.
    """

    lo: float
    hi: float
    kind: str = "minmax"

    @classmethod
    def fit(cls, density: np.ndarray, region_mask: np.ndarray | None = None) -> "MinMax":
        return cls(lo=float(density.min()), hi=float(density.max()))

    def __call__(self, density: np.ndarray) -> np.ndarray:
        if self.hi == self.lo:
            return np.zeros(density.shape, np.float32)
        return ((density - self.lo) / (self.hi - self.lo)).astype(np.float32)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Standard:
    """x -> (x - mean) / std, on the values themselves (no logarithm).

    For input channels that are not densities, such as a mean galaxy color
    (``inputs`` extra channel ``color``). Fit on the training region.
    """

    mean: float
    std: float
    kind: str = "standard"

    @classmethod
    def fit(cls, values: np.ndarray, region_mask: np.ndarray | None = None) -> "Standard":
        sample = values if region_mask is None else values[region_mask]
        std = float(sample.std())
        return cls(mean=float(sample.mean()), std=std if std > 0 else 1.0)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return ((values - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Arcsinh:
    """arcsinh(x), then standardized: x -> (arcsinh(x) - mean) / std.

    For channels that take both signs and have long tails, such as the
    eigenvalues of a tidal tensor (``inputs`` extra channel ``tidal``):
    arcsinh is close to x below 1 and grows like a logarithm above it.
    Fit on the training region.
    """

    mean: float
    std: float
    kind: str = "arcsinh"

    @classmethod
    def fit(cls, values: np.ndarray, region_mask: np.ndarray | None = None) -> "Arcsinh":
        sample = np.arcsinh(values if region_mask is None else values[region_mask])
        std = float(sample.std())
        return cls(mean=float(sample.mean()), std=std if std > 0 else 1.0)

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return ((np.arcsinh(values) - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict:
        return asdict(self)


def normalizer(settings: dict):
    """The normalizer saved as ``settings`` (a ``to_dict()`` result)."""
    if settings.get("kind") == "minmax":
        return MinMax(**settings)
    if settings.get("kind") == "standard":
        return Standard(**settings)
    if settings.get("kind") == "arcsinh":
        return Arcsinh(**settings)
    return Normalizer(**settings)


def auto_class_weights(labels: np.ndarray, n_classes: int = 4) -> list[float]:
    """Class weights from label frequencies: w_c proportional to f_c^(-1/2).

    The square root keeps very rare classes (halos, ~0.5% of voxels) from
    dominating. Weights are scaled so the average weight per voxel is 1,
    which keeps the loss on the same scale as unweighted cross-entropy.
    """
    f = np.bincount(labels.ravel(), minlength=n_classes) / labels.size
    w = np.where(f > 0, f, 1.0) ** -0.5
    w = w / np.sum(f * w)
    return [float(x) for x in w]
