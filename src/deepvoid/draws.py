"""Possible class maps drawn from class scores, with neighboring voxels changing together.

A class map takes the highest score in every voxel. Where a thin wall could be
in several places, void can win in all of them and the wall is gone. A drawn
map picks each voxel's class at random with the probabilities given by its
scores, so over many draws a voxel is a wall as often as its wall score says.
Drawn one voxel at a time, that gives grainy noise. Here the random numbers
come from one smooth random field per draw (:func:`uniform_field`), so nearby
voxels change together.

In each voxel the field's value u, uniform between 0 and 1, picks the class
from the running sum of the scores in the order void, wall, filament, halo:
where u is high the draw is denser structure, where it is low it is void. The
length over which the field varies is an input, the same everywhere; nothing is
learned. The scores must be probabilities for the draws to mean anything
(calibrated, see ``calibrate.py``). NumPy and SciPy only.
"""

from __future__ import annotations

import numpy as np


def uniform_field(shape: tuple[int, int, int], length: float, rng) -> np.ndarray:
    """A smooth random field, uniform on (0, 1) at every voxel (float32, periodic).

    White Gaussian noise smoothed with a Gaussian of sigma = ``length`` / 2 and
    put through the normal distribution's cumulative function. Before that last
    step, values r cells apart have correlation exp(-r^2 / length^2), so
    ``length`` (cells) is where it falls to 1/e. ``length`` 0 gives independent
    voxels.
    """
    from scipy import fft
    from scipy.special import ndtr
    if length < 0:
        raise ValueError("length must not be negative")
    noise = np.random.default_rng(rng).standard_normal(shape, dtype=np.float32)
    if length > 0:
        filters = [np.exp(-0.5 * (2 * np.pi * np.fft.fftfreq(n) * length / 2) ** 2) for n in shape]
        std = np.sqrt(np.prod([np.mean(f ** 2) for f in filters]))
        half = filters[2][:shape[2] // 2 + 1]
        transfer = filters[0][:, None, None] * filters[1][None, :, None] * half[None, None, :] / std
        noise = fft.irfftn(fft.rfftn(noise, workers=-1) * transfer.astype(np.float32), s=shape, workers=-1)
    return ndtr(noise).astype(np.float32)


def draw_classes(scores: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The class each value of ``u`` in (0, 1) picks; ``scores`` is (..., classes), ``u`` is (...)."""
    edges = np.cumsum(scores, axis=-1, dtype=np.float32)
    return (u[..., None] * edges[..., -1:] >= edges[..., :-1]).sum(-1).astype(np.uint8)


def iou_distance(a: np.ndarray, b: np.ndarray, n_classes: int = 4) -> float:
    """1 minus the intersection over union of each class, averaged over the classes in ``a`` or ``b``."""
    cm = np.bincount(a.astype(np.int64).ravel() * n_classes + b.ravel(), minlength=n_classes ** 2)
    cm = cm.reshape(n_classes, n_classes)
    both, union = np.diag(cm), cm.sum(0) + cm.sum(1) - np.diag(cm)
    return float(1 - np.mean(both[union > 0] / union[union > 0]))


def energy_score(draws: list[np.ndarray], truth: np.ndarray) -> dict:
    """How well a set of drawn maps describes the truth (lower is better).

    ``score`` = mean distance from a draw to the truth, minus half the mean
    distance between two draws, with :func:`iou_distance`. A set is rewarded
    for being near the truth and for differing among themselves as much as they
    differ from it. It compares sets of draws: a single map gets nothing for
    variety, so even uninformed draws can beat it. Also returned: the two means.
    """
    to_truth = float(np.mean([iou_distance(truth, d) for d in draws]))
    pairs = [iou_distance(a, b) for i, a in enumerate(draws) for b in draws[i + 1:]]
    between = float(np.mean(pairs)) if pairs else 0.0
    return {"score": to_truth - between / 2, "to_truth": to_truth, "between_draws": between}


def block_sums(values: np.ndarray, size: int) -> np.ndarray:
    """Sums over blocks of ``size``^3 voxels; ``size`` must divide every side."""
    if any(n % size for n in values.shape):
        raise ValueError(f"blocks of {size} do not fit {values.shape}")
    a, b, c = (n // size for n in values.shape)
    return values.reshape(a, size, b, size, c, size).sum((1, 3, 5), dtype=np.int64)


def ranks(truth: np.ndarray, draws: np.ndarray, rng) -> np.ndarray:
    """How many draws lie below the truth, per element; ties are broken at random.

    ``draws`` is (draw, element). If the truth looks like one more draw, every
    rank from 0 to the number of draws is equally common. Too many at both ends
    means the draws are too alike; too many in the middle, too different.
    """
    below, equal = (draws < truth).sum(0), (draws == truth).sum(0)
    return below + np.random.default_rng(rng).integers(0, equal + 1)
