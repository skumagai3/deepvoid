"""Spatial train / validation / test splits.

Slabs (``slab_split``, the default). A box is cut into slabs along one axis
before any patches are drawn, with empty buffer slabs between the parts so
that no training crop touches a validation or test voxel. Because the box
is periodic, the end of the test slab is next to the start of the training
slab, so a buffer goes there too.

    | train | buf | val | buf | test | buf |

Wedges (``wedge_split``, for radial views with the observer at the corner
(0, 0, 0)). Each slab lies at its own range of distances from such an
observer, so the slabs are not alike. The wedges are cut instead by the
azimuth phi = atan2(y, x) of the grid point around the z axis through the
observer, so each part runs from the observer to the far side of the box and
spans all heights z. Two layouts:

    layout "middle" (validation and test around the diagonal x = y)
        training    0 <= phi < phi_1  and  phi_2 <= phi <= 90
        validation  phi_1 <= phi < 45
        test        45 <= phi < phi_2

    Data-limit tests (``train_part``, layout "middle" only; validation and
    test unchanged): "one_side" trains on the side next to validation only
    (0 <= phi < phi_1); "z_layers" keeps both sides but only alternate layers
    of ``z_layer`` cells in z (z = 0 to z_layer - 1, 2 z_layer to
    3 z_layer - 1, ...). Each keeps about half the training volume.

    layout "edges" (validation and test along the faces)
        validation  0 <= phi < phi_1     (along the y = 0 face)
        training    phi_1 <= phi < phi_2
        test        phi_2 <= phi <= 90   (along the x = 0 face)

The angles follow from the fractions (the share of a square's area below an
azimuth is tan(phi) / 2 up to 45 degrees). In both layouts the validation and
test wedges are mirror images across the plane x = y (swapping x and y maps
one onto the other): the same distances from the observer, heights and
distances to the box faces. "edges" puts about 41% of the validation and
test voxels within 10 h^-1 Mpc of a box face (the scores drop there),
"middle" about 13%, like the training wedge.

Gaps: grid points within ``buffer / 2`` cells of an inner boundary plane are
left out, as are those within ``buffer`` cells of the far faces x = n and
y = n, which the periodic box joins to the faces x = 0 and y = 0. So every
two parts are at least ``buffer`` cells apart, as with slabs. With
``buffer = 0`` the parts touch: grid points exactly on a boundary plane go to
training, and those on the diagonal x = y (between validation and test in the
"middle" layout, 0.2% of a 512 grid) alternate, even positions along it to
validation and odd to test, so nothing is left out and the two differ only
there. The column x = y = 0 (the z axis through the observer, where the
azimuth is undefined) belongs to no part.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    """A slab of the box: cells ``start <= i < stop`` along ``axis``."""

    name: str
    axis: int
    start: int
    stop: int

    @property
    def size(self) -> int:
        return self.stop - self.start

    def mask(self, n: int) -> np.ndarray:
        """Boolean (n, n, n) array that is True inside the region."""
        m = np.zeros(n, dtype=bool)
        m[self.start:self.stop] = True
        shape = [1, 1, 1]
        shape[self.axis] = n
        return np.broadcast_to(m.reshape(shape), (n, n, n))

    def crop_origins(self, crop: int, n: int) -> tuple[range, range, range]:
        """Valid crop origins per axis so a crop of side ``crop`` stays inside."""
        full = range(0, n - crop + 1)
        along = range(self.start, self.stop - crop + 1)
        if len(along) == 0:
            raise ValueError(f"the {self.name!r} slab is {self.size} cells thick, thinner than "
                             f"the {crop}-cell crop; use a smaller crop or a larger slab")
        return tuple(along if a == self.axis else full for a in range(3))


def slab_split(n: int, fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
               buffer: int = 16, axis: int = 0, train_fraction: float = 1.0,
               method: str = "slabs", layout: str | None = None,
               train_part: str | None = None, z_layer: int = 128) -> dict[str, Region]:
    """Split an n-cell axis into train, val and test slabs with buffers.

    ``buffer`` (in cells) should be at least the receptive-field half-width
    you care about; with crops drawn entirely inside each slab, any buffer
    above zero already prevents shared voxels.

    ``train_fraction`` < 1 trains on only the first part of the training slab
    (rounded to whole cells) and leaves the rest unused; the validation and
    test slabs stay exactly where they are, so runs with less training data
    score on the same regions (data-limit tests).

    ``method``, ``layout``, ``train_part`` and ``z_layer`` are accepted so a
    config's whole ``data.split`` can be passed; for ``"wedges"`` use
    :func:`make_split`.
    """
    if method != "slabs" or layout is not None or train_part is not None:
        raise ValueError(f"slab_split makes slabs; for method {method!r} use make_split")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    if not 0.0 < train_fraction <= 1.0:
        raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}")
    usable = n - 3 * buffer
    sizes = [int(round(f * usable)) for f in fractions]
    sizes[0] = usable - sizes[1] - sizes[2]
    regions, start = {}, 0
    for name, size in zip(("train", "val", "test"), sizes):
        regions[name] = Region(name, axis, start, start + size)
        start += size + buffer
    if train_fraction < 1.0:
        t = regions["train"]
        regions["train"] = Region("train", axis, t.start, t.start + int(round(train_fraction * t.size)))
    return regions


@dataclass(frozen=True)
class Wedge:
    """Grid points whose azimuth around the z axis through the corner lies in a range.

    ``phi_min`` < phi < ``phi_max`` (degrees), or with ``closed`` (the training
    wedge of the "edges" layout) ``phi_min`` <= phi <= ``phi_max``; an end at 0
    or 90 is always included. With ``outside``, the rest of the octant (phi <=
    ``phi_min`` or phi >= ``phi_max``: the training part of the "middle"
    layout). So grid points exactly on a boundary go to training, except on
    the diagonal between validation and test, which they share by alternating
    (module docstring). Gaps as in the module docstring. ``keep_min`` and
    ``keep_max`` (degrees) further limit an ``outside`` wedge to
    ``keep_min`` <= phi <= ``keep_max``, and ``z_layer`` > 0 limits a wedge
    to alternate layers of that many cells in z, starting with a kept layer
    at z = 0: smaller training parts (``wedge_split(train_part=...)``).
    ``n`` is the grid the split was made on; :meth:`mask` scales to other
    grids (for example finer label grids). A grid point i sits at i cells
    from the observer along each axis.
    """

    name: str
    phi_min: float
    phi_max: float
    buffer: int
    n: int
    kind: str = "wedge"
    outside: bool = False
    closed: bool = False
    keep_min: float = 0.0
    keep_max: float = 90.0
    z_layer: int = 0

    def mask2d(self, n: int | None = None) -> np.ndarray:
        """Boolean (n, n) array over (x, y): the wedge's footprint (it spans all z)."""
        n = self.n if n is None else n
        c = np.arange(n) * (self.n / n)            # grid point positions in cells of the split grid
        x, y = c[:, None], c[None, :]
        phi = np.degrees(np.arctan2(y, x))
        eps = 1e-9                                   # degrees: grid points on a plane, despite rounding
        if self.outside:
            inside = (phi <= self.phi_min + eps) | (phi >= self.phi_max - eps)
            if self.keep_min > 0 or self.keep_max < 90:
                inside &= (phi >= self.keep_min - eps) & (phi <= self.keep_max + eps)
        else:
            closed_lo, closed_hi = self.closed or self.phi_min == 0, self.closed or self.phi_max == 90
            lo = phi >= self.phi_min - eps if closed_lo else phi > self.phi_min + eps
            hi = phi <= self.phi_max + eps if closed_hi else phi < self.phi_max - eps
            inside = lo & hi
            if 45.0 in (self.phi_min, self.phi_max):
                # The diagonal x = y, between validation and test: even positions along it go
                # to the wedge below 45 degrees, odd to the one above (a gap removes them anyway).
                even = np.floor(x + 1e-9).astype(int) % 2 == 0
                inside |= (np.abs(x - y) < 1e-9) & (even if self.phi_max == 45.0 else ~even)
        for a in (self.phi_min, self.phi_max):
            if 0 < a < 90:                          # an inner boundary plane through the z axis
                t = math.radians(a)
                inside &= np.abs(x * math.sin(t) - y * math.cos(t)) >= self.buffer / 2
        inside &= (x > 0) | (y > 0)  # the z axis through the observer: no azimuth, in no part
        far = self.n - self.buffer
        return inside & (x < far) & (y < far)

    def z_keep(self, n: int | None = None, shift: int = 0) -> np.ndarray:
        """Boolean (n,) array over z: the layers the wedge keeps (all, without ``z_layer``),
        rolled by ``shift`` cells as a shifted view's labels are."""
        n = self.n if n is None else n
        if not self.z_layer:
            return np.ones(n, bool)
        c = np.arange(n) * (self.n / n)            # positions in cells of the split grid
        keep = np.floor(c / self.z_layer + 1e-9).astype(int) % 2 == 0
        return np.roll(keep, int(shift)) if shift else keep

    def mask(self, n: int | None = None, shift=(0, 0, 0)) -> np.ndarray:
        """Boolean (n, n, n) array that is True inside the wedge.

        ``shift``: a shifted view's ``grid_shift_cells`` (the labels of such a
        view are rolled by it, ``inputs.shifted_labels``); the mask is rolled
        the same way so it covers the same structures.
        """
        n = self.n if n is None else n
        m2 = self.mask2d(n)
        if shift[0] or shift[1]:
            m2 = np.roll(m2, (int(shift[0]), int(shift[1])), axis=(0, 1))
        if self.z_layer:
            return m2[:, :, None] & self.z_keep(n, shift[2])[None, None, :]
        return np.broadcast_to(m2[:, :, None], (n, n, n))

    def z_origins(self, crop: int, n: int | None = None, shift: int = 0) -> np.ndarray:
        """z origins of crops that lie entirely inside the kept z layers (all of 0 .. n - crop
        without ``z_layer``). Crops never cross the box faces."""
        n = self.n if n is None else n
        keep = self.z_keep(n, shift)
        c = np.concatenate([[0], np.cumsum(keep)])
        z = np.flatnonzero(c[crop:] - c[:-crop] == crop).astype(np.int32)
        if len(z) == 0:
            raise ValueError(f"no {crop}-cell crop fits inside a z layer of the {self.name!r} wedge")
        return z

    def crop_origin_table(self, crop: int, n: int | None = None,
                          shift=(0, 0, 0)) -> np.ndarray:
        """(M, 2) array of (x, y) origins of crops that lie entirely inside the wedge.

        Any z origin from :meth:`z_origins` goes with them (0 to n - crop
        unless ``z_layer`` is set). Crops never cross the box faces.
        """
        n = self.n if n is None else n
        m2 = self.mask2d(n)
        if shift[0] or shift[1]:
            m2 = np.roll(m2, (int(shift[0]), int(shift[1])), axis=(0, 1))
        if crop > n:
            raise ValueError(f"crop {crop} is larger than the box ({n})")
        sat = np.zeros((n + 1, n + 1), np.int64)   # summed-area table
        sat[1:, 1:] = np.cumsum(np.cumsum(m2, axis=0), axis=1)
        k = n - crop + 1
        inside = (sat[crop:crop + k, crop:crop + k] - sat[:k, crop:crop + k]
                  - sat[crop:crop + k, :k] + sat[:k, :k])
        xy = np.argwhere(inside == crop * crop).astype(np.int32)
        if len(xy) == 0:
            raise ValueError(f"no {crop}-cell crop fits inside the {self.name!r} wedge")
        return xy


def wedge_split(n: int, fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
                buffer: int = 16, layout: str = "middle",
                train_part: str | None = None, z_layer: int = 128) -> dict[str, Wedge]:
    """Training, validation and test wedges around the corner observer (module docstring).

    ``fractions`` are shares of the box before the gaps are taken out.
    ``train_part`` (layout "middle" only): None (all of the training part),
    "one_side" (only the side next to validation, 0 <= phi < phi_1) or
    "z_layers" (both sides, alternate layers of ``z_layer`` cells in z).
    Validation and test do not change, so the scores compare directly with
    the full split.
    """
    if train_part not in (None, "one_side", "z_layers"):
        raise ValueError("train_part must be None, 'one_side' or 'z_layers'")
    if train_part is not None and layout != "middle":
        raise ValueError("train_part needs wedge layout 'middle'")
    if train_part == "z_layers" and not 0 < z_layer < n:
        raise ValueError("z_layer must be between 0 and n cells")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("fractions must sum to 1")
    _, f_val, f_test = fractions
    if not (0 < f_val <= 0.5 and 0 < f_test <= 0.5):
        raise ValueError("wedges need validation and test fractions in (0, 0.5]")
    if layout == "edges":
        phi_1 = math.degrees(math.atan(2 * f_val))
        phi_2 = 90 - math.degrees(math.atan(2 * f_test))
        return {"train": Wedge("train", phi_1, phi_2, buffer, n, closed=True),
                "val": Wedge("val", 0.0, phi_1, buffer, n),
                "test": Wedge("test", phi_2, 90.0, buffer, n)}
    if layout == "middle":
        phi_1 = math.degrees(math.atan(1 - 2 * f_val))
        phi_2 = 90 - math.degrees(math.atan(1 - 2 * f_test))
        part = {"one_side": {"keep_max": phi_1}, "z_layers": {"z_layer": int(z_layer)}}.get(train_part, {})
        return {"train": Wedge("train", phi_1, phi_2, buffer, n, outside=True, **part),
                "val": Wedge("val", phi_1, 45.0, buffer, n),
                "test": Wedge("test", 45.0, phi_2, buffer, n)}
    raise ValueError("wedge layout must be 'middle' or 'edges'")


def make_split(n: int, split: dict) -> dict:
    """The regions for a config's ``data.split`` (``method``: "slabs" or "wedges")."""
    if split.get("method", "slabs") == "wedges":
        return wedge_split(n, split["fractions"], split["buffer"], split.get("layout") or "middle",
                           split.get("train_part"), int(split.get("z_layer") or 128))
    return slab_split(n, **split)


def split_to_dict(regions: dict) -> dict:
    """``split.json`` contents for slabs or wedges."""
    return {k: asdict(v) for k, v in regions.items()}


def load_split(raw: dict) -> dict:
    """Regions from ``split.json`` contents: wedges carry ``kind: wedge``, slabs no kind.

    Wedges saved before ``outside`` existed load with ``outside=False``.
    """
    return {k: (Wedge(**v) if v.get("kind") == "wedge" else Region(**v)) for k, v in raw.items()}
