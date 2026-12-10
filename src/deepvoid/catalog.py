"""Named datasets.

Notebooks and configs refer to data by name (``"tng300-3/dm"``) instead of by
file path. ``catalog.yaml`` (shipped with the package; pass another path to
use your own) maps each name to a file under a data root and
records what the file is, so the right metadata travels with every volume.

The data root defaults to the ``root`` entry in the catalog and can be
overridden with the ``DEEPVOID_DATA`` environment variable, which is how the
same catalog works on Colab, a cluster and a laptop. A catalog with no
``root`` entry (such as the one :class:`deepvoid.Project` writes) uses the
folder it sits in, so a project folder can be moved or copied as a whole.

A config names its catalog with the ``catalog`` setting; without it the
packaged catalog is used.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .io import load_volume, read_fvol
from .volume import Volume

DEFAULT_CATALOG = Path(__file__).resolve().parent / "catalog.yaml"


class Catalog:
    """A set of named datasets read from a YAML file."""

    def __init__(self, path: str | os.PathLike = DEFAULT_CATALOG, root: str | None = None):
        self.file = Path(path)
        with open(path) as f:
            spec = yaml.safe_load(f) or {}
        if "root" in spec:
            self.root = Path(root or os.environ.get("DEEPVOID_DATA") or spec["root"])
        else:
            self.root = Path(root) if root else self.file.resolve().parent
        self.sims: dict[str, dict[str, Any]] = spec.get("simulations") or {}
        self.entries: dict[str, dict[str, Any]] = spec.get("datasets") or {}

    def names(self, prefix: str = "") -> list[str]:
        """List dataset names, optionally only those starting with ``prefix``."""
        return sorted(n for n in self.entries if n.startswith(prefix))

    def path(self, name: str) -> Path:
        """Full path of a dataset's file."""
        return self.root / self._entry(name)["file"]

    def info(self, name: str) -> dict[str, Any]:
        """Metadata for a dataset: its own entry merged over its simulation's."""
        entry = self._entry(name)
        sim = dict(self.sims.get(entry.get("sim"), {}))
        sim.update({k: v for k, v in entry.items() if k not in ("file", "sim")})
        return sim

    def load(self, name: str) -> Volume:
        """Load a dataset as a :class:`Volume`.

        An entry with ``crop: n`` keeps the first ``n`` cells along each axis
        and gives the result the simulation's box size: for a grid of ``n``^3
        cells that was padded to a larger size by copying cells from the other
        side (the dissertation-era Bolshoi files are 624^3 grids padded to
        640^3).
        """
        path = self.path(name)
        info = self.info(name)
        crop = info.pop("crop", None)
        if path.suffix == ".npz":
            vol = load_volume(path)
            info.pop("box_size", None)            # the file's own box size is on the Volume
            vol.meta = {**info, **vol.meta}
            if crop:
                vol = Volume(data=_crop(vol.data, crop), box_size=self.info(name)["box_size"],
                             meta={**vol.meta, "cropped_from": vol.data.shape[0]})
            return vol
        data = read_fvol(path)
        if crop:
            n_file = data.shape[0]
            data = _crop(data, crop)
            info["cropped_from"] = n_file
        if info.get("field") == "mask":
            data = data.astype(np.uint8)
        box_size = info.pop("box_size")
        return Volume(data=data, box_size=box_size, meta={"name": name, **info})

    def load_tracers(self, name: str):
        """Load a tracer catalog (an entry with ``field: tracers``) as :class:`~deepvoid.sources.Tracers`.

        The entry's metadata is merged into ``meta``, under the file's own.
        """
        from .io import load_tracers
        info = self.info(name)
        if info.get("field") != "tracers":
            raise ValueError(f"{name!r} is not a tracer catalog (field: {info.get('field')})")
        t = load_tracers(self.path(name))
        info.pop("box_size", None)
        t.meta = {"name": name, **info, **t.meta}
        return t

    def tracers_for(self, name: str) -> str:
        """The tracer catalog of a grid: the entry's ``tracers`` setting."""
        info = self.info(name)
        if "tracers" not in info:
            raise KeyError(f"{name!r} has no tracer catalog ('tracers' in its catalog entry)")
        return info["tracers"]

    @classmethod
    def for_config(cls, cfg: dict, catalog: "Catalog | None" = None) -> "Catalog":
        """The catalog a config asks for: ``catalog`` if given, else the file
        named by the config's ``catalog`` setting, else the packaged one."""
        if catalog is not None:
            return catalog
        return cls(cfg["catalog"]) if cfg.get("catalog") else cls()

    def _entry(self, name: str) -> dict[str, Any]:
        try:
            return self.entries[name]
        except KeyError:
            raise KeyError(f"unknown dataset {name!r}; see Catalog.names()") from None


def _crop(data: np.ndarray, n: int) -> np.ndarray:
    if any(d < n for d in data.shape[:3]):
        raise ValueError(f"cannot crop a {data.shape[:3]} grid to {n}^3")
    return np.ascontiguousarray(data[:n, :n, :n])
