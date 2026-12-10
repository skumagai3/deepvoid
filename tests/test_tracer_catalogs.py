import numpy as np
import pytest
import yaml

from deepvoid import Catalog
from deepvoid.grid import cic
from deepvoid.io import load_tracers, save_tracers
from deepvoid.sources import Tracers


def _tracers(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return Tracers(pos=rng.uniform(0, 50.0, (n, 3)), box_size=50.0,
                   mass=10 ** rng.uniform(10, 13, n), meta={"spacing": 3.0, "rsd": "radial"})


def test_save_load_round_trip(tmp_path):
    t = _tracers()
    save_tracers(t, tmp_path / "t.npz")
    u = load_tracers(tmp_path / "t.npz")
    assert np.array_equal(u.pos, t.pos) and np.array_equal(u.mass, t.mass)
    assert u.box_size == t.box_size and u.meta["spacing"] == 3.0
    assert np.array_equal(cic(u, 16).data, cic(t, 16).data)


def test_catalog_tracers(tmp_path):
    t = _tracers()
    save_tracers(t, tmp_path / "t.npz")
    spec = {"datasets": {
        "grid": {"file": "g.npz", "field": "density", "tracers": "grid/tracers"},
        "grid/tracers": {"file": "t.npz", "field": "tracers", "grid": "grid"},
    }}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(spec))
    c = Catalog(tmp_path / "c.yaml")
    assert c.tracers_for("grid") == "grid/tracers"
    u = c.load_tracers("grid/tracers")
    assert len(u) == len(t) and u.meta["grid"] == "grid"
    with pytest.raises(ValueError):
        c.load_tracers("grid")


def test_packaged_catalog_pairs():
    c = Catalog()
    for L in (3, 5, 7, 10):
        for suffix in ("", "-shift"):
            grid = f"tng300-3/subhalos/L{L}/rsd-radial{suffix}"
            info = c.info(c.tracers_for(grid))
            assert info["field"] == "tracers" and info["grid"] == grid
            assert info.get("grid_shift_cells", [0, 0, 0]) == c.info(grid).get("grid_shift_cells", [0, 0, 0])
            assert info["spacing"] == c.info(grid)["spacing"]
