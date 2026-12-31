"""Gadget-1 reader, on small files written by ``gadget.write_file``."""

import numpy as np
import pytest

from deepvoid.sources import gadget


def particles(n=50, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.uniform(0, 100, (n, 3)).astype(np.float32), rng.normal(0, 300, (n, 3)).astype(np.float32),
            np.arange(n, dtype=np.int64) + (1 << 33))


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("id_dtype", [np.int64, np.int32])
def test_round_trip(tmp_path, endian, id_dtype):
    pos, vel, ids = particles()
    ids = ids.astype(id_dtype) if id_dtype == np.int64 else np.arange(len(pos), dtype=np.int32)
    total = 3840 ** 3
    path = gadget.write_file(tmp_path / "snap_130.0", pos, vel, ids, box_size=1000.0, mass=0.151,
                             num_files=7, total=total, hubble=0.6777, endian=endian)
    head = gadget.read_header(path)
    assert head["endian"] == endian and head["n_file"] == len(pos) and head["npart"][1] == len(pos)
    assert head["total"][1] == total and head["num_files"] == 7
    assert head["box_size"] == 1000.0 and head["hubble"] == pytest.approx(0.6777) and head["mass"][1] == pytest.approx(0.151)
    data = gadget.read_file(path)
    np.testing.assert_array_equal(data["pos"], pos)
    np.testing.assert_array_equal(data["vel"], vel)
    np.testing.assert_array_equal(data["ids"], ids)
    assert data["pos"].dtype == np.float32 and data["pos"].dtype.byteorder in ("=", "|")
    assert set(gadget.read_file(path, fields=("pos",))) == {"pos"}
    assert [n for _, n in gadget.records(path)] == [256, 12 * len(pos), 12 * len(pos), ids.dtype.itemsize * len(pos)]


def test_truncated_file_is_refused(tmp_path):
    pos, vel, ids = particles()
    path = gadget.write_file(tmp_path / "snap", pos, vel, ids, box_size=100.0, mass=1.0)
    raw = path.read_bytes()
    (tmp_path / "cut").write_bytes(raw[:-100])
    with pytest.raises(ValueError, match="past the end"):
        gadget.records(tmp_path / "cut")
    (tmp_path / "html").write_bytes(b"<html>log in</html>" + b" " * 300)
    with pytest.raises(ValueError, match="header"):
        gadget.read_header(tmp_path / "html")


def test_mdpl2_high_word_layout(tmp_path):
    # MDPL2 keeps the upper word of the dark-matter total in npart_total[2]
    pos, vel, ids = particles()
    total = 3840 ** 3
    path = gadget.write_file(tmp_path / "snap", pos, vel, ids, box_size=1000.0, mass=0.151, total=total,
                             high_word="next_slot", extra=(b"\0" * 8, b"\1" * 768))
    head = gadget.read_header(path, high_word="next_slot")
    assert head["total"][1] == total and head["total"][2] == 0 and head["npart_total"][2] == 13
    assert gadget.read_header(path)["total"][1] != total          # the standard reading gets it wrong
    assert [n for _, n in gadget.records(path)][-2:] == [8, 768]
    np.testing.assert_array_equal(gadget.read_file(path)["pos"], pos)
    assert gadget.header_from_bytes(path.read_bytes()[:300], "next_slot")["total"] == head["total"]
    with pytest.raises(ValueError, match="high_word"):
        gadget.read_header(path, high_word="other")
