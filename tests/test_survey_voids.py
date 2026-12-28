import numpy as np
import pytest
from scipy import ndimage

from deepvoid import voids as V
from deepvoid.labels import IGNORE
from deepvoid.sources.vast import read_table, read_v2, read_voidfinder
from deepvoid.survey_voids import VoidGrid, coarsen, field_profile, fill_narrow_gaps, galaxy_profile, paint_spheres, split_voids, survey_catalog, survey_edge


def _ball(shape, center, r):
    g = np.indices(shape)
    return sum((a - c) ** 2 for a, c in zip(g, center)) <= r * r


def test_coarsen():
    c = np.full((4, 5, 2), IGNORE, np.uint8)
    c[:2, :2] = 0                                   # void
    c[2:, :2] = 0
    c[2:, 0] = 1                                    # half void, half wall: structure
    c[:2, 2, :] = 0                                 # half observed, all void: observed and void
    c[2, 2, 0] = 0                                  # one voxel in eight: not observed
    g = coarsen(c, first=(-4, 0, 6), cell=0.5)
    assert g.void.shape == (2, 3, 1) and g.step == 1.0
    np.testing.assert_allclose(g.origin, [-1.75, 0.25, 3.25])
    assert g.observed[:, :, 0].tolist() == [[True, True, False], [True, False, False]]
    assert g.void[:, :, 0].tolist() == [[True, True, False], [False, False, False]]


def test_narrow_gaps_are_filled_and_wide_ones_are_not():
    shape = (60, 40, 30)
    observed = np.zeros(shape, bool)
    observed[5:55, 5:35, 5:25] = True
    observed[20] = False                            # one voxel wide
    observed[35:47] = False                         # twelve voxels wide
    void = observed.copy()
    void[:20] = False                               # structure on one side of the narrow gap
    g = fill_narrow_gaps(VoidGrid(void, observed, np.zeros(3), 1.0), width=4.0)
    assert g.observed[20, 6:34, 6:24].all()
    assert not g.observed[35:47].any() and not g.observed[:5].any() and not g.observed[:, :5].any()
    assert (g.observed | ~observed).all()
    np.testing.assert_array_equal(g.void[observed], void[observed])
    assert fill_narrow_gaps(g, 0) is g


def test_a_gap_cuts_a_void_and_filling_joins_it():
    shape = (50, 40, 36)
    void = _ball(shape, (25, 20, 18), 12)
    observed = np.zeros(shape, bool)
    observed[1:-1, 1:-1, 1:-1] = True
    observed[25] = False
    grid = VoidGrid(void & observed, observed, np.array([-10.0, 5.0, 2.0]), 0.8)
    cut, _ = split_voids(grid, 1.0, 1.0)
    whole_grid = fill_narrow_gaps(grid, 3.0)
    whole, distance = split_voids(whole_grid, 1.0, 1.0)
    assert cut.max() == 2 and whole.max() == 1
    assert distance.max() == pytest.approx(12 * 0.8, abs=1.0)
    c = survey_catalog(whole, whole_grid)
    np.testing.assert_allclose(c["center"][0], np.array([25, 20, 18]) * 0.8 + grid.origin, atol=0.05)
    assert c["r_eff"][0] == pytest.approx(12 * 0.8, rel=0.03) and not c["edge"][0]
    assert survey_catalog(cut, grid)["edge"].all()


def test_voids_do_not_wrap_around_the_grid():
    void = np.zeros((40, 20, 20), bool)
    void[:8] = void[-8:] = True
    grid = VoidGrid(void, np.ones_like(void), np.zeros(3), 1.0)
    labels, _ = split_voids(grid, 1.0, 1.0)
    assert labels.max() == 2 and survey_catalog(labels, grid)["edge"].all()


def test_catalog_files_and_spheres(tmp_path):
    (tmp_path / "m.txt").write_text("#x y z radius flag edge s ra dec Reff\n"
                                    "10 0 0 5 7 0 10 0 0 6.5\n-20 4 0 4 3 1 20 170 0 4.0\n")
    (tmp_path / "h.txt").write_text("x y z radius flag\n10 0 0 5 7\n13 0 0 4 7\n-20 4 0 4 3\n")
    v = read_voidfinder(tmp_path / "m.txt", tmp_path / "h.txt")
    assert v["r_eff"].tolist() == [6.5, 4.0] and v["edge"].tolist() == [0, 1] and v["sphere_void"].tolist() == [0, 0, 1]
    grid = VoidGrid(np.zeros((60, 30, 20), bool), np.ones((60, 30, 20), bool), np.array([-30.0, -15.0, -10.0]), 1.0)
    ids = paint_spheres(v["sphere_center"], v["sphere_radius"], v["sphere_void"] + 1, grid)
    p = np.array([[10, 0, 0], [16.9, 0, 0], [-20, 4, 3.9], [0, 0, 0], [500, 0, 0]])
    assert grid.at(ids, p).tolist() == [1, 1, 2, 0, 0]
    assert (ids == 2).sum() == pytest.approx(4 / 3 * np.pi * 4 ** 3, rel=0.1)
    (tmp_path / "z.txt").write_text("x y z redshift ra dec radius area edge\n1 2 3 0.1 0 0 20 100 5\n1 2 3 0.1 0 0 12 100 50\n")
    z = read_v2(tmp_path / "z.txt")
    assert z["r_eff"].tolist() == [20, 12] and z["edge"].tolist() == [0, 1]
    (tmp_path / "bad.txt").write_text("1 2 3\n4 5 6\n")
    with pytest.raises(ValueError):
        read_table(tmp_path / "bad.txt")


def _survey(seed, shape=(70, 44, 38)):
    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.normal(size=shape), 3)
    g = np.indices(shape)
    r = np.sqrt(g[0] ** 2 + (g[1] - 22) ** 2 + (g[2] - 19) ** 2)
    observed = (r > 12) & (r < 66)
    observed[rng.random(shape) < 0.002] = False                    # specks
    observed[:, 10] = False                                        # and a line across the survey
    observed[31:33] = False
    return VoidGrid((field < np.quantile(field, 0.7)) & observed, observed, np.zeros(3), 0.5)


@pytest.mark.parametrize("seed", [0, 1])
def test_slabs_give_the_same_voids_as_the_whole_array(seed):
    grid = _survey(seed)
    void = np.pad(grid.void & grid.observed, 1)
    distance = (ndimage.distance_transform_edt(void) * grid.step).astype(np.float32)
    basins = V.ascent_basins(distance, void)[0]
    whole = V.cut_tree(basins, V.merge_tree(basins, distance), 0.4, distance=distance, min_radius=0.8)[1:-1, 1:-1, 1:-1]
    assert whole.max() > 5
    for slab in (7, 64, 1000):
        labels, d = split_voids(grid, 0.4, 0.8, slab=slab)
        np.testing.assert_allclose(d, distance[1:-1, 1:-1, 1:-1], rtol=1e-6)
        np.testing.assert_array_equal(labels, whole)


def test_a_void_wider_than_the_first_margin():
    void = np.ones((150, 90, 90), bool)                            # radius 45 voxels, more than the 32 a slab starts with
    grid = VoidGrid(void, void, np.zeros(3), 1.0)
    _, d = split_voids(grid, 1.0, 1.0, slab=10)
    np.testing.assert_allclose(d, ndimage.distance_transform_edt(np.pad(void, 1))[1:-1, 1:-1, 1:-1], rtol=1e-6)


def test_slabs_fill_the_same_gaps():
    grid = _survey(2)
    one, many = fill_narrow_gaps(grid, 2.0, slab=1000), fill_narrow_gaps(grid, 2.0, slab=9)
    assert one.observed.sum() > grid.observed.sum()
    np.testing.assert_array_equal(one.observed, many.observed)
    # the class comes from an observed voxel at the smallest distance; between equally near ones either will do
    assert (one.void != many.void).sum() <= 0.05 * (one.observed & ~grid.observed).sum()


def test_galaxy_profile_recovers_the_density_next_to_a_survey_edge():
    rng = np.random.default_rng(0)
    centers = np.array([[30.0, 30, 30], [30, 80, 80], [95, 40, 75], [70, 75, 25]])     # the third is near the edge at x = 100
    radii = np.array([8.0, 12.0, 10.0, 9.0])
    pos = rng.uniform(0, 110, (400_000, 3))
    inside = np.zeros(len(pos), bool)
    for c, r in zip(centers, radii):
        inside |= np.linalg.norm(pos - c, axis=1) < r
    pos = pos[~inside | (rng.random(len(pos)) < 0.2)]                                  # voids at 0.2 of the mean

    def expected(p):                                                                   # half complete for z < 50
        return np.where((p[:, 0] < 100) & np.all((p >= 0) & (p < 110), axis=1), np.where(p[:, 2] < 50, 0.5, 1.0), 0.0)

    pos = pos[rng.random(len(pos)) < expected(pos)]
    edges = np.array([0, 0.5, 1, 1.3])
    mean, error = galaxy_profile(centers, radii, pos, expected, 400_000 / 110 ** 3, edges, n_points=4000)
    np.testing.assert_allclose(mean, [0.2, 0.2, 1.0], atol=0.06)
    assert (error < 0.1).all()


def test_distance_to_the_survey_edge():
    mask = np.ones((30, 40, 50), bool)
    mask[20:23] = False                                                # a gap inside
    grid = VoidGrid(mask, mask, np.array([10.0, 0.0, 0.0]), 0.5)
    pos = np.array([[10 + 0.5 * 12, 10.0, 12.0], [10 + 0.5 * 4, 10.0, 12.0], [10 + 0.5 * 12, 1.0, 12.0]])
    np.testing.assert_allclose(survey_edge(mask, grid).query(pos)[0], [8 * 0.5, 5 * 0.5, 3 * 0.5])


def test_field_profile_leaves_out_what_does_not_count():
    centers, radii = np.array([[30.0, 30, 30], [2.0, 30, 30]]), np.array([10.0, 8.0])

    def field(p):                                                      # 0.3 inside the void, 1 outside, and a wrong value at x < 0
        d = np.linalg.norm(p[:, None] - centers, axis=-1) / radii
        return np.where(p[:, 0] < 0, 99.0, np.where(d.min(axis=1) < 1, 0.3, 1.0))

    mean, error = field_profile(centers[:1], radii[:1], field, lambda p: p[:, 0] >= 0, [0, 0.5, 1, 1.5], n_points=500)
    np.testing.assert_allclose(mean, [0.3, 0.3, 1.0])
    mean, _ = field_profile(centers[1:], radii[1:], field, lambda p: p[:, 0] >= 0, [0, 0.5, 1, 1.5], n_points=500)
    np.testing.assert_allclose(mean, [0.3, 0.3, 1.0])
