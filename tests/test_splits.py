import numpy as np
from princeton_noise import splits as S


def test_random_splits_partition_the_data():
    for train, test, _ in S.random_splits(100, 5, seed=1):
        assert len(test) == 20 and len(train) == 80
        assert not set(train) & set(test)


def test_random_kfold_covers_every_site_once_per_repeat():
    seen = np.concatenate([te for _, te, g in S.random_kfold(50, 5, 1) if g[0] == 0])
    assert sorted(seen) == list(range(50))


def test_leave_one_region_out_holds_out_whole_regions():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 1000, (120, 2))
    labels = S.kmeans_regions(xy, 6, 0)
    tests = []
    for train, test, r in S.leave_one_region_out(xy, labels):
        assert set(labels[test]) == {r} and r not in set(labels[train])
        tests.append(test)
    assert sorted(np.concatenate(tests)) == list(range(120))


def test_buffer_removes_nearby_training_sites():
    xy = np.c_[np.arange(0, 1000, 10.0), np.zeros(100)]
    labels = (xy[:, 0] >= 500).astype(int)
    train, test, _ = next(S.leave_one_region_out(xy, labels, buffer=100))
    d = np.abs(xy[train][:, None, 0] - xy[test][None, :, 0]).min(1)
    assert d.min() > 100


def test_grid_regions_group_by_cell():
    xy = np.array([[1, 1], [2, 2], [900, 900]], float)
    lab = S.grid_regions(xy, 500, np.random.default_rng(0))
    assert lab.dtype.kind in "iu"
    assert lab[0] != lab[2] and lab[1] != lab[2]   # far-apart sites never share a cell
