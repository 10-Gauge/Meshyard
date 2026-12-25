import threading

import numpy as np
import pytest
from scipy import ndimage

from scsandbox import parallel, printprep


@pytest.fixture(params=[1, 4])
def cores(request, monkeypatch):
    """Everything has to come out the same on one core and on several."""
    monkeypatch.setattr(parallel, "cores", lambda: request.param)
    return request.param


def _grids():
    rng = np.random.default_rng(5)
    blobs = ndimage.gaussian_filter(rng.random((61, 38, 45)), 1.5) > 0.5
    blobs[:4] |= rng.random((4, 38, 45)) > 0.4      # right up to the edge, and ragged
    return [blobs, np.zeros((5, 6, 7), bool), np.ones((20, 6, 7), bool), rng.random((1, 9, 8)) > 0.3,
            rng.random((17, 1, 1)) > 0.5]


def test_jobs_come_back_in_their_order_and_a_mistake_is_not_swallowed(cores):
    assert list(parallel.in_order(lambda x: x * x, range(50))) == [x * x for x in range(50)]
    assert list(parallel.in_order(str, [])) == []
    assert list(parallel.in_order(str, [7])) == ["7"]
    with pytest.raises(ZeroDivisionError):
        list(parallel.in_order(lambda x: 1 // (x - 20), range(50)))


def test_only_a_few_jobs_are_worked_on_ahead():
    made, lock = [], threading.Lock()

    def jobs():
        for i in range(100):
            with lock:
                made.append(i)
            yield i
    some = parallel.in_order(lambda x: x, jobs(), ahead=3)
    assert next(some) == 0
    assert len(made) < 8
    some.close()


def test_work_inside_of_work_does_not_get_stuck():
    def inner(x):
        return sum(parallel.in_order(lambda y: x * y, range(30)))
    assert list(parallel.in_order(inner, range(60))) == [435 * x for x in range(60)]


def test_every_row_is_worked_on_once(cores):
    count = np.zeros(1234, int)

    def work(s):
        count[s] += 1
    parallel.by_rows(work, len(count), 100)
    assert (count == 1).all()
    parallel.by_rows(work, 0, 100)


def test_growing_and_shrinking_match_scipy(cores):
    cross, box = ndimage.generate_binary_structure(3, 1), np.ones((3, 3, 3), bool)
    for v in _grids():
        before = v.copy()
        for times in (1, 3):
            assert (parallel.dilate(v, times) == ndimage.binary_dilation(v, cross, iterations=times)).all()
            assert (parallel.erode(v, times) == ndimage.binary_erosion(v, cross, iterations=times)).all()
        assert (parallel.dilate_box(v) == ndimage.binary_dilation(v, box)).all()
        for r in (1, 2, 3, 4):
            assert (parallel.open_ball(v, r) == ndimage.binary_opening(v, printprep._ball(r))).all()
        assert (v == before).all()


def test_holes_and_sizes_match_scipy(cores):
    for v in _grids():
        assert (parallel.fill_holes(v) == ndimage.binary_fill_holes(v)).all()
        labels, n = ndimage.label(v)
        some = np.random.default_rng(6).random(v.shape) > 0.5
        assert parallel.sizes(labels, n).tolist() == list(ndimage.sum(v, labels, range(1, n + 1)))
        assert parallel.sizes(labels, n, some).tolist() == list(ndimage.sum(some, labels, range(1, n + 1)))
        keep = np.arange(n + 1) % 2 == 1
        assert (parallel.having(labels, keep) == keep[labels]).all()


def test_filters_match_scipy(cores):
    rng = np.random.default_rng(7)
    field = rng.random((40, 23, 31)).astype(np.float32)
    want = ndimage.gaussian_filter(field, 1.0, truncate=3.0)
    assert (parallel.blur(field, 1.0, 3.0) == want).all()
    a = rng.integers(0, 50, (90, 47)).astype(np.int32)
    for r in (1, 3, 11):
        y, x = np.ogrid[-r:r + 1, -r:r + 1]
        disk = x * x + y * y <= r * r
        for pick, kind in ((np.maximum, ndimage.maximum_filter), (np.minimum, ndimage.minimum_filter)):
            assert (parallel.disk_filter(pick, a, r, 40) == kind(a, footprint=disk, mode="constant", cval=40)).all()


def test_unique_matches_numpy(cores):
    rng = np.random.default_rng(8)
    for keys in (rng.integers(0, 90_000, 300_000) * 5_000_000_007, np.zeros(250_000, np.int64),
                 np.sort(rng.integers(-50, 50, 250_000)), np.array([3, 1, 3])):
        want = np.unique(keys, return_index=True, return_inverse=True)
        for got, wanted in ((parallel.unique(keys), want[::2]), (parallel.unique(keys, index=True), want)):
            assert len(got) == len(wanted)
            assert all(np.array_equal(x, y) for x, y in zip(got, wanted))


def test_nothing_within_reach_is_missed():
    rng = np.random.default_rng(9)
    points, spots = rng.uniform(0, 10, (3000, 3)), rng.uniform(2, 5, (40, 3))
    d = np.linalg.norm(points[:, None] - spots, axis=2).min(axis=1)
    near = parallel.close_by(points, spots, 0.5)
    assert near[d <= 0.5].all()
    assert not near[d > 0.5 * 2 * 3 ** 0.5].any()
