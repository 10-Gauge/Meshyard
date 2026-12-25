"""Uses all processor cores for the big arrays of a print export, and has quicker ways to do
some of what scipy does. Nothing in here changes a result: every function returns exactly
what the plain one would."""
from __future__ import annotations

import math
import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# One core stays free, so that the computer can still be used. More threads than MOST hardly
# help, for they all wait for the same memory, and each needs some room of its own.
MOST = 12
# Points handled at a time by each thread: few enough to stay in the processor's cache.
STEP = 100_000
# Starting threads takes longer than looking up fewer points than this.
FEW = 4000
# What this module's own threads are called.
NAME = "export"

_pool: ThreadPoolExecutor | None = None


def cores() -> int:
    return max(1, min((os.cpu_count() or 2) - 1, MOST))


def _threads() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(cores(), thread_name_prefix=NAME)
    return _pool


def workers(points) -> int:
    """How many threads a k-d tree should use to look up these points."""
    return 1 if len(points) < FEW else -1


def in_order(work, jobs, ahead: int | None = None):
    """Yield work(job) for each job, in their order, with a few always worked on ahead."""
    jobs = iter(jobs)
    waiting = deque()
    first = next(jobs, None)
    if first is None:
        return
    second = next(jobs, None)
    # nothing to share out, or work that is shared out already: waiting for more threads
    # from inside one could take forever
    if second is None or cores() == 1 or threading.current_thread().name.startswith(NAME):
        yield work(first)
        if second is not None:
            yield work(second)
            yield from map(work, jobs)
        return
    pool = _threads()
    try:
        waiting.extend((pool.submit(work, first), pool.submit(work, second)))
        for job in jobs:
            while len(waiting) >= (ahead or cores() + 1):
                yield waiting.popleft().result()
            waiting.append(pool.submit(work, job))
        while waiting:
            yield waiting.popleft().result()
    finally:
        for w in waiting:
            w.cancel()


def slices(count: int, step: int = STEP) -> list[slice]:
    return [slice(a, min(a + step, count)) for a in range(0, count, step)]


def by_rows(work, count: int, step: int = STEP) -> None:
    """work(slice) for all of count rows. It has to put its results in place itself."""
    for _ in in_order(work, slices(count, step)):
        pass


def _slabs(shape, thick: int = 16) -> list[slice]:
    return slices(shape[0], thick)


# --- cells ------------------------------------------------------------------------------

def dilate(v: np.ndarray, times: int = 1) -> np.ndarray:
    """ndimage.binary_dilation of a 3D grid with its six neighbors, `times` over."""
    for _ in range(times):
        out = np.empty_like(v)

        def work(s):
            a, b = s.start, s.stop
            o, w = out[s], v[s]
            o[...] = w
            o[:, 1:] |= w[:, :-1]
            o[:, :-1] |= w[:, 1:]
            o[:, :, 1:] |= w[:, :, :-1]
            o[:, :, :-1] |= w[:, :, 1:]
            low = max(a, 1)
            out[low:b] |= v[low - 1:b - 1]
            high = min(b, len(v) - 1)
            out[a:high] |= v[a + 1:high + 1]
        by_rows(work, len(v), 16)
        v = out
    return v


def dilate_box(v: np.ndarray) -> np.ndarray:
    """ndimage.binary_dilation of a 3D grid with all 26 cells around each."""
    for axis in range(3):
        out = v.copy()

        def work(s):
            part = s if axis else (slice(None), s)
            o, w = np.moveaxis(out[part], axis, 0), np.moveaxis(v[part], axis, 0)
            o[1:] |= w[:-1]
            o[:-1] |= w[1:]
        by_rows(work, v.shape[0 if axis else 1], 16)
        v = out
    return v


def disk_filter(pick, a: np.ndarray, radius: int, outside) -> np.ndarray:
    """The largest (pick: np.maximum) or smallest (np.minimum) value of a 2D array within
    radius cells of each one. The cells around the array hold `outside`. The same as ndimage's
    maximum_filter and minimum_filter with a disk, in a fraction of the time."""
    r = int(radius)
    wide = np.pad(a, r, constant_values=outside)
    line, out = wide.copy(), a.copy()       # line: over the cells up to h along the row
    reach = {x: math.isqrt(r * r - x * x) for x in range(-r, r + 1)}
    for h in range(r + 1):
        if h:
            pick(line[:, h:], wide[:, :-h], out=line[:, h:])
            pick(line[:, :-h], wide[:, h:], out=line[:, :-h])
        for x, far in reach.items():
            if far == h:
                pick(out, line[r + x:r + x + len(a), r:r + a.shape[1]], out=out)
    return out


def erode(v: np.ndarray, times: int = 1) -> np.ndarray:
    """ndimage.binary_erosion of a 3D grid with its six neighbors, `times` over. What lies
    outside the grid counts as empty."""
    for _ in range(times):
        out = np.empty_like(v)

        def work(s):
            a, b = s.start, s.stop
            o, w = out[s], v[s]
            o[...] = w
            o[:, 1:] &= w[:, :-1]
            o[:, :-1] &= w[:, 1:]
            o[:, :, 1:] &= w[:, :, :-1]
            o[:, :, :-1] &= w[:, :, 1:]
            o[:, 0] = o[:, -1] = o[:, :, 0] = o[:, :, -1] = False
            low = max(a, 1)
            out[low:b] &= v[low - 1:b - 1]
            high = min(b, len(v) - 1)
            out[a:high] &= v[a + 1:high + 1]
        by_rows(work, len(v), 16)
        out[0] = out[-1] = False
        v = out
    return v


def _grow_ball(v: np.ndarray, r: int, outside: bool) -> np.ndarray:
    """v grown by printprep._ball(r). outside: what the cells around the grid hold."""
    most = r * r + 0.5
    reach = {(x, y): int(math.sqrt(most - x * x - y * y)) for x in range(-r, r + 1) for y in range(-r, r + 1)
             if x * x + y * y <= most}
    out = np.empty_like(v)

    def work(s):
        a, b = max(s.start - r, 0), min(s.stop + r, len(v))
        part = np.pad(v[a:b], ((a - (s.start - r), s.stop + r - b), (r, r), (r, r)), constant_values=outside)
        o = np.zeros((s.stop - s.start, part.shape[1] - 2 * r, part.shape[2]), bool)
        line = part.copy()      # each cell and those up to h along the last axis from it
        for h in range(r + 1):
            if h:
                line[:, :, h:] |= part[:, :, :-h]
                line[:, :, :-h] |= part[:, :, h:]
            for (x, y), far in reach.items():
                if far == h:
                    o |= line[r + x:r + x + len(o), r + y:r + y + o.shape[1]]
        out[s] = o[:, :, r:-r]
    by_rows(work, len(v), 16)
    return out


def open_ball(v: np.ndarray, r: int) -> np.ndarray:
    """ndimage.binary_opening of a 3D grid with printprep._ball(r)."""
    return _grow_ball(~_grow_ball(~v, r, True), r, False)


def fill_holes(v: np.ndarray) -> np.ndarray:
    """ndimage.binary_fill_holes of a 3D grid."""
    from scipy import ndimage
    labels, n = ndimage.label(~v)
    hole = np.ones(n + 1, bool)     # 0, the solid itself, stays too
    for axis in range(3):
        for end in (0, -1):
            hole[np.unique(labels.take(end, axis=axis))] = False
    hole[0] = True
    return having(labels, hole)


def blur(field: np.ndarray, sigma: float, truncate: float) -> np.ndarray:
    """ndimage.gaussian_filter of a 3D field, in place."""
    from scipy import ndimage
    for axis in range(3):
        split = 1 if axis == 0 else 0

        def work(s):
            part = field[:, s] if split else field[s]
            ndimage.gaussian_filter1d(part, sigma, axis, output=part, truncate=truncate)
        by_rows(work, field.shape[split], 16)
    return field


def sizes(labels: np.ndarray, count: int, where: np.ndarray | None = None) -> np.ndarray:
    """How many cells each of the labels 1 to count has, or how many of those in `where`."""
    def work(s):
        some = labels[s]
        return np.bincount(some[some > 0] if where is None else some[where[s]], minlength=count + 1)
    return sum(in_order(work, _slabs(labels.shape)), np.zeros(count + 1, np.int64))[1:]


def having(labels: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Which cells have one of the labels that keep (a bool for each label from 0) says yes to."""
    out = np.empty(labels.shape, bool)

    def work(s):
        out[s] = keep[labels[s]]
    by_rows(work, len(labels), 16)
    return out


# --- lists ------------------------------------------------------------------------------

def unique(keys: np.ndarray, index: bool = False):
    """np.unique(keys, return_inverse=True) for a list of whole numbers; with index,
    return_index=True as well."""
    n = cores()
    if len(keys) < 200_000 or n == 1:
        return np.unique(keys, return_index=index, return_inverse=True)
    sample = np.sort(keys[::max(1, len(keys) // 4096)])
    cuts = np.unique(sample[np.linspace(0, len(sample) - 1, 2 * n + 1).astype(int)[1:-1]])
    ends = [None, *cuts.tolist(), None]
    inverse = np.empty(len(keys), np.int64)

    def work(job):
        low, high = job
        mine = np.ones(len(keys), bool) if low is None else keys >= low
        if high is not None:
            mine &= keys < high
        mine = np.flatnonzero(mine)
        return mine, np.unique(keys[mine], return_index=index, return_inverse=True)
    values, first, start = [], [], 0
    for mine, (some, *at, back) in in_order(work, zip(ends[:-1], ends[1:])):
        inverse[mine] = back + start
        start += len(some)
        values.append(some)
        if index:
            first.append(mine[at[0]])
    values = np.concatenate(values)
    return (values, np.concatenate(first), inverse) if index else (values, inverse)


def close_by(points: np.ndarray, spots: np.ndarray, reach: float) -> np.ndarray:
    """Which points are within about `reach` of a spot: never misses one, may have some more."""
    low = points.min(axis=0) - 2 * reach
    size = np.ceil((points.max(axis=0) - low) / reach).astype(np.int64) + 2
    cells = np.unique(((spots - low) // reach).astype(np.int64), axis=0)
    around = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), axis=-1).reshape(-1, 3)
    step = np.array([1, size[0], size[0] * size[1]])
    return np.isin(((points - low) // reach).astype(np.int64) @ step, ((cells[:, None] + around).reshape(-1, 3)) @ step)
