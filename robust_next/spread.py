"""Spread packets over the full strip or stagger their ownership across rows."""

from combined import WIDTHS, sys
from optical import scan, np
from functools import lru_cache

Original = scan.Weave


@lru_cache(None)
def perm(mode):
    # Maps the original lane, row and column to a physical sample. Markers are unchanged.
    frame = Original(3)
    old = np.stack(
        [np.arange(np.prod(frame.shape)).reshape(frame.shape)[q] for q in frame.slices]
    )
    if mode == "all":
        z = np.random.default_rng(91234).permutation(old.ravel()).reshape(old.shape)
    elif mode == "cycle":
        lane, row, col = np.indices(old.shape)
        z = old[(lane + 3 * row + col) % 9, row, col]
    elif mode == "bands":
        lane, row, col = np.indices(old.shape)
        z = old[(lane + 3 * ((row // 2) % 3)) % 9, row, col]
    elif mode == "standard":
        z = old
    else:
        raise ValueError(mode)
    assert np.array_equal(np.sort(z.ravel()), np.flatnonzero(frame.keep))
    return [np.unravel_index(t, frame.shape) for t in z]


class Spread(Original):
    mode = "standard"

    @property
    def slices(self):
        return perm(self.mode)


def test(job):
    from combined import trial

    scan.select(14)
    Spread.mode = job[0]
    scan.Weave = Spread
    try:
        return trial(job)
    finally:
        scan.Weave = Original


if __name__ == "__main__":
    from combined import save, get_context

    jobs = [
        (mode, L, w, 148, 1.25, 32, 0, 8820000, 4)
        for mode in ["all", "cycle", "bands"]
        for L, w in enumerate(WIDTHS)
    ]
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        save(sum(pool.map(test, jobs, chunksize=1), []), "spread")
