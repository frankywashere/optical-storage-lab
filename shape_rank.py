"""Rank thousands of thermally formed patches by their synthetic detector waveforms."""

from functools import lru_cache
import json
import numpy as np
from scipy.spatial.distance import cdist
from shape_atlas import OUT, T, D, G
from medium import multiply
from pupil_zones import pupil_transfer
from mixed_marks import intensity


@lru_cache(None)
def rows():
    return np.load(OUT / "atlas.npz")["rows"]


def signals():
    # Simulate a 16-sector reader every quarter tick, centred on each isolated
    # pulse envelope. The search interpolates from this grid. Validation uses
    # independent direct thermal and diffraction integration on the chosen marks.
    m = np.load(OUT / "atlas.npz")["masks"]
    x, y = (v.ravel() for v in G)
    times = np.arange(-32, 33) * T / 4
    xx = x[None, :] - times[:, None]
    f = pupil_transfer(xx, y, 7 * 8, 2) + pupil_transfer(xx, -y, 7 * 8, 2)
    f[:, y == 0] *= 0.5
    mat = f.transpose(1, 0, 2).reshape(x.size, -1).astype(np.complex64)
    c = 0.6 * np.exp(0.31j * np.pi) - 1
    traces = []
    for k in range(0, len(m), 512):
        block = m[k : k + 512]
        out = multiply(block.reshape(len(block), -1).astype(np.complex64), mat).reshape(
            len(block), len(times), -1
        )
        val = intensity(1 + c * out, 1 + c * out.conj(), 2)
        traces.append(val.astype(np.float32))
    result = np.concatenate(traces)
    np.save(OUT / "traces.npy", result)
    print("Waveforms", result.shape)


@lru_cache(None)
def traces():
    return np.load(OUT / "traces.npy", mmap_mode="r")


def placements(ticks, gap, kind):
    # The independent pulse generator chooses start and stop on the T/16 grid.
    # Reserve the entire gap at the 50% conversion contour. At least 9/16 T
    # of low power is required between any two pulse trains.
    a = rows()
    span = a[:, 1:4].sum(axis=1)
    guard = (ticks - gap) * T / 2
    lo = np.maximum(-guard - a[:, 8], (span + 9 - ticks * 16) * D / 2)
    hi = np.minimum(guard - a[:, 9], -(span + 9 - ticks * 16) * D / 2)
    allowed = (hi >= lo) & (a[:, 9] - a[:, 8] >= gap * T)
    if kind == "single":
        allowed &= a[:, 2] == 0
    if kind == "flat":
        allowed &= (a[:, 1] == 9) & (a[:, 2] == 0)
    if kind == "shaped":
        allowed &= a[:, 2] > 0
    # Test all distinct half-tick or shorter offsets (stride 2/16 T) plus both limits.
    low = np.ceil(lo / D + span / 2)
    high = np.floor(hi / D + span / 2)
    counts = np.where(
        allowed & (high >= low), np.maximum(0, np.ceil((high - low) / 2) + 1), 0
    ).astype(int)
    tags = np.repeat(np.arange(len(a)), counts)
    if not len(tags):
        raise ValueError("no allowed candidate")
    j = np.arange(len(tags)) - np.repeat(counts.cumsum() - counts, counts)
    offsets = (np.minimum(low[tags] + j * 2, high[tags]) - span[tags] / 2) * D
    assert np.all(offsets >= lo[tags] - 1e-8) and np.all(offsets <= hi[tags] + 1e-8)
    return tags, offsets


def interpolate(ids, shifts, ticks):
    times = (np.arange(ticks) - (ticks - 1) / 2) * 4 + 32
    z = times[None, :] - 4 * shifts[:, None] / T
    j = np.floor(z).astype(int)
    assert j.min() >= 0 and j.max() + 1 < traces().shape[1]
    d = (z - j).astype(np.float32)[:, :, None, None]
    return traces()[ids[:, None], j] * (1 - d) + traces()[ids[:, None], j + 1] * d


def features(ids, shifts, ticks, sector):
    out = []
    blank = intensity(np.ones((1, 32)), np.ones((1, 32)), 2)
    if sector == "sum":
        blank = np.ones((1, 1))
    for i in range(0, len(ids), 2000):
        v = interpolate(ids[i : i + 2000], shifts[i : i + 2000], ticks)
        if sector == "sum":
            v = v.sum(axis=(-1, -2), keepdims=True)
        obs = 2 * np.sqrt(50000) * (np.sqrt(v) - np.sqrt(blank))
        out.append(obs.reshape(len(v), -1).astype(np.float32))
    return np.vstack(out)


def embed(tags, offsets, ticks, sector):
    # Approximate noise metric only for selection. The final readback model
    # tests actual errors. PCA prevents over-weighting the strong area axis.
    obs = features(tags, offsets, ticks, sector)
    rng = np.random.default_rng(41208)
    idx = rng.choice(len(tags), size=min(3500, len(tags)), replace=False)
    X = obs[idx].astype(float)
    center = X.mean(0)
    X -= center
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    axes = vt[: min(12, np.count_nonzero(s > s[0] * 0.0001))].T
    z = multiply(
        obs.astype(np.float32) - center.astype(np.float32), axes.astype(np.float32)
    )
    q = tags[idx]
    off = offsets[idx]
    dx = (
        features(q, off + 3, ticks, sector) - features(q, off - 3, ticks, sector)
    ) * 0.5
    jitter = multiply(dx, axes)
    dose = 0.027 * multiply(obs[idx], axes)
    cov = np.eye(len(axes.T)) + (
        multiply(jitter.T, jitter) + multiply(dose.T, dose)
    ) / len(q)
    return multiply(z, np.linalg.inv(np.linalg.cholesky(cov)).T).astype(np.float64)


def farthest(z, count):
    # Farthest-point traversal in whitened optical signal space.
    if len(z) < count:
        raise ValueError("not enough candidates")
    mind = np.full(len(z), np.inf)
    pick = []
    k = np.argmax(np.sum((z - z.mean(0)) ** 2, axis=1))
    for _ in range(count):
        pick.append(k)
        mind = np.minimum(mind, cdist(z, z[k : k + 1], "sqeuclidean").ravel())
        k = np.argmax(mind)
    return np.array(pick)


def reorder(z, pick):
    # Recursively bisect the cloud. Improve nearest-neighbour bit labelling
    # by swapping IDs to reduce confusion-weighted Hamming distance.
    def bisect(ii):
        if len(ii) == 1:
            return list(ii)
        vec = z[ii] - z[ii].mean(0)
        axis = np.linalg.svd(vec, full_matrices=False)[2][0]
        jj = ii[np.argsort(np.einsum("ij,j->i", vec, axis))]
        return bisect(jj[: len(ii) // 2]) + bisect(jj[len(ii) // 2 :])[::-1]

    n = len(pick)
    d = cdist(z[pick], z[pick])
    d[d == 0] = np.inf
    w = np.exp(-3.5 * d / np.median(d.min(axis=1)))
    h = np.bitwise_count(np.arange(n)[:, None] ^ np.arange(n)).astype(float)
    order = np.array(bisect(np.arange(n)))
    for step in range(n * 3):
        ww = w[np.ix_(order, order)]
        c = multiply(ww, h)
        change = c + c.T - c.diagonal()[None, :] - c.diagonal()[:, None] + 2 * ww * h
        a, b = np.unravel_index(np.argmin(change), change.shape)
        if change[a, b] >= -1e-8:
            break
        order[a], order[b] = order[b], order[a]
    return pick[order]


def dictionary(ticks, gap, kind, sector, nbits):
    ids, off = placements(ticks, gap, kind)
    z = embed(ids, off, ticks, sector)
    raw = farthest(z, 2 ** max(nbits))
    a = rows()
    results = []
    for bits in nbits:
        s = reorder(z, raw[: 2**bits])
        dist = cdist(z[s], z[s])
        idx = ids[s]
        results.append(
            dict(
                ticks=ticks,
                gap=gap,
                kind=kind,
                sector=sector,
                bits=bits,
                eligible=int(np.unique(ids).size),
                placements=len(ids),
                selected=[[int(i), float(o)] for i, o in zip(idx, off[s])],
                min_distance=float(dist[np.triu_indices(len(s), 1)].min()),
                shaped=int((a[idx, 2] > 0).sum()),
                unique_recipes=int(np.unique(idx).size),
            )
        )
    return results


def all_books():
    res = []
    for gap, ticks in [(2, 5), (2, 6), (2, 7), (2, 8), (1, 4), (1, 5), (1, 6)]:
        for kind, sector in [("all", "split"), ("single", "split"), ("all", "sum")]:
            r = dictionary(ticks, gap, kind, sector, [4, 5, 6, 7])
            print(
                "pack",
                ticks,
                gap,
                kind,
                sector,
                r[0]["eligible"],
                r[0]["placements"],
                [round(x["min_distance"], 2) for x in r],
                flush=True,
            )
            res += r
    (OUT / "books.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    signals()
    all_books()
