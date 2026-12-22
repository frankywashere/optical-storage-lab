"""Cache registered nested averages at each read speed. Score confidence only in screening."""

from burst import SETTINGS, observations, scan, g, get_context, np, sys, SCR, W, P
from core import save
import os
from spatial import score


def take(tag, L, slow, ks, n):
    scan.select(14)
    frame = scan.Weave(3)
    folder = SCR / tag
    seed = SETTINGS[tag][3] + g.IDS[L]
    for i in range(n + 5):
        short = any(k < 8 for k in ks)
        which = "short" if short else "avg"
        path = folder / f"{which}{L}_{i}_{slow}.npz"
        counts = (4, 6, 8, 16, 64) if short else (8, 16, 32, 48, 64)
        if not path.exists():
            z, sl, dig = observations(folder, L, i, slow, seed, counts, frame)
            tmp = path.with_suffix(f".{os.getpid()}.npz")
            np.savez(
                tmp,
                **{f"a{k}": view for k, view in z.items()},
                slips=np.array(list(sl.values())),
                mask=dig,
            )
            tmp.replace(path)
        with np.load(path) as src:
            yield [src[f"a{k}"] for k in ks], src["slips"], str(src["mask"])


def cache(task):
    tag, L, slow = task
    rows = []
    for i, (_, sl, m) in enumerate(take(tag, L, slow, [], SETTINGS[tag][4])):
        rows.append(dict(layer=L, step=i, slow=slow, slips=int(sl[-1]), mask=m))
    print(tag, L, slow, "slips", sum(x["slips"] for x in rows), flush=True)
    return rows


def pilot(tag, L):
    return np.stack([np.load(SCR / tag / f"pilot{L}_{i}.npy") for i in range(5)])


def expected(tag, L):
    w = W[L]
    data = (SCR / tag / f"file{L}.bin").read_bytes()
    return g.slow_outer.encode(
        [data[i : i + w] for i in range(0, len(data), w)], 3, total=180, width=w
    )


def assess(task):
    tag, L, slow, looks = task
    n = 3
    items = list(take(tag, L, slow, [looks], n))
    s = [g.retime(v[0], P) for v, sl, d in items]
    k = pilot(tag, L)
    d = g.fit(L, W[L], s[:5], k, (8, 34, 24), 1e-4)
    t = expected(tag, L)
    scores = []
    for j, im in enumerate(s[5:]):
        h = g.smart.infer(d, im)
        _, ll = d.initial(g.translate(im, h))
        truth = [
            (L * 1000000 + i).to_bytes(4, "big") + t[i] for i in range(j * 9, j * 9 + 9)
        ]
        scores.append(score(ll, d, truth))
    print(task, np.round(scores, 4), flush=True)
    return dict(
        tag=tag,
        layer=L,
        slow=slow,
        looks=looks,
        mean=np.mean(scores),
        low=min(scores),
        high=max(scores),
    )


if __name__ == "__main__":
    _, op, tag, n = sys.argv
    if op == "cal":
        tasks = [
            (tag, L, slow, k)
            for slow, k in [(1, 64), (1, 32), (2, 64), (4, 32), (4, 64), (1, 8)]
            for L in [0, 2]
        ]
        with get_context("spawn").Pool(int(n)) as pool:
            save(pool.map(assess, tasks, chunksize=1), tag + "_screen")
    if op == "cache":
        jobs = [(tag, L, slow) for slow in SETTINGS[tag][5] for L in range(4)]
        with get_context("spawn").Pool(int(n)) as pool:
            save(sum(pool.map(cache, jobs, chunksize=1), []), tag + "_scans")
