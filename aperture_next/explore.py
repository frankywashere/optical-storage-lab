"""Optical grid scan with locally corrected timing and a larger linear filter."""

from optical import f, sys, get_context, store, BASE, OUT, screen, csv
from wavefit import load, estimate
from wavecompare import wide, features64


def trials():
    for p, speed, jitter in [
        (140, 1, 1),
        (145, 1, 1.25),
        (140, 4, 1),
        (136, 4, 1),
        (132, 4, 1),
        (124, 4, 1),
        (150, 1, 1.25),
        (150, 4, 1.25),
    ]:
        for l in range(4):
            name = f"grid{p}_{speed}_{jitter}".replace(".", "p")
            yield name, (l, p, jitter, speed, 7250000, 3, BASE[l])


def examine(job):
    store(job)
    tag, (L, p, scale, slow, seed, n, w) = job
    s, k, t = load(tag, L)
    scores = []
    for fn in (features64, wide):
        f.features = fn
        scores.append(estimate(s, k, p, w, t, 384, fn))
    print(tag, L, *[round(x, 4) for x in scores], flush=True)
    return dict(
        tag=tag,
        layer=L,
        pitch=p,
        scale=scale,
        slow=slow,
        regular=scores[0],
        wide=scores[1],
    )


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        rows = pool.map(examine, [*trials(), *screen()], chunksize=1)
    with (OUT / "grid.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
