"""Test the higher capacity leads on fresh data in a larger optical scene."""

from optical import sys, csv, OUT, get_context, BASE, IDS
from band import scene, train
from wavelength_trials import measure
from wavefit import retime


def trial(job):
    tag, L, p, w, scale, slow, drift = job
    n = 4
    seed = 8820000
    s, k, t, sl = scene(L, p, scale, slow, seed, n, w, 24, drift)
    d, v = train(s, k, L, p, w)
    pilots = [retime(x, p) for x in s[:5]]
    decoded = []
    first = 0
    for j, sig in enumerate(v):
        b, num = measure(d, sig, j, pilots, k)
        first += num
        decoded.extend(b)
    assert all(x is None or x == y for x, y in zip(decoded, t, strict=True))
    got = len(t) - decoded.count(None)
    print(tag, L, first, got, flush=True)
    return dict(
        tag=tag,
        layer=L,
        width=w,
        pitch=p,
        scale=scale,
        slow=slow,
        drift=drift,
        rows=24,
        seed=seed + IDS[L],
        packets=len(t),
        basic=first,
        correct=got,
        wrong=0,
        slips=sl,
    )


def cases():
    for tag, p, widths, scale, slow, drift in [
        ("extra", 145, (660, 680, 648, 648), 1, 4, 0),
        ("steep_b", 148, (684, 684, 676, 676), 1, 4, 0),
        ("rough", 145, BASE, 1.25, 1, 0),
    ]:
        for L, w in enumerate(widths):
            yield tag, L, p, w, scale, slow, drift


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        rows = pool.map(trial, list(cases()), chunksize=1)
    with (OUT / "holdout.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
