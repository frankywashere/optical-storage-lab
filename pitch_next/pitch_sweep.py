"""Tighten the along-track spacing while holding the 400 GB format fixed."""

from pathlib import Path
from multiprocessing import get_context
import sys, csv, time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "capacity_next"))
from pooling import scan, f, np, paired, Both, Case, HARD, slots, make

WIDTH = (632, 636, 616, 616)
BASE = (0.01, 0.01, 3.0)
EXTRA = (0.0125, 0.0125, 3.75)
NOISE = {
    "usual": BASE,
    "combined": EXTRA,
}


def sample(c):
    plan, frame, bank = scan.setup(c)
    _, tx = make(c.seed, c.width)
    pilot = []
    labels = []
    rows = []
    for j in range(-5, c.strips):
        rng = np.random.default_rng([c.seed, j + 5])
        x, _ = f.fill(frame, None, rng)
        target = []
        if j >= 0:
            for lane, sl in enumerate(frame.slices):
                g, k = slots(j, lane)
                p = (plan.j * 1000000 + 9 * j + lane).to_bytes(4, "big") + tx[g][k]
                x[sl], _ = f.encoded(p, 3)
                target.append(p)
        sig, cl, slips = scan.expose(c, plan, frame, x, bank, rng)
        if j < 0:
            assert cl == 0 and slips == 0
            pilot.append(sig)
            labels.append(x)
            continue
        if j == 0:
            Both.layer = plan.j
            Both.estimates.clear()
            decoder = Both(pilot, labels, c.width + 4)
        assert decoder.strip == j
        initial, first, last, _ = decoder.read(sig)
        actual = np.stack([f.labels(3)[1][x[s]].ravel() for s in frame.slices])
        misses = "".join(str(i) for i, p in enumerate(last) if p is None) or "-"
        bad = sum(
            p != q and p is not None
            for seq in (first, last)
            for p, q in zip(seq, target, strict=True)
        )
        assert not bad
        rows.append(
            dict(
                strip=j,
                pitch=c.pitch,
                mid=c.mid,
                layer=plan.j,
                width=c.width,
                seed=c.seed,
                power=f.NOMINAL[0],
                duration_ns=f.NOMINAL[1],
                placement_nm=f.NOMINAL[2],
                displacement_nm=np.random.default_rng([c.seed, j + 5, 1173]).uniform(
                    -10, 10
                ),
                contrast=c.rule,
                passes=c.looks,
                marker=c.marker,
                packets=9,
                raw_errors=np.count_nonzero(actual != (initial < 0)),
                bits=actual.size,
                first=sum(p == q for p, q in zip(first, target, strict=True)),
                recovered=sum(p == q for p, q in zip(last, target, strict=True)),
                missing=misses,
                wrong=bad,
                slips=slips,
                clips=cl,
            )
        )
    return dict(rows=rows)


def run(job):
    noise, pitch, mid, width, n, seed = job
    c = Case(mid, pitch, width, seed + mid, n, 25, 64, marker=14, rule="0.70")
    scan.test = sample
    f.NOMINAL = NOISE[noise]
    start = time.monotonic()
    r = paired.experiment((c, 25, "moving"))
    rows = [
        dict(noise=noise, **row, offset_nm=r["offset_nm"], drift=r["drift_nm"])
        for row in r["rows"]
    ]
    print(
        noise,
        pitch,
        mid,
        sum(x["recovered"] for x in rows),
        "/",
        9 * n,
        round(time.monotonic() - start, 1),
        flush=True,
    )
    return rows


def trials():
    for policy, pitch in [
        ("usual", 150),
        ("usual", 155),
        ("combined", 155),
        ("combined", 150),
        ("usual", 124),
        ("usual", 140),
    ]:
        for mid, w in zip(HARD["nominal"], WIDTH, strict=True):
            yield policy, pitch, mid, w, 3, 4780000


if __name__ == "__main__":
    with get_context("spawn").Pool(2) as pool:
        rows = sum(pool.map(run, list(trials()), 1), [])
    with (HERE / "sweep.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
