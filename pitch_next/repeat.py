"""Keep the training strips at 64 passes, revisit only missing packets."""

from pitch_sweep import (
    HERE,
    WIDTH,
    Case,
    HARD,
    NOISE,
    scan,
    paired,
    np,
    f,
    slots,
    make,
    csv,
    get_context,
)
from rescan import capture, combine, missing
from region_replay import receiver, read_strip
import time


def session(c):
    plan, frame, bank = scan.setup(c)
    _, tx = make(c.seed, c.width)
    signals = []
    known = []
    for step in range(5):
        rng = np.random.default_rng([c.seed, step])
        x, _ = f.fill(frame, None, rng)
        sig, clips, slips = scan.expose(c, plan, frame, x, bank, rng)
        assert clips == 0 and slips == 0
        signals.append(sig)
        known.append(x)
    dec = receiver(plan.j, signals, known)
    reports = []
    for j in range(c.strips):
        seen = []
        out = [None] * 9
        row = dict(
            pitch=c.pitch, layer=plan.j, mid=c.mid, width=c.width, strip=j, seed=c.seed
        )
        obs = capture(c, plan, frame, bank, tx, j)
        for rep in range(1, 5):
            if None in out:
                seen.append(next(obs))
                sig = np.mean(seen, axis=0)
                b = read_strip(dec, j, sig)
                combine(out, b)
            row[f"miss{rep * 64}"] = missing(out)
        for lane, p in enumerate(out):
            g, k = slots(j, lane)
            assert p is None or tx[g][k] == p
        reports.append(dict(**row, total_passes=64 * len(seen)))
    return dict(rows=reports)


def run(job):
    noise, pitch, mid, width, n, seed = job
    c = Case(mid, pitch, width, seed + mid, n, 25, 64, marker=14, rule="0.70")
    scan.test = session
    f.NOMINAL = NOISE[noise]
    start = time.monotonic()
    rows = [
        dict(noise=noise, **row) for row in paired.experiment((c, 25, "moving"))["rows"]
    ]
    print(
        noise,
        pitch,
        mid,
        [
            9 * n - sum(len(r[key].strip("-")) for r in rows)
            for key in ["miss64", "miss128", "miss192", "miss256"]
        ],
        round(time.monotonic() - start, 1),
        flush=True,
    )
    return rows


def trials():
    for policy, pitch in [
        ("usual", 153),
        ("usual", 152),
        ("usual", 154),
        ("usual", 150),
        ("combined", 155),
    ]:
        for mid, w in zip(HARD["nominal"], WIDTH, strict=True):
            yield policy, pitch, mid, w, 3, 4780000


def save(filename, jobs):
    with get_context("spawn").Pool(2) as pool:
        rows = sum(pool.map(run, list(jobs), 1), [])
    with (HERE / filename).open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    save("repeat.csv", trials())
