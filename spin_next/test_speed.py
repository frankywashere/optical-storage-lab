"""Matched sensor and packet tests on the saved five-flash write."""

from pathlib import Path
import sys, csv
from scipy import fft

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "region_next"), str(ROOT / "synth_next"), str(ROOT)]
from region_next.audit import expected, position
from sensor import Sensor, np
from area_rx import fit, g, P, get_context, inspect_strip
from kernel_next.predict import refine


def trial(args):
    L, speed, power, reads, band, tag = args
    n = reads or (10, 6, 12, 10)[L]
    sensor = Sensor("full", 5, L)
    sensor.scale *= power / speed
    base = sensor.base
    target = HERE / "scratch" / f"L{L}_{speed}_{band}"
    target.mkdir(exist_ok=True)
    d = sensor.plan.d
    x = fft.rfftfreq(6384, d.pitch / (4 * d.read_speed)) * 1000 / d.bandwidth
    response = np.sqrt((1 + x**4) / (1 + (x * speed / band) ** 4))
    if speed != band:
        sensor.base = target

    def read(k):
        f = f"view{k}.npy"
        if speed != band and not (target / f).exists():
            a = np.load(base / f)
            np.save(target / f, fft.irfft(fft.rfft(a) * response))
        if tag.startswith("locked"):
            # Perfect tracking and sample timing. Preserve shot and electronic noise.
            a = np.load(sensor.base / f).copy()
            rng = np.random.default_rng([sensor.seed, k + 5, 129])
            v = rng.poisson(np.maximum(0, a) * sensor.scale * (n // 2)) / (
                sensor.scale * (n // 2)
            )
            v += rng.normal(0, 0.001 / np.sqrt(n // 2), v.shape)
            v[:, 1::2] = np.roll(v[:, 1::2], -2, axis=-1)
            return v.astype("f4")
        y = sensor.read(k, n)
        sensor.drop(k)
        if speed == power == band == 1 and reads == 0:
            p = ROOT / "region_next/recording" / f"v{L}_{k}_{n}.npy"
            if p.exists():
                assert np.array_equal(np.load(p), y)
        return y

    retime = (lambda v, p: v) if tag.startswith("locked") else g.retime
    pilots = [read(i) for i in range(-5, 0)]
    if tag.startswith("locked"):
        from area_rx import scan

        scan.select(14)
        d = g.fit(L, (688, 676, 688, 688)[L], pilots, sensor.labels, (10, 40, 28), 1e-4)
        pred = g.adjust.correction(d, pilots, sensor.labels, radius=4.2)
        params = refine(
            (d, [d.rx.frame.keep.ravel() & (d.rx.row == r) for r in range(2)], pred)
        )
    else:
        params = refine(fit(L, pilots, sensor.labels))
    truth = expected(L, 18)[1]
    rows = []
    for k in (0, 35, 71, 107, 143, 179):
        v = retime(read(k), P)
        for side in (0, 1):
            j = k * 2 + side
            got, h, it = inspect_strip(
                *params, j, np.roll(v, 12, axis=1) if side else v, [None] * 9, 18
            )
            for i, u in enumerate(got):
                a, b = position(j, i, 18)
                assert (
                    u is None
                    or u == (L * 1000000 + j * 9 + i).to_bytes(4, "big") + truth[a][b]
                )
            rows.append(
                dict(
                    test=tag,
                    layer=L,
                    strip=j,
                    speed=speed,
                    power=power,
                    band=band,
                    reads=n,
                    correct=9 - got.count(None),
                    mask="".join("0" if u is None else "1" for u in got),
                    slips=sensor.slips,
                )
            )
    print(tag, L, sum(r["correct"] for r in rows), sensor.slips, flush=True)
    return rows


cases = [
    ("base", 1, 1, 0, 1),
    ("double", 2, 1, 0, 1),
    ("four", 4, 1, 0, 1),
    ("day", 4, 1, 6, 1),
    ("light", 4, 4, 0, 1),
    ("daylight", 4, 4, 6, 1),
    ("equal", 2, 1, 20, 1),
    ("boost", 4, 7, 6, 1),
    ("wide", 4, 7, 6, 4),
]
if __name__ == "__main__":
    extra = len(sys.argv) > 1
    if extra:
        cases = [
            ("mild", 1.1, 1, 0, 1),
            ("quarter", 1.25, 1, 0, 1),
            ("half", 1.5, 1, 0, 1),
            ("locked1", 1, 1, 0, 1),
            ("locked2", 2, 1, 0, 1),
            ("lockedDay", 4, 1, 6, 1),
            ("doubleLight", 2, 2, 0, 1),
        ]
    with (
        get_context("spawn").Pool(2 if extra else 4) as pool,
        (HERE / ("extra.csv" if extra else "strips.csv")).open("w") as fp,
    ):
        w = None
        for tag, s, p, n, b in cases:
            for rows in pool.map(trial, [(L, s, p, n, b, tag) for L in range(4)]):
                if not w:
                    w = csv.DictWriter(fp, fieldnames=rows[0])
                    w.writeheader()
                w.writerows(rows)
            fp.flush()
