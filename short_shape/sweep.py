"""Controlled short-pulse substitutions in 128 GB BDXL mixed-position encodings."""

import os, sys

for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import numpy as np
import csv, time, json, math, functools
import shape_channel as sc
from shape_atlas import STEP, D
import pulse_channel as pc
from shape_decoder import Weighted
from shape_parity import protection
import shape_verify as sv
import packet
from medium import PATH
from scipy.stats import norm

# No shape_results file is touched. Keep the original writer's scheduler and reader.
MASTER = []
sc.rows = lambda: np.array(MASTER)


@functools.lru_cache(None)
def profile(d, refine=1):
    phys = pc.Physics(dt=STEP / (2 * refine))
    pc.PULSES["fresh"] = ((0.0, d * STEP, 1.0),)
    x = np.arange(-180.0, 180.1, 0.5)
    h = pc.heat(x, 0.0, phys, [("fresh", d / 9, 0)])
    return x, h[h.max(axis=1) > 1 / 50], phys


def measure(d, pow, refine=1):
    x, h, phys = profile(d, refine)
    c = pc.changed(h, phys, pow)
    i = np.argmax(c)
    if c[i] < 0.5:
        return 0.0, 0.0, float(c[i])
    lo = np.interp(0.5, c[: i + 1], x[: i + 1])
    hi = np.interp(0.5, c[i:][::-1], x[i:][::-1])
    return float(hi - lo), float(hi + lo) / 2, float(c[i])


@functools.lru_cache(None)
def calibrate(d, length, refine=1):
    x, h, phys = profile(d, refine)
    lo, hi = 0.0, 40.0
    for k in range(30):
        p = (lo + hi) / 2
        test = measure(d, p, refine)
        if test[0] > length:
            hi = p
        else:
            lo = p
    assert length == 0 or abs(test[0] - length) < 0.001, (d, p, test, length)
    return p


@functools.lru_cache(None)
def make(spec):
    kind, d, target, mode = spec
    if isinstance(kind, int):
        ticks = kind
        levels, positions, spacing, maxlen = mode
        sym = [None] * (levels * positions)
        sels = [None] * len(sym)
        for l, power in enumerate(
            np.geomspace(calibrate(d, target), calibrate(d, maxlen), levels)
        ):
            nm, center, _ = measure(d, power)
            for j in range(positions):
                k = (l ^ (l >> 1)) + levels * (j ^ (j >> 1))
                off = (
                    round((j - (positions - 1) / 2) * spacing - center / D - d / 2)
                    + d / 2
                ) * D
                sym[k] = dict(
                    symbol=k,
                    short=l == 0,
                    start=round(8 * ticks + off / D - d / 2),
                    steps=d,
                    ns=d * STEP,
                    power=power,
                    offset=off,
                    length=nm,
                    left=off + center - nm / 2,
                    right=off + center + nm / 2,
                )
                i = len(MASTER)
                MASTER.append([i, d, 0, 0, power, 0, 0])
                sels[k] = (i, off)
        b = sc.Alphabet(ticks, tuple(sels))
        sc.schedule(b)
        return b, sym
    orig = list(
        csv.DictReader((OUT.parent / "shape_results" / f"symbols_{kind}.csv").open())
    )
    sym = []
    s0 = min(int(i["first_sixteenths"]) for i in orig)
    for k, v in enumerate(orig):
        steps = int(v["first_sixteenths"])
        power = float(v["first_level"])
        nm, center, _ = measure(steps, power)
        off = float(v["offset_nm"])
        short = steps == s0
        if d and (mode == "all" or short):
            length = target if short else nm
            steps = d
            power = calibrate(d, length)
            nm, c, _ = measure(d, power)
            off = (round((off + center - c) / D - steps / 2) + steps / 2) * D
            center = c
        sym.append(
            dict(
                symbol=k,
                short=short,
                start=int(round(48 + off / D - steps / 2)),
                steps=steps,
                ns=steps * STEP,
                power=power,
                offset=off,
                length=nm,
                left=off + center - nm / 2,
                right=off + center + nm / 2,
            )
        )
    sels = []
    for v in sym:
        i = len(MASTER)
        MASTER.append([i, v["steps"], 0, 0, v["power"], 0, 0])
        sels.append((i, v["offset"]))
    b = sc.Alphabet(6, tuple(sels))
    sc.schedule(b)
    return b, sym


def run(spec, n, checks, seed, res, extra=0, both=0, looks=1):
    t = time.time()
    b, sym = make(spec)
    shortmask = np.array([s["short"] for s in sym])
    shr = next(s for s in sym if s["short"])
    d = shr["steps"]
    with protection(checks):
        sv._CHECK = packet._CHECK
        rx = Weighted(
            b,
            res=res,
            memory=True,
            run=sc.Run(order=2, iterations=4, full_count=50000 * looks),
        )
        runs = []
        for label, m, noise in [
            ("nominal", n, pc.Noise()),
            ("power", extra, pc.Noise(0.02, 3)),
            ("position", extra, pc.Noise(0.01, 6)),
            ("both", both, pc.Noise(0.02, 6)),
        ]:
            if not m:
                continue
            cases = []
            for i in range(seed, seed + m):
                counts, source, enc = rx.write_read(i, noise, True)
                got, retries, bits = sv.recover(rx, counts)
                marked = shortmask[enc @ (1 << np.arange(b.bits))]
                wrong = bits != enc
                cases.append(
                    dict(
                        seed=i,
                        exact=source == got,
                        files=sum(a == y for a, y in zip(source, got)),
                        bit_errors=int(wrong.sum()),
                        short=int(marked.sum()),
                        short_wrong=int(np.sum(marked & wrong.any(axis=1))),
                        retries=retries,
                    )
                )
            ok = sum(q["exact"] for q in cases)
            short_err = sum(q["short_wrong"] for q in cases)
            short_total = sum(q["short"] for q in cases)
            gb = 4 * math.floor(PATH / 4 / b.pitch / 2104) * b.bits * pc.BYTES / 1e9
            r = dict(
                label=label,
                looks=looks,
                spec=spec,
                gb=gb,
                res=res,
                checks=checks,
                ok=ok,
                trials=m,
                bytes=m * pc.BYTES * b.bits,
                symbols=2040 * m,
                noise=noise.__dict__,
                raw_ber=sum(q["bit_errors"] for q in cases) / (b.bits * 2040 * m),
                short_wrong=short_err,
                short_total=short_total,
                short_length=shr["length"],
                short_duration=shr["ns"],
                short_peak=measure(d, shr["power"])[2],
                nominal_gap=b.pitch
                + min(s["left"] for s in sym)
                - max(s["right"] for s in sym),
                drop_prob=float(
                    norm.cdf((calibrate(d, 0) / shr["power"] - 1) / noise.dose)
                ),
                cases=cases,
                schedule=sym,
            )
            print(
                spec,
                label,
                round(gb, 2),
                f"{ok}/{m}",
                round(r["raw_ber"], 5),
                f"{short_err}/{short_total}",
                "drop",
                round(r["drop_prob"], 6),
                f"{time.time() - t:.2f}s",
                flush=True,
            )
            runs.append(r)
    return runs


def save(filename, cases):
    rows = []
    for q in cases:
        rows.extend(run(*q))
        (OUT / (filename + ".json")).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "screen":
        save(
            which,
            [
                ((kind, d, target, mode), 3, c, 925002, 28)
                for kind, c in [("push", 48), ("tight", 32)]
                for d, target, mode in [
                    (0, 0, "base"),
                    (2, 20, "short"),
                    (4, 35, "short"),
                    (6, 50, "short"),
                    (2, 20, "all"),
                    (4, 35, "all"),
                    (6, 50, "all"),
                ]
            ],
        )
    if which == "confirm":
        save(
            which,
            [
                (("push", d, 54, mode), 32, 48, 2489100, 32, 5)
                for d, mode in [(9, "short"), (2, "short")]
            ],
        )
    if which == "regular":
        save(
            which,
            [
                ((t, 9, 54, (l, s, p, h)), 3, 32, 925600, 28)
                for t, l, s, p, h in [
                    (4, 4, 4, 6, 142),
                    (4, 4, 4, 7, 132),
                    (4, 4, 4, 5, 149),
                    (5, 8, 4, 6, 183),
                    (5, 8, 4, 7, 167),
                    (5, 8, 4, 5, 186),
                    (5, 4, 8, 4, 150),
                    (6, 8, 8, 5, 191),
                    (6, 8, 8, 5, 180),
                    (3, 2, 4, 5, 98),
                    (3, 4, 2, 7, 113),
                    (3, 4, 2, 8, 122),
                    (4, 8, 4, 5, 155),
                    (4, 4, 8, 3, 133),
                ]
            ],
        )
    if which == "margin":
        save(
            which,
            [
                ((6, 9, 77, (8, 4, 7, 226)), 3, 48, 925601, 28, 2),
                ((6, 9, 77, (8, 4, 8, 206)), 3, 48, 925601, 28, 2),
                ((6, 9, 77, (4, 8, 6, 176)), 3, 48, 925601, 28, 2),
                ((6, 9, 77, (4, 4, 10, 195)), 3, 32, 925601, 28, 2),
                ((5, 9, 77, (4, 4, 7, 167)), 3, 32, 925601, 28, 2),
                ((5, 9, 54, (4, 4, 7, 167)), 3, 32, 925601, 28, 2),
                ((5, 9, 54, (8, 4, 6, 182)), 3, 64, 925601, 28, 2),
                ((6, 9, 54, (8, 4, 7, 221)), 3, 32, 925601, 28, 2),
                ((6, 9, 54, (8, 8, 5, 200)), 3, 48, 925601, 28, 2),
            ],
        )
    if which == "freq":
        save(
            which,
            [(("push", d, 54, "all"), 6, 32, 925633, 32) for d in (2, 6, 9)]
            + [(("push", d, 54, "all"), 6, 40, 925633, 32) for d in (2, 6, 9)],
        )
    if which == "robust":
        save(which, [((6, 9, 77, (4, 4, 10, 195)), 16, 32, 2589400, 32, 6, 16)])
    if which == "fast":
        save(which, [(("push", 6, 54, "all"), 32, 40, 2589300, 32, 5)])
    if which == "bright":
        save(which, [(("push", 9, 54, "all"), 32, 32, 2589450, 32, 5, 0, 4)])
    if which == "limit":
        save(which, [(("push", 6, 54, "all"), 32, 32, 2589300, 32)])
