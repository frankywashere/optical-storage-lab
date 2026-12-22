"""Evaluate an independent format for each coating including a simpler L3."""

import sys
from coatings import check, save, precalc, best
from multiprocessing import get_context

# Each entry is (power table, top length, bits, pitch, payload). 120 files
# and 5 pilots fit a chargeable group per layer at their respective pitches.
A = ("nominal", 210, 3, 145, 660)
B = ("nominal", 210, 3, 150, 645)
C = ("stress", 210, 3, 160, 505)
D = ("stress", 185, 2, 145, 420)
E = ("nominal", 185, 2, 150, 425)
F = ("stress", 185, 2, 165, 380)
G = ("stress", 210, 3, 160, 470)
H = ("nominal", 185, 2, 150, 400)
I = ("stress", 185, 2, 155, 395)
J = ("nominal", 210, 3, 145, 645)


def tasks(name):
    if name in ("validation", "finecheck", "stresscheck"):
        count = 120 if name != "finecheck" else 24
        s, dx = (12, 8) if name != "finecheck" else (20, 5)
        for formats in ((A, A, A, E), (C, C, C, I)):
            for j, (b, c, k, p, size) in enumerate(formats):
                if name == "stresscheck":
                    for t in (
                        ["power", "position", "timing", "stress"]
                        if b == "nominal"
                        else ["nominal"]
                    ):
                        yield (2.0, b, c, k, 1.0, p, size, j, t, 24, 19100000, s, dx, 4)
                else:
                    for u in (0, 1):
                        seed = (
                            14100000 if name == "validation" else 18100000
                        ) + u * 100000
                        yield (2.0, b, c, k, 1.0, p, size, j, b, count, seed, s, dx, 4)
    if name == "weak":
        for test in ["nominal", "stress"]:
            for base in ["nominal", "stress"]:
                for p in (140, 150, 160, 170, 180):
                    for width in (360, 400, 425):
                        yield (
                            2.0,
                            base,
                            185,
                            2,
                            1.0,
                            p,
                            width,
                            3,
                            test,
                            12,
                            9200000,
                            12,
                            8,
                            4,
                        )
    if name == "first":
        for t, j, choices in [
            ("nominal", 0, [A, B]),
            ("nominal", 1, [A, B]),
            ("nominal", 2, [A, B, J]),
            ("stress", 0, [C, D]),
            ("stress", 1, [C, D]),
            ("stress", 2, [C, D, G]),
        ]:
            for b, c, k, p, size in choices:
                yield (2.0, b, c, k, 1.0, p, size, j, t, 120, 9200000, 12, 8, 4)


if __name__ == "__main__":
    name = sys.argv[1]
    with get_context("spawn").Pool(4) as pool:
        if name == "fineprep":
            pool.map(precalc, [(2.0, best(j), 5) for j in range(4)])
        else:
            jobs = list(tasks(name))
            assert jobs
            rows = pool.map(check, jobs, chunksize=1)
            save(name + ".csv", rows)
            for r in rows:
                print(
                    r["layer"],
                    r["base"],
                    r["test"],
                    r["pitch_nm"],
                    r["payload"],
                    round(r["gb"] / 4, 2),
                    r["exact"],
                    r["clips"],
                )
