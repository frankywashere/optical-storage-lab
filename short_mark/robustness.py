"""Uniform four-level layouts on previously tested and unused material hypotheses."""

from alternatives import jobs as early
import coatings
from coatings import MODELS, OUT, precalc, check, best
from reader import save
from multiprocessing import get_context
import sys


def materials(stage):
    if stage == "full":
        for m in MODELS:
            yield m["id"], m
    elif stage == "tune":
        for i, r in early():
            yield i, r
        for j in range(4):
            yield 6, best(j)
    else:
        used = {r["id"] for i, r in materials("tune")}
        for j in range(4):
            group = sorted(
                [m for m in MODELS if m["layer"] == j and m["id"] not in used],
                key=lambda m: m["score"],
            )
            for i, idx in enumerate(
                [0, 1, len(group) // 3, 2 * len(group) // 3, len(group) - 1]
            ):
                yield i, group[idx]


def test(arg):
    stage, i, m = arg
    j = m["layer"]
    coatings.best = lambda layer: m if layer == j else best(layer)
    path = OUT / "cache" / f"mdl_{m['id']}_2.00000000_8.npy"
    keep = path.exists()
    if not keep:
        precalc((2.0, m, 8))
    try:
        rows = []
        cases = {
            "full": [
                ("nominal", 155, 410),
                ("nominal", 150, 425),
                ("stress", 165, 380),
            ],
            "tune": [
                ("nominal", 150, 425),
                ("nominal", 155, 410),
                ("stress", 155, 395),
                ("stress", 165, 380),
            ],
            "check": [("nominal", 150, 425), ("stress", 165, 380)],
        }[stage]
        for case, pitch, size in cases:
            seed = 41100000 if stage == "tune" else 44100000
            n = 10 if stage == "tune" else 32
            if stage == "full":
                seed, n = 55100000, 12
            r = check(
                (
                    2.0,
                    case,
                    185,
                    2,
                    1.0,
                    pitch,
                    size,
                    j,
                    case,
                    n,
                    seed + i * 100000,
                    12,
                    8,
                    4,
                )
            )
            rows.append(dict(set_id=i, **r))
        return rows
    finally:
        if not keep:
            path.unlink()


if __name__ == "__main__":
    stage = sys.argv[1]
    (OUT / "cache").mkdir(exist_ok=True)
    with get_context("spawn").Pool(6 if stage == "full" else 5) as pool:
        results = []
        for group in pool.imap(
            test, [(stage, i, m) for i, m in materials(stage)], chunksize=1
        ):
            results.append(group)
            if stage == "full" and len(results) % 10 == 0:
                save("full_progress.csv", sum(results, []))
                print("coatings", len(results), flush=True)
    rows = sum(results, [])
    save("uniform_" + stage + ".csv", rows)
    if stage == "full":
        (OUT / "full_progress.csv").unlink(missing_ok=True)
    for pitch in sorted({r["gb"] for r in rows}):
        matches = [r for r in rows if r["gb"] == pitch]
        print(
            pitch,
            sum(r["exact"] for r in matches),
            sum(r["files"] for r in matches),
            [r["model"] for r in matches if r["exact"] < r["files"]],
        )
