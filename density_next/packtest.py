"""Search the timing-aware, calibrated channel for alternatives to the two original formats."""

import sys, csv, time
from pathlib import Path
import numpy as np
from dataclasses import replace
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
sys.path.insert(0, str(HERE.parent / "paired_next"))
import framed as f
import trial
from run import DEV

MARKERS = {20: "00011100011001111000", 14: "00011110011000", 12: "001110001100"}


def select(m):
    f.MARK = trial.MARK = np.array([int(x) * 7 for x in MARKERS[m]])
    assert len(f.MARK) == m


def fmt(mid, profile, pitch, size, fine):
    return replace(f.layout(mid, profile, fine), pitch=pitch, size=size)


def test(job):
    mid, profile, pitch, size, span, m, n, seed, fine, radial = job
    select(m)
    trial.layout = lambda i, p, r: fmt(i, p, pitch, size, r)
    rows = trial.evaluate(
        mid,
        profile,
        "soft",
        n,
        seed,
        span=span,
        fine=fine,
        controls=False,
        radial=radial,
        side=bool(radial),
    )
    for r in rows:
        r["marker"] = m
        del r["powers"]
    return rows


def jobs(name):
    if name == "screen":
        # Reference, spacing alone, marker length alone, carry several packets per interval,
        # and mixed setups. Same seeds for same sized frames within each scenario.
        for mid in DEV:
            for pitch, size, span, m in [
                (165, 600, 1, 20),
                (160, 600, 1, 20),
                (155, 600, 1, 20),
                (150, 600, 1, 20),
                (165, 600, 1, 14),
                (165, 600, 1, 12),
                (160, 600, 1, 14),
                (165, 600, 3, 20),
                (160, 600, 3, 20),
                (165, 620, 3, 20),
                (165, 600, 3, 14),
            ]:
                yield mid, "buffered", pitch, size, span, m, 2, 1020000 + mid, False, 0
            for pitch, size, span, m in [
                (210, 460, 3, 20),
                (205, 460, 3, 20),
                (200, 460, 3, 20),
                (190, 460, 3, 20),
                (180, 460, 3, 20),
                (200, 490, 3, 20),
                (200, 510, 3, 20),
                (205, 490, 3, 14),
                (195, 490, 3, 20),
            ]:
                yield mid, "stress", pitch, size, span, m, 2, 1030000 + mid, False, 0
    elif name == "edge":
        for mid in [275, 269, 264, 256]:
            for pitch, size in [
                (200, 460),
                (190, 460),
                (180, 460),
                (170, 460),
                (190, 490),
                (200, 510),
                (200, 490),
            ]:
                yield mid, "stress", pitch, size, 3, 20, 3, 1050000 + mid, False, 0
        for mid in [140, 141, 152, 255]:
            for pitch, size in [
                (165, 600),
                (160, 600),
                (165, 620),
                (165, 640),
                (170, 640),
            ]:
                yield mid, "buffered", pitch, size, 3, 20, 3, 1040000 + mid, False, 0
    elif name in ("shift", "fine"):
        for mid in DEV:
            for profile, pitch, size in [
                ("buffered", 165, 600),
                ("stress", 180, 460),
                ("stress", 190, 460),
            ]:
                for off in (-25.0, 25.0) if name == "shift" else (0.0,):
                    yield (
                        mid,
                        profile,
                        pitch,
                        size,
                        3,
                        20,
                        3 if off else 6,
                        (1100000 if off else 1200000)
                        + mid
                        + 1000 * (profile == "stress"),
                        not off,
                        off,
                    )
    elif name == "panel":
        excluded = set(DEV + [275, 269, 264, 256, 140, 141, 152])
        for layer in range(4):
            cases = sorted(
                (
                    m
                    for m in f.MAP.values()
                    if m["layer"] == layer and m["id"] not in excluded
                ),
                key=lambda m: m["score"],
            )
            for i in np.linspace(0, len(cases) - 1, 6).round().astype(int):
                mid = cases[i]["id"]
                for profile, pitch, size in [
                    ("buffered", 165, 600),
                    ("stress", 180, 460),
                ]:
                    yield (
                        mid,
                        profile,
                        pitch,
                        size,
                        3,
                        20,
                        5,
                        1400000 + mid + 1000 * (profile == "stress"),
                        False,
                        0,
                    )
    else:
        raise ValueError(name)


def launch(name, func, items, workers):
    items = list(items)
    t = time.monotonic()
    with (
        get_context("spawn").Pool(workers) as pool,
        (OUT / (name + ".csv")).open("w") as stream,
    ):
        for i, rows in enumerate(pool.imap(func, items)):
            if not i:
                log = csv.DictWriter(stream, fieldnames=list(rows[0]))
                log.writeheader()
            log.writerows(rows)
            stream.flush()
            if i % 10 == 9 or i + 1 == len(items):
                print(i + 1, len(items), round(time.monotonic() - t, 2), flush=True)


if __name__ == "__main__":
    launch(sys.argv[1], test, jobs(sys.argv[1]), int(sys.argv[2]))
