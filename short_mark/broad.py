"""Reduce the lowest two power settings when the whole mark is very broad."""

from coatings import MODELS, heat, profile, ch, trial, save, thresholds, powers
from reader import library_plane, NW, WD, NP
from multiprocessing import get_context
import numpy as np
import sys
from drive_write import OPC
from formation import REF


def thermal_table(m, stage):
    j = m["layer"]
    dx = 5 if stage == "repeat" else 8
    r = 300 // dx * dx
    d = 2.0
    pc = float(thresholds(m, d)(0.0))
    broad = m["reaction"] >= 8.0
    scale = 0.75 if broad else 1.0
    x, y = np.meshgrid(np.arange(-r, r + 0.01, dx), np.arange(0, r + 0.01, dx))
    table = np.empty((2 * NW + 1, NP, *x.shape), dtype="f4")
    for i in range(-NW, NW + 1):
        h, w = heat(m, x, y, d + i * WD, 0.0125 if stage == "repeat" else 0.025)
        table[i + NW] = library_plane(h, w, pc * scale).reshape(NP, *x.shape)
    assert (
        table[:, :, :, -1].max() == 0
        and table[:, :, :, 0].max() == 0
        and table[:, :, -1, :].max() == 0
    )
    coef = -m["field"] / ch.coefficient(j, 0.0).real
    return d, dx, pc, broad, scale, table, coef


def selected(m, d, broad):
    if broad:
        return 0.69, 1.12
    a, _, b, _ = powers(m, d, "nominal", 185)
    return a, b


def run(job):
    stage, m = job
    j = m["layer"]
    d, dx, pc, broad, scale, table, coef = thermal_table(m, stage)
    xs = np.arange(-360.0, 360.1, 0.5)
    h, w = heat(m, xs, 0.0, d, 0.01)

    def info(p):
        meta = profile(xs, h, w, pc * p)
        meta["power_ratio"] *= REF / (m["gain"] * OPC[j])
        return meta

    if stage == "test":
        cases = [
            (p1, p3, 150, 425, 10)
            for p1 in (0.69, 0.75, 0.82, 0.90)
            for p3 in (1.12, 1.25, 1.365)
        ]
    else:
        a, b = selected(m, d, broad)
        cases = [(a, b, p, 425, 24) for p in (150, 145, 140)]
        if stage == "repeat":
            cases = [(a, b, p, 425, 120) for p in (150, 145, 140)]
    rows = []
    for p1, p3, pitch, size, n in cases:
        first, last = info(p1), info(p3)
        first_m = info((p1 + p3) / 2)
        seed = (220000000 if stage == "test" else 260000000) + m["id"] * 100000
        conditions = [("nominal", n, 4)]
        if stage == "repeat":
            seed = 310000000 + m["id"] * 100000
            conditions += [("stress", 24, 4), ("nominal", 24, 1)]
        for condition, count, looks in conditions:
            args = (
                d,
                "nominal",
                last["length_nm"],
                2,
                1.0,
                pitch,
                size,
                j,
                condition,
                count,
                seed,
                16 if stage == "repeat" else 12,
                dx,
                looks,
            )
            out = trial(args, (table, coef, p1 / scale, first, p3 / scale, last))
            rows.append(
                dict(
                    model=m["id"],
                    p1=p1,
                    p3=p3,
                    first_peak=first["peak"],
                    halo=first["halo10_nm"],
                    middle_nm=first_m["length_nm"],
                    **out,
                )
            )
    return rows


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "test":
        ids = (53, 112, 133, 140, 150, 155)
        group = [m for m in MODELS if m["id"] in ids]
    elif stage == "confirm":
        group = MODELS
    elif stage == "repeat":
        group = [
            m
            for m in MODELS
            if m["id"] in (53, 60, 112, 133, 140, 150, 169, 185, 255, 270)
        ]
    else:
        raise ValueError(stage)
    with get_context("spawn").Pool(3 if stage == "repeat" else 6) as pool:
        rows = []
        for block in pool.imap(run, [(stage, m) for m in group]):
            rows.extend(block)
            if len(rows) % 30 == 0:
                save("broad_" + stage + ".csv", rows)
    save("broad_" + stage + ".csv", rows)
    key = lambda r: (
        r["p1"] if stage == "test" else r["test"],
        r["p3"] if stage == "test" else r["looks"],
        r["pitch_nm"],
    )
    for a, b, p in sorted(set(map(key, rows))):
        t = [x for x in rows if key(x) == (a, b, p)]
        print(
            a,
            b,
            p,
            sum(r["exact"] for r in t),
            sum(r["files"] for r in t),
            sum(r["clips"] for r in t),
            round(max(r["ber"] for r in t), 4),
            [r["model"] for r in t if r["exact"] != r["files"]],
        )
