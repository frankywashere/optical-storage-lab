"""Can the faintest symbol be read even if no point is half changed?"""

from coatings import MODELS, OUT, powers, best, precalc, heat, profile, ch, trial, save
import numpy as np
from reader import DS
import sys
from multiprocessing import get_context


def data(task):
    m, d, stage = task
    j = m["layer"]
    path = OUT / "cache" / f"mdl_{m['id']}_{d:.8f}_8.npy"
    keep = path.exists()
    if not keep:
        precalc((d, m, 8))
    try:
        tab = np.load(path, mmap_mode="r")
        coef = -m["field"] / ch.coefficient(j, 0.0).real
        low, meta, top, maxmeta = powers(m, d, "nominal", 185)
        x = np.arange(-360.0, 360.1, 0.5)
        h, w = heat(m, x, 0.0, d, 0.01)
        from coatings import thresholds

        crit = thresholds(m, d)(0.0)
        if stage == "compare":
            tests = [(r, 155, 410, 24) for r in (1.0, 0.95, 0.90)]
        elif stage == "focus":
            tests = [
                (r, p, b, 12)
                for r in (1.0, 0.97, 0.95, 0.92, 0.90, 0.88)
                for p, b in ((150, 425), (145, 425))
            ]
        else:
            raise ValueError(stage)
        rows = []
        for ratio, pitch, size, n in tests:
            meta1 = profile(x, h, w, crit * low * ratio)
            meta1["power_ratio"] = meta["power_ratio"] * ratio
            seed = {"compare": 90000000, "focus": 130000000}[stage] + m["id"] * 100000
            job = (
                d,
                "nominal",
                185,
                2,
                1.0,
                pitch,
                size,
                j,
                "nominal",
                n,
                seed,
                12,
                8,
                4,
            )
            result = trial(job, (tab, coef, low * ratio, meta1, top, maxmeta))
            rows.append(
                dict(
                    model=m["id"],
                    first_scale=ratio,
                    first_peak=meta1["peak"],
                    first_halo=meta1["halo10_nm"],
                    **result,
                )
            )
        return rows
    finally:
        if not keep:
            path.unlink()


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage in ("compare", "focus"):
        cases = [best(i) for i in range(4)] + [
            m for m in MODELS if m["id"] in (53, 112, 140)
        ]
    else:
        raise ValueError(stage)
    durations = [0.5, 1.0, 2.0, DS[-1]] if stage == "compare" else [2.0]
    with get_context("spawn").Pool(4 if stage != "verify" else 6) as pool:
        data_rows = []
        for r in pool.imap(data, [(m, d, stage) for d in durations for m in cases]):
            data_rows += r
            save("faint_" + stage + ".csv", data_rows)
    for d, scale, pitch in sorted(
        set((r["d_ns"], r["first_scale"], r["pitch_nm"]) for r in data_rows)
    ):
        tmp = [
            r
            for r in data_rows
            if (r["d_ns"], r["first_scale"], r["pitch_nm"]) == (d, scale, pitch)
        ]
        print(
            round(d, 3),
            scale,
            pitch,
            sum(r["exact"] for r in tmp),
            sum(r["files"] for r in tmp),
            sum(r["clips"] for r in tmp),
            max(r["ber"] for r in tmp),
            [r["model"] for r in tmp if r["files"] != r["exact"]],
        )
