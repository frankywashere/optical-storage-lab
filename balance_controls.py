"""Replay identical optical signals through different decision rules."""

import json
import multiprocessing as mp
from dataclasses import replace
from collections import Counter
import numpy as np
import balance_codec as codec
from balance_study import jobs, OUT, calibrate, expose, change, estimate, adjust, design


def compare(job):
    m, pitch, seed, n, cases, formats, budget, noise, fine, speed = job
    d = replace(
        adjust(design(180, m["layer"]), 64, fine),
        pitch=pitch,
        noise=noise,
        speed=speed,
        read_speed=speed,
    )
    p, rx = calibrate(d, m, seed)
    rows = []
    for mode in formats:
        for case in cases:
            counts = Counter()
            for i in range(n):
                f = np.random.default_rng([seed, 214, i]).bytes(budget)
                states = codec.write(f, mode, budget)
                z = estimate(
                    d, rx, expose(d, m, p, states, seed + 2 + i, change(case, i))
                )
                # Apply both estimators, regardless of what the writer used.
                q = codec.centers(z, "balanced")
                k = codec.centers(z, "plain")
                for name, values in [("fixed", z), ("quantile", q), ("cluster", k)]:
                    ans = codec.restore(values, mode, budget)
                    counts[name] += int(ans == f)
                    counts["wrong"] += int(ans is not None and ans != f)
                counts["no_correction"] += int(
                    codec.restore(q, mode, budget, False) == f
                )
            rows.append(
                dict(
                    mode=mode,
                    model=m["id"],
                    pitch=pitch,
                    seed=seed,
                    case=case,
                    noise=noise,
                    n=n,
                    **counts,
                )
            )
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    tasks = [
        j for name in ["holdout", "power", "outlier"] for j in jobs(name) if j[1] == 160
    ]
    with mp.get_context("spawn").Pool(5) as pool:
        results = [row for batch in pool.imap(compare, tasks) for row in batch]
    (OUT / "controls.json").write_text(json.dumps(results, indent=2) + "\n")
    for mode in ["balanced", "plain"]:
        for name in ["holdout", "power", "outlier"]:
            seeds = {j[2] for j in jobs(name)}
            rows = [r for r in results if r["mode"] == mode and r["seed"] in seeds]
            print(
                mode,
                name,
                {
                    k: sum(r[k] for r in rows)
                    for k in [
                        "n",
                        "no_correction",
                        "fixed",
                        "quantile",
                        "cluster",
                        "wrong",
                    ]
                },
            )
