"""Single-layer sensitivity study using the published RITEK-BR3-000 DI example.
Only the Castle records. Use 2x and 4x for fitting, reserve 6x as a check.
"""

import json
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import numpy as np
import calib_screen as c
from tl_screen import TAUS, REACTIONS

OUT = Path(__file__).resolve().parent / "sl_results"
# Gough Lui 2025 Mag-Lab & Daiso, BD-R 6x SL. DI 00e0,0150,01c0.
# Bytes 47-48,49,54,50,51,52,53,56,59,68,77,78. JIS X 6230 §15.8.3.5.
FIELDS = np.array(
    [
        [100, 110, 26, 109, 167, 11, 74, 228, 48, 80, 72, 176],
        [161, 116, 28, 103, 137, 7, 67, 220, 40, 64, 96, 192],
        [177, 108, 27, 111, 139, 7, 59, 228, 48, 72, 120, 176],
    ],
    int,
)
P = FIELDS[:, 0] / 20
MOD = FIELDS[:, 1] / 200
KAPPA = FIELDS[:, 2] / 20
V = (9.834, 19.668, 29.502)
T = 74.5
GOAL = np.r_[MOD[:2], KAPPA[:2]].reshape(1, -1)


def edges(j):
    cool, top, width, last, end = map(int, FIELDS[j, 7:])

    def signed(a):
        return a if a < 128 else a - 256

    start = 1 - (signed(top) >> 3) / 16
    cooling = 7 - (signed(cool) >> 2) / 16
    return [
        start,
        start + (width >> 2) / 16,
        cooling - (last >> 3) / 16,
        cooling,
        8 - (signed(end) >> 2) / 16,
    ]


def wave(j, layer, steps, r):
    rho, mid, cool, space = FIELDS[j, 3:7]
    os = max(32 // steps, 1)
    t = (np.arange(16 * steps * os) + 0.5) / (steps * os)
    ps = space * r / 200
    values = np.array([ps, r, mid * r / 200, r, rho * cool / 20000, ps])
    return values[np.searchsorted(edges(j), t, side="right")].reshape(-1, os).mean(1)


def run(task):
    (tau, diff), eligible = task
    fine = 1 if eligible is None else 2
    data = []
    for j in range(2 if fine == 1 else 3):
        k = c.kernel(min(1, j), tau, diff, fine, T, (V[0], V[j]))
        h, base = [c.history(k, j, 0, r, wave) * float(P[j]) for r in (1.0, 0.0)]
        if j == 0:
            g = c.PEAKS / float(h.max()) if fine == 1 else np.unique(eligible[:, 4])
        data.append(
            c.integrate(h, base, g, k[2], c.weights(fine, T), REACTIONS, c.RATIOS)
        )
    f = c.fit(
        0, tau, diff, g, np.stack(data[:2], axis=2), REACTIONS, MOD[:2, None], GOAL
    )
    if fine == 1:
        return f
    keep = set(map(tuple, eligible[:, 3:5]))
    out = []
    for i, row in enumerate(f):
        if tuple(row[3:5]) not in keep:
            continue
        u = data[2].reshape(-1, len(c.RATIOS), 2)[i]
        f0 = row[5]
        m = 1 - ((1 - f0 * u[:, 0]) / (1 - f0 * u[:, 1])) ** 2
        z = m * c.RATIOS
        slope = (z * (c.RATIOS - 1)).sum() / ((c.RATIOS - 1) ** 2).sum()
        k = slope / (slope - z.mean()) if slope > z.mean() else 0
        out.append(
            dict(
                c.asdict(row),
                m6=float(m[2]),
                k6=float(k),
                score6=float(max(abs(m[2] - MOD[2]) / 0.025, abs(k - KAPPA[2]) / 0.05)),
            )
        )
    return out


def main():
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        table = np.vstack(
            pool.map(run, [(pair, None) for pair in product(TAUS, c.DIFF)], chunksize=1)
        )
        keep = table[table[:, -2] <= 1]
        print(
            "fit", len(keep), "of", len(table), "best", table[:, -2].min(), flush=True
        )
        if len(keep) < 10:
            keep = table[table[:, -2].argsort()[:10]]
        jobs = [
            (pair, keep[(keep[:, 1:3] == pair).all(1)])
            for pair in np.unique(keep[:, 1:3], axis=0)
        ]
        models = sorted(
            sum(pool.map(run, jobs, chunksize=1), []), key=lambda r: r["score"]
        )
    result = dict(
        checked=len(table),
        coarse_hits=int(sum(table[:, -2] <= 1)),
        fine_hits=sum(r["score"] <= 1 for r in models),
        all_three=sum(r["score"] <= 1 and r["score6"] <= 1 for r in models),
        models=models,
    )
    print(result["fine_hits"], result["all_three"], models[0], flush=True)
    (OUT / "br3.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
