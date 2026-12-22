"""Two-speed calibration screen for two published TL media examples.

Data: Gough Lui, Experimenting with BDXL Part 1 (2024), first two dumps,
units starting at hex 0000, 0070, 00e0, 0150, 01c0, 0230. Neither sample
identifies the retail Canadian SKU. No hardware commands.
"""

from itertools import product
from multiprocessing import get_context
from pathlib import Path
import json

import numpy as np
import calib_screen as s
from calib_castle import waveform

OUT = Path(__file__).resolve().parent / "tl_results"
T = 55.87
VEL = (7.375, 14.75)
TAUS = (*s.TAU, 25.0, 30.0)
REACTIONS = np.r_[s.REACTION, 32.0, 64.0]
# Bytes 33:34 (big endian), 35, 40, 36, 37, 38, 39, 46, 51, 54, 56, 61
# in each 112-byte DI unit. Both use extended Castle at both speeds.
INFO = np.array(
    [
        [
            [262, 86, 29, 113, 134, 2, 62, 16, 60, 216, 104, 172],
            [246, 95, 30, 116, 140, 2, 56, 32, 72, 224, 120, 176],
            [240, 90, 28, 119, 137, 2, 60, 32, 80, 220, 120, 176],
            [416, 76, 30, 114, 126, 1, 64, 24, 68, 220, 112, 172],
            [390, 82, 31, 121, 133, 1, 57, 40, 72, 224, 120, 168],
            [402, 84, 31, 118, 133, 1, 61, 40, 80, 220, 120, 172],
        ],
        [
            [250, 97, 28, 117, 129, 1, 59, 24, 64, 220, 104, 184],
            [284, 76, 27, 114, 130, 1, 60, 48, 68, 216, 104, 176],
            [324, 98, 28, 112, 134, 1, 53, 40, 76, 212, 112, 160],
            [396, 94, 29, 114, 128, 1, 65, 24, 72, 212, 104, 176],
            [475, 76, 29, 114, 130, 1, 60, 40, 72, 220, 112, 172],
            [486, 74, 27, 112, 126, 1, 70, 48, 80, 208, 112, 164],
        ],
    ],
    dtype=int,
).reshape(2, 2, 3, 12)
MEDIA = ("VERBAT-IMk-000", "RITEK-TL2-000")
PIND, MOD, KAPPA = [
    INFO[..., i].reshape(2, 2, 3).transpose(1, 0, 2).reshape(2, 6) / factor
    for i, factor in enumerate((20, 200, 20))
]
TARGET = np.concatenate([MOD, KAPPA]).T


def wave(speed, layer, steps, ratio):
    os = max(32 // steps, 1)
    t = (np.arange(16 * steps * os) + 0.5) / (steps * os)
    fields = INFO[:, speed, :, 3:].reshape(6, 9)
    return waveform(layer, t, ratio, fields).reshape(-1, os).mean(1)


def run(task):
    (tau, diff), selected = task
    fine = 1 if selected is None else 2
    layers = (
        list(range(6)) if selected is None else np.unique(selected[:, 0]).astype(int)
    )
    fields = {j: [] for j in layers}
    gains = {}
    for speed in [0, 1]:
        k = s.kernel(speed, tau, diff, fine, T, VEL)
        for j in layers:
            h, base = [
                s.history(k, speed, j, r, wave) * float(PIND[speed, j])
                for r in (1.0, 0.0)
            ]
            if speed == 0:
                gains[j] = (
                    s.PEAKS / float(h.max())
                    if selected is None
                    else np.unique(selected[selected[:, 0] == j, 4])
                )
            fields[j].append(
                s.integrate(
                    h, base, gains[j], k[2], s.weights(fine, T), REACTIONS, s.RATIOS
                )
            )
    rows = []
    for j in layers:
        data = s.fit(
            j, tau, diff, gains[j], np.stack(fields[j], axis=2), REACTIONS, MOD, TARGET
        )
        if selected is not None:
            keys = set(map(tuple, selected[selected[:, 0] == j, 3:5]))
            data = np.asarray([r for r in data if tuple(r[3:5]) in keys])
        rows.extend(data)
    return np.vstack(rows)


def settings(a):
    row = s.asdict(a)
    profile, j = divmod(row["layer"], 3)
    return dict(row, layer=j, media=MEDIA[profile])


def main():
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        coarse = np.vstack(
            pool.map(run, [(t, None) for t in product(TAUS, s.DIFF)], chunksize=1)
        )
        keep = coarse[coarse[:, -2] <= 1]
        # Also retain the nearest unmatched example if a layer had no coarse fit.
        print("coarse", np.bincount(keep[:, 0].astype(int), minlength=6), flush=True)
        for j in range(6):
            if not np.any(keep[:, 0] == j):
                a = coarse[coarse[:, 0] == j]
                keep = np.vstack([keep, a[a[:, -2].argsort()[:3]]])
        jobs = [
            (t, keep[(keep[:, 1:3] == t).all(1)])
            for t in np.unique(keep[:, 1:3], axis=0)
        ]
        fine = np.vstack(pool.map(run, jobs, chunksize=1))
    assert len(fine) == len(keep)
    rows = []
    for j in range(6):
        a = coarse[coarse[:, 0] == j]
        b = fine[fine[:, 0] == j]
        models = sorted((settings(r) for r in b), key=lambda r: r["score"])
        print(
            j,
            len(a),
            sum(a[:, -2] <= 1),
            sum(b[:, -2] <= 1),
            models[0]["score"],
            flush=True,
        )
        rows.append(
            dict(
                checked=len(a),
                coarse_hits=int(sum(a[:, -2] <= 1)),
                fine_hits=int(sum(b[:, -2] <= 1)),
                strict_hits=int(sum(b[:, -1] <= 1)),
                models=models,
            )
        )
    (OUT / "screen.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
