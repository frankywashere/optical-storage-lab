"""Replay any clipped pulse using direct thermal integration at its actual duration."""

import csv
import numpy as np
import framed
from framed import OUT, MAP
from thermal import heat, thresholds, NW, WD, DP, P0, NP
from trial import evaluate
from sweep import jobs
from formation import dose


def verify(name):
    with (OUT / (name + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    order = [k for k in rows if k["mode"] == "sync"]
    for task, row in zip(jobs(name), order, strict=True):
        if int(row["clips"]) == 0:
            continue
        m = MAP[task["mid"]]
        pc = float(thresholds(m, 2.0)(0.0))
        original = framed.stamp
        outside = []

        def expanded(g, ny, nx, s, pitch, dx, bits, ps, ws, xs, ys, spacing):
            bad = (
                (bits != 0)
                & (ps != 0)
                & ((np.abs(ws) >= NW * WD) | (ps < P0) | (ps >= P0 + (NP - 1) * DP))
            )
            # Skip the clipped sites in the tabulated update.
            a = bits.copy()
            a[bad] = 0
            mask, cl = original(g, ny, nx, s, pitch, dx, a, ps, ws, xs, ys, spacing)
            for i, j in zip(*np.where(bad)):
                outside.append(float(ws[i, j] * 1000))
                # Evaluate the true intensity at the discrete grid surrounding this mark.
                ix = np.arange(-3 * s, 3 * s + 1)
                x, y = np.meshgrid(
                    ix * pitch / s - xs[i, j], ix * spacing / s - ys[i, j]
                )
                h, w = heat(m, x, y, 2.0 + ws[i, j], 0.0125 if dx == 5 else 0.025)
                rho = dose(h, w, pc * ps[i, j]).reshape(x.shape)
                assert (
                    max(rho[:, 0].max(), rho[:, -1].max(), rho[0].max(), rho[-1].max())
                    == 0
                )
                sel = np.ix_((i * s + ix) % (ny * s), (j * s + ix) % (nx * s))
                mask[sel] = 1 - (1 - mask[sel]) * np.exp(-rho)
            return mask, cl

        framed.stamp = expanded
        try:
            revised = evaluate(**task)[0]
        finally:
            framed.stamp = original
        assert not revised["clips"] and len(outside) == int(row["clips"])
        print(
            name,
            m["id"],
            task["profile"],
            outside,
            "ps",
            "initial",
            row["exact"],
            "new",
            revised["exact"],
            "of",
            revised["files"],
            "wrong",
            revised["wrong"],
        )


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        verify(name)
