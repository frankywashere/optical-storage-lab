"""Two extra calibration patches. Infer the relative land write setting from scans."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import DEV, chosen
from thermal import OUT, PATH
from paired_channel import powers, record, evaluate
from dataclasses import replace
from multiprocessing import get_context
import numpy as np
import csv


def infer(probes):
    # A blank reflects more. Increase power on the odd rows if they are brighter.
    delta = [float(s[1::2].mean() - s[::2].mean()) for s in probes]
    slope = (delta[1] - delta[0]) / 0.22
    if slope >= -0.001:
        return 1.0, delta
    return float(np.clip(0.94 - delta[0] / slope, 0.9, 1.30)), delta


def task(job):
    mid, ratio, phase = job
    seed = 3100000 + mid * 1000 + int(100 * ratio) + int(phase) * 10
    plan = chosen(
        mid, 165, 640, 32, res=12, optics="analytic", land=ratio, relief=phase
    )
    p = powers(plan)
    measured = []
    for i, a in enumerate((0.94, 1.16)):
        pilot = replace(plan, land=ratio * a)
        sig, x, _, clip, _ = record(pilot, p, seed + i, False, matched=True)
        assert clip == 0
        measured.append(sig)
    setting, (d0, d1) = infer(measured)
    rows = []
    for a, extra in [(1.0, 0), (setting, 2)]:
        plan2 = replace(plan, land=ratio * a)
        metrics = evaluate(plan2, 24, seed + 400)
        gb = int(PATH / 4 * 2 / (165 * 2040 * (125 + extra))) * 4 * 120 * 640 / 1e9
        metrics["gb"] = gb
        rows.append(
            dict(
                true_gain=ratio,
                extra=extra,
                command=a,
                delta_0=d0,
                delta_1=d1,
                command_peak=metrics["peak"] * max(a, 1.0),
                **metrics,
            )
        )
    return rows


if __name__ == "__main__":
    with get_context("spawn").Pool(3) as pool:
        jobs = [
            (m, r, phase)
            for m in DEV
            for r in [1.0, 0.9, 0.8, 0.0]
            for phase in [0.0, 30.0]
        ]
        with (OUT / "gain.csv").open("w") as f:
            for i, rows in enumerate(pool.imap(task, jobs)):
                if not i:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                w.writerows(rows)
                f.flush()
