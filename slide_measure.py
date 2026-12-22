"""Summarize paired equal-energy slide exposures from the measurement template."""

import csv
import math
from pathlib import Path
import sys


def measurement(r):
    power = float(r["power_mW"])
    dwell = float(r["dwell_us"])
    if not (0 < power < math.inf and 0 < dwell < math.inf):
        raise ValueError("Enter positive measured power and dwell time.")

    def ratio(prefix):
        pre = float(r[prefix + "_before"]) - float(r["dark_before"])
        post = float(r[prefix + "_after"]) - float(r["dark_after"])
        if not (0 < pre < math.inf and 0 < post < math.inf):
            raise ValueError(
                "A background-corrected intensity was not positive and finite."
            )
        return post / pre

    ctrl = ratio("control")
    signal = ratio("target") / ctrl
    neighbor = ratio("neighbor") / ctrl
    return (power, dwell, -math.log(signal), 1 - neighbor, ctrl)


def analyze(rows):
    pairs = {}
    for r in rows:
        pairs.setdefault(r["pair"], []).append(measurement(r))
    for key, group in pairs.items():
        if len(group) != 2:
            raise ValueError(f"{key} needs exactly two measurements")
        (p, t, d, adj, c), (q, u, e, adj2, c2) = sorted(group)
        if p == q:
            raise ValueError("Compare two different measured powers.")
        fit = math.log((e / u) / (d / t)) / math.log(q / p) if min(e, d) > 0 else None
        yield dict(
            pair=key,
            energy_ratio=q * u / (p * t),
            low_log_fade=d,
            high_log_fade=e,
            apparent_order=fit,
            neighbor_loss_low=adj,
            neighbor_loss_high=adj2,
            control_retained_low=c,
            control_retained_high=c2,
        )


if __name__ == "__main__":
    with Path(sys.argv[1]).open(encoding="utf-8-sig") as f:
        out = list(analyze(csv.DictReader(f)))
    if not out:
        raise SystemExit("No measurements found.")
    w = csv.DictWriter(sys.stdout, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
