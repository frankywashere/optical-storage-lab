"""Sensitivity to miscalibration, motion, and layer order for the preliminary winner."""

from drive_search import evaluate, OUT
from drive_refine import best
from drive_channel import capture, train, test
from shape_parity import protection
from dataclasses import replace
import json
import sys


def challenge(target):
    base = replace(best(1, target), layer=0)
    cases = {
        "reference": {},
        "not_staggered": {"stagger": False},
        "raw_power_steps": {"strategy": "linear"},
        "equal_area": {"gamma": 1.0},
        "fast_reader": {"read_speed": 15.38},
        "less_bandwidth": {"bandwidth": 44},
        "faster_writer": {"speed": 15.38},
        "larger_spot": {"blur": 1.07},
        "placement_6nm": {"jitter": 6.0},
        "power_2pct": {"noise": 0.02},
        "cool_slow": {"cooling": 3.0},
        "cool_fast": {"cooling": 2.0},
        "read_mask": {"read_hole": 0.55},
        "read_20nm_off": {"read_offset": 20.0},
        "unknown_mark_phase": {"phase": 0.45},
        "detector_background": {"extra": 0.004},
        "centred_only": {},
        "linear_decoder": {},
    }
    result = {}
    for j, (key, settings) in enumerate(cases.items()):
        d = replace(base, **settings)
        r = evaluate(
            d,
            range(500100, 500108),
            side=key != "centred_only",
            correct=key != "linear_decoder",
        )
        result[key] = r
        print(target, key, r["success"], round(100 * r["ber"], 4), flush=True)
    (OUT / f"stress{target}.json").write_text(json.dumps(result, indent=1) + "\n")


def drift(target):
    base = replace(best(1, target), layer=0)
    out = []
    with protection(base.check):
        normal = train(base)
        for gain, trans in [
            (1, 1),
            (1.01, 1),
            (1.021**3, 1),
            (1, 1.021**6),
            (1.021**3, 1.021**6),
        ]:
            d = replace(base, gain=gain)
            new = train(d)
            stats = {k: [] for k in ("stale", "rescale", "refresh")}
            for seed in range(640982, 640994):
                rec = capture(d, seed)
                for label, rx, scale in [
                    ("stale", normal, trans),
                    ("rescale", normal, 1.0),
                    ("refresh", new, 1.0),
                ]:
                    item = (rec[0] * scale, *rec[1:])
                    stats[label].append(test(d, rx, item))
            print(
                target,
                gain,
                trans,
                [sum(r["ok"] for r in v) for v in stats.values()],
                flush=True,
            )
            out.append(dict(gain=gain, read_scale=trans, results=stats))
    (OUT / f"drift{target}.json").write_text(json.dumps(out, indent=1) + "\n")


def fine(target):
    result = []
    for layer in range(4):
        d = replace(best(1, target), layer=layer, dt=0.125, res=16)
        row = evaluate(d, range(810820 + 100 * layer, 810826 + 100 * layer))
        result.append(row)
        print(
            target,
            "fine",
            layer,
            row["success"],
            round(100 * row["ber"], 4),
            flush=True,
        )
    (OUT / f"fine{target}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    t = int(sys.argv[1])
    challenge(t)
    drift(t)
    fine(t)
