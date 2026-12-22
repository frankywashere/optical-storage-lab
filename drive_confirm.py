"""Separate data, no parameter updates. Test the earlier extra-row designs."""

import json
from dataclasses import replace
from drive_write import OUT, Design
from drive_search import evaluate
from drive_channel import train


def fast(gb):
    found = json.loads((OUT / "fast_extra.json").read_text())
    row = min([r for r in found if round(r["gb"]) == gb], key=lambda r: r["ber"])
    return Design(**row["design"])


def measure():
    out = []
    for gb in [200, 225, 250]:
        for layer in range(4):
            d = replace(fast(gb), layer=layer)
            seeds = range(970000 + 100 * layer, 970016 + 100 * layer)
            r = evaluate(d, seeds)
            out.append(r)
            print(gb, layer, r["success"], round(100 * r["ber"], 3), flush=True)
    (OUT / "verify_land.json").write_text(json.dumps(out, indent=1) + "\n")
    out = {}
    d = replace(fast(225), layer=0)
    tests = {
        "reference": {},
        "missed_row": dict(land_gain=0.0),
        "land_1pct": dict(land_gain=1.01),
        "land_5pct": dict(land_gain=1.05),
        "slip": dict(row_shift=15.0),
        "phase_35": dict(relief=35.0),
        "phase_60": dict(relief=60.0),
        "no_stagger": dict(stagger=False),
        "jitter": dict(jitter=6.0),
        "power": dict(noise=0.02),
        "fine": dict(res=16, dt=0.125),
    }
    rx = train(d)
    for name, options in tests.items():
        q = replace(d, **options)
        out[name] = {}
        for status, decoder in [("original", rx), ("recalibrated", None)]:
            if name in ("fine", "no_stagger") and status == "original":
                continue
            r = evaluate(q, range(990000, 990008), rx=decoder)
            out[name][status] = r
            print(name, status, r["success"], round(100 * r["ber"], 3), flush=True)
    (OUT / "land_changes.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    measure()
