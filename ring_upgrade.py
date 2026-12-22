"""Reread the same thermal marks through idealized higher NA optics, serially."""

from pathlib import Path
import json
import optical_trials as o
import pupil_zones as zones
from next_lab import SEEDS, payload, trial


def study():
    out = Path(__file__).parent / "upgrade_results"
    out.mkdir(exist_ok=True)
    rows = []
    orig = (zones.WL, zones.NA)
    cfg = o.Settings(rings=True)
    try:
        for name, deg in [("fast32", 34), ("extra32", 51)]:
            for seed in SEEDS:
                data = payload(seed)
                track = o.Recorded(data, o.Layout(name, False, deg), seed)
                for wl, na in [(405, 0.85), (405, 0.95), (405, 1.25), (380, 0.85)]:
                    zones.WL, zones.NA = wl, na
                    o.projected.cache_clear()
                    trial(out, rows, data, track, "fixed writer", cfg)
                    rows[-1].update(read_nm=wl, read_NA=na)
                    r = rows[-1]
                    print(
                        name,
                        seed,
                        wl,
                        na,
                        r["projected_GB"],
                        r["ber_percent"],
                        r["exact"],
                        flush=True,
                    )
    finally:
        zones.WL, zones.NA = orig
        o.projected.cache_clear()
    (out / "ring_read.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


def stress():
    out = Path(__file__).parent / "upgrade_results"
    out.mkdir(exist_ok=True)
    rows = []
    orig = zones.NA
    cfg = o.Settings(rings=True)
    try:
        zones.NA = 1.25
        o.projected.cache_clear()
        lay = o.Layout("fast32", False, 34)
        for label, r in [
            ("finer", o.Read(order=6, reach=3)),
            ("threshold", o.Read(threshold_rms=0.015)),
            ("dim", o.Read(watts=0.0011, blank=0.018, efficiency=0.15)),
            ("new files", o.Read()),
        ]:
            for seed in (150793, 162511, 920471) if label == "new files" else SEEDS[:1]:
                data = payload(seed)
                track = o.Recorded(data, lay, seed, r)
                trial(out, rows, data, track, label, cfg)
                rows[-1].update(read_nm=405, read_NA=1.25)
    finally:
        zones.NA = orig
        o.projected.cache_clear()
    (out / "ring_stress.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


def margin():
    out = Path(__file__).parent / "upgrade_results"
    out.mkdir(exist_ok=True)
    rows = []
    orig = zones.NA
    cfg = o.Settings(rings=True)
    try:
        lay = o.Layout("fast32", False, 17)
        for label, r, na, ss in [
            ("stock", o.Read(), 0.85, SEEDS[:1]),
            ("dry", o.Read(), 0.95, SEEDS[:1]),
            ("nominal", o.Read(), 1.25, SEEDS),
            ("finer", o.Read(order=6, reach=3), 1.25, SEEDS),
            ("threshold", o.Read(threshold_rms=0.015), 1.25, SEEDS[:1]),
            (
                "dim",
                o.Read(watts=0.0011, blank=0.018, efficiency=0.15),
                1.25,
                SEEDS[:1],
            ),
        ]:
            zones.NA = na
            o.projected.cache_clear()
            for seed in ss:
                data = payload(seed)
                track = o.Recorded(data, lay, seed, r)
                trial(out, rows, data, track, label, cfg)
                rows[-1].update(read_nm=405, read_NA=na)
    finally:
        zones.NA = orig
        o.projected.cache_clear()
    (out / "ring_margin.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    study()
    stress()
    margin()
