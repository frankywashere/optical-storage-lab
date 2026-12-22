"""Vary spot conversion, then run fixed cases on completely new test files."""

import json
from land500 import Case, OUT, run


def explore():
    for gb in (300, 350, 500):
        for k in (2, 3, 4):
            for size in (0.36, 0.42, 0.5, 0.58, 0.64):
                for wh in (0, 0.50, 0.68, 0.8):
                    yield Case(gb, k, stagger=True, size=size, write_hole=wh)


def grid():
    found = []
    for case in explore():
        found.append(run(case, 4, first=60500))
    (OUT.parent / "land_grid.json").write_text(json.dumps(found, indent=2) + "\n")
    for gb in (300, 350, 500):
        for k in (2, 3, 4):
            rec = min(
                (r for r in found if r["gb"] == gb and r["bits"] == k),
                key=lambda r: r["error_rate"],
            )
            print(
                gb,
                k,
                *[rec[t] for t in ["write_hole", "size", "error_rate", "recovered"]],
            )


def confirm():
    from dataclasses import replace

    base = Case(275, 2, stagger=True, write_hole=0.68)
    cases = {
        "250_aligned": Case(250, 2),
        "250_stagger": Case(250, 2, stagger=True),
        "250_mask": replace(base, gb=250),
        "275_aligned": Case(275, 2),
        "275_stagger": Case(275, 2, stagger=True),
        "275_mask": base,
        "275_mask_fine": replace(base, res=16),
        "275_lower_gain": replace(base, land_gain=0.95),
        "275_noise": replace(base, jitter=6, dose=0.02),
        "275_shot": replace(base, photons=25000),
        "275_high_counts": replace(base, photons=95000),
        "300_mask": replace(base, gb=300, bits=3),
        "300_high_counts": replace(base, gb=300, bits=3, photons=100000),
        "350_high_counts": replace(base, gb=350, bits=3, photons=120000),
        "500_mask": replace(base, gb=500, bits=4),
        "500_high_counts": replace(base, gb=500, bits=4, photons=175000),
        "500_fine": replace(base, gb=500, bits=4, photons=175000, res=16),
        "500_ideal": replace(base, gb=500, bits=4, photons=0, jitter=0, dose=0),
        "500_ideal_fine": replace(
            base, gb=500, bits=4, photons=0, jitter=0, dose=0, res=16
        ),
    }
    results = {}
    for key, c in cases.items():
        r = run(c, 30, first=90900)
        results[key] = r
        print(
            key, r["recovered"], round(100 * r["error_rate"], 5), r["single_pass_MB_s"]
        )
    (OUT.parent / "land_confirm.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    grid()
    confirm()
