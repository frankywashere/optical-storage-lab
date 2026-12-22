"""Controlled comparisons with identical centre files and detector counts."""

import json
from dataclasses import replace
from mixed_marks import Optics, Format, Run, OUT, scale

FIVE = Format(narrow=86.0, wide=158.0, lateral=33.0, low=0.43, phase=1.1)
SIX = replace(FIVE, mode="depth4")
SEVEN = replace(SIX, mode="both", long=2.6, timing=0.2)
CHECK = replace(SIX, long=2.6, timing=0.2, parity=(0, 5))
NOISY = Run(size=3.0, placement=3.0, depth_noise=1.0, amp_noise=0.01)
SEEDS = range(31810, 31820)


def main():
    OUT.mkdir(exist_ok=True)
    results = []

    def check(tag, cap, fmt, run=Run(), k=10, side=False, det=("split",)):
        system = Optics(cap, fmt, run)
        rows = [
            dict(case=tag, **row)
            for seed in SEEDS[:k]
            for row in system.check(seed, det, side)
        ]
        results.extend(rows)
        print(
            tag,
            cap,
            round(rows[0]["net_gb"], 2),
            side,
            [
                (
                    name,
                    sum(r["exact"] for r in rows if r["reader"]["sector"] == name),
                    k,
                )
                for name in det
            ],
            flush=True,
        )
        (OUT / "runs.json").write_text(
            json.dumps(results, indent=1, allow_nan=False) + "\n"
        )

    for cap in [128, 100, 25]:
        check(
            "five",
            cap,
            FIVE,
            det=("split", "quad", "rings") if cap == 128 else ("split",),
        )
        check("six", cap, SIX)
        check("seven", cap, SEVEN)
    for name, fmt in [
        ("five", FIVE),
        ("six", SIX),
        ("seven", SEVEN),
        ("timing_check", CHECK),
    ]:
        check(name + "_stress", 128, fmt, NOISY)
        check(name + "_stress", 128, fmt, NOISY, side=True)
    check("seven_adjacent", 128, SEVEN, side=True)
    check("seven_adjacent", 100, SEVEN, side=True)
    check("seven_refined", 128, SEVEN, Run(order=7, reach=3), k=3, side=True)
    check(
        "timing_check_refined_stress",
        128,
        CHECK,
        replace(NOISY, order=7, reach=3),
        k=3,
        side=True,
    )
    check("width_sets_reflectance", 128, FIVE, Run(coupled=True), k=3)
    check("seven_dim", 128, SEVEN, Run(full_count=18000.0), k=3, side=True)
    (OUT / "geometry.json").write_text(
        json.dumps(
            {
                name: [scale(cap, fmt) for cap in [25, 50, 100, 128]]
                for name, fmt in [("five", FIVE), ("six", SIX), ("seven", SEVEN)]
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
