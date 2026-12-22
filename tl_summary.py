"""Aggregate saved attempts, preserving repeated seeds as paired comparisons."""

import csv
import json
import numpy as np
from tl_trial import OUT, COST, TARGET, budget, setup, perfect


def main():
    rows = []
    for file in (
        "verbat",
        "ritek",
        "perfect",
        "inverse",
        "verbat_tuned",
        "ritek_tuned",
        "fresh",
    ):
        data = json.loads((OUT / (file + ".json")).read_text())
        for t in data:
            assert not t["wrong_file"] and t["wrong_blocks"] == 0
            assert t["gb"] == budget(t["pitch"])["gb"]
            rows.append(
                dict(
                    series=file,
                    seed=t["seed"],
                    pitch_nm=t["pitch"],
                    projected_GB=round(t["gb"], 4),
                    price_if_success_CAD_TB=round(t["dollars_tb"], 4),
                    raw_errors=sum(v["hard_bit_errors"] for v in t["layers"]),
                    blocks_lost=t["after_retry"],
                    exact=t["exact"],
                )
            )
    with (OUT / "trials.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        "Paired trials",
        len(rows),
        "distinct payload seeds",
        len({r["seed"] for r in rows}),
    )
    print("Threshold price", TARGET, "GB needed", 1000 * COST / TARGET)
    pattern = np.tile([0.0, 31.0], (12, 85))
    for p in [194, 154, 77]:
        d = setup(0, p)
        print(
            p,
            budget(p),
            "Reversed stripe maximum difference",
            float(np.max(abs(perfect(d, pattern) - perfect(d, 31 - pattern)))),
        )
        for f in sorted(set(r["series"] for r in rows)):
            g = [r for r in rows if r["series"] == f and r["pitch_nm"] == p]
            if g:
                print(f, sum(r["exact"] for r in g), len(g))
    for i in json.loads((OUT / "screen.json").read_text()):
        print(
            i["models"][0]["media"],
            i["models"][0]["layer"],
            i["fine_hits"],
            i["strict_hits"],
        )


if __name__ == "__main__":
    main()
