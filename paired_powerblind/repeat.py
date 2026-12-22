"""Targeted repeat on stressed cases that failed in the 253-model sweep."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import save_table
from transfer import HERE, run, csv

import numpy as np

if __name__ == "__main__":
    cases = list(csv.DictReader((HERE / "all.csv").open()))
    assert len(cases) == 253 * 4
    failed = [
        int(r["mid"])
        for r in cases
        if r["case"] == "stress" and r["policy"] == "fixed" and r["exact"] != r["files"]
    ]
    assert 0 < len(failed) <= 12
    results = []
    for i in range(2):
        name = "repeat" + str(i + 1)
        run(name, failed, 24, 430000000 + i * 10000000, ["fixed", "oracle"])
        rows = list(csv.DictReader((HERE / (name + ".csv")).open()))
        assert len(rows) == 4 * len(failed)
        assert not sum(int(r["clips"]) + int(r["wrong"]) for r in rows)
        results.extend(rows)
    summary = []
    for mid in failed:
        for case in ("nominal", "stress"):
            for policy in ("fixed", "oracle"):
                subset = [
                    r
                    for r in results
                    if int(r["mid"]) == mid
                    and r["case"] == case
                    and r["policy"] == policy
                ]
                assert len(subset) == len({r["seed"] for r in subset}) == 2
                summary.append(
                    dict(
                        mid=mid,
                        case=case,
                        policy=policy,
                        first=int(subset[0]["exact"]),
                        second=int(subset[1]["exact"]),
                        exact=sum(int(r["exact"]) for r in subset),
                        files=48,
                        ber=np.mean([float(r["ber"]) for r in subset]),
                    )
                )
    save_table("repeat_summary", summary)
    for row in summary:
        print(row)
