"""Validate recorded small-file trials and export a compact tabular view."""

import csv
import json
from pathlib import Path
from shade_codec import Codec, PITCH, COUNTS

OUT = Path(__file__).resolve().parent / "shade_results"


def summary():
    for path in sorted(OUT.glob("*.json")):
        for case in json.loads(path.read_text()):
            c = Codec(case["levels"])
            pitch = case.get(
                "pitches_nm", [p * case.get("pitch_scale", 1) for p in PITCH]
            )
            assert case["payload"] == c.payload
            for j, row in enumerate(case["layers"]):
                assert row["layer"] == j and row["distinct"] == c.levels
            # Count usable bytes independently from the areas of the four layers.
            area = 3.141592653589793 * (58**2 - 24**2) * 1e12
            length = max((n + 2) * p for n, p in zip(COUNTS, pitch))
            # Two calibration patches are already in n + 2 on each layer.
            expected = (area / 320) * c.payload / (length * 2040 * 1e9)
            assert abs(case["net_gb"] - expected) < 1e-7
            assert [s["looks"] for s in case["scans"]] == [1, 4, 16]
            for trial in case["scans"]:
                assert not trial["wrong_file"] and not trial["accepted_wrong"]
                assert trial["rejected"] == sum(trial["rejected_by_layer"])
                assert trial["exact_file"] == (trial["rejected"] <= 16)
            final = case["scans"][-1]
            yield dict(
                study=path.stem,
                seed=case["seed"],
                levels=c.levels,
                gb=round(expected, 4),
                bytes_tested=case["payload"],
                model_ids="/".join(str(k["model"]) for k in case["layers"]),
                nm="/".join(str(p) for p in pitch),
                power_SD_pct=100 * case["noise"],
                jitter_nm=case["jitter"],
                nominal_coating_nm=case["nominal_edge_nm"],
                drift=case["drift"],
                **{
                    f"rejected_after_{s['looks']}": s["rejected"] for s in case["scans"]
                },
                final_rejected_per_layer="/".join(map(str, final["rejected_by_layer"])),
                exact_after_16=final["exact_file"],
                raw_shade_error_pct_after_16=round(100 * final["shade_error"], 3),
                raw_bit_error_pct_after_16=round(100 * final["bit_error"], 3),
            )


if __name__ == "__main__":
    rows = list(summary())
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "groups checked,", 192 * len(rows), "patches")
