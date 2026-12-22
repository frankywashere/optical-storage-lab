"""Export the selected timing dictionaries and audit the simulated footprints."""

import csv
import json
import numpy as np
from shape_rank import rows, OUT
from shape_atlas import STEP
from shape_channel import schedule, book
from shape_verify import get
from shape_stress import CONFIG


def save():
    atlas = np.load(OUT / "atlas.npz")
    masks = atlas["masks"]
    unique = len({m.tobytes() for m in masks})
    stats = dict(
        trains=int(atlas["total"]),
        connected=len(masks),
        distinct_sampled_masks=unique,
        slots={},
    )
    for name, spec in {
        **CONFIG,
        "grid": (7, 6, 2, "single"),
        "mixed": (7, 5, 2, "all"),
    }.items():
        b = book(get(*spec))
        start, w, level = schedule(b)
        units = []
        for k, (index, shift) in enumerate(b.selections):
            a = rows()[index]
            units.append(
                dict(
                    bits=format(k, f"0{b.bits}b"),
                    atlas_id=index,
                    start_sixteenths=int(start[k]),
                    first_sixteenths=w[k, 0],
                    middle_sixteenths=w[k, 1],
                    last_sixteenths=w[k, 2],
                    start_ns=start[k] * STEP,
                    exposure_ns=w[k].sum() * STEP,
                    first_level=level[k, 0],
                    middle_level=level[k, 1],
                    last_level=level[k, 2],
                    offset_nm=shift,
                    left_nm=a[8] + shift,
                    right_nm=a[9] + shift,
                    length_nm=a[9] - a[8],
                    width_nm=a[10],
                    area_nm2=a[11],
                )
            )
        with (OUT / f"symbols_{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(units[0]))
            writer.writeheader()
            writer.writerows(units)
        stats["slots"][name] = dict(
            spec=spec,
            symbols=len(units),
            distinct_unshifted_recipes=len(set(u["atlas_id"] for u in units)),
            min_nm=min(u["length_nm"] for u in units),
            max_nm=max(u["length_nm"] for u in units),
            min_nominal_gap_nm=b.pitch
            + min(u["left_nm"] for u in units)
            - max(u["right_nm"] for u in units),
            duration_ns=[
                min(u["exposure_ns"] for u in units),
                max(u["exposure_ns"] for u in units),
            ],
        )
    (OUT / "counts.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    save()
