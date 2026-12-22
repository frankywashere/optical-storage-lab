"""Repeat registered formats on new files after picking the gain schedule."""

import json
from multiprocessing import get_context
from tl_trial import trial, OUT


if __name__ == "__main__":
    rows = []
    with get_context("spawn").Pool(3) as pool:
        for seed in (607000000, 608000000, 609000000):
            for pitch in (194.0, 77.0):
                rows.append(trial(pool, "verbat_tuned", pitch, seed))
                (OUT / "fresh.json").write_text(json.dumps(rows, indent=2) + "\n")
