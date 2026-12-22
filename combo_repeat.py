"""Repeat the first 10 stressed frames after spreading each packet across channels."""

import json
from dataclasses import replace
from combo_study import CHECK, NOISY, SEEDS
from mixed_marks import OUT, Optics

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    reader = Optics(128, CHECK, replace(NOISY, rotate=True))
    result = [
        dict(case="timing_check_repeat", **reader.check(s, stack=True)[0])
        for s in SEEDS
    ]
    print(sum(r["exact"] for r in result), len(result))
    (OUT / "repeat.json").write_text(
        json.dumps(result, indent=1, allow_nan=False) + "\n"
    )
