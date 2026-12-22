"""Remove the independent reflection coefficient while keeping the same framing."""

from dataclasses import replace
import json
from combo_study import CHECK, NOISY
from mixed_marks import OUT, Optics

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    results = []
    for mode in ["coupled", "depth_link"]:
        trial = Optics(128, CHECK, replace(NOISY, rotate=True, **{mode: True}))
        batch = [
            dict(case=mode, **trial.check(seed, stack=True)[0])
            for seed in range(74930, 74935)
        ]
        print(mode, sum(t["exact"] for t in batch), len(batch))
        results.extend(batch)
    (OUT / "coupled.json").write_text(
        json.dumps(results, indent=1, allow_nan=False) + "\n"
    )
