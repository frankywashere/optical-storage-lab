"""Check sensitivity to a known shift of the adjacent spiral turns and more jitter."""

from dataclasses import replace
import json
from combo_study import CHECK, NOISY
from mixed_marks import OUT, Optics

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = []
    for label, kwargs in [
        ("aligned", {}),
        ("half-slot", dict(stagger=0.5)),
        ("position 6 nm", dict(placement=6.0)),
        (
            "twice the variation",
            dict(placement=6.0, size=6.0, depth_noise=2.0, amp_noise=0.02),
        ),
    ]:
        r = Optics(128, CHECK, replace(NOISY, rotate=True, **kwargs))
        block = [
            dict(case=label, **r.check(s, stack=True)[0]) for s in range(83150, 83160)
        ]
        rows.extend(block)
        print(label, sum(x["exact"] for x in block), len(block), flush=True)
        (OUT / "stagger.json").write_text(
            json.dumps(rows, indent=1, allow_nan=False) + "\n"
        )
