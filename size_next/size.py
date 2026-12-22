"""Compare fixed layer payloads under the existing moving-offset hybrid model."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "read_next"))
import scan
from hybrid import trial
from scan import Case, HARD

scan.OUT = HERE


def cases(name):
    if name == "screen":
        for width in [632, 624, 640, 648]:
            for mid in HARD["nominal"]:
                yield (
                    Case(
                        mid,
                        155,
                        width,
                        3190000 + mid,
                        4,
                        25,
                        64,
                        marker=14,
                        rule="0.70",
                    ),
                    25,
                    "moving",
                )
    elif name == "fresh":
        for mid, width in zip(HARD["nominal"], (632, 636, 616, 616), strict=True):
            yield (
                Case(
                    mid, 155, width, 3210000 + mid, 12, 25, 64, marker=14, rule="0.70"
                ),
                25,
                "moving",
            )
    else:
        raise ValueError(name)


if __name__ == "__main__":
    scan.run(sys.argv[1], cases(sys.argv[1]), 2, trial)
