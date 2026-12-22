"""Frozen 380 GB candidate with fresh data, timing and changing whole-strip displacement."""

from hybrid import trial
from scan import HARD, Case, run, sys


def jobs():
    for mid in HARD["nominal"]:
        yield (
            Case(mid, 155, 616, 2750000 + mid, 120, 25, 64, marker=14, rule="0.70"),
            25,
            "moving",
        )


if __name__ == "__main__":
    run("validation", jobs(), int(sys.argv[1]), trial)
