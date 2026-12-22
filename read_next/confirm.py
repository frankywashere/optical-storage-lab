"""Try known headers on fixed recordings, then on an independent 4-layer trial."""

from header import trial
from follow import more
from scan import run, sys, HARD, Case


def jobs(name):
    if name == "rescue":
        # Reuse the pilot seed, the transmission and the read noise of the
        # sole panel region with an erased packet. This is a diagnostic only.
        for c in more("panel"):
            if c.mid == 260:
                yield c
    elif name == "confirm":
        for m in HARD["nominal"]:
            yield Case(m, 155, 616, 2710000 + m, 12, 25, 64, marker=14, rule="0.70")
    else:
        raise ValueError(name)


if __name__ == "__main__":
    run(sys.argv[1], jobs(sys.argv[1]), int(sys.argv[2]), trial)
