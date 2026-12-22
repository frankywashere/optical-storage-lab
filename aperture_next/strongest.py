"""Paired repeat of 455.79 GB geometry. Reuse the larger-scene file and error draws."""

import sys
from holdout import trial
from wavelength_trials import run

widths = (684, 684, 676, 676)


def jobs():
    for L, w in enumerate(widths):
        yield ("roughest", L, 148, w, 1.25, 4, 0)


if __name__ == "__main__":
    run(jobs(), trial, "strongest", int(sys.argv[1]))
