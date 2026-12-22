"""Warm the fixed five-pulse strip reader, then profile 24 strips from layer 2."""

from pathlib import Path
import sys, cProfile, pstats

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(ROOT / "region_next"))
from area_rx import g, fit, np, P, inspect_strip
from rowfix import refine


def capture():
    folder = ROOT / "region_next/recording"

    def read(i):
        return np.load(folder / f"v2_{i}_10.npy")

    params = refine(
        fit(2, [read(i) for i in range(-5, 0)], np.load(folder / "label2.npy"))
    )

    def both(i):
        v = g.retime(read(i), P)
        for s in (0, 1):
            inspect_strip(
                *params, 2 * i + s, np.roll(v, 12, axis=1) if s else v, [None] * 9, 16
            )

    both(0)
    pr = cProfile.Profile()
    pr.enable()
    for idx in range(0, 180, 15):
        both(idx)
    pr.disable()
    with (SRC / "profile.txt").open("w") as fp:
        pstats.Stats(pr, stream=fp).strip_dirs().sort_stats("tottime").print_stats(30)


if __name__ == "__main__":
    capture()
