"""Offline replay. Inputs are four detector waveform files, with no seed or answer."""

from multiprocessing import get_context
from pathlib import Path
import sys
from comp_joint import Joint
from comp_check import read_only


def replay(folder):
    codec = Joint(3400, 2)
    with get_context("spawn").Pool(4) as pool:
        first, final = read_only(pool, Path(folder), codec)
    result = codec.recover(final)
    if result is None:
        raise ValueError("Recovery failed, no file produced")
    print("Uncorrected blocks before/after retry", first.count(None), final.count(None))
    return result[1]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("python3 -B comp_demo.py waveform_directory output_filename")
    data = replay(sys.argv[1])
    with open(sys.argv[2], "xb") as out:
        out.write(data)
    print("Recovered bytes", len(data))
