"""Replay total counts from one track, knowing the book and the frame start."""

from pathlib import Path
import sys
import numpy as np
import packet
from mixed_marks import rotate_bits, SYMS
from pulse_study import FAST, OUT
from pulse_channel import Reader
from pulse_memory import Thermal


def summed(counts):
    return counts[0].sum(axis=(-2, -1))


def recover(samples):
    if (
        samples.shape != (SYMS, FAST.ticks)
        or samples.dtype.kind not in "iu"
        or (samples < 0).any()
    ):
        raise ValueError("need one clocked non-negative integer count per sample")
    # One receiving channel. Only the sum is available to the decoder.
    reader = Reader(FAST)
    estimates = reader.recover({0: samples[..., None, None]}, sector="sum")
    return [packet.decode(col) for col in rotate_bits(estimates, inverse=True).T]


def capture():
    samples, files, _ = Thermal(FAST).write_read(62491, stack=False)
    np.save(OUT / "sum.npy", summed(samples))
    wanted = b"".join(files)
    (OUT / "reference.bin").write_bytes(wanted)
    if b"".join(recover(np.load(OUT / "sum.npy", allow_pickle=False))) != wanted:
        raise ValueError("File recovery failed")
    print("exact bytes", len(wanted))


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "capture":
        capture()
    elif len(sys.argv) == 3:
        result = recover(np.load(sys.argv[1], allow_pickle=False))
        Path(sys.argv[2]).write_bytes(b"".join(result))
        print("Decoded", len(result), "files")
    else:
        raise SystemExit("Use capture or supply counts.npy and destination.bin")
