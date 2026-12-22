"""Read stored detector counts without the original data or the simulation seed."""

from pathlib import Path
import numpy as np
from dataclasses import replace
import packet
from combo_study import CHECK, NOISY
from mixed_marks import Optics, OUT, rotate_bits


def replay(path):
    with np.load(path, allow_pickle=False) as f:
        optics = Optics(128, CHECK, replace(NOISY, rotate=True))
        tracks = {
            j: optics.decode(f[key], "split", raw=True)
            for j, key in [(-1, "left"), (1, "right")]
        }
        y = optics.decode(f["centre"], "split", tracks)
    return [packet.decode(stream) for stream in rotate_bits(y, inverse=True).T]


def save(path=OUT / "receiver.npz"):
    Path(path).parent.mkdir(exist_ok=True)
    optics = Optics(128, CHECK, replace(NOISY, rotate=True))
    counts, _, source = optics.acquire(74930, stack=True)
    np.savez_compressed(path, left=counts[-1], centre=counts[0], right=counts[1])
    recovered = replay(path)
    if source != recovered:
        raise ValueError("Payload mismatch")
    for key, items in [("original", source), ("decoded", recovered)]:
        (Path(path).parent / (key + ".bin")).write_bytes(b"".join(items))
    return len(recovered), sum(map(len, recovered))


if __name__ == "__main__":
    print(save())
