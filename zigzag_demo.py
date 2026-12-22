"""Replay one previously simulated 83.31 GB setting. No hardware access."""

from dataclasses import replace
from pathlib import Path
from sys import argv
import numpy as np
from comp_joint import Joint
from comp_retry import retry
from zigzag import geometry, inverse, known


def create(folder):
    from zigzag_heat import heat
    from tl_trial import contents

    folder.mkdir(parents=True, exist_ok=True)
    code = Joint(2100, 2)
    seed = 870000000
    data = contents(seed, code)
    for j, b in enumerate(np.split(code.encode(data, seed), 3)):
        heat(
            geometry(j),
            [known(j), *b],
            seed + 1000 * j,
            16,
            "sl0_half_heat_correct_ac_eq",
            folder / f"area{j}.npz",
        )
    (folder.parent / "original.bin").write_bytes(data)


def recover(folder):
    d = replace(geometry(0), speed=9.834, read_speed=4.917)
    pieces = []
    for j in range(3):
        with np.load(folder / f"area{j}.npz", allow_pickle=False) as a:
            assert set(a.files) == {"signal", "response"}
            ll, _ = inverse(d, a["signal"].astype(float), known(j), a["response"], True)
            if not np.isfinite(ll).all():
                raise ValueError("bad samples")
            pieces.append(ll)
    code = Joint(2100, 2)
    obs = np.concatenate(pieces)
    pieces = code.decode(obs)
    if pieces.count(None) > code.parity:
        pieces = retry(code, obs, pieces)
    print("Blocks reconstructed using outer parity:", pieces.count(None))
    result = code.recover(pieces)
    if result is None:
        raise ValueError("file recovery failed")
    return result[1]


if __name__ == "__main__":
    if len(argv) == 3 and argv[1] == "--create":
        create(Path(argv[2]))
    elif len(argv) == 3:
        data = recover(Path(argv[1]))
        with open(argv[2], "xb") as out:
            out.write(data)
        print("Bytes recovered:", len(data))
    else:
        raise SystemExit("Use python3.12 zigzag_demo.py folder new-file.bin")
