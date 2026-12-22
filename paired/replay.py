"""Reconstruct one file split over four simulated layers. The decoder takes scans only."""

from pathlib import Path
import sys
import numpy as np
from thermal import OUT, BEST
from paired_channel import record, powers, read, learn, decode, Plan, encoded

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import chosen


def make():
    scans = []
    fragments = []
    counts = []
    for j, mid in enumerate(BEST):
        plan = chosen(mid, 165, 640, 32, res=12, optics="analytic")
        p = powers(plan)
        assert plan.j == j
        seed = 2400000 + j * 10000
        pilots = [record(plan, p, seed + i, False) for i in range(5)]
        assert all(r[3] == 0 for r in pilots)
        sig, x, src, clip, code = record(plan, p, seed + 10, True)
        assert not clip
        scans.append(
            (np.stack([r[0] for r in pilots]), np.stack([r[1] for r in pilots]), sig)
        )
        fragments.append(src)
        counts.append(
            [np.bincount(x[row::2].ravel(), minlength=8).tolist() for row in [0, 1]]
        )
    assert np.min(counts) > 0
    print("Number of symbols in each physical row type by layer", counts)
    np.savez_compressed(
        OUT / "record.npz",
        pilots=np.stack([r[0] for r in scans]),
        known=np.stack([r[1] for r in scans]),
        signals=np.stack([r[2] for r in scans]),
    )
    (OUT / "source.bin").write_bytes(b"".join(fragments))
    return counts


def recover(path):
    # Only the public format is needed. A fixed dummy model identifier is used
    # for all four layers to decouple recovery from the simulation truth.
    plan = Plan(0, pitch=165, size=640, res=12, bits=3, tracks=2, stagger=True)
    fragments = []
    with np.load(path, allow_pickle=False) as r:
        assert set(r) == {"pilots", "signals", "known"}
        for train, symbols, sig in zip(
            r["pilots"], r["known"], r["signals"], strict=True
        ):
            model = learn(plan, list(zip(train, symbols, strict=True)))
            out = decode(read(plan, model, sig), 3, 640)
            if out is None:
                raise ValueError("Unrecoverable recording")
            fragments.append(out)
    if len(fragments) != 4:
        raise ValueError("Missing layer")
    return b"".join(fragments)


def check():
    data = recover(OUT / "record.npz")
    assert len(data) == 2560 and data == (OUT / "source.bin").read_bytes()
    with np.load(OUT / "record.npz") as r:
        wrong_bits = []
        for j, (train, syms, sig) in enumerate(
            zip(r["pilots"], r["known"], r["signals"], strict=True)
        ):
            d = Plan(0, pitch=165, size=640, res=12)
            model = learn(d, list(zip(train, syms, strict=True)))
            margin = read(d, model, sig)
            _, truth = encoded(data[640 * j : 640 * (j + 1)], 3)
            wrong_bits.append(int(np.count_nonzero((margin < 0) != truth)))
            # A missing scan must not accidentally return a valid file.
            assert decode(read(d, model, np.ones_like(sig)), 3, 640) is None
    print(
        "Four-layer replay passed. Bytes", len(data), "raw errors per layer", wrong_bits
    )


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
        check()
    elif sys.argv[1] == "test":
        check()
    else:
        with Path(sys.argv[2]).open("xb") as f:
            f.write(recover(sys.argv[1]))
