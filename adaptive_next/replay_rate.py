"""Read the saved recordings in isolation. Only 'check' can access scoring files."""

from pathlib import Path
from argparse import ArgumentParser
from fusion import recover, RATE
import numpy as np


def read_one(source, layer, erased=False):
    with np.load(source / f"region{layer}.npz", allow_pickle=False) as f:
        assert set(f.files) == {"signals", "known"}
        signals, labels = f["signals"], f["known"]
    assert len(signals) in (6, 125) and len(labels) == 5
    full = len(signals) == 125
    if erased:
        signals[5:] = 0
    addr = layer * 1000000
    mode, first, final = recover(signals, labels, "nominal", addr)
    if mode < 0:
        raise ValueError("Incomplete recording")
    for k, packet in enumerate(final):
        if packet is None:
            continue
        if (
            len(packet) != 4 + RATE["nominal"][mode]
            or int.from_bytes(packet[:4], "big") != (mode << 30) + addr + k
        ):
            raise ValueError("Unrecognised packet")
    if full:
        import slow_outer

        groups = [
            slow_outer.decode(
                [u[4:] if u is not None else None for u in final[k::9]],
                parity=2,
                total=120,
                width=RATE["nominal"][mode],
            )
            for k in range(9)
        ]
        if any(group is None for group in groups):
            raise ValueError("Incomplete recording")
        data = b"".join(groups[k][j] for j in range(118) for k in range(9))
    else:
        if any(x is None for x in final):
            raise ValueError("Incomplete recording")
        data = b"".join(x[4:] for x in final)
    print(
        "Layer",
        layer,
        "mode",
        mode,
        "first",
        sum(x is not None for x in first),
        "after retries",
        sum(x is not None for x in final),
        "bytes",
        len(data),
    )
    return data


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("decode", "check"))
    cli.add_argument("source", type=Path)
    cli.add_argument("destination", type=Path, nargs="?")
    args = cli.parse_args()
    data = b"".join(read_one(args.source, i) for i in range(4))
    if args.operation == "decode":
        if args.destination is None:
            cli.error("Provide a destination file")
        with args.destination.open("xb") as out:
            out.write(data)
        print("Wrote", len(data), "bytes")
        return
    assert data == b"".join(
        (args.source / f"region{i}.bin").read_bytes() for i in range(4)
    )
    print("Byte-exact replay of", len(data), "bytes")
    try:
        read_one(args.source, 0, True)
    except ValueError as e:
        assert str(e) == "Incomplete recording"
        print("Erased data strip rejected")
    else:
        raise AssertionError("Erasure was accepted")


if __name__ == "__main__":
    main()
