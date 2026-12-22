"""Decode the first strip using pilot observations and public local geometry."""

from argparse import ArgumentParser
from pathlib import Path
from precision import Both, setup, restore, scan, f, np, SCRATCH, HERE


def record():
    seed = 5820140
    with np.load(SCRATCH / f"{seed}.npz", allow_pickle=False) as a:
        np.savez_compressed(
            HERE / "reading.npz", signals=a["signals"][:6], pilots=a["known"]
        )
    raw = (SCRATCH / f"{seed}.bin").read_bytes()
    out = b"".join(raw[i * 636 + 4 : (i + 1) * 636] for i in range(9))
    assert len(out) == 9 * 632
    (HERE / "reference.bin").write_bytes(out)


def decode(path):
    scan.select(14)
    f.features = scan.combined
    with np.load(path, allow_pickle=False) as a:
        assert set(a.files) == {"pilots", "signals"}
        s, k = a["signals"], a["pilots"]
    assert s.shape == (6, 2, 12, 6384) and k.shape == (5, 12, 1596)
    dec = Both(s[:5], k, 636)
    dec.layer = 0
    b = dec.read(s[5])[2]
    print("Baseline", 9 - b.count(None), "of 9")
    if None in b:
        setup(dec, s[:5], k)
        b, count = restore(dec, 0, s[5], dec.estimates[-1], b, 16)
        print("Updates", count, "recovered", 9 - b.count(None), "of 9")
    if None in b:
        raise ValueError("Incomplete strip")
    assert all(
        len(v) == 636 and int.from_bytes(v[:4], "big") == i for i, v in enumerate(b)
    )
    return b"".join(v[4:] for v in b)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["record", "check", "decode"])
    parser.add_argument("reading", type=Path, nargs="?", default=HERE / "reading.npz")
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action == "record":
        record()
    elif args.action == "check":
        got = decode(args.reading)
        assert got == (HERE / "reference.bin").read_bytes()
        print("Exact bytes", len(got))
    else:
        if not args.output:
            parser.error("Supply reading and output paths")
        got = decode(args.reading)
        with args.output.open("xb") as fp:
            fp.write(got)
