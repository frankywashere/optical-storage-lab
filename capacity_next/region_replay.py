"""Portable readback of a fixed prefix of every simulated layer."""

from pathlib import Path
import argparse
from pooling import OUT, HERE, np, scan, f, Both

WIDTH = (632, 636, 616, 616)
DEMO = OUT / "record"


def record():
    from pooling import slots, make, make_cases

    DEMO.mkdir(exist_ok=True)
    content = []
    for layer, c in enumerate(make_cases("candidate")):
        assert WIDTH[layer] == c.width
        folder = HERE / "scratch" / str(c.seed)
        with np.load(folder / "pilots.npz") as src:
            k = src["known"]
            pilots = src["signals"]
        sig = np.concatenate(
            [pilots, np.stack([np.load(folder / f"strip{j}.npy") for j in range(3)])]
        )
        extra = {}
        for j in range(3):
            file = folder / f"extra{j}.npy"
            if file.exists():
                extra[f"read{j}"] = np.load(file)
        np.savez_compressed(DEMO / f"layer{layer}.npz", signals=sig, pilots=k, **extra)
        data, _ = make(c.seed, c.width)
        for j in range(3):
            for lane in range(9):
                g, r = slots(j, lane)
                content.append(data[g][r])
    (OUT / "reference.bin").write_bytes(b"".join(content))


def receiver(layer, s, k):
    scan.select(14)
    f.features = scan.combined
    dec = Both(s, k, WIDTH[layer] + 4)
    dec.layer = layer
    return dec


def read_strip(dec, j, sig):
    dec.strip = j
    b = dec.read(sig)[2]
    return [
        u[4:]
        if u is not None
        and len(u) == dec.size
        and int.from_bytes(u[:4], "big") == dec.layer * 1000000 + 9 * j + lane
        else None
        for lane, u in enumerate(b)
    ]


def decode(path, erase=False):
    data = []
    for layer in range(4):
        with np.load(path / f"layer{layer}.npz", allow_pickle=False) as src:
            assert set(src.files) <= {"signals", "pilots", "read0", "read1", "read2"}
            extra = {j: src[f"read{j}"] for j in range(3) if f"read{j}" in src.files}
            s, k = src["signals"], src["pilots"]
        assert s.shape == (8, 2, 12, 1596 * 4) and k.shape == (5, 12, 1596)
        dec = receiver(layer, s[:5], k)
        if erase:
            s[5:] = 0
            extra.clear()
        for j, sig in enumerate(s[5:]):
            b = read_strip(dec, j, sig)
            if None in b and j in extra:
                seen = [sig]
                print("Layer", layer, "strip", j, "initial gaps", b.count(None))
                for more in extra[j]:
                    seen.append(more)
                    new = read_strip(dec, j, np.mean(seen, axis=0))
                    for i, u in enumerate(new):
                        if u is not None:
                            assert b[i] is None or b[i] == u
                            b[i] = u
                    if None not in b:
                        break
                print(
                    "Additional scans",
                    64 * (len(seen) - 1),
                    "remaining gaps",
                    b.count(None),
                )
            if None in b:
                raise ValueError("Unreadable packet")
            data.extend(b)
        print("Layer", layer, "recovered", 27 * WIDTH[layer], "bytes")
    return b"".join(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("record", "check", "decode"))
    ap.add_argument("source", nargs="?", type=Path, default=DEMO)
    ap.add_argument("dest", nargs="?", type=Path)
    args = ap.parse_args()
    if args.command == "record":
        record()
    elif args.command == "decode":
        if args.dest is None:
            ap.error("Specify input directory and new output file")
        actual = decode(args.source)
        with args.dest.open("xb") as fp:
            fp.write(actual)
        print("Wrote", len(actual), "bytes")
    else:
        actual = decode(args.source)
        assert actual == (OUT / "reference.bin").read_bytes()
        print("Exact bytes", len(actual))
        try:
            decode(args.source, True)
        except ValueError as e:
            assert str(e) == "Unreadable packet"
            print("Blank signal rejected")
        else:
            raise AssertionError("Blank signal accepted")
