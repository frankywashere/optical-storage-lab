"""Capture a fresh example, or decode from the four paired observations alone."""

from scan import np, f, Joint, combined, select, HARD, Case, write, OUT
from pathlib import Path
import argparse
from multiprocessing import get_context

DEMO = OUT / "record"


def record(m):
    c = Case(m, 155, 616, 2660000 + m, 3, 25, 64, marker=14, rule="0.70")
    signals = []
    known = []
    content = []
    for plan, frame, original, j, sig, cl, slip, x, truth in write(c):
        assert cl == 0
        signals.append(sig)
        if j < 0:
            known.append(x.astype("u1"))
        else:
            content.extend(u[4:] for u in truth)
    np.savez_compressed(
        DEMO / f"layer{plan.j}.npz", signals=np.stack(signals), pilots=np.stack(known)
    )
    return b"".join(content)


def decode(path, erase=False):
    f.features = combined
    select(14)
    data = []
    for layer in range(4):
        with np.load(path / f"layer{layer}.npz", allow_pickle=False) as src:
            assert set(src.files) == {"signals", "pilots"}
            s, k = src["signals"], src["pilots"]
        assert s.shape == (8, 2, 12, 1596 * 4) and k.shape == (5, 12, 1596)
        dec = Joint(s[:5], k, 620)
        if erase:
            s[5:] = 0
        initial = final = 0
        for n, sig in enumerate(s[5:]):
            _, old, new, _ = dec.read(sig)
            initial += sum(v is not None for v in old)
            for j, u in enumerate(new):
                if u is None:
                    raise ValueError("Unreadable packet")
                if (
                    len(u) != 620
                    or int.from_bytes(u[:4], "big") != layer * 1000000 + 9 * n + j
                ):
                    raise ValueError("Wrong packet")
                final += 1
                data.append(u[4:])
        print("Layer", layer, "initial", initial, "final", final)
    return b"".join(data)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("record", "check", "decode"))
    ap.add_argument("source", nargs="?", type=Path, default=DEMO)
    ap.add_argument("dest", nargs="?", type=Path)
    args = ap.parse_args()
    if args.command == "record":
        DEMO.mkdir(exist_ok=True)
        with get_context("spawn").Pool(2) as pool:
            entries = pool.map(record, HARD["nominal"])
        (OUT / "reference.bin").write_bytes(b"".join(entries))
    elif args.command == "decode":
        if args.dest is None:
            ap.error("Specify the recording directory and a new output file")
        data = decode(args.source)
        with args.dest.open("xb") as stream:
            stream.write(data)
        print("Wrote", len(data), "bytes")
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
