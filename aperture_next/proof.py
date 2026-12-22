"""Replay signals or apply erasure correction to the full saved packet decisions."""

from pathlib import Path
from argparse import ArgumentParser
from endurance import PITCH, SEED, REC
from optical import BASE, IDS, CACHE, OUT, np, slots, make, csv
from smart import train, read
from pooling import slow_outer


def package():
    original = []
    for layer, w in enumerate(BASE):
        raw = np.concatenate(
            [np.load(CACHE / f"survive{layer}_{j}.npy") for j in range(0, 360, 90)]
        )
        with (OUT / "endurance.csv").open() as fp:
            rows = [r for r in csv.DictReader(fp) if int(r["layer"]) == layer]
        mask = np.array(
            [[str(i) not in r["missing"] for i in range(9)] for r in rows], bool
        )
        assert raw.shape == (360, 9, w + 4) and mask.shape == (360, 9)
        assert not raw[~mask].any()
        np.savez_compressed(REC / f"packets{layer}.npz", present=mask, packets=raw)
        src, _ = make(SEED + IDS[layer], w)
        original.extend(p for g in src for p in g)
    (OUT / "file.bin").write_bytes(b"".join(original))


def layer_repair(path, erase=False):
    contents = []
    for layer, w in enumerate(BASE):
        with np.load(path / f"packets{layer}.npz", allow_pickle=False) as fp:
            assert set(fp.files) == {"packets", "present"}
            raw, ok = fp["packets"], fp["present"]
        assert raw.shape == (360, 9, w + 4) and ok.shape == (360, 9)
        groups = [[None] * 180 for _ in range(18)]
        for j, strip in enumerate(raw):
            for i, p in enumerate(strip):
                g, k = slots(j, i)
                if ok[j, i] and not (erase and g == 0 and k < 4):
                    if (
                        int.from_bytes(bytes(p[:4]), "big")
                        != layer * 1000000 + j * 9 + i
                    ):
                        raise ValueError("Address mismatch")
                    groups[g][k] = bytes(p[4:])
        for g, row in enumerate(groups):
            out = slow_outer.decode(row, parity=3, total=180, width=w)
            if out is None:
                raise ValueError(f"Incomplete layer {layer} group {g}")
            contents.extend(out)
        print(
            "Layer",
            layer,
            "erased",
            sum(r.count(None) for r in groups),
            "bytes",
            w * 177 * 18,
        )
    return b"".join(contents)


def optical(path):
    contents = []
    for L, w in enumerate(BASE):
        with np.load(path / f"layer{L}.npz", allow_pickle=False) as fp:
            assert set(fp.files) == {"signals", "pilots", "strip0", "strip1"}
            s, k, obs = fp["signals"], fp["pilots"], [fp["strip0"], fp["strip1"]]
        assert s.shape == (5, 2, 12, 6384) and k.shape == (5, 12, 1596)
        d = train(L, PITCH, w, s, k)
        for j, views in enumerate(obs):
            out = [None] * 9
            for i in range(len(views)):
                b = read(d, j, PITCH, np.mean(views[: i + 1], axis=0), matched=False)[0]
                for lane, p in enumerate(b):
                    if p is not None:
                        assert (
                            len(p) == w + 4
                            and int.from_bytes(p[:4], "big")
                            == L * 1000000 + j * 9 + lane
                        )
                        assert out[lane] is None or out[lane] == p[4:]
                        out[lane] = p[4:]
            if None in out:
                raise ValueError("Missing optical packet")
            contents.extend(out)
        print("Optical sample", L, 18 * w, "bytes")
    return b"".join(contents)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["record", "check", "packets", "optical"])
    ap.add_argument("source", nargs="?", type=Path, default=REC)
    ap.add_argument("dest", nargs="?", type=Path)
    args = ap.parse_args()
    if args.mode == "record":
        package()
    elif args.mode == "check":
        got = layer_repair(args.source)
        assert got == (OUT / "file.bin").read_bytes()
        print("Outer code exact bytes", len(got))
        try:
            layer_repair(args.source, True)
        except ValueError as e:
            assert str(e) == "Incomplete layer 0 group 0"
            print("Four missing packets in one group correctly rejected")
        else:
            raise AssertionError("Accepted impossible group")
        got = optical(args.source)
        assert got == b"".join(
            (REC / f"original{L}.bin").read_bytes() for L in range(4)
        )
        print("Optical exact bytes", len(got))
    else:
        if not args.dest:
            ap.error("Provide observations directory and output file")
        got = (layer_repair if args.mode == "packets" else optical)(args.source)
        with args.dest.open("xb") as stream:
            stream.write(got)
        print("Wrote", len(got), "bytes")
