"""Repair the layer from receiver bytes. Revisit the earliest gap in an overloaded group."""

from region_replay import receiver, read_strip, DEMO
from pooling import np, make_cases, make, slow_outer, OUT, slots, HERE
import argparse
from pathlib import Path


def load(folder):
    with np.load(folder / "survivors.npz", allow_pickle=False) as fp:
        assert set(fp.files) == {"payload", "present"}
        present, payload = fp["present"], fp["payload"]
    assert present.shape == (360, 9) and payload.shape == (360, 9, 632)
    assert not payload[~present].any()
    return [
        [bytes(payload[j, i]) if present[j, i] else None for i in range(9)]
        for j in range(360)
    ]


def group(packets):
    g = [[None] * 180 for _ in range(18)]
    for j, row in enumerate(packets):
        for lane, p in enumerate(row):
            a, b = slots(j, lane)
            g[a][b] = p
    return g


def first(packets):
    over = {i for i, row in enumerate(group(packets)) if row.count(None) > 3}
    return next(
        j
        for j, strip in enumerate(packets)
        if any(p is None and slots(j, lane)[0] in over for lane, p in enumerate(strip))
    )


def record():
    j = first(load(DEMO))
    c = next(make_cases("candidate"))
    folder = HERE / "scratch" / str(c.seed)
    np.savez_compressed(
        DEMO / f"again{j}.npz",
        original=np.load(folder / f"strip{j}.npy"),
        additional=np.load(folder / f"extra{j}.npy")[0],
    )
    src, _ = make(c.seed, c.width)
    (OUT / "layer_reference.bin").write_bytes(b"".join(b"".join(row) for row in src))
    print("Rescan location from gaps", j)


def correct(packets):
    return [
        slow_outer.decode(row, parity=3, total=180, width=632) for row in group(packets)
    ]


def decode(folder, repeat=False):
    p = load(folder)
    before = correct(p)
    print("Groups before optical retry", 18 - before.count(None))
    j = first(p)
    with np.load(folder / "layer0.npz", allow_pickle=False) as pilots:
        dec = receiver(0, pilots["signals"][:5], pilots["pilots"])
    with np.load(folder / f"again{j}.npz", allow_pickle=False) as pair:
        assert set(pair.files) == {"original", "additional"}
        s = pair["original"]
        extra = s if repeat else pair["additional"]
    assert read_strip(dec, j, s) == p[j]
    extra_packets = read_strip(dec, j, np.mean([s, extra], axis=0))
    count = 0
    for lane, u in enumerate(extra_packets):
        if u is not None:
            assert p[j][lane] is None or p[j][lane] == u
            count += p[j][lane] is None
            p[j][lane] = u
    print("Strip", j, "new packets", count)
    after = correct(p)
    print("Groups after retry", 18 - after.count(None))
    if None in after:
        raise ValueError("Unrecoverable group")
    assert all(prev is None or prev == curr for prev, curr in zip(before, after))
    return b"".join(b"".join(row) for row in after)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("record", "check", "decode"))
    ap.add_argument("source", type=Path, nargs="?", default=DEMO)
    ap.add_argument("destination", type=Path, nargs="?")
    args = ap.parse_args()
    if args.command == "record":
        record()
    elif args.command == "decode":
        if not args.destination:
            ap.error("Provide capture directory and destination")
        data = decode(args.source)
        with args.destination.open("xb") as fp:
            fp.write(data)
        print("Bytes recovered", len(data))
    else:
        data = decode(args.source)
        assert data == (OUT / "layer_reference.bin").read_bytes()
        print("Exact bytes", len(data))
        try:
            decode(args.source, True)
        except ValueError as e:
            assert str(e) == "Unrecoverable group"
            print(
                "Duplicating the first observation left the group incomplete as expected"
            )
        else:
            raise AssertionError("Negative control unexpectedly passed")
