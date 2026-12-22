"""Replay archived optical erasures with fresh packet bytes, without re-simulating optics."""

from pathlib import Path
from functools import lru_cache
import math, csv, sys, random
from itertools import product

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import slow_outer as fec


def read(path):
    with (HERE.parent / path).open() as f:
        return list(csv.DictReader(f))


def output(name, rows):
    with (HERE / (name + ".csv")).open("w") as h:
        w = csv.DictWriter(h, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dimensions(mode, n):
    if mode == "lanes":
        return 9 * n, 120, 2
    if mode in ("fold", "skew"):
        return 6 * n, 180, 3
    if mode in ("pair", "pair3", "straight"):
        assert n == 2
        return 9, 240, 3 if mode == "pair3" else 4
    if mode == "triple":
        assert n == 3
        return 18, 180, 3
    raise ValueError(mode)


def locate(mode, r, i, j):
    """Physical region, packet lane, strip to code group and code position."""
    if mode == "lanes":
        return 9 * r + i, j
    if mode in ("fold", "skew"):
        k = i // 3
        family = (i % 3 + (k if mode == "skew" else 0)) % 3
        return 6 * r + family + 3 * ((j + k) % 2), 3 * (j // 2) + k
    if mode in ("pair", "pair3", "straight"):
        return (i + (0 if mode == "straight" else 3 * r)) % 9, 2 * j + r
    if mode == "triple":
        return 2 * ((i + 3 * r) % 9) + j % 2, 3 * (j // 2) + r
    raise ValueError(mode)


@lru_cache(None)
def encoded(mode, n, width):
    g, t, p = dimensions(mode, n)
    # Giving every physical payload packet the same source across equal-rate
    # layouts isolates erasure protection. Parity values can change.
    rng = random.Random(719224 + n + width)
    data = [[None] * (t - p) for _ in range(g)]
    used = set()
    for r in range(n):
        for j in range(120):
            for i in range(9):
                u, v = locate(mode, r, i, j)
                assert (u, v) not in used and 0 <= u < g and 0 <= v < t
                used.add((u, v))
                if mode != "pair3":
                    assert (v < t - p) == (j < 118)
                if v < t - p:
                    data[u][v] = rng.randbytes(width)
    assert len(used) == g * t
    return data, [fec.encode(a, parity=p, total=t, width=width) for a in data]


def replay(mode, masks, width):
    n = len(masks)
    data, sent = encoded(mode, n, width)
    received = [a.copy() for a in sent]
    g, t, p = dimensions(mode, n)
    for r, mask in enumerate(masks):
        for i, j in mask:
            assert 0 <= i < 9 and 0 <= j < 120
            u, v = locate(mode, r, i, j)
            assert received[u][v] is not None
            received[u][v] = None
    erased = [a.count(None) for a in received]
    got = [fec.decode(a, parity=p, total=t, width=width) for a in received]
    for a, b, k in zip(got, data, erased, strict=True):
        if k <= p:
            assert a == b
        else:
            assert a is None
    ok = sum(a is not None for a in got)
    return dict(
        mode=mode,
        regions=n,
        width=width,
        parity_packets=g * p,
        erased=sum(erased),
        worst_group=max(erased),
        good=ok,
        groups=g,
        complete=int(ok == g),
        exact_bytes=ok * (t - p) * width,
        loads=" ".join(map(str, erased)),
    )


def exact_trials():
    sources = [
        "joint_next/protected.csv",
        "density_next/results/blocks.csv",
        "density_next/results/woven.csv",
        "density_next/results/hard170.csv",
    ]
    for src in sources:
        for row in read(src):
            mask = {
                (int(k.split("/")[0]), int(k.split("/")[1]))
                for k in row["erased"].split()
            }
            assert (
                len(mask) == int(row["missing"])
                and int(row["wrong"]) == int(row["silent"]) == 0
            )
            for mode in ("lanes", "fold", "skew"):
                result = replay(mode, [mask], int(row["user"]))
                if mode == "lanes":
                    assert result["good"] == int(row["ok_lanes"])
                yield dict(
                    source=src,
                    mid=row["mid"],
                    profile=row.get("reader", row.get("profile")),
                    **result,
                )


def archived_counts():
    for label, first in [
        ("proof", "proof"),
        ("room", "room"),
        ("faint", "faint"),
        ("validation", "validation"),
    ]:
        rows = read("read_next/results/" + first + ".csv")
        # room and faint changed layers 0,1 only. They retained the layers 2,3 from proof.
        if len(rows) == 2:
            rows += read("read_next/results/proof.csv")[2:]
        for a in rows:
            counts = list(map(int, a["losses"].split()))
            assert sum(counts) == 1080 - int(a["final"])
            yield "read_next/" + label, int(a["mid"]), counts, int(a["groups"])
    for a in read("adaptive_next/results/limit.csv"):
        counts = list(map(int, a["retry_losses"].split()))
        assert sum(counts) == 1080 - int(a["joint"])
        yield (
            "adaptive_next/" + a["case"],
            int(a["mid"]),
            counts,
            int(a["retry_groups"]),
        )


def status(mode, counts):
    if mode == "lanes":
        return "pass" if max(counts) <= 2 else "fail"
    # An entire lane can only land in its two groups. Each half holds at most
    # 60 erasures. The 3-erasure budget makes any pair total over 6 fatal.
    totals = [0] * 3
    for i, e in enumerate(counts):
        totals[locate(mode, 0, i, 0)[0] % 3] += e
    if max(totals) > 6:
        return "fail"
    if max(totals) <= 3:
        return "pass"
    return "unknown"


def count_trials():
    for source, mid, counts, ok in archived_counts():
        assert len(counts) == 9 and sum(x <= 2 for x in counts) == ok
        yield dict(
            source=source,
            mid=mid,
            lane_counts=" ".join(map(str, counts)),
            missing=sum(counts),
            old_good_groups=ok,
            lanes=status("lanes", counts),
            fold=status("fold", counts),
            skew=status("skew", counts),
        )


def synthetic():
    # THESE ARE CONSTRUCTED TESTS. No archive supplies the strip numbers here.
    triple = {(i, j) for i in (6, 7, 8) for j in (10, 11, 12)}
    concentrated = {(i, j) for i in (6, 7, 8) for j in (0, 2, 4)}
    adjacent = {(0, 3), (0, 4), (0, 5), (0, 6)}
    even = {(0, j) for j in (0, 2)} | {(5, j) for j in (1, 3)}
    collision = {(0, 0), (0, 2), (3, 1), (3, 3)}
    stripe = {(u, v) for u in range(9) for v in (118, 119)}
    complement = {(i, j) for i in (3, 4, 5) for j in (10, 11, 12)}
    examples = [
        ("three_adjacent", triple),
        ("three_even", concentrated),
        ("four_on_lane", adjacent),
        ("skew_collision", even),
        ("fold_collision", collision),
        ("two_whole_strips", stripe),
    ]
    for label, mask in examples:
        for mode in ("lanes", "fold", "skew"):
            yield dict(example=label, **replay(mode, [mask], 616))
    cases = [
        ("same_triple_twice", [triple, triple]),
        ("shifted_triple", [triple, complement]),
        ("one_lane_four", [adjacent, set()]),
        ("pooled_collision", [{(0, 0), (0, 1), (0, 2)}, {(6, 0), (6, 1)}]),
        ("two_whole_strips_twice", [stripe, stripe]),
        ("repeated_three_regions", [triple] * 3),
    ]
    for label, masks in cases:
        for mode in (
            ("lanes", "straight", "pair", "pair3")
            if len(masks) == 2
            else ("lanes", "triple")
        ):
            yield dict(example=label, **replay(mode, masks, 616))


def partitions():
    # Only three lost lane counts survive in room #141. Enumerate all ways
    # their losses can split between even and odd strips in six-group layouts.
    for even in product(range(4), repeat=3):
        mask = set()
        for i, k in enumerate(even):
            mask.update((6 + i, 2 * t) for t in range(k))
            mask.update((6 + i, 2 * t + 1) for t in range(3 - k))
        for mode in ("fold", "skew"):
            yield dict(
                even_counts=" ".join(map(str, even)), **replay(mode, [mask], 616)
            )


def geometry():
    for mode, n in [
        ("lanes", 1),
        ("skew", 1),
        ("pair", 2),
        ("pair3", 2),
        ("triple", 3),
    ]:
        g, t, p = dimensions(mode, n)
        for probes in sorted({7, 7 * n}):
            strips = n * 120 + probes
            sets = math.floor(
                math.pi * (58**2 - 24**2) * 1e12 / (160 * 155 * 12 * 1596 * strips)
            )
            yield dict(
                mode=mode,
                regions=n,
                training=probes,
                strips=strips,
                groups=g,
                length=t,
                checks=p,
                total_checks=p * g,
                body=g * (t - p),
                bytes_region=g * (t - p) * 616,
                sets_layer=sets,
                gb=sets * 4 * g * (t - p) * 616 / 1e9,
            )


def main():
    output("archive", list(exact_trials()))
    output("bounds", list(count_trials()))
    output("controls", list(synthetic()))
    output("partitions", list(partitions()))
    output("geometry", list(geometry()))


if __name__ == "__main__":
    main()
