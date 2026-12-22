"""Independent capacity accounting, frame mapping and replay of saved erasure positions."""

import csv
from collections import defaultdict
import math
import numpy as np
from packtest import f, select, OUT, jobs, MARKERS
from protect import tasks, contents, restore
from weave import Weave
from crosscheck import cases


def table(name):
    with (OUT / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def gb(space, size, span, marker=20, parity=0):
    # mm² to nm², one physical layer. One group has 120 data/parity strips and 7 references.
    area = math.pi * (58**2 - 24**2) * 1e12
    sites = 12 * (510 * span + 4 * marker + 10)
    groups = math.floor(area / (sites * 160 * space * 127))
    return groups * 4 * (120 - parity) * 3 * span * size / 1e9


def geometry():
    for length in MARKERS:
        select(length)
        for frame in [f.Frame(1), f.Frame(3), Weave(3)]:
            marks = np.zeros(frame.shape, int)
            for i, s in enumerate(frame.slices):
                assert marks[s].shape == (12, 170)
                marks[s] += 1
            assert marks.max() == 1 and marks.sum() == len(frame.slices) * 2040
            for p in frame.anchors:
                assert marks[:, p : p + length].sum() == 0
            assert frame.anchors[0] * 4 - 20 >= 0
            assert (
                frame.anchors[-1] * 4 - 2 + 18 + len(f.reference(165))
                <= frame.shape[1] * 4
            )
        assert np.array_equal(f.Frame(3).keep, Weave(3).keep)
    select(20)
    # Verify the exact triplet permutation in the middle of one timing interval.
    frame = Weave(3)
    labels = np.zeros(frame.shape, int)
    for i, s in enumerate(frame.slices):
        labels[s] = i + 1
    for j, base in enumerate(frame.anchors[:-1] + 20):
        assert np.array_equal(
            labels[0, base : base + 510], np.tile(np.arange(1, 4) + 3 * j, 170)
        )
    print("Marker boundaries, interleaving and packet shapes pass")


def tally():
    groups = defaultdict(list)
    pairs = {}
    for name in [
        "screen",
        "edge",
        "panel",
        "fine",
        "shift",
        "retry",
        "mix_shift",
        "mix_fine",
        "mix_panel",
        "boundary",
        "move170",
    ]:
        if name == "move170":
            from final_pitch import shift_cases

            ts = shift_cases()
        elif name == "boundary":
            from boundary import cases as boundary_jobs

            ts = boundary_jobs()
        elif name.startswith("mix_"):
            ts = cases(name[4:])
        elif name == "retry":
            ts = (a for a in jobs("shift") if a[2] != 190)
        else:
            ts = jobs(name)
        rows = table(name)
        index = 0
        for mid, profile, pitch, size, span, m, n, seed, fine, offset in ts:
            modes = ["sync"]
            if offset:
                modes.append("side" if name == "shift" else "retry")
            for mode in modes:
                r = rows[index]
                index += 1
                assert (
                    r["mode"] == mode
                    and r["profile"] == profile
                    and int(r["mid"]) == mid
                )
                assert (
                    int(r["pitch"]) == pitch
                    and int(r["marker"]) == m
                    and int(r["user"]) == size - 4
                )
                assert (
                    int(r["span"]) == span
                    and int(r["seed"]) == seed
                    and int(r["fine"]) == fine
                )
                assert int(r["files"]) == n * 3 * span and float(r["radial"]) == offset
                assert int(r["wrong"]) == 0
                assert math.isclose(
                    gb(pitch, size - 4, span, m), float(r["gb"]), abs_tol=1e-10
                )
                pair = mid, pitch, seed, offset
                if name == "shift" and mode == "sync":
                    pairs[pair] = (r["ber"], r["exact"])
                if name == "retry" and mode == "sync":
                    assert pairs[pair] == (r["ber"], r["exact"])
                groups[
                    name, profile, pitch, size - 4, span, m, abs(offset), mode
                ].append(r)
        assert index == len(rows)
        print(name, index, "rows")
    with (OUT / "summary.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(
            "test profile pitch user span marker abs_shift mode GB_without_outer_parity models exact packets slips clips raw_ber".split()
        )
        for k, rows in groups.items():

            def count(col):
                return sum(int(r[col]) for r in rows)

            ber = sum(float(r["ber"]) * int(r["files"]) for r in rows) / count("files")
            writer.writerow(
                [
                    *k,
                    rows[0]["gb"],
                    len(set(r["mid"] for r in rows)),
                    count("exact"),
                    count("files"),
                    count("slips"),
                    count("clips"),
                    ber,
                ]
            )


def outer():
    for name in ["blocks", "woven", "hard170"]:
        expected = [
            t for t in tasks("blocks") if name == "blocks" or t[1] == "buffered"
        ]
        if name == "hard170":
            from final_pitch import groups

            expected = list(groups())
        for task, r in zip(expected, table(name), strict=True):
            mid, profile, pitch, size, seed = task
            width = size - 4
            assert int(r["mid"]) == mid and int(r["seed"]) == seed
            assert (
                profile == r["profile"]
                and int(r["user"]) == width
                and int(r["pitch"]) == pitch
            )
            assert (
                int(r["bytes_checked"]) == 9 * 118 * width and int(r["packets"]) == 1080
            )
            assert math.isclose(
                float(r["protected_gb"]), gb(pitch, width, 3, 20, 2), abs_tol=1e-10
            )
            assert int(r["wrong"]) == int(r["silent"]) == 0
            truth, received = contents(seed, width)
            # Replay only the erasure code. Reconstruct the exact saved missing positions.
            for label in r["erased"].split():
                lane, pos = map(int, label.split("/"))
                assert received[lane][pos] is not None
                received[lane][pos] = None
            recovered = restore(received, width)
            assert sum(a.count(None) for a in received) == int(r["missing"])
            assert max(a.count(None) for a in received) == int(r["max_in_lane"])
            assert sum(x == y for x, y in zip(truth, recovered)) == int(r["ok_lanes"])
            print(
                name,
                profile,
                mid,
                "missing",
                r["missing"],
                "recovered lanes",
                r["ok_lanes"],
                "of 9",
            )
    raw, tx = contents(150987, 456)
    for row in tx:
        row[4] = row[85] = None
    assert restore(tx, 456) == raw
    tx[0][20] = None
    assert restore(tx, 456)[0] is None
    print("Two erased strips reconstructed. Three in one lane rejected.")


if __name__ == "__main__":
    geometry()
    tally()
    outer()
