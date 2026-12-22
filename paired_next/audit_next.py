"""Recount saved results and independently check formats, exact capacity and controls."""

import csv
import math
from collections import defaultdict
from framed import MAP, OUT
from sweep import jobs
import replay_next

RUNS = (
    "screen whole limits side fine long combine stretch match confirm extended".split()
)


def recalc(r):
    # Divide usable annular area, in square nm, by one full group's footprint.
    per_layer = math.pi * (58**2 - 24**2) * 1e12
    n = int(r["span"])
    h = int(r["height"])
    pitch = int(r["pitch"])
    cols = 510 * n + 4 * 20 + 2 * 5
    sites = 12 * h * cols
    overhead = 2 if r["kind"] in ("probe", "soft") else 0
    assert int(r["extra"]) == overhead
    groups = math.floor(per_layer / (160 * pitch * sites * (125 + overhead)))
    raw = 765
    ecc = {"dense": 117, "buffered": 157, "stress": 297}[r["profile"]]
    payload = raw - 8 - 4 - ecc
    assert payload == int(r["user"])
    return groups * 4 * 120 * 3 * n * h * payload / 1e9


def checks():
    collect = defaultdict(list)
    shared = {}
    for name in RUNS:
        with (OUT / (name + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        idx = 0
        for task in jobs(name):
            controls = task.get("controls", True)
            modes = ["sync", "perfect", "lost"] if controls else ["sync"]
            if task.get("side"):
                modes.append("side")
            for mode in modes:
                r = rows[idx]
                idx += 1
                for k in ["mid", "seed", "profile", "kind"]:
                    assert r[k] == str(task[k])
                assert r["mode"] == mode
                assert int(r["layer"]) == MAP[task["mid"]]["layer"]
                assert int(r["fine"]) == task.get("fine", False)
                assert int(r["span"]) == task.get("span", 1)
                assert int(r["height"]) == task.get("height", 1)
                assert float(r["radial"]) == task.get("radial", 0)
                assert float(r["bow"]) == task.get("bow", 0.03)
                assert int(r["files"]) == task["n"] * 3 * int(r["span"]) * int(
                    r["height"]
                )
                assert int(r["headers"]) == (task["n"] + 5) * 12 * 4 * int(
                    r["looks"]
                ) * int(r["height"])
                assert 0 <= int(r["exact"]) <= int(r["files"]) and int(r["wrong"]) == 0
                assert 0 <= float(r["ber"]) <= 1 and math.isclose(
                    recalc(r), float(r["gb"]), abs_tol=1e-10
                )
                if mode == "side":
                    assert len(r["choice"].split()) == task["n"]
                if r.get("powers"):
                    levels = list(map(float, r["powers"].split()))
                    assert len(levels) == (16 if int(r["extra"]) else 8)
                    for start in range(0, len(levels), 8):
                        block = levels[start : start + 8]
                        assert (
                            block[0] == 0
                            and len(set(block)) == 8
                            and sorted(block) == block
                        )
                    if int(r["extra"]):
                        assert max(levels) <= 1.6
                if (
                    name in ("limits", "side")
                    and mode == "sync"
                    and r["span"] == r["height"] == "1"
                    and r["bow"] == "0.03"
                ):
                    key = r["profile"], r["mid"], r["radial"]
                    scores = r["seed"], r["ber"], r["exact"]
                    if name == "limits":
                        shared[key] = scores
                    elif float(r["radial"]) >= 0:
                        assert shared[key] == scores
                keys = [
                    "profile",
                    "kind",
                    "mode",
                    "span",
                    "height",
                    "fine",
                    "bow",
                    "radial",
                    "gb",
                ]
                collect[(name, *(r[k] for k in keys))].append(r)
        assert idx == len(rows)
        print(name, len(rows), "rows checked")
    with (OUT / "summary.csv").open("w") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "test",
                *keys,
                "models",
                "packets",
                "exact",
                "wrong",
                "raw_ber",
                "bytes_checked",
                "clips",
                "failed_ids",
            ]
        )
        for key, rows in collect.items():

            def total(k):
                return sum(int(r[k]) for r in rows)

            bad = " ".join(r["mid"] for r in rows if r["exact"] != r["files"])
            ber = sum(float(r["ber"]) * int(r["files"]) for r in rows) / total("files")
            out.writerow(
                [
                    *key,
                    len(rows),
                    total("files"),
                    total("exact"),
                    total("wrong"),
                    ber,
                    total("files") * int(rows[0]["user"]),
                    total("clips"),
                    bad,
                ]
            )
    replay_next.test()
    print("Saved counts, paired controls and capacity checks passed")


if __name__ == "__main__":
    checks()
