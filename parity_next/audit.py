"""Run against saved tables only. No optics or numerical dependencies."""

import math, csv, itertools
from pathlib import Path

root = Path(__file__).resolve().parent


def rows(name):
    with (root / name).open() as fp:
        return list(csv.DictReader(fp))


def numbers(r, key):
    return list(map(int, r[key].split()))


a = rows("archive.csv")
b = rows("bounds.csv")
c = rows("controls.csv")
d = rows("partitions.csv")
e = rows("geometry.csv")
assert list(map(len, (a, b, c, d, e))) == [72, 24, 40, 128, 8]
for r in a + c + d:
    checks = int(r["parity_packets"])
    g, n = int(r["groups"]), int(r["regions"])
    assert checks == 18 * n or r["mode"] == "pair3" and checks == 27
    assert checks % g == 0 and 1080 * n % g == 0
    load = numbers(r, "loads")
    assert (
        len(load) == g
        and max(load) == int(r["worst_group"])
        and sum(load) == int(r["erased"])
    )
    success = sum(k <= checks // g for k in load)
    assert success == int(r["good"]) and int(r["complete"]) == (g == success)
    assert success * (1080 * n - checks) // g * int(r["width"]) == int(r["exact_bytes"])
for r in a:
    hits = [
        x
        for x in rows("../" + r["source"])
        if x["mid"] == r["mid"] and x.get("reader", x.get("profile")) == r["profile"]
    ]
    assert len(hits) == 1
    loads = [0] * int(r["groups"])
    for item in hits[0]["erased"].split():
        lane, j = map(int, item.split("/"))
        if r["mode"] == "lanes":
            k = lane
        else:
            table = (
                [0, 1, 2, 3, 4, 5, 0, 1, 2]
                if r["mode"] == "fold"
                else [0, 1, 2, 4, 5, 3, 2, 0, 1]
            )
            k = (table[lane] + 3 * j) % 6
        loads[k] += 1
    assert loads == numbers(r, "loads")
    if r["mode"] == "lanes":
        assert int(r["good"]) == int(hits[0]["ok_lanes"])
for r in b:
    m = numbers(r, "lane_counts")
    assert (
        len(m) == 9
        and sum(m) == int(r["missing"])
        and sum(k <= 2 for k in m) == int(r["old_good_groups"])
    )
    assert r["lanes"] == ("pass" if max(m) <= 2 else "fail")
    for mode, idx in [
        ("fold", [(0, 3, 6), (1, 4, 7), (2, 5, 8)]),
        ("skew", [(0, 5, 7), (1, 3, 8), (2, 4, 6)]),
    ]:
        worst = max(sum(m[j] for j in q) for q in idx)
        assert r[mode] == (
            "pass" if worst <= 3 else "unknown" if worst <= 6 else "fail"
        )
for mode in ("fold", "skew"):
    assert {tuple(numbers(r, "even_counts")) for r in d if r["mode"] == mode} == set(
        itertools.product(range(4), repeat=3)
    )
assert all(
    int(r["erased"]) == 9 and int(r["exact_bytes"]) == 654192 and int(r["complete"])
    for r in d
)
case = {(r["example"], r["mode"]): int(r["complete"]) for r in c}
for mode in ("fold", "skew"):
    assert (
        case[(mode + "_collision", mode)] == 0
        and case[(mode + "_collision", "lanes")] == 1
    )
assert case["same_triple_twice", "pair"] == 1 and case["shifted_triple", "pair"] == 0
assert (
    case["two_whole_strips_twice", "pair"] == 1
    and case["two_whole_strips_twice", "pair3"] == 0
)
for r in e:
    total = int(r["strips"])
    assert total == int(r["regions"]) * 120 + int(r["training"])
    area = math.pi * (58**2 - 24**2) * 1e12
    sets = int(area / (total * 160 * 155 * 12 * (1530 + 14 * 4 + 10)))
    assert sets == int(r["sets_layer"])
    user = (int(r["regions"]) * 120 * 9 - int(r["total_checks"])) * 616
    assert user == int(r["bytes_region"]) and math.isclose(
        4 * user * sets / 1e9, float(r["gb"]), abs_tol=1e-9
    )
print(
    "Passed 72 archived mask tests, 24 bounds, 40 controlled cases, 128 partitions and eight geometry checks."
)
