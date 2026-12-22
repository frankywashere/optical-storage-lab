"""Count exact matches, reconstruct from the accepted packets, and check complete groups."""

from pathlib import Path
from collections import defaultdict
import csv, math, sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
sys.path.insert(0, str(ROOT.parent))
import slow_outer


def capacity(p, widths):
    counts = [
        math.floor(2 * math.pi * r / (1596 * p))
        for r in range(24000000, 58000001 - 1920, 1920)
    ]
    n = sum(counts) // 367
    unit = sum(widths) * 18 * 177
    return n, round(n * unit / 1e9, 6), round((n * 99 // 100) * unit / 1e9, 6)


def read(name):
    with (OUT / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def csv_table(name, rows, create):
    if create:
        with (OUT / (name + ".csv")).open("w") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert read(name) == [{k: str(v) for k, v in row.items()} for row in rows]


def valid(r):
    m = r["missing"]
    if m == "-":
        m = ""
    assert m == "".join(sorted(set(m))) and set(m) <= set("012345678")
    assert 0 <= int(r["first"]) <= int(r["ok"]) == 9 - len(m)
    return m


def screen():
    a = read("taps")
    assert len(a) == len({(r["layer"], r["reg"], r["rows"]) for r in a}) == 24
    for L in ("0", "2"):
        best = max((r for r in a if r["layer"] == L), key=lambda x: float(x["mean"]))
        assert best["rows"] == "21" and float(best["reg"]) == 0.0001
    summaries = []
    for table, n in [("combined", 2), ("spread", 3), ("border", 4), ("rebalance", 4)]:
        trials = defaultdict(list)
        for row in read(table):
            trials[row["tag"]].append(row)
        assert len(trials) == n
        for tag, rows in trials.items():
            assert len(rows) == 16
            assert {(int(r["layer"]), int(r["strip"])) for r in rows} == {
                (L, j) for L in range(4) for j in range(4)
            }
            for key in ["pitch", "noise", "slow", "drift"]:
                assert len(set(r[key] for r in rows)) == 1
            hits = [0] * 4
            widths = [0] * 4
            seeds = set()
            for r in rows:
                L = int(r["layer"])
                seeds.add(int(r["seed"]) - (140, 141, 152, 255)[L])
                assert int(r["wrong"]) == 0 and widths[L] in (0, int(r["width"]))
                widths[L] = int(r["width"])
                hits[L] += 9 - len(valid(r))
            assert len(seeds) == 1
            p = int(r["pitch"])
            _, gb, res = capacity(p, widths)
            summaries.append(
                dict(
                    tag=tag,
                    table=table,
                    pitch=p,
                    GB=gb,
                    reserved_GB=res,
                    seed=seeds.pop(),
                    widths=" ".join(map(str, widths)),
                    scatter=r["noise"],
                    slow=r["slow"],
                    drift=r["drift"],
                    first=sum(int(a["first"]) for a in rows),
                    by_layer=" ".join(map(str, hits)),
                    correct=sum(hits),
                    total=144,
                    verified_bytes=sum(x * y for x, y in zip(hits, widths)),
                )
            )
    return summaries


from records import reload_packet


def verify_groups(config):
    rows = []
    for tag, (p, widths) in config.items():
        path = OUT / tag
        n, gb, res = capacity(p, widths)
        for L, w in enumerate(widths):
            log = read(tag + f"/log{L}")
            assert len(log) == 20
            packets = reload_packet(path, L, w)
            for j, r in enumerate(log):
                assert r["tag"] == tag and (
                    int(r["layer"]),
                    int(r["width"]),
                    int(r["j"]),
                ) == (L, w, j)
                attempts = list(map(int, r["attempts"].split()))
                assert (
                    attempts == sorted(attempts)
                    and len(attempts) <= 5
                    and attempts[0] == int(r["first"])
                    and attempts[-1] == int(r["ok"])
                )
                mask = valid(r)
                assert mask == "".join(
                    str(i)
                    for i, u in enumerate(packets[j * 9 : j * 9 + 9])
                    if u is None
                )
            decoded = slow_outer.decode(packets, 3, total=180, width=w)
            original = (path / f"file{L}.bin").read_bytes()
            assert len(original) == 177 * w
            expected = slow_outer.encode(
                [original[i : i + w] for i in range(0, len(original), w)],
                3,
                total=180,
                width=w,
            )
            assert all(
                x is None or x == y for x, y in zip(packets, expected, strict=True)
            )
            gaps = packets.count(None)
            assert (decoded is not None) == (gaps <= 3)
            if decoded is not None:
                assert b"".join(decoded) == original
            assert (
                slow_outer.decode([None] * 4 + expected[4:], 3, total=180, width=w)
                is None
            )
            assert (
                slow_outer.decode([None] * 3 + expected[3:], 3, total=180, width=w)
                == expected[:177]
            )
            history = [gaps]
            if gaps > 3:
                final = reload_packet(path, L, w, "boost")
                history = list(map(int, (path / f"clues{L}.txt").read_text().split()))
                assert (
                    history[0] == gaps
                    and history == sorted(history, reverse=True)
                    and history[-1] == final.count(None)
                )
                for was, now, ref in zip(packets, final, expected, strict=True):
                    assert (now is None or now == ref) and (was is None or now == was)
                decoded = slow_outer.decode(final, 3, total=180, width=w)
                assert (decoded is not None) == (history[-1] <= 3)
                if decoded is not None:
                    assert b"".join(decoded) == original
            rows.append(
                dict(
                    case=tag,
                    layer=L,
                    pitch=p,
                    width=w,
                    sets=n,
                    GB=gb,
                    reserved_GB=res,
                    first=sum(int(r["first"]) for r in log),
                    good=180 - gaps,
                    missing=gaps,
                    remaining_after_clues=history[-1],
                    history=" ".join(map(str, history)),
                    wrong=0,
                    group_ok=int(decoded is not None),
                    file_bytes_verified=0 if decoded is None else len(original),
                )
            )
    return rows


if __name__ == "__main__":
    build = sys.argv[1:] == ["build"]
    tests = screen()
    csv_table("comparison", tests, build)
    for r in tests:
        print(r["tag"], r["GB"], r["correct"], r["by_layer"])
    groups = verify_groups(
        {
            "original": (148, (684, 684, 676, 676)),
            "edge": (143, (688, 676, 688, 688)),
            "step": (148, (668, 664, 672, 672)),
            "push": (143, (676, 664, 680, 680)),
            "reserve": (148, (648, 648, 656, 656)),
            "higher": (148, (664, 656, 660, 660)),
            "normal": (143, (672, 664, 664, 664)),
        }
    )
    csv_table("groups", groups, build)
    for r in groups:
        print(
            r["case"],
            r["GB"],
            r["layer"],
            r["good"],
            r["group_ok"],
            r["file_bytes_verified"],
        )
    print(
        "Checked projections, masks, accepted packets, erasure limits and recoveries."
    )
