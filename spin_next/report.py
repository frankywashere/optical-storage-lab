"""Summarize saved speed probes and independently validate a four-layer recovery."""

from pathlib import Path
import csv, sys
from collections import defaultdict

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sprint_next.audit import verify, PER, read


def write(name, data):
    with (HERE / name).open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)


def summarize():
    groups = defaultdict(list)
    for src in ("strips.csv", "extra.csv", "clock.csv"):
        for r in read(HERE / src):
            assert len(r["mask"]) == 9 and r["mask"].count("1") == int(r["correct"])
            groups[r["test"]].append(r)
    table = []
    for test, rows in groups.items():
        assert len(rows) == 48
        assert {(int(r["layer"]), int(r["strip"])) for r in rows} == {
            (i, j * 2 + s)
            for i in range(4)
            for j in (0, 35, 71, 107, 143, 179)
            for s in (0, 1)
        }
        n = [int(r["reads"]) for r in rows[::12]]
        per = [
            sum(int(r["correct"]) for r in rows if int(r["layer"]) == i)
            for i in range(4)
        ]
        x = float(rows[0]["speed"])
        row = dict(
            test=test,
            speed=x,
            read_power=float(rows[0]["power"]),
            bandwidth=float(rows[0]["band"]),
            passes="/".join(map(str, n)),
            initial_hours=round(24 * PER * 365 * sum(n) / x, 2),
            initial_packets=sum(per),
            out_of=432,
            L0=per[0],
            L1=per[1],
            L2=per[2],
            L3=per[3],
            max_slips=max(int(r["slips"]) for r in rows),
        )
        table.append(row)
        print(test, sum(per), row["initial_hours"], row["max_slips"])
    assert len(table) == 21
    write("comparison.csv", table)


if __name__ == "__main__":
    summarize()
    if "screen" not in sys.argv:
        layers, total, _ = verify(HERE / "full", "steady")
        assert total["verified_bytes"] == 8729640
        for r in [*layers, total]:
            r["speed"] = 1.1
            r["scan_days"] = round(
                PER * (r["data_visits"] + r["pilot_visits"]) / 1.1, 6
            )
        for k in ("days", "days_separate_pilots"):
            del total[k]
        write("recovery.csv", [total])
        write("layers.csv", layers)
        print(total)
