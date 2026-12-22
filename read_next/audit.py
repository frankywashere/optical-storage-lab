"""Independent geometry and packet accounting for the dual-position simulations."""

from pathlib import Path
from collections import Counter, defaultdict
import math, csv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
TRIALS = dict(
    side=24,
    combine=28,
    guard=4,
    proof=4,
    room=2,
    faint=2,
    paired=8,
    check=4,
    header=4,
    confirm=4,
    rescue=1,
    panel=24,
    drift=12,
    recenter=12,
    unseen=8,
    fallback=12,
    hybrid=12,
    validation=4,
)


def load(stem):
    with (OUT / (stem + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def gb(r):
    group = int(r["pitch"]) * 160 * 12 * (1530 + 10 + 4 * int(r["marker"])) * 127
    n = math.floor(math.pi * (58**2 - 24**2) * 1e12 / group)
    return 4 * n * 118 * 9 * int(r["width"]) / 1e9


def audit():
    records = {k: load(k) for k in TRIALS}
    for trial, n in TRIALS.items():
        cases = records[trial]
        assert len(cases) == n, (trial, len(cases), n)
        combinations = set()
        for r in cases:
            assert r["profile"] == "nominal" and r["marker"] in ("12", "14", "20")
            key = tuple(
                r.get(k)
                for k in (
                    "mid",
                    "seed",
                    "pitch",
                    "width",
                    "marker",
                    "looks",
                    "shift",
                    "rule",
                    "drift_nm",
                )
            )
            assert key not in combinations
            combinations.add(key)
            assert abs(float(r["projected"]) - gb(r)) < 1e-8
            assert int(r["wrong"]) == int(r["clips"]) == 0
            nstrip = int(r["strips"])
            n = 9 * nstrip
            assert 0 <= int(r["basic"]) <= int(r["final"]) <= int(r["packets"]) == n
            missed = list(map(int, r["losses"].split()))
            assert min(missed) >= 0 and max(missed) <= nstrip and len(missed) == 9
            assert sum(missed) == n - int(r["final"])
            assert int(r["groups"]) == (
                sum(m <= 2 for m in missed) if nstrip == 120 else -1
            )
            assert 0 <= float(r["ber"]) <= 1 and float(r["score"]) <= 1
            if "estimated" in r:
                pred = list(map(int, r["estimated"].split()))
                assert len(pred) == int(r.get("retried", nstrip)) and all(
                    abs(x) <= 15 for x in pred
                )
    for a, b in zip(records["drift"], records["recenter"], strict=True):
        assert all(
            a[k] == b[k]
            for k in (
                "mid",
                "seed",
                "width",
                "pitch",
                "marker",
                "rule",
                "looks",
                "shift",
                "drift_nm",
            )
        )
    assert Counter(x["layer"] for x in records["panel"]) == {
        str(i): 6 for i in range(4)
    }
    assert not set(x["mid"] for x in records["proof"]) & set(
        x["mid"] for x in records["panel"]
    )
    rescue = records["rescue"][0]
    ref = next(r for r in records["panel"] if r["mid"] == rescue["mid"])
    for group in [
        (ref, rescue),
        *zip(records["check"][2:], records["header"][2:], strict=True),
    ]:
        a, b = group
        assert all(
            a[k] == b[k]
            for k in (
                "mid",
                "width",
                "pitch",
                "seed",
                "rule",
                "ber",
                "basic",
                "marker",
                "looks",
                "shift",
            )
        )
        assert int(a["final"]) <= int(b["final"])
    for old, new in zip(records["fallback"], records["hybrid"], strict=True):
        assert all(
            old[k] == new[k]
            for k in (
                "mid",
                "seed",
                "pitch",
                "marker",
                "width",
                "basic",
                "rule",
                "looks",
                "drift_nm",
                "shift",
                "ber",
            )
        )
        assert int(new["final"]) >= int(old["final"])
    assert not set(x["seed"] for x in records["confirm"]) & {
        x["seed"] for trial, rows in records.items() if trial != "confirm" for x in rows
    }
    assert not set(x["seed"] for x in records["validation"]) & {
        x["seed"]
        for trial, rows in records.items()
        if trial != "validation"
        for x in rows
    }
    assert all(
        r["rule"] == "0.70"
        and r["drift_nm"] == "moving"
        and r["strips"] == "120"
        and r["width"] == "616"
        and r["pitch"] == "155"
        and r["looks"] == "64"
        and r["marker"] == "14"
        for r in records["validation"]
    )
    pairs = records["paired"]
    for a, b in zip(pairs[::2], pairs[1::2], strict=True):
        assert all(
            a[k] == b[k] for k in ("mid", "seed", "looks", "width", "rule", "marker")
        )
        assert [int(a["shift"]), int(b["shift"])] == [0, 25]
    section = defaultdict(list)
    for trial, rows in records.items():
        for r in rows:
            if trial in ("room", "faint", "rescue"):
                continue
            keys = (
                ("pitch", "width", "shift", "looks", "rule")
                if trial in ("side", "combine")
                else ("shift",)
                if trial == "paired"
                else ("drift_nm",)
                if "drift_nm" in r
                else ()
            )
            section[trial, " ".join(k + "=" + r[k] for k in keys)].append(r)
    for t in ("room", "faint"):
        rows = records[t] + records["proof"][2:]
        assert [r["layer"] for r in rows] == list("0123")
        assert all(
            r["width"] == "616"
            and r["marker"] == "14"
            and r["pitch"] == "155"
            and r["looks"] == "64"
            for r in rows
        )
        for i, r in enumerate(rows):
            assert r["rule"] == ("0.70" if i >= 2 or t == "faint" else "soft")
            assert r["seed"] == records["proof"][i]["seed"]
        section[t, "includes unchanged layers 2 and 3 of proof"] = rows
    summary = []
    for (trial, config), rows in section.items():
        assert len(rows) % 4 == 0
        assert len(set((r["layer"], r["mid"]) for r in rows)) == len(rows)
        assert Counter(r["layer"] for r in rows) == {
            str(i): len(rows) // 4 for i in range(4)
        }

        def total(key):
            return sum(int(r[key]) for r in rows)

        islong = all(r["strips"] == "120" for r in rows)
        summary.append(
            dict(
                test=trial,
                settings=config,
                attempt_GB=round(sum(map(gb, rows)) / len(rows), 4),
                first=total("basic"),
                final=total("final"),
                packets=total("packets"),
                slips=total("slips"),
                groups=total("groups") if islong else "",
                recovered_group_bytes=sum(
                    118 * int(r["width"]) * int(r["groups"]) for r in rows
                )
                if islong
                else "",
            )
        )
    with (OUT / "summary.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    notes = [
        f"Verified {sum(TRIALS.values())} result rows and {len(summary)} summaries.",
        "Checked capacity after timing, calibration and parity, matched trial inputs, group erasures and recovered counts.",
        "Long layouts reuse unchanged layers. Never sum parallel trials as independent evidence.",
        "No incorrect accepted packets or clipped commands reported. These checks are on saved simulation records.",
    ]
    text = "\n".join(notes) + "\n"
    (OUT / "verification.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    audit()
