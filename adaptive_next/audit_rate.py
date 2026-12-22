"""Recompute geometry and outcomes independently of the optical channel."""

from pathlib import Path
from collections import defaultdict, Counter
import math, csv

OUT = Path(__file__).resolve().parent / "results"


def load(s):
    with (OUT / (s + ".csv")).open() as f:
        return list(csv.DictReader(f))


def get_mode(profile, q):
    base, margin = (596, 0.075) if profile == "nominal" else (456, 0.11)
    return min(3, max(0, math.floor(((q - margin) * 765 - 12 - base) / 20)))


def projection(pitch, width):
    area = math.pi * (58**2 - 24**2) * 10**12
    return (
        math.floor(area / (160 * pitch * 12 * 1620 * 127)) * 4 * 118 * 9 * width / 1e9
    )


def audit():
    sizes = dict(
        compare=36,
        panel=96,
        fine=12,
        full=8,
        combined=16,
        seek=4,
        extra=48,
        replay=4,
        limit=8,
        split=4,
        transfer=48,
    )
    assert len(load("pilots")) == 19
    assert load("record") == load("split")
    tallies = defaultdict(list)
    for name, want in sizes.items():
        rows = load(name)
        assert len(rows) == want, (name, len(rows), want)
        assert (
            len({(r["case"], r["pitch"], r["mid"], r.get("policy")) for r in rows})
            == want
        )
        for r in rows:
            case = r["case"]
            pitch, mode, width, n = map(
                int, (r["pitch"], r["mode"], r["width"], r["packets"])
            )
            rule = r.get("policy", "adaptive")
            assert case in ("nominal", "stress") and mode in range(4)
            assert width == (596 if case == "nominal" else 456) + 20 * mode
            q = (
                float(r["score"])
                if "score" in r
                else min(float(r["score1"]), float(r["score2"]))
            )
            m = get_mode(case, q)
            if "predicted" in r:
                assert m == int(r["predicted"])
            assert mode == (m if rule == "adaptive" else int(rule))
            assert abs(float(r["gb_equiv"]) - projection(pitch, width)) < 1e-8
            assert int(r["clips"]) == 0 and all(
                int(r.get(k, 0)) == 0 for k in ("wrong", "wrong0", "wrong1")
            )
            direct = int(r.get("first", r.get("exact")))
            final = int(r.get("joint", r.get("exact")))
            assert (
                n
                == dict(
                    compare=36,
                    panel=45,
                    fine=36,
                    full=1080,
                    combined=72,
                    seek=72,
                    extra=36,
                    replay=9,
                    limit=1080,
                    split=1080,
                    transfer=36,
                )[name]
            )
            assert 0 <= direct <= final <= n
            assert int(r["detected"]) == mode or (
                int(r["detected"]) == -1 and not final
            )
            for k, t, g in [
                ("erased", final, "ok_groups"),
                ("retry_losses", final, "retry_groups"),
                ("basic_losses", direct, "basic_groups"),
            ]:
                if k in r:
                    a = list(map(int, r[k].split()))
                    assert len(a) == 9 and sum(a) == n - t
                    assert max(a) <= n // 9 and min(a) >= 0
                    if n == 1080:
                        assert sum(v <= 2 for v in a) == int(r[g])
            if name in ("split", "transfer"):
                assert pitch == (
                    (155, 155, 160, 160)[int(r["layer"])] if case == "nominal" else 165
                )
                if case == "nominal":
                    pitch = "155/160"
            tallies[name, case, pitch, rule].append(r)
    for a, b in zip(
        [x for x in load("combined") if x["pitch"] == "155"], load("seek"), strict=True
    ):
        for key in ["mid", "seed", "score", "mode", "pitch", "width"]:
            assert a[key] == b[key]
        assert int(b["joint"]) >= int(a["joint"])
    for name in (
        "full",
        "limit",
        "extra",
        "panel",
        "replay",
        "seek",
        "combined",
        "split",
        "transfer",
    ):
        for k, rows in tallies.items():
            if k[0] == name:
                assert Counter(r["layer"] for r in rows) == {
                    str(i): len(rows) // 4 for i in range(4)
                }
    assert {x["mid"] for x in load("panel")} == {x["mid"] for x in load("extra")}
    assert not {x["mid"] for x in load("panel")} & {
        x["mid"] for x in load("full") + load("compare")
    }
    assert {r["mid"] for r in load("panel")} == {r["mid"] for r in load("transfer")}
    table = []
    for (name, case, pitch, rule), rows in tallies.items():

        def num(field):
            return sum(int(r[field]) for r in rows)

        gb = sum(float(r["gb_equiv"]) for r in rows) / len(rows)
        group = {
            "limit": "retry_groups",
            "split": "retry_groups",
            "full": "ok_groups",
        }.get(name)
        eq = all(
            sum(r["layer"] == str(j) for r in rows) == len(rows) / 4 for j in range(4)
        )
        table.append(
            dict(
                trial=name,
                case=case,
                nm=pitch,
                policy=rule,
                models=len(rows),
                packets=num("packets"),
                first=num("first") if "first" in rows[0] else num("exact"),
                final=num("joint") if "joint" in rows[0] else num("exact"),
                balanced_attempt_GB=f"{gb:.4f}" if eq else "",
                complete_groups=num(group) if group else "",
                total_groups=9 * len(rows) if group else "",
                exact_group_bytes=sum(
                    int(r[group]) * 118 * int(r["width"]) for r in rows
                )
                if group
                else "",
                mode_counts=" ".join(
                    str(sum(int(r["mode"]) == j for r in rows)) for j in range(4)
                ),
            )
        )
    with (OUT / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    text = f"Passed {sum(sizes.values())} simulated result rows and {len(table)} summaries.\n"
    text += "Checked independent capacity geometry, packet totals, calibration choices, estimated address modes, losses by lane, no accepted wrong packets and no clipped commands.\n"
    text += "Blank GB columns have uneven layer representation. Rates describe attempted layouts, including failed tests.\n"
    (OUT / "verification.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    audit()
