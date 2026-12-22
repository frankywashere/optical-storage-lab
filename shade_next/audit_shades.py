"""CSV-only count and geometry checks. Run after scan_shades.py has finished."""

from pathlib import Path
from itertools import product
import csv, math

HERE = Path(__file__).resolve().parent


def rows(path):
    with (HERE / path).open() as src:
        return list(csv.DictReader(src))


def total(R, name):
    return sum(int(r[name]) for r in R)


def capacity(pitch, width):
    area = math.pi * (58**2 - 24**2) * 1e12
    groups = int(area / (160 * pitch * 12 * 1620 * 127))
    return groups * 4 * 9 * 118 * width / 1e9


def main():
    baseline = {
        int(r["mid"]): r
        for r in rows("../adaptive_next/results/limit.csv")
        if r["case"] == "nominal"
    }
    assert set(baseline) == {140, 141, 152, 255}
    for mid, r in baseline.items():
        assert (
            int(r["seed"]) == 1970000 + mid
            and r["pitch"] == "155"
            and r["width"] == "596"
        )
        assert (
            int(r["packets"]) == 1080 and int(r["wrong1"]) == 0 and int(r["clips"]) == 0
        )
        losses = list(map(int, r["retry_losses"].split()))
        assert len(losses) == 9 and sum(losses) == 1080 - int(r["joint"])
        assert sum(x <= 2 for x in losses) == int(r["retry_groups"])
    report = []
    records = {}
    for trial, count, seed, width, pitch, candidates in [
        ("screen", 18, 2200000, 596, 155, 11),
        ("check", 72, 2220000, 596, 155, 2),
        ("long", 1080, 1970000, 596, 155, 1),
        ("transfer", 36, 2260000, 596, 155, 2),
    ]:
        R = rows(trial + ".csv")
        records[trial] = R
        layers = (
            {149: 2, 154: 3, 264: 2, 256: 3}
            if trial == "transfer"
            else {152: 2, 255: 3}
        )
        assert len(R) == len(layers) * candidates
        knobs = {(float(r["gamma"]), float(r["fraction"])) for r in R}
        assert len(knobs) == candidates and (1.18, 0.70) in knobs
        assert {
            (int(r["mid"]), (float(r["gamma"]), float(r["fraction"]))) for r in R
        } == set(product(layers, knobs))
        if trial in {"check", "transfer"}:
            assert knobs == {(1.18, 0.7), (1.18, 1)}
        for r in R:
            mid = int(r["mid"])
            assert int(r["seed"]) == mid + seed and int(r["layer"]) == layers[mid]
            assert (
                int(r["packets"]) == count
                and 0 <= int(r["first"]) <= int(r["joint"]) <= count
            )
            assert int(r["wrong"]) == int(r["clips"]) == 0
            assert int(r["width"]) == width and int(r["pitch"]) == pitch
            assert abs(float(r["gb"]) - capacity(pitch, width)) < 1e-8
            assert 0 < float(r["ber"]) < 1 and 0 < float(r["info"]) < 1
            failures = list(map(int, r["losses"].split()))
            assert (
                len(failures) == 9
                and min(failures) >= 0
                and max(failures) <= count // 9
            )
            assert sum(failures) == count - int(r["joint"])
            assert int(r["groups"]) == (
                sum(x <= 2 for x in failures) if count == 1080 else -1
            )
            power = list(map(float, r["power"].split()))
            assert len(power) == 16
            for j in (0, 8):
                z = power[j : j + 8]
                assert z[0] == 0 and z[1] >= 0.60 and z[7] <= 1.60
                assert all(a < b for a, b in zip(z, z[1:]))
        for g, c in sorted(knobs):
            sub = [r for r in R if (float(r["gamma"]), float(r["fraction"])) == (g, c)]
            report.append(
                dict(
                    trial=trial,
                    gamma=g,
                    fraction=c,
                    packets=total(sub, "packets"),
                    first=total(sub, "first"),
                    joint=total(sub, "joint"),
                    average_ber=sum(float(r["ber"]) for r in sub) / len(layers),
                    average_score=sum(float(r["info"]) for r in sub) / len(layers),
                    groups=total(sub, "groups") if count == 1080 else "",
                    recovered_user_bytes=total(sub, "groups") * 118 * width
                    if count == 1080
                    else "",
                )
            )
    winner = max(
        (r for r in report if r["trial"] == "screen"),
        key=lambda r: (r["joint"], r["average_score"]),
    )
    assert (winner["gamma"], winner["fraction"]) == (1.18, 0.7)
    with (HERE / "summary.csv").open("w") as out:
        w = csv.DictWriter(out, fieldnames=report[0])
        w.writeheader()
        w.writerows(report)
    long = records["long"]
    inherited = [baseline[140], baseline[141]]
    previous = [baseline[152], baseline[255]]
    tally = total(inherited, "joint") + total(long, "joint")
    groups = total(inherited, "retry_groups") + total(long, "groups")
    results = [
        f"Conditional four-layer projection {capacity(155, 596):.5f} GB",
        "Screen winner by joint count then mean first-pass score: gamma 1.18, fraction 0.70",
        f"Long unchanged layers 0–1 reuse {total(inherited, 'joint')}/2160 direct, {total(inherited, 'retry_groups')}/18 complete from earlier rows",
        f"Long previous layers 2–3: {total(previous, 'joint')}/2160 direct, {total(previous, 'retry_groups')}/18 complete",
        f"Long updated layers 2–3: {total(long, 'joint')}/2160 direct, {total(long, 'groups')}/18 complete",
        f"Four-layer composite with unchanged rows: {tally}/4320 direct, {groups}/36 groups, {groups * 118 * 596:,} user bytes from complete groups",
        "Passed all archive consistency checks. No physical discs tested.",
    ]
    # A geometric bound only. Changing the code would change the data marks.
    if groups != 36:
        budgets = [max(max(map(int, r["losses"].split())) - 2, 0) for r in long]
        estimate = capacity(155, 596) * (1 - sum(budgets) / (118 * 4))
        results.append(
            f"Conditional extra parity in layers 2 and 3 = {budgets}, projected GB if losses repeat exactly = {estimate:.4f}. This is an arithmetic estimate only."
        )
    txt = "\n".join(results) + "\n"
    (HERE / "verification.txt").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
