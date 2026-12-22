"""Recompute the fixed table, validate result files and replay one test per layer."""

import csv, math, sys
from transfer import (
    CAL,
    HERE,
    check_cache,
    fixed,
    pc,
    representative,
    scenario,
    t,
    validation_ids,
)
import numpy as np


def read_table(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def save_table(name, rows):
    with (HERE / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit(files):
    assert tuple(t.BEST) == CAL
    for layer in range(4):
        p = fixed(layer)
        assert p[0] == 0 and len(p) == 8 and (np.diff(p) > 0).all()
        assert max(p) < 1.65
    assert len(set(validation_ids())) == 253 and len(set(representative())) == 24
    assert not set(validation_ids()) & set(CAL)
    seeds = set()
    report = []
    for f in files:
        rows = read_table(f)
        ids = set(representative()) if f == "panel" else set(validation_ids())
        n = 12 if f == "panel" else 4
        assert len(rows) == 4 * len(ids)
        for case in ["nominal", "stress"]:
            test = [r for r in rows if r["case"] == case]
            fixed_seeds = {
                int(r["mid"]): int(r["seed"]) for r in test if r["policy"] == "fixed"
            }
            oracle_seeds = {
                int(r["mid"]): int(r["seed"]) for r in test if r["policy"] == "oracle"
            }
            assert (
                fixed_seeds == oracle_seeds
                and set(fixed_seeds) == ids
                and len(test) == 2 * len(ids)
            )
            for seed in fixed_seeds.values():
                used = set(range(seed, seed + 5)) | set(range(seed + 10, seed + 10 + n))
                assert not used & seeds
                seeds.update(used)
            for policy in ["fixed", "oracle"]:
                g = [r for r in test if r["policy"] == policy]
                assert len(g) == len(ids)
                for r in g:
                    mid = int(r["mid"])
                    j = int(r["layer"])
                    assert j == t.MAP[mid]["layer"] and int(r["files"]) == n
                    assert 0 <= int(r["exact"]) <= n and int(r["wrong"]) == 0
                    assert int(r["clips"]) == 0
                    assert math.isclose(
                        float(r["ber"]),
                        (float(r["groove"]) + float(r["land"])) / 2,
                        abs_tol=1e-14,
                    )
                    assert float(r["land_ratio"]) == 1.0 and int(r["extra"]) == 0
                    cmd = np.fromstring(r["commands"], sep=" ")
                    assert len(cmd) == 8 and cmd[0] == 0.0 and (np.diff(cmd) > 0).all()
                    assert abs(cmd[-1] - float(r["peak"])) < 5.1e-9
                    if policy == "fixed":
                        assert np.allclose(cmd, fixed(j), atol=5.1e-9, rtol=0)
                    pitch, payload = (165, 640) if case == "nominal" else (210, 460)
                    groups = math.floor(
                        math.pi * (58**2 - 24**2) * 1e12 / (160 * pitch * 2040 * 125)
                    )
                    assert abs(4 * groups * 120 * payload / 1e9 - float(r["gb"])) < 1e-8
                for subset in ["all", "strict", "L0", "L1", "L2", "L3"]:

                    def in_subset(r):
                        if subset == "all":
                            return True
                        if subset == "strict":
                            return t.MAP[int(r["mid"])]["strict_score"] <= 1.0
                        return subset == "L" + r["layer"]

                    sel = [r for r in g if in_subset(r)]
                    if not sel:
                        continue

                    def total(k):
                        return sum(int(r[k]) for r in sel)

                    def avg(k):
                        return sum(float(r[k]) for r in sel) / len(sel)

                    failed = [r["mid"] for r in sel if r["exact"] != r["files"]]
                    report.append(
                        dict(
                            run=f,
                            case=case,
                            policy=policy,
                            subset=subset,
                            models=len(sel),
                            complete=len(sel) - len(failed),
                            exact=total("exact"),
                            files=total("files"),
                            bytes_tested=payload * total("files"),
                            wrong=total("wrong"),
                            clips=total("clips"),
                            gb=float(sel[0]["gb"]),
                            ber=avg("ber"),
                            groove=avg("groove"),
                            land=avg("land"),
                            failed_ids=" ".join(failed),
                        )
                    )
                    if subset == "all":
                        print(
                            f,
                            case,
                            policy,
                            len(sel) - len(failed),
                            len(sel),
                            total("exact"),
                            total("files"),
                            round(avg("ber"), 6),
                        )
    save_table("summary", report)
    print(
        "Verified exact counts, no silent errors, distinct seed ranges, fixed settings, no grid clips and capacity arithmetic."
    )


def direct():
    rows = read_table("all")
    for j, mid in enumerate(CAL):
        check_cache(mid)
        for case in ["nominal", "stress"]:
            plan = scenario(mid, case)
            p = pc.powers(plan) * t.power_ref(mid)
            assert np.allclose(p, fixed(j), atol=1e-12, rtol=0)
    print("Fixed commands match calibration models at both operating points.")
    for case in ["nominal", "stress"]:
        for j in range(4):
            # Choose the most difficult sheet in this subset after the test
            # to audit, without using its outcome in any tuning.
            subset = [
                r
                for r in rows
                if r["layer"] == str(j) and r["policy"] == "fixed" and r["case"] == case
            ]
            r = max(subset, key=lambda x: float(x["ber"]))
            mid = int(r["mid"])
            check_cache(mid)
            plan = (
                pc.Plan(
                    mid, 165, 640, "unused", looks=32, res=12, dx=8, optics="analytic"
                )
                if case == "nominal"
                else pc.Plan(
                    mid,
                    210,
                    460,
                    "unused",
                    looks=16,
                    res=12,
                    dx=8,
                    optics="analytic",
                    noise="stress",
                    land=0.9,
                    relief=30.0,
                    phasewalk=3.0,
                )
            )
            p = fixed(j) / t.power_ref(mid)
            seed = int(r["seed"])
            pilots = [pc.record(plan, p, seed + i, False) for i in range(5)]
            assert not sum(item[3] for item in pilots)
            receiver = pc.learn(plan, pilots)
            exact = wrong = errors = 0
            for i in range(int(r["files"])):
                samples, x, src, clips, code = pc.record(plan, p, seed + 10 + i, True)
                assert clips == 0
                margin = pc.read(plan, receiver, samples)
                decoded = pc.decode(margin, plan.bits, plan.size)
                exact += int(decoded == src)
                wrong += int(decoded is not None and decoded != src)
                errors += int(np.sum((margin < 0) != code))
            assert int(r["exact"]) == exact and not wrong
            assert math.isclose(
                errors / (int(r["files"]) * 2040 * 3), float(r["ber"]), abs_tol=1e-14
            )
            print(
                "Independent fixed-command replay", case, j, mid, exact, "/", r["files"]
            )


if __name__ == "__main__":
    audit(["panel", "all"])
    if "--replay" in sys.argv:
        direct()
