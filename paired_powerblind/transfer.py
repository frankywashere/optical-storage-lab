"""Can a fixed or empirically calibrated writer transfer to an unknown layer?"""

import os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(HERE / ".cache")
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "paired"))
from run import chosen
import thermal as t
import paired_channel as pc
from fixed import CAL, fixed
from dataclasses import replace
import numpy as np
from multiprocessing import get_context
import csv, time


def scenario(mid, case):
    if case == "nominal":
        return chosen(mid, 165, 640, 32, res=12, dx=8, optics="analytic")
    if case == "stress":
        return chosen(
            mid,
            210,
            460,
            16,
            res=12,
            dx=8,
            optics="analytic",
            noise="stress",
            land=0.9,
            phasewalk=3.0,
            relief=30.0,
        )
    raise ValueError(case)


def representative():
    # Six per layer covering closest, farthest and intermediate standard-pattern fits.
    for j in range(4):
        group = sorted(
            (m for m in t.MAP.values() if m["layer"] == j and m["id"] not in CAL),
            key=lambda m: m["score"],
        )
        for i in np.linspace(0, len(group) - 1, 6).round().astype(int):
            yield group[i]["id"]


def validation_ids():
    return [mid for mid in t.MAP if mid not in CAL]


def check_cache(mid):
    if not t.path(t.MAP[mid], 8).exists():
        raise FileNotFoundError("Build parent thermal lookup tables first. See README.")


def trial(plan, case, policy, n, seed):
    check_cache(plan.mid)
    # Thermodynamic scaling and sensitivity are hidden from the controller.
    # P_IND is the unit of the real command. Only the virtual instrument converts
    # to and from its internal thermal-response units.
    scale = t.power_ref(plan.mid)
    extra, clips, land_ratio = 0, 0, 1.0
    if policy == "oracle":
        cmd = pc.powers(plan) * scale
    elif policy == "fixed":
        cmd = fixed(plan.j)
    else:
        raise ValueError(policy)
    assert cmd[0] == 0.0 and len(cmd) == 8 and np.all(np.diff(cmd) > 0)
    target = replace(plan, land=land_ratio * plan.land)
    original = pc.powers
    pc.powers = lambda _: cmd / scale
    try:
        r = pc.evaluate(target, n, seed)
    finally:
        pc.powers = original
    clips += r["clips"]
    gb = (
        int(t.PATH / 4 * 2 / (target.pitch * pc.N * (125 + extra)))
        * 4
        * 120
        * target.size
        / 1e9
    )
    return dict(
        case=case,
        policy=policy,
        layer=target.j,
        mid=target.mid,
        files=n,
        exact=r["exact"],
        wrong=r["wrong"],
        clips=clips,
        gb=gb,
        extra=extra,
        seed=seed,
        ber=r["ber"],
        groove=r["even"],
        land=r["odd"],
        gmi=r["gmi"],
        land_ratio=land_ratio,
        peak=cmd[-1] * max(land_ratio, 1.0),
        commands=" ".join(f"{v:.8f}" for v in cmd),
    )


def worker(args):
    mid, stage, n, seed, policies = args
    rows = []
    for case in ["nominal", "stress"]:
        plan = scenario(mid, case)
        for policy in policies:
            rows.append(
                trial(
                    plan,
                    case,
                    policy,
                    n,
                    seed + mid * 5000 + (2000 if case == "stress" else 0),
                )
            )
    return rows


def run(stage, ids, n, seed, policies):
    jobs = [(mid, stage, n, seed, policies) for mid in ids]
    start = time.time()
    with (
        get_context("spawn").Pool(2) as pool,
        (HERE / (stage + ".csv")).open("w", newline="") as f,
    ):
        for i, rows in enumerate(pool.imap(worker, jobs)):
            if not i:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            if (i + 1) % 10 == 0 or i == len(jobs) - 1:
                print(i + 1, "/", len(jobs), round(time.time() - start, 2), flush=True)


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "panel":
        run(stage, list(representative()), 12, 410000000, ["fixed", "oracle"])
    elif stage == "all":
        run(stage, validation_ids(), 4, 420000000, ["fixed", "oracle"])
    else:
        raise ValueError(stage)
