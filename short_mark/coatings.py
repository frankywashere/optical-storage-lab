"""Test transfer from generic thermal constants to alternative layer hypotheses."""

import sys
import numpy as np
from multiprocessing import get_context
from levels import trial
from reader import NP, WD, NW, library_plane, ch, NOMINAL, STRESS, OUT, save
from formation import unit, dose, profile, REF
from scipy.special import roots_hermitenorm, ndtr
from scipy.optimize import brentq
from scipy.interpolate import CubicSpline
import json
from drive_write import OPC

MODELS = json.loads((OUT.parent.parent / "calib_results/survivors.json").read_text())


def best(j):
    return min([m for m in MODELS if m["layer"] == j], key=lambda m: m["score"])


def heat(m, x, y, d, dt):
    return unit(x, y, d, dt, tau=m["tau"], diffusion=m["diff"], reaction=m["reaction"])


def thresholds(m, d):
    offsets = np.linspace(-0.12, 0.12, 13)
    limits = []
    for delta in offsets:
        h, w = heat(m, np.arange(-4.0, 16.0, 0.25), 0.0, d + delta, 0.01)
        limits.append(brentq(lambda p: dose(h, w, p).max() - np.log(2), 0.0, 50.0))
    return CubicSpline(offsets, limits)


def powers(m, d, base, top):
    critical = thresholds(m, d)
    pc = critical(0.0)
    z, wg = roots_hermitenorm(64)
    power, width, _ = NOMINAL if base == "nominal" else STRESS

    def fail(a):
        eff = critical(np.clip(width * z, -0.12, 0.12))
        return np.dot(wg, ndtr((eff / a - 1) / power)) / np.sqrt(2 * np.pi) - 0.001

    p1 = brentq(fail, pc, pc * 1.30)
    x = np.arange(-240.0, 240.01, 0.5)
    h, w = heat(m, x, 0.0, d, 0.01)

    def measure(p):
        info = profile(x, h, w, p)
        info["power_ratio"] *= REF / (m["gain"] * OPC[m["layer"]])
        return info

    p2 = brentq(lambda p: measure(p)["length_nm"] - top, pc, pc * 1.91)
    return p1 / pc, measure(p1), p2 / pc, measure(p2)


def precalc(task):
    d, m, dx = task
    (OUT / "cache").mkdir(exist_ok=True)
    path = OUT / "cache" / f"mdl_{m['id']}_{d:.8f}_{dx}.npy"
    pc = float(thresholds(m, d)(0.0))
    # Use extra lateral space for the broader responses.
    r = int(300 / dx) * dx
    x, y = np.meshgrid(np.arange(-r, r + 0.01, dx), np.arange(0, r + 0.01, dx))
    z = np.lib.format.open_memmap(
        path, mode="w+", shape=(NW * 2 + 1, NP, *x.shape), dtype="f4"
    )
    for i in range(-NW, NW + 1):
        h, w = heat(m, x, y, d + i * WD, 0.025)
        z[i + NW] = library_plane(h, w, pc).reshape(NP, *x.shape)
    assert (
        z[:, :, :, -1].max() == 0
        and z[:, :, :, 0].max() == 0
        and z[:, :, -1, :].max() == 0
    )
    z.flush()
    print(path.name, pc, flush=True)


def check(job):
    d, base, top, bits, gamma, pitch, size, j, case, count, seed, s, dx, looks = job
    m = best(j)
    path = OUT / "cache" / f"mdl_{m['id']}_{d:.8f}_{dx}.npy"
    table = np.load(path, mmap_mode="r")
    coef = -m["field"] / ch.coefficient(j, 0.0).real
    params = powers(m, d, base, top)
    result = trial(job, (table, coef, *params))
    return dict(model=m["id"], **result)


if __name__ == "__main__":
    name = sys.argv[1]
    with get_context("spawn").Pool(4) as pool:
        if name == "prep":
            pool.map(precalc, [(2.0, best(j), 8) for j in range(4)])
        elif name in ("transfer", "transfer2"):
            jobs = []
            tests = [
                ("nominal", 210, 3, 145, 660, "nominal"),
                ("nominal", 210, 3, 145, 620, "nominal"),
                ("nominal", 210, 3, 155, 620, "nominal"),
                ("nominal", 210, 3, 160, 550, "nominal"),
                ("stress", 210, 3, 160, 550, "stress"),
                ("stress", 210, 3, 160, 505, "stress"),
                ("stress", 185, 2, 145, 420, "stress"),
                ("stress", 185, 2, 150, 400, "stress"),
            ]
            if name == "transfer2":
                tests = [
                    ("nominal", 210, 3, 145, 660, "nominal"),
                    ("stress", 210, 3, 160, 550, "stress"),
                ]
            for b, cap, k, p, m, t in tests:
                for j in range(4):
                    jobs.append(
                        (
                            2.0,
                            b,
                            cap,
                            k,
                            1.0,
                            p,
                            m,
                            j,
                            t,
                            16 if name == "transfer" else 120,
                            8100000 if name == "transfer" else 8700000,
                            12,
                            8,
                            4,
                        )
                    )
            results = pool.map(check, jobs)
            save(name + ".csv", results)
            for r in results:
                print(
                    r["layer"],
                    round(r["gb"], 1),
                    r["exact"],
                    r["clips"],
                    round(r["power_last"], 2),
                )
