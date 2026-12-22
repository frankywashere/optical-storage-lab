"""Try several calibrated eight-shade power distributions with fixed geometry."""

from pathlib import Path
import sys, os
from dataclasses import replace
from multiprocessing import get_context
import csv, time

HERE = Path(__file__).resolve().parent
for k in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "scratch")
sys.path.insert(0, str(HERE.parent / "adaptive_next"))
from fusion import f, HARD, setting, scan, Weave, create, Joint
from probe import probe, P, select
import slow_outer
import numpy as np


def powers(curves, limit=0.16, gamma=1.18, bias=0, frac=1):
    out = []
    for row, curve in enumerate(curves):
        z = np.maximum.accumulate(curve)
        goal = frac * min(limit * (1 + bias * (2 * row - 1)), z[-1])
        out.append(np.r_[0, np.interp(goal * (np.arange(1, 8) / 7) ** gamma, z, P)])
    assert np.all(np.diff(out, axis=1) > 0)
    return np.asarray(out)


if __name__ == "__main__" and sys.argv[1] == "inspect":
    for mid in HARD["nominal"]:
        plan = replace(setting(mid, "nominal"), pitch=155)
        curves, clips = probe(plan, f.Frame(3), 1970000 + mid, 0.03)
        print(
            mid,
            clips,
            "curves vs power",
            curves.round(4),
            "power",
            powers(curves).round(4),
            flush=True,
        )


def trial(job):
    mid, seed, pitch, width, n, gamma, frac = job
    plan = replace(setting(mid, "nominal"), pitch=pitch, size=width + 4)
    frame = Weave(3)
    curves, clips = probe(plan, f.Frame(3), seed, 0.03)
    command = powers(curves, gamma=gamma, frac=frac)
    if frac == 1 and gamma == 1.18:
        assert np.array_equal(command, select(curves, "soft"))
    original, tx = create(seed, width)
    pilots = []
    signals = []
    first = joint = raw = wrong = 0
    score = 0
    losses = [[] for _ in range(9)]
    rescued = [[None] * n for _ in range(9)]
    for k in range(-5, n):
        rng = np.random.default_rng([seed, k + 5])
        x, _ = f.fill(frame, None, rng)
        example = []
        labels = []
        if k >= 0:
            for lane, sl in enumerate(frame.slices):
                u = (plan.j * 1000000 + 9 * k + lane).to_bytes(4, "big") + tx[lane][k]
                example.append(u)
                x[sl], bits = f.encoded(u, 3)
                labels.append(bits)
        sig, cl, _ = scan(plan, frame, x, command, rng)
        clips += cl
        sig = sig.astype("f4")
        if k < 0:
            pilots.append(x.astype("u1"))
            signals.append(sig)
            continue
        if k == 0:
            decoder = Joint(signals, pilots, width + 4)
        margins, old, new, _ = decoder.read(sig)
        bits = np.array(labels)
        raw += np.sum((margins < 0) != bits)
        score += 1 - np.mean(np.logaddexp(0.0, margins * (2.0 * bits - 1))) / np.log(2)
        for i, u in enumerate(example):
            first += old[i] == u
            joint += new[i] == u
            wrong += int(new[i] is not None and new[i] != u)
            if new[i] is None:
                losses[i].append(k)
            elif int.from_bytes(new[i][:4], "big") == plan.j * 1000000 + 9 * k + i:
                rescued[i][k] = new[i][4:]
    groups = -1
    if n == 120:
        recovered = [
            slow_outer.decode(lane, parity=2, total=120, width=width)
            for lane in rescued
        ]
        groups = sum(x == y for x, y in zip(original, recovered))
        assert all(y is None or x == y for x, y in zip(original, recovered))
    return dict(
        mid=mid,
        seed=seed,
        layer=plan.j,
        pitch=pitch,
        width=width,
        gamma=gamma,
        fraction=frac,
        gb=frame.gb(plan, 2) * 118 / 120,
        packets=n * 9,
        first=first,
        joint=joint,
        ber=raw / (6120 * n * 9),
        info=score / n,
        wrong=wrong,
        clips=clips,
        groups=groups,
        losses=" ".join(str(len(x)) for x in losses),
        power=" ".join(f"{p:.7f}" for p in command.ravel()),
    )


def tasks(test):
    if test == "screen":
        for frac, gamma in [
            (1, 1.18),
            (1, 1),
            (1, 1.35),
            (1, 1.5),
            (0.85, 1.18),
            (0.70, 1.18),
            (0.85, 1.35),
            (0.85, 1.0),
            (1, 0.85),
            (1, 1.10),
            (1, 1.25),
        ]:
            for mid in (152, 255):
                yield mid, 2200000 + mid, 155, 596, 2, gamma, frac
    elif test == "check":
        for frac in (0.7, 1):
            for mid in (152, 255):
                yield mid, 2220000 + mid, 155, 596, 8, 1.18, frac
    elif test == "transfer":
        for frac in (0.7, 1):
            for mid in (149, 154, 264, 256):
                yield mid, 2260000 + mid, 155, 596, 4, 1.18, frac
    elif test == "long":
        for mid in (152, 255):
            yield mid, 1970000 + mid, 155, 596, 120, 1.18, 0.7
    else:
        raise ValueError(test)


if __name__ == "__main__" and sys.argv[1] != "inspect":
    name = sys.argv[1]
    t = time.monotonic()
    with get_context("spawn").Pool(2) as pool, (HERE / (name + ".csv")).open("w") as fo:
        for i, result in enumerate(pool.imap(trial, tasks(name))):
            if not i:
                writer = csv.DictWriter(fo, fieldnames=result)
                writer.writeheader()
            writer.writerow(result)
            fo.flush()
            print(
                round(time.monotonic() - t, 1),
                *(
                    result[k]
                    for k in [
                        "mid",
                        "pitch",
                        "gamma",
                        "fraction",
                        "first",
                        "joint",
                        "groups",
                        "clips",
                    ]
                ),
                round(result["ber"], 4),
                round(result["info"], 4),
                flush=True,
            )
