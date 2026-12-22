"""Repeated scans of *one* hypothetical write, with no throughput floor."""

import json
from pathlib import Path
from dataclasses import replace
from collections import defaultdict
import multiprocessing as mp
import sys
import numpy as np
from balance_study import (
    codec,
    design,
    adjust,
    change,
    from_ladder,
    ladder,
    NX,
    NY,
    metric,
    closest,
)
from balance_medium import terrain, gradient
from calib_files import imprint
from drive_channel import observe, coefficient, train, estimate, electrons

OUT = Path(__file__).resolve().parent / "slow_results"
READS = (1, 4, 16, 64)
DEFAULT = 7.69
SLOW = 1.9225


def config(m, pitch, speed, noise, fine=False, width=7.5):
    d = replace(
        adjust(design(180, m["layer"]), 64, fine),
        speed=speed,
        read_speed=DEFAULT,
        pitch=float(pitch),
        noise=noise,
        width=width,
    )
    if d.pitch - d.width * d.speed < 22 or d.tracks != 1:
        raise ValueError("pulse overlap risk or nonstandard track layout")
    return d


def burned(d, m, powers, states, seed, gain):
    rng = np.random.default_rng(seed)
    mask = imprint(d, dict(m, gain=m["gain"] * (1.0 + gain)), powers, states, rng)
    return mask * (-m["field"] / coefficient(d.layer, 0.0).real)


def scans(d, mask, seed, counts=READS):
    # Sum additional independent Poisson scans exactly in distribution.
    # The first 4 observations are also in the first 16, etc.
    light = observe(d, mask, None)
    rng = np.random.default_rng([seed, 480])
    n = electrons(d) / 4
    total = np.zeros_like(light)
    prev = 0
    for count in counts:
        delta = count - prev
        assert delta > 0
        total += rng.poisson(np.maximum(light * n * delta, 0)) / n
        total += rng.normal(0, np.hypot(0.001, d.extra) * np.sqrt(delta), light.shape)
        yield total / count
        prev = count


def powers_for(d, measures, retarget=False):
    if not retarget:
        return from_ladder(d, measures)[0]
    ref = replace(d, width=7.5, gamma=1.18)
    target = from_ladder(ref, measures)[1]
    if measures.max() <= 0:
        raise ValueError("No available contrast")
    scale = max(1.0, target[-1] / (0.97 * measures.max()))
    return from_ladder(ref, measures * scale)[0]


def settings(d, m, seed, edge, counts=READS, retarget=False):
    def field(i):
        if not edge:
            return m
        return dict(m, threshold=1 + scale * terrain(d, seed + i))

    powers = powers_for(d, ladder(d, m, seed), retarget)
    if edge:
        # Set the simulation perturbation only. The reader never receives a map.
        scale = edge * gradient(d, m, powers[4])
        powers = powers_for(d, ladder(d, field(0), seed), retarget)
    known = np.random.default_rng([seed, 77]).integers(0, 8, (NY, NX), dtype="u1")
    ref = burned(d, field(1), powers, known, seed + 1, 0.0)
    filters = [train(d, records=[(s, known)]) for s in scans(d, ref, seed + 1, counts)]
    return powers, filters, field


def decode(d, rx, signal):
    return codec.read(estimate(d, rx, signal))[0]


def experiment(args):
    m, pitch, speed, noise, edge, n, start, cases, fine = args
    seed = start + m["id"] * 1000
    d = config(m, pitch, speed, noise, fine)
    p, filters, field = settings(d, m, seed, edge)
    out = []
    for i in range(n):
        payload = np.random.default_rng([seed, 214, i]).bytes(codec.B)
        states = codec.write(payload)
        loc = field(i + 2)
        for case in cases:
            mask = burned(d, loc, p, states, seed + 2 + i, change(case, i))
            trials = []
            for r, s in zip(filters, scans(d, mask, seed + 2 + i), strict=True):
                ans = decode(d, r, s)
                trials.append(0 if ans is None else 1 if ans == payload else -1)
            out.append(dict(i=i, case=case, exact=trials))
    return dict(
        seed=seed,
        model=m["id"],
        layer=m["layer"],
        pitch=pitch,
        write=speed,
        read=d.read_speed,
        noise=noise,
        edge=edge,
        fine=fine,
        gb=metric(pitch)["gb"],
        trials=out,
    )


def jobs(name):
    if name == "screen":
        for pitch in (160, 150, 145, 140, 135, 125):
            for speed in [DEFAULT, SLOW]:
                for m in closest():
                    yield (
                        m,
                        pitch,
                        speed,
                        0.01,
                        0,
                        4,
                        101000000,
                        ("steady", "minus", "skew"),
                        False,
                    )
    elif name == "noise":
        for pitch in (180, 160, 150):
            for speed in [DEFAULT, SLOW]:
                for m in closest():
                    yield (
                        m,
                        pitch,
                        speed,
                        0.02,
                        0,
                        4,
                        102000000,
                        ("steady", "minus", "skew"),
                        False,
                    )
    elif name == "500":
        pitch = metric(160)["gb"] * 160 / 500
        for m in closest():
            yield m, pitch, SLOW, 0.01, 0, 4, 103000000, ("steady", "skew"), False
    else:
        raise ValueError(name)


def report(rows):
    tab = defaultdict(list)
    for r in rows:
        tab[(r["pitch"], r["write"], r["noise"], r["edge"])].extend(
            [t["exact"] for t in r["trials"]]
        )
    for key, x in tab.items():
        a = np.array(x)
        print(
            key,
            len(a),
            np.sum(a == 1, axis=0),
            "any",
            np.any(a == 1, axis=1).sum(),
            "wrong",
            np.sum(a < 0),
        )


def run(name):
    OUT.mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(4) as pool:
        rows = list(pool.imap(experiment, jobs(name)))
    (OUT / f"{name}.json").write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    report(rows)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
