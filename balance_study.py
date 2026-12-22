"""Matched hypothetical optical channel trials. No measured disc signals."""

import json
import multiprocessing as mp
import sys
from pathlib import Path
from dataclasses import replace
from collections import defaultdict
import numpy as np
from calib_files import design, imprint, getdata
from calib_confirm import closest, adjust
from calib_probe import ladder, from_ladder
from drive_channel import estimate, train, observe, coefficient
from drive_write import LENGTH
import balance_codec as codec
from balance_codec import N, NX, NY, B

OUT = Path(__file__).resolve().parent / "balance_results"
BASE = 181.18612030803536
FORMATS = ("balanced", "plain")
CONDITIONS = ("steady", "plus", "minus", "skew")


def metric(pitch, budget=B, speed=7.69):
    usable = 0.96 * budget / N
    return dict(
        gb=LENGTH * usable / pitch / 1e9,
        mbps=speed * 1e3 * usable / pitch,
        msps=4e3 * speed / pitch,
    )


def change(case, i):
    if case == "skew":
        return 0.015 * np.sin(
            2
            * np.pi
            * (np.arange(NX)[None, :] / NX + np.arange(NY)[:, None] / NY + i / 20)
        )
    if case == "rows":
        return np.linspace(-0.015, 0.015, NY)[:, None]
    return dict(steady=0.0, plus=0.02, minus=-0.02)[case]


def expose(d, m, powers, states, seed, gain):
    rng = np.random.default_rng(seed)
    profile = imprint(d, dict(m, gain=m["gain"] * (1.0 + gain)), powers, states, rng)
    return observe(d, profile * (-m["field"] / coefficient(d.layer, 0.0).real), rng)


def calibrate(d, m, start):
    p, _ = from_ladder(d, ladder(d, m, start))
    pattern = np.random.default_rng([start, 77]).integers(0, 8, (NY, NX), dtype="u1")
    s = expose(d, m, p, pattern, start + 1, 0.0)
    return p, train(d, records=[(s, pattern)])


def capture(d, m, p, rx, mode, budget, start, i, case):
    payload = np.random.default_rng([start, 214, i]).bytes(budget)
    states = codec.write(payload, mode, budget)
    signal = expose(d, m, p, states, start + 2 + i, change(case, i))
    z = estimate(d, rx, signal)
    answer, method = codec.read(z, mode, budget)
    raw = (
        codec.sorted_only(z)
        if mode == "balanced"
        else codec.restore(codec.centers(z, mode), mode, budget, False)
    )
    return dict(
        ok=answer == payload,
        wrong=answer is not None and answer != payload,
        method=method,
        raw=raw == payload,
        raw_wrong=raw is not None and raw != payload,
        fixed_errors=int(np.count_nonzero(np.rint(z).clip(0, 7) != states.ravel())),
        local_errors=int(
            np.count_nonzero(
                np.rint(codec.centers(z, mode)).clip(0, 7) != states.ravel()
            )
        ),
    )


def run(job):
    m, pitch, seed, n, cases, formats, budget, noise, fine, speed = job
    d = replace(
        adjust(design(180, m["layer"]), 64, fine),
        pitch=pitch,
        noise=noise,
        speed=speed,
        read_speed=speed,
    )
    assert d.pitch - d.width * d.speed >= 22 and d.tracks == 1
    p, rx = calibrate(d, m, seed)
    return [
        dict(
            model=m["id"],
            layer=m["layer"],
            seed=seed,
            pitch=pitch,
            mode=mode,
            budget=budget,
            case=case,
            noise=noise,
            fine=fine,
            speed=speed,
            **metric(pitch, budget, speed),
            trials=[
                capture(d, m, p, rx, mode, budget, seed, i, case) for i in range(n)
            ],
        )
        for case in cases
        for mode in formats
    ]


def jobs(name):
    def series(
        pitches,
        start,
        n,
        cases=CONDITIONS,
        formats=FORMATS,
        budget=B,
        noise=0.01,
        fine=False,
        group=None,
        speed=7.69,
    ):
        for pitch in pitches:
            for m in closest() if group is None else group:
                yield (
                    m,
                    pitch,
                    start + m["id"] * 1000,
                    n,
                    cases,
                    formats,
                    budget,
                    noise,
                    fine,
                    speed,
                )

    if name == "screen":
        return series(
            [BASE, 175, 170, 165, 160, 150, 140, 125], 71000000, 4, ("steady", "skew")
        )
    if name == "holdout":
        return series([BASE, 160], 72000000, 48)
    if name == "films":
        return series([160], 73000000, 2, group=getdata())
    if name == "fine":
        return series([160], 74000000, 12, fine=True)
    if name == "stress":
        return series([BASE, 160], 75000000, 12, ("steady", "skew"), noise=0.02)
    if name == "edge":
        return series([158, 156, 154, 152], 76000000, 12)
    if name == "confirm":
        return series([156, 160], 77000000, 48)
    if name == "power":
        return series([BASE, 160], 78000000, 48, noise=0.02)
    if name == "weaker":
        return series([160], 79000000, 48, formats=("plain",), budget=464, noise=0.02)
    if name == "outlier":
        return series(
            [156, 160], 80000000, 48, group=[m for m in getdata() if m["id"] == 275]
        )
    if name == "margin":
        return series([185, 190, 195], 81000000, 48, formats=("balanced",), noise=0.02)
    if name == "broad":
        return series(
            [195], 82000000, 2, formats=("balanced",), noise=0.02, group=getdata()
        )
    if name == "slower":
        target = LENGTH * 0.96 * B / N / 500e9
        return (
            job
            for pitch in [160, 156, 150, 140, 125, target]
            for job in series(
                [pitch], 83000000, 6, ("steady", "skew"), speed=pitch / 25.6
            )
        )
    raise KeyError(name)


def show(rows):
    tab = defaultdict(list)
    for r in rows:
        tab[(r["gb"], r["mode"], r["case"])].extend(r["trials"])
    print(
        "GB / format / case / total / raw exact / corrected exact / silent / mean errors"
    )
    for (g, m, c), ts in sorted(tab.items()):
        print(
            f"{g:6.2f} {m:8} {c:7} {len(ts):4d}",
            *(sum(t[k] for t in ts) for k in ("raw", "ok", "wrong")),
            round(np.mean([t["local_errors"] for t in ts]), 1),
        )


def main(name):
    OUT.mkdir(exist_ok=True)
    path = OUT / (name + ".json")
    with mp.get_context("spawn").Pool(5) as pool:
        rows = [r for batch in pool.imap(run, jobs(name)) for r in batch]
    path.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    show(rows)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
