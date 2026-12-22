"""Simulate four-pass BDXL readback. Retain only detector signals for decoders."""

from dataclasses import replace
from pathlib import Path
import json
from multiprocessing import get_context
import sys
import numpy as np
import pickup_trial as p
from shade_codec import LAYOUT

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "comp_results"
SOURCE = json.loads((ROOT / "shade_results/rescue.json").read_text())[2:]


def geometry(j):
    return replace(
        p.mac.config(dict(layer=j), p.PITCH[j], p.RATE, 0.005, True, 3.5),
        bits=5,
        jitter=1.0,
    )


def known(j):
    return np.random.default_rng([541, j]).integers(0, 32, (12, 170), dtype="u1")


def contents(seed, codec=p.CODE):
    return np.random.default_rng([seed, 91]).bytes(codec.payload)


def capture(args):
    j, mid, seed, noise, off, parts, path = args
    m = next(m for m in p.mac.getdata() if m["id"] == mid)
    start = seed + 1000 * j
    d = replace(geometry(j), noise=noise)
    d8 = replace(d, bits=3)
    powers = p.powers_for(d8, p.ladder(d8, m, start), True)
    scale = p.gradient(d8, m, powers[4])

    def film(i):
        return dict(m, threshold=1 + scale * p.terrain(d8, start + i))

    calibration = p.relative_ladder(d8, film(0), start, 10, off)
    cmd = p.dose_grid(p.powers_for(d, calibration, True), j, 10)
    raw = []
    for i, part in enumerate([None, *parts]):
        labels = (
            known(j)
            if i == 0
            else (p.CODE.encode(part) if isinstance(part, bytes) else part)
        )
        mask = p.record(d, film(i + 1), cmd, labels, start + i + 1, 0, off)
        raw.append(p.signals(d, mask, start + i + 1))
    data = np.stack(raw)
    del raw
    _, obs, clips = next(p.read_variants(d, data, False, 0.8))
    np.save(path / f"L{j}.npy", obs)
    return int(clips)


def group(pool, root, seed, index, noise, off):
    path = root / f"g{seed}_{int(noise * 10000)}_{off}"
    path.mkdir(parents=True, exist_ok=True)
    info = SOURCE[index]
    parts = p.CODE.group(contents(seed), seed)
    tasks = [
        (
            j,
            v["model"],
            seed,
            noise,
            off,
            [u for k, u in zip(LAYOUT, parts) if k == j],
            path,
        )
        for j, v in enumerate(info["layers"])
    ]
    clips = pool.map(capture, tasks)
    meta = dict(
        seed=seed,
        models=[v["model"] for v in info["layers"]],
        power=noise,
        registration=off,
        clips=clips,
    )
    (path / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(path.name, clips, flush=True)


def main(folder, which):
    if which == "dev":
        tests = [
            (160000000 + i * 1000000, i, n, r)
            for n, r in [(0.005, 3), (0.01, 1)]
            for i in range(3)
        ]
    elif which == "blind":
        tests = [
            (300000000 + i * 1000000, i % 3, n, r)
            for n, r in [(0.005, 3), (0.01, 1)]
            for i in range(3)
        ]
    else:
        raise ValueError(which)
    with get_context("spawn").Pool(4) as pool:
        for test in tests:
            group(pool, Path(folder) / which, *test)


if __name__ == "__main__":
    main(*sys.argv[1:])
