"""Fixed, spatially correlated conversion thresholds in the thermal model."""

import json
import sys
from dataclasses import replace
import multiprocessing as mp
import numpy as np
from scipy.ndimage import gaussian_filter
from calib_files import lookup
from balance_study import (
    codec,
    design,
    adjust,
    calibrate,
    expose,
    change,
    estimate,
    OUT,
    getdata,
    CONDITIONS,
    NX,
    NY,
)


def gradient(d, m, mid):
    # Maximum temperature envelope of an isolated mid-level pulse across
    # the track. Approximate edge slope at the unit conversion threshold.
    temp = lookup(d, m)[0].max(axis=(0, 2)).astype(float) * m["gain"] * mid
    crossing = np.flatnonzero(temp >= 1)[-1]
    return (temp[crossing] - temp[crossing + 1]) / 4.0


def terrain(d, seed):
    shape = (d.res * NY, d.res * NX)
    raw = np.random.default_rng([seed, 193]).standard_normal(shape)
    # Gaussian blur adds variances under autocorrelation. Target e^(-1/2)
    # spatial correlation at 20 nm along each direction of the coating.
    sigma = 20 / np.sqrt(2) * d.res / np.array([320, d.pitch])
    g = gaussian_filter(raw, sigma, mode="wrap")
    return (g - g.mean()) / g.std()


def run(task):
    m, size, pitch, repeat, n, start = task
    seed = start + 1000 * m["id"]
    d = replace(
        adjust(design(180, m["layer"]), 64, True), pitch=float(pitch), noise=0.01
    )
    # Diagnostic scaling only. No information from this noise-free-coating
    # calibration is provided to the receiver in the actual experiment.
    pure, _ = calibrate(d, m, seed)
    slope = gradient(d, m, pure[4])
    field = terrain(d, seed)

    def film(index):
        if size == 0:
            return m
        noise = field if repeat or index == 0 else terrain(d, seed + index)
        return dict(m, threshold=1 + size * slope * noise)

    p, rx = calibrate(d, film(0), seed)
    results = []
    for i in range(n):
        item = film(i + 1)
        f = np.random.default_rng([seed, 214, i]).bytes(codec.B)
        marks = codec.write(f)
        for case in CONDITIONS:
            signal = expose(d, item, p, marks, seed + 2 + i, change(case, i))
            z = estimate(d, rx, signal)
            values = codec.centers(z, "balanced")
            labels = np.rint(values).clip(0, 7).astype("u1")
            err = int(
                np.count_nonzero(codec.GBITS[labels] != codec.GBITS[marks.ravel()])
            )
            answer, method = codec.read(z)
            results.append(
                dict(
                    i=i,
                    case=case,
                    errors=err,
                    ok=answer == f,
                    method=method,
                    wrong=answer is not None and answer != f,
                )
            )
    return dict(
        pitch=pitch,
        seed=seed,
        model=m["id"],
        layer=m["layer"],
        repeat=repeat,
        nominal_nm=size,
        threshold_rms=size * slope,
        correlation=[
            float((field * np.roll(field, round(20 * d.res / spacing), axis=k)).mean())
            for k, spacing in enumerate([320, d.pitch])
        ],
        trials=results,
    )


def models():
    return [
        m
        for layer in range(4)
        for m in sorted(
            [s for s in getdata() if s["layer"] == layer], key=lambda s: s["score"]
        )[:2]
    ]


def main(edge=False):
    plans = [
        (0, 160, True, 12, 87000000),
        (3.5, 160, True, 12, 87000000),
        (5, 160, True, 12, 87000000),
        (5, 160, False, 12, 87000000),
        (5, 190, False, 12, 87000000),
    ]
    if edge:
        plans = [(nm, 160, True, 12, 87000000) for nm in (7.5, 10)]
    out = OUT / ("medium_edge.json" if edge else "medium.json")
    OUT.mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(5) as pool:
        allrows = []
        for args in plans:
            rows = pool.map(run, [(m, *args) for m in models()])
            allrows += rows
            ts = [t for r in rows for t in r["trials"]]
            print(
                args,
                len(ts),
                sum(t["ok"] for t in ts),
                sum(t["wrong"] for t in ts),
                np.mean([t["errors"] for t in ts]) / 6120,
                flush=True,
            )
            out.write_text(json.dumps(allrows, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main("--edge" in sys.argv)
