"""Compare full file recovery on the same mixed-pitch coating models."""

from dataclasses import replace
import json
from pathlib import Path
import multiprocessing as mp
import sys
import numpy as np
import slow_mac as mac
from shade_codec import Codec, PITCH, COUNTS, LAYOUT
from slow_read import powers_for, ladder
from drive_channel import estimate
from balance_medium import gradient, terrain

OUT = Path(__file__).resolve().parent / "shade_results"


def separation(stats):
    # Diagnostic after decoding. Only the evaluator receives true labels.
    count, total, squared = stats
    centers = total / count
    variance = np.maximum(0, squared / count - centers**2)
    pooled = np.sqrt((variance[:-1] + variance[1:]) / 2)
    score = np.diff(centers) / np.maximum(pooled, 1e-12)
    return dict(minimum=float(score.min()), median=float(np.median(score)))


def layer(job):
    levels, m, seed, parts, noise, edge, jitter, drift, pitch_scale = job
    c = Codec(levels)
    j = m["layer"]
    start = seed + 1000 * j
    d8 = replace(
        mac.config(m, PITCH[j] * pitch_scale, 7.69, noise, True, 3.5), jitter=jitter
    )
    d = replace(d8, bits=c.bits)
    powers8 = powers_for(d8, ladder(d8, m, start), True)
    # Same absolute threshold map across all three alphabets.
    scale = edge * gradient(d8, m, powers8[4])

    def film(index):
        return dict(m, threshold=1 + scale * terrain(d8, start + index)) if edge else m

    response = ladder(d8, film(0), start)
    p = powers_for(d, response, True)
    pattern = np.random.default_rng([541, j]).integers(
        0, levels, (mac.codec.NY, mac.codec.NX), dtype="u1"
    )
    rx = {}
    stats = {n: np.zeros((3, levels)) for n in (1, 4, 16)}
    records = []
    for i, part in enumerate([None] + parts):
        labels = pattern if i == 0 else c.encode(part)
        gain = (
            0
            if not i or not drift
            else mac.change(("steady", "plus", "minus", "skew")[(i - 1) % 4], i - 1)
        )
        mask = mac.burned(d, film(i + 1), p, labels, start + i + 1, gain)
        q = mac.device(d, mask, start + i + 1, True)
        for n in (1, 4, 16):
            s = (q[:n].mean(axis=0) + 0.5) / 320 + 0.25
            if i == 0:
                rx[n] = mac.train(d, records=[(s, labels)])
                continue
            z = estimate(d, rx[n], s)
            out = c.read(z)
            u = c.normalize(z)
            for row, weights in zip(stats[n], (None, u, u * u)):
                row += np.bincount(labels.ravel(), weights, minlength=levels)
            hard = np.rint(u).clip(0, levels - 1).astype("u1")
            errors = int(np.count_nonzero(hard != labels.ravel()))
            bit_errors = int(np.count_nonzero(c.gray[hard] != c.gray[labels.ravel()]))
            records.append(
                (n, out, errors, bit_errors, out is not None and out != part)
            )
    return dict(
        layer=j,
        model=m["id"],
        powers=p.tolist(),
        distinct=len(np.unique(p)),
        adjacent_separation={str(n): separation(stats[n]) for n in stats},
        min_nonzero_gap=float(np.min(np.diff(p[1:]) / p[1:-1])),
    ), records


def run(
    pool,
    levels,
    seed,
    models,
    noise=0.02,
    edge=5.0,
    jitter=3.0,
    drift=True,
    pitch_scale=1.0,
    widen_l2=False,
):
    c = Codec(levels)
    scales = [pitch_scale] * 4
    if widen_l2:
        scales[2] = 205.0 / PITCH[2]
    spacing = [p * s for p, s in zip(PITCH, scales)]

    def length(pitches):
        return max(p * (count + 2) for p, count in zip(pitches, COUNTS))

    net_gb = c.gb * length(PITCH) / length(spacing)
    f = np.random.default_rng([seed, 91]).bytes(c.payload)
    parts = c.group(f, seed)
    films = {m["id"]: m for m in mac.getdata()}
    tasks = [
        (
            levels,
            films[mid],
            seed,
            [x for x, k in zip(parts, LAYOUT) if j == k],
            noise,
            edge,
            jitter,
            drift,
            scales[j],
        )
        for j, mid in enumerate(models)
    ]
    results = pool.map(layer, tasks)
    scans = []
    for n in (1, 4, 16):
        records = [r for _, rows in results for r in rows if r[0] == n]
        assert len(records) == 192
        decoded = c.recover([r[1] for r in records])
        scans.append(
            dict(
                looks=n,
                exact_file=decoded == (seed, f),
                wrong_file=decoded is not None and decoded != (seed, f),
                accepted_wrong=sum(r[4] for r in records),
                rejected_by_layer=[
                    sum(r[1] is None for r in rows if r[0] == n) for _, rows in results
                ],
                rejected=sum(r[1] is None for r in records),
                shade_error=sum(r[2] for r in records) / (192 * 2040),
                bit_error=sum(r[3] for r in records) / (192 * c.n),
            )
        )
    print(
        seed,
        levels,
        c.payload,
        round(net_gb, 2),
        [
            (
                r["looks"],
                r["rejected"],
                r["exact_file"],
                round(100 * r["shade_error"], 2),
            )
            for r in scans
        ],
        flush=True,
    )
    return dict(
        seed=seed,
        noise=noise,
        nominal_edge_nm=edge,
        jitter=jitter,
        drift=drift,
        levels=levels,
        net_gb=net_gb,
        pitches_nm=spacing,
        pitch_scale=pitch_scale,
        payload=c.payload,
        layers=[r[0] for r in results],
        scans=scans,
    )


def main(name):
    if name == "paired":
        cases = [(levels, 129000000, mac.GROUPS[1]) for levels in (8, 16, 32)]
    elif name == "favorable":
        cases = [
            (levels, 133000000, mac.GROUPS[2], 0.01, 0.0, 3.0, False)
            for levels in (8, 16, 32)
        ]
    elif name == "ideal":
        cases = [
            (levels, 134000000, mac.GROUPS[1], 0.0, 0.0, 0.0, False)
            for levels in (16, 32)
        ]
    elif name == "wide":
        cases = [
            (32, 129000000, mac.GROUPS[1], 0.02, 5.0, 3.0, True, 1.25),
            (32, 133000000, mac.GROUPS[2], 0.01, 0.0, 3.0, False, 1.25),
            (32, 134000000, mac.GROUPS[1], 0.0, 0.0, 0.0, False, 1.25),
        ]
    elif name == "tolerance":
        # Change only the write errors on the same wider-spaced 32-level file.
        cases = [
            (32, 134000000, mac.GROUPS[1], noise, 0.0, jitter, False, 1.25)
            for noise, jitter in (
                (0.0025, 0),
                (0.005, 0),
                (0.01, 0),
                (0, 3),
                (0.0025, 1),
                (0.005, 1),
                (0.01, 3),
            )
        ]
    elif name == "matched":
        cases = [
            (32, 137000000 + j * 1000000, mac.GROUPS[j], noise, edge, 1.0, False, 1.25)
            for j in (0, 1, 2)
            for noise, edge in ((0.005, 0.0), (0.01, 0.0), (0.005, 1.0))
        ]
    elif name == "rescue":
        cases = [
            (32, seed, mac.GROUPS[j], 0.005, 1.0, 1.0, False, 1.25, True)
            for j, seed in (
                (0, 137000000),
                (1, 138000000),
                (0, 140000000),
                (1, 141000000),
                (2, 142000000),
            )
        ]
    elif name == "challenge":
        cases = [
            (32, seed, mac.GROUPS[j], 0.01, 1.0, 1.0, False, 1.25, True)
            for j, seed in ((0, 140000000), (1, 141000000), (2, 142000000))
        ] + [(32, 129000000, mac.GROUPS[1], 0.02, 5.0, 3.0, True, 1.25, True)]
    elif name == "repeat":
        cases = [
            (16, seed, mac.GROUPS[j], 0.01, 0.0, 3.0, False)
            for j in (2, 1, 0)
            for seed in (135000000, 136000000)
        ]
    elif name == "stress":
        cases = [
            (16, 133000000, mac.GROUPS[2], noise, edge, 3.0, drift)
            for noise, edge, drift in [
                (0.01, 1, False),
                (0.01, 2, False),
                (0.01, 5, False),
                (0.02, 0, False),
                (0.01, 0, True),
                (0.02, 5, True),
            ]
        ]
    else:
        raise ValueError(name)
    OUT.mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(4) as pool:
        results = []
        for case in cases:
            results.append(run(pool, *case))
            (OUT / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
