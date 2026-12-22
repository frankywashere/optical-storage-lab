"""Small paired follow-up for the calibrated single-groove channel.
Run with python3 -B layer_check.py. Only layer_check.json is written.
"""

from dataclasses import replace
from statistics import mean

from calib_files import design, getdata, execute, N
from calib_confirm import (
    closest,
    adjust,
    redundancy,
    ladder,
    from_ladder,
    train,
    capture,
    recover,
)
from drive_channel import estimate, decide


def trial(d, m, start, n, drift):
    with redundancy(64):
        p, _ = from_ladder(d, ladder(d, m, start))
        training = capture(d, m, p, start + 1)
        rx = train(d, records=[training])
        # Intentionally based on a known training patch, not independent.
        fit_error = float(
            (decide(d, estimate(d, rx, training[0])) != training[3]).mean()
        )
        future = dict(m, gain=m["gain"] * (1 + drift))
        hits = 0
        errors = 0
        for seed in range(start + 2, start + 2 + n):
            s, _, original, truth = capture(d, future, p, seed)
            bits, files, _ = recover(d, rx, s)
            hits += int(files == original)
            errors += int((bits != truth).sum())
    return dict(
        hits=hits,
        n=n,
        known_ber=fit_error,
        ber=errors / (n * N * d.bits),
        gb=d.gb / 4,
        rate=d.rate,
    )


def evaluate(args):
    m, start, n, kind = args
    d = adjust(design(180, m["layer"]), 64, False)
    if kind == "noise":
        d = replace(d, noise=0.02)
    drift = 0.01 if kind == "drift" else 0.0
    eight = trial(d, m, start, n, drift)
    fallback = eight["known_ber"] > 0.01
    four = None
    if fallback or m["layer"] == 2:
        four = trial(
            replace(d, bits=2, speed=11.535, read_speed=11.535),
            m,
            start + 2_000_000,
            n,
            drift,
        )
    return dict(
        layer=d.layer,
        id=m["id"],
        start=start,
        kind=kind,
        eight=eight,
        four=four,
        fallback=fallback,
    )


def report(data):
    for kind in ["nominal", "drift", "noise", "other"]:
        rows = [r for r in data if r["kind"] == kind]
        for policy in ["original", "fixed", "adaptive"]:
            group = []
            for r in rows:
                use4 = (policy == "fixed" and r["layer"] == 2) or (
                    policy == "adaptive" and r["fallback"]
                )
                # 48 payload patches per region. An adaptive switch consumes
                # a second pair of patches (52 total instead of 50).
                cost = 50 / 52 if policy == "adaptive" and use4 else 1.0
                q = r["four"] if use4 else r["eight"]
                group.append(
                    (q["hits"], q["n"], cost * q["gb"], cost * q["rate"], int(use4))
                )
            print(
                kind,
                policy,
                sum(x[0] for x in group),
                sum(x[1] for x in group),
                "switches",
                sum(x[4] for x in group),
                "of",
                len(rows),
                "GB",
                round(4 * mean(x[2] for x in group), 3)
                if kind != "other"
                else "single layer",
                "min rate",
                round(min(x[3] for x in group), 3),
            )
        if kind == "nominal":
            for layer in range(4):
                a = [r for r in rows if r["layer"] == layer]
                print(
                    layer,
                    [round(100 * r["eight"]["known_ber"], 3) for r in a],
                    [r["eight"]["hits"] for r in a],
                    [r["four"]["hits"] if r["four"] else None for r in a],
                )


def main():
    jobs = []
    for m in closest():
        for j in range(4):
            start = 31_000_000 + 10_000 * m["layer"] + j * 100
            jobs.append((m, start, 48, "nominal"))
            if j == 0:
                jobs.extend((m, start, 12, k) for k in ("drift", "noise"))
    # Additional L3 coating that had previously produced errors.
    alt = next(m for m in getdata() if m["id"] == 276)
    jobs.extend((alt, 32_000_000 + j * 100, 48, "other") for j in range(2))
    data = execute(jobs, "layer_check", evaluate)
    report(data)


if __name__ == "__main__":
    main()
