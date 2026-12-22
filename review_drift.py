"""Blind level-centre estimation on the adaptive BDXL simulation.
No knowledge of imposed drift, test files or write settings in the retry.
"""

from dataclasses import replace
import numpy as np
from drive_channel import decide, estimate, train
from calib_files import design, capture, execute
from calib_confirm import closest, adjust, redundancy, recover, margins
from calib_probe import ladder, from_ladder
import packet
import shape_verify


def recenter(z, levels, minimum=32):
    # Whitened data gives many examples of each level in one 2040-site patch.
    center = np.arange(levels, dtype=float)
    for _ in range(3):
        ix = np.searchsorted((center[:-1] + center[1:]) / 2, z)
        sizes = np.bincount(ix, minlength=levels)
        if sizes.min() < minimum:
            return z
        center = np.bincount(ix, weights=z, minlength=levels) / sizes
    return np.interp(z, center, np.arange(levels))


def retry(d, rx, signal, local=False):
    raw = estimate(d, rx, signal)
    if local:
        # Fixed regions chosen before testing, independent of direction of drift.
        matrix = raw.reshape(12, 170)
        adjusted = matrix.copy()
        for j in range(0, 12, 3):
            for i in (0, 85):
                sub = matrix[j : j + 3, i : i + 85].ravel()
                adjusted[j : j + 3, i : i + 85] = recenter(
                    sub, d.size, minimum=12
                ).reshape(3, 85)
        z = adjusted.ravel()
    else:
        z = recenter(raw, d.size)
    out = []
    for bits, conf in zip(decide(d, z).T, margins(d, z).T):
        order = np.argsort(conf.reshape(-1, 8).min(1))
        for k in range(0, d.check + 1, 4):
            try:
                data = (
                    packet.decode(bits)
                    if k == 0
                    else shape_verify.erased(bits, order[:k])
                )
                out.append(data)
                break
            except ValueError:
                pass
        else:
            out.append(None)
    return out


def run(args):
    m, case, base, n = args
    start = base + 10_000 * m["layer"]
    d = adjust(design(180, m["layer"]), 64, False)
    with redundancy(64):

        def calibrate():
            p, _ = from_ladder(d, ladder(d, m, start))
            known = capture(d, m, p, start + 1)
            rx = train(d, records=[known])
            return p, rx, (decide(d, estimate(d, rx, known[0])) != known[3]).mean()

        p, rx, err = calibrate()
        if err > 0.01:
            start += 2_000_000
            d = replace(d, bits=2, speed=11.535, read_speed=11.535)
            p, rx, _ = calibrate()
        if case == "jump":
            gain = [0.01 * (np.arange(170)[None, :] >= 85) for _ in range(n)]
        elif case == "across":
            gain = [np.linspace(-0.015, 0.015, 170)[None, :] for _ in range(n)]
        elif case == "rows":
            gain = [np.linspace(-0.015, 0.015, 12)[:, None] for _ in range(n)]
        elif case == "skew":
            gain = [
                0.015
                * np.sin(
                    2
                    * np.pi
                    * (
                        np.arange(170)[None, :] / 170
                        + np.arange(12)[:, None] / 12
                        + i / 20
                    )
                )
                for i in range(n)
            ]
        else:
            gain = {
                "steady": np.zeros(n),
                "step": np.full(n, 0.01),
                "negative": np.full(n, -0.01),
                "ramp": np.linspace(-0.015, 0.015, n),
                "oscillation": 0.015 * np.sin(np.arange(n) * 2 * np.pi / 8),
            }[case]
        rows = []
        for i, k in enumerate(gain):
            s, _, files, _ = capture(
                d, dict(m, gain=m["gain"] * (1 + k)), p, start + 2 + i
            )
            _, old, _ = recover(d, rx, s)
            # Only allow a retry on a failed integrity check. Never look at
            # source bytes or the simulated gain to select a decoder.
            triggered = None in old
            after = retry(d, rx, s) if triggered else old
            final = retry(d, rx, s, local=True) if None in after else after
            rows.append(
                [
                    float(k) if np.ndim(k) == 0 else None,
                    int(old == files),
                    int(after == files),
                    int(triggered),
                    int(final == files),
                ]
            )
    return dict(
        layer=d.layer,
        id=m["id"],
        case=case,
        start=start,
        n=n,
        bits=d.bits,
        records=rows,
    )


def main():
    groups = [
        ("step", 31_000_000, 12),
        ("steady", 45_000_000, 48),
        ("step", 46_000_000, 48),
        ("negative", 47_000_000, 48),
        ("ramp", 48_000_000, 48),
        ("oscillation", 49_000_000, 48),
        ("jump", 50_000_000, 48),
        ("across", 51_000_000, 48),
        ("rows", 52_000_000, 48),
        ("skew", 53_000_000, 48),
    ]
    result = execute([(m, *g) for g in groups for m in closest()], "review_drift", run)
    for i, g in enumerate(groups):
        rows = [t for r in result[i * 4 : i * 4 + 4] for t in r["records"]]
        print(
            g,
            len(rows),
            sum(t[1] for t in rows),
            sum(t[2] for t in rows),
            sum(t[4] for t in rows),
            [r["bits"] for r in result[i * 4 : i * 4 + 4]],
            flush=True,
        )
        if i == 0:
            assert sum(t[1] for t in rows) == 39


if __name__ == "__main__":
    main()
