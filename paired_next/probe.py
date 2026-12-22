"""Two calibration strips. One row class per strip, public power staircase."""

import numpy as np
from framed import fill, write, capture, align, layout, Frame, DEV

P = np.linspace(0.60, 1.60, 21)


def probe(plan, frame, seed, bow):
    curves = []
    cl = 0
    for parity in (0, 1):
        rng = np.random.default_rng([seed, 800 + parity])
        x, _ = fill(frame, None, rng)
        x[frame.keep] = 0
        cmd = x / 7 * 1.45  # known high-contrast markers
        # Space probes by 4 rows and 5 slots. Record on just one row type per strip.
        rows = np.arange(parity, len(x), 4)
        cols = np.concatenate(
            [
                np.arange(sl.start + 4, sl.stop - 3, 5)
                for sy, sl in frame.slices
                if sy.start == 0
            ]
        )
        y, t = np.meshgrid(rows, cols, indexing="ij")
        idx = rng.permutation(y.size).reshape(y.shape) % len(P)
        x[y, t] = 7
        cmd[y, t] = P[idx]
        base, clip = write(plan, frame, x, cmd, rng)
        cl += clip
        raw, _ = capture(plan, base, rng, bow, frame.span)
        sig, _, _ = align(raw, frame, plan.pitch)
        drop = (
            np.sqrt(sig[y, 4 * t - 10]) + np.sqrt(sig[y, 4 * t + 10])
        ) / 2 - np.sqrt(sig[y, 4 * t])
        bins = idx.ravel()
        curves.append(np.bincount(bins, weights=drop.ravel()) / np.bincount(bins))
    return np.array(curves), cl


def select(curves, policy):
    limit = {"probe": 1.0, "soft": 0.16}[policy]
    out = []
    for a in curves:
        z = np.maximum.accumulate(a)
        goal = min(z[-1], limit)
        out.append(np.r_[0, np.interp(goal * (np.arange(1, 8) / 7) ** 1.18, z, P)])
    return np.array(out)


def calibrate(plan, frame, policy, seed, bow):
    curves, cl = probe(plan, frame, seed, bow)
    return select(curves, policy), 2, cl


if __name__ == "__main__":
    for mid in DEV + [53, 0]:
        a, c = probe(layout(mid, "dense"), Frame(), 900001, 0.03)
        print(mid, c, "contrast", np.round(a[0, ::2], 3))
        print(np.round(select(a, "probe")[0], 3))
