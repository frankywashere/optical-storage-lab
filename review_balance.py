"""Test Claude's fixed-count sorting idea before coding. One row per layer model.
Score 6 balanced 4 x 64 rectangles in a 12 x 170 patch, other sites random.
Calibration and all three drift cases share the same four data seeds per model.
"""

import numpy as np
from math import factorial
from calib_files import imprint, design, getdata, execute
from drive_channel import train, estimate, observe, coefficient
from calib_confirm import adjust
from calib_probe import ladder, from_ladder
from review_drift import recenter


def blocks(matrix):
    return matrix[:, :128].reshape(3, 4, 2, 64).transpose(0, 2, 1, 3).reshape(6, 256)


def insert(matrix, rows):
    matrix[:, :128] = rows.reshape(3, 2, 4, 64).transpose(0, 2, 1, 3).reshape(12, 128)


def labels(x):
    return np.argsort(np.argsort(x, axis=1), axis=1) // 32


def patch(d, m, p, seed, drift):
    rng = np.random.default_rng(seed)
    state = rng.integers(0, 8, (12, 170))
    insert(
        state,
        np.stack([rng.permutation(np.repeat(np.arange(8), 32)) for _ in range(6)]),
    )
    mask = imprint(d, dict(m, gain=m["gain"] * (1 + drift)), p, state, rng)
    signal = observe(d, mask * (-m["field"] / coefficient(d.layer, 0.0).real), rng)
    return signal, state


def score(z, truth, sort):
    out = (
        labels(blocks(z.reshape(12, 170)))
        if sort
        else np.clip(np.rint(blocks(z.reshape(12, 170))), 0, 7)
    )
    err = (out != blocks(truth)).sum(1)
    return [int(err.sum()), int((err == 0).sum())]


def assess(m):
    d = adjust(design(180, m["layer"]), 64, False)
    seed = 60_000_000 + 10000 * m["layer"]
    p, _ = from_ladder(d, ladder(d, m, seed))
    rx = train(d, records=[patch(d, m, p, seed + 1, 0.0)])
    result = {}
    for percent in [-2, 0, 2]:
        drift = percent / 100.0
        first = patch(d, m, p, seed + 2, drift)[0]
        z = estimate(d, rx, first)
        synthetic = np.clip(np.rint(recenter(z, 8)), 0, 7).reshape(12, 170)
        insert(synthetic, labels(blocks(z.reshape(12, 170))))
        updated = train(d, records=[(first, synthetic)])
        sums = np.zeros((4, 2), int)
        for i in range(3, 6):
            s, states = patch(d, m, p, seed + i, drift)
            z = estimate(d, rx, s)
            sums += np.array(
                [
                    score(z, states, False),
                    score(recenter(z, 8), states, False),
                    score(z, states, True),
                    score(estimate(d, updated, s), states, True),
                ]
            )
        result[str(percent)] = sums.tolist()
    return dict(
        id=m["id"], layer=m["layer"], seeds=list(range(seed, seed + 6)), result=result
    )


def main():
    print("fixed bits", (factorial(256) // factorial(32) ** 8).bit_length() - 1)
    out = execute(getdata(), "review_balance", assess)
    for j in ["-2", "0", "2"]:
        a = np.array([r["result"][j] for r in out])
        print(
            j,
            len(a) * 18,
            "blocks",
            a.sum(0).tolist(),
            100 * a.sum(0)[:, 0] / (len(a) * 18 * 256),
        )


if __name__ == "__main__":
    main()
