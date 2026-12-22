"""Local correction using estimated brightness on nearby sites. No transmitted labels at test time."""

from dataclasses import replace
import json
import numpy as np
from land500 import Case, OUT, run, train, sample, estimate_levels
from land500 import N, trial


def features(v, bits):
    # Mirror the half-site offset on even rows so left and right refer to the same physical neighbours.
    z = v / (2**bits - 1) - 0.5
    cols = [np.ones_like(z), z, np.roll(z, 1, axis=1), np.roll(z, -1, axis=1)]
    for d in [-1, 1]:
        n = np.roll(z, d, axis=0)
        # Even row centred at 0 has closest odd neighbours at columns -1 and 0.
        left = n.copy()
        left[::2] = np.roll(n[::2], 1, axis=1)
        right = n.copy()
        right[1::2] = np.roll(n[1::2], -1, axis=1)
        cols.extend([left, right])
    cols.extend([np.roll(z, d, axis=axis) for d in [-2, 2] for axis in [0, 1]])
    a = np.column_stack([u.ravel() for u in cols])
    i, j = np.triu_indices(a.shape[1] - 1)
    return np.column_stack([a, a[:, i + 1] * a[:, j + 1], a[:, 1:8] ** 3])


def local_model(case, weights):
    assert case.stagger
    xs = []
    ys = []
    for seed in range(23000, 23012):
        _, _, x, y = sample(case, seed)
        levels = estimate_levels(y, weights)
        xs.append(features(levels, case.bits))
        ys.append((x - levels).ravel())
    a = np.vstack(xs)
    coef = np.linalg.solve(
        np.einsum("ni,nj->ij", a, a) + 1e-6 * np.eye(a.shape[1]),
        np.einsum("ni,n->i", a, np.concatenate(ys)),
    )

    def corrected(v):
        pred = v + np.einsum("ni,i->n", features(v, case.bits), coef).reshape(v.shape)
        if not np.all(np.isfinite(pred)):
            raise ArithmeticError("Invalid regression output")
        return pred

    return corrected


def check():
    base = Case(300, 3, stagger=True, photons=100000)
    tests = {
        "275_plain": Case(275, 2, stagger=True),
        "300_plain": base,
        "300_mask": replace(base, write_hole=0.68),
        "300_mask_stress": replace(base, write_hole=0.68, jitter=6, dose=0.02),
        "325_mask": replace(base, gb=325, write_hole=0.68, photons=110000),
        "350_mask": replace(base, gb=350, write_hole=0.68, photons=120000),
        "500_plain": replace(base, gb=500, bits=4, photons=175000),
        "500_mask": replace(base, gb=500, bits=4, photons=175000, write_hole=0.68),
        "500_mask_doubled": replace(
            base, gb=500, bits=4, photons=350000, write_hole=0.68
        ),
        "500_perfect": replace(
            base, gb=500, bits=4, photons=0, write_hole=0.68, jitter=0, dose=0
        ),
    }
    out = {}
    for name, c in tests.items():
        w = train(c)
        local = local_model(c, w)
        direct = run(c, 30, first=104700)
        amended = [trial(c, w, seed, local) for seed in range(104700, 104730)]
        direct.update(
            corrected_trials=amended,
            corrected_recovered=sum(r["exact"] for r in amended),
            corrected_error_rate=sum(r["errors"] for r in amended)
            / (len(amended) * N * c.bits),
        )
        out[name] = direct
        print(
            name,
            direct["recovered"],
            direct["corrected_recovered"],
            round(100 * direct["error_rate"], 5),
            round(100 * direct["corrected_error_rate"], 5),
        )
    (OUT.parent / "land_decode.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    check()
