"""Recalculate the reference responses with half the time and space steps.
Keep the same heat gains used on the coarse grid."""

import json
import multiprocessing as mp
import numpy as np
from calib_screen import (
    OUT,
    NAMES,
    asdict,
    summarize,
    REACTION,
    kernel,
    history,
    PIND,
    weights,
    RATIOS,
    integrate,
    fit,
)


def refine(task):
    pair, eligible = task
    tau, diff = pair
    layers = np.unique(eligible[:, 0]).astype(int)
    fields = {layer: [] for layer in layers}
    for speed in [0, 1]:
        k = kernel(speed, tau, diff, 2)
        for layer in layers:
            h = history(k, speed, layer, 1.0) * float(PIND[speed, layer])
            base = history(k, speed, layer, 0.0) * float(PIND[speed, layer])
            g = np.unique(eligible[eligible[:, 0] == layer, 4])
            fields[layer].append(
                integrate(h, base, g, k[2], weights(2), REACTION, RATIOS)
            )
    refined = []
    for layer in layers:
        a = eligible[eligible[:, 0] == layer]
        g = np.unique(a[:, 4])
        data = fit(layer, tau, diff, g, np.stack(fields[layer], axis=2), REACTION)
        for row in a:
            f = data[(data[:, 3] == row[3]) & (data[:, 4] == row[4])][0]
            refined.append(f)
    return np.vstack(refined)


def main():
    a = np.load(OUT / "grid.npz")["rows"]
    accepted = a[a[:, -2] <= 1]
    tasks = [
        (pair, accepted[(accepted[:, 1:3] == pair).all(1)])
        for pair in np.unique(accepted[:, 1:3], axis=0)
    ]
    with mp.get_context("spawn").Pool(3) as pool:
        data = np.vstack(pool.map(refine, tasks))
    assert len(data) == len(accepted)
    np.savez_compressed(OUT / "refined.npz", rows=data, fields=NAMES)
    summary = summarize(data)
    print(summary, flush=True)
    (OUT / "refined_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    out = [dict(id=i, **asdict(x)) for i, x in enumerate(data) if x[-2] <= 1]
    (OUT / "survivors.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
