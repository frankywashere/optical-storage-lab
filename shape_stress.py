"""New, disjoint holdout batches. Each run uses one dictionary and identical seeds across conditions."""

import sys
import json
from pathlib import Path
import numpy as np
from shape_verify import experiment, OUT, pc, get, book, recover, Weighted, Run

CONFIG = {
    "margin": (7, 5, 2, 1.9),
    "standard": (8, 6, 2, 1.9),
    "tight": (6, 5, 1, 1.85),
    "push": (6, 6, 1, 2.1),
}


def test(label):
    spec = CONFIG[label]
    cases = [
        ("nominal", dict(n=32, record=label == "standard")),
        ("fine", dict(n=5, res=40, order=3)),
        ("sum", dict(n=5, sector="sum")),
        ("no_neighbour_scans", dict(n=5, stack=False)),
        ("dim", dict(n=5, runoptions=dict(full_count=25000))),
        ("placement", dict(n=5, noise=pc.Noise(0.01, 6))),
        ("bias", dict(n=5, noise=pc.Noise(0.01, 3, 0.01))),
        ("dose", dict(n=5, noise=pc.Noise(0.02, 3))),
        ("phase_zero", dict(n=5, phase=0.0)),
        ("sharp", dict(n=5, noise=pc.Noise(0.005, 1.5))),
    ]
    if label == "push":
        cases = cases[:2] + cases[-1:]
    data = {}
    for i, (name, kw) in enumerate(cases):
        print(label, name, flush=True)
        data[name] = experiment(spec, seed=240113, **kw)
        (OUT / f"stress_{label}.json").write_text(json.dumps(data, indent=1) + "\n")


def replay(path, output):
    z = np.load(path)
    spec = tuple(map(int, z["spec"][:3])) + (float(z["spec"][-1]),)
    b = book(get(*spec))
    rx = Weighted(
        b, res=int(z["res"]), memory=False, run=Run(order=int(z["order"]), iterations=4)
    )
    received, _, _ = recover(rx, {-1: z["minus"], 0: z["centre"], 1: z["plus"]})
    if None in received:
        raise ValueError("Uncorrectable capture")
    Path(output).write_bytes(b"".join(received))


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        replay(*sys.argv[2:])
    else:
        test(sys.argv[1])
