"""Decode four simulated layers separately, scoring only after final recovery."""

import numpy as np
from pathlib import Path
import sys
import json
import multiprocessing as mp
from comp_capture import OUT, geometry, known, contents
from align_rx import train_align, align_estimate
from soft_rx import soft_train, soft_read
from pickup_trial import CODE
from drive_channel import train, estimate
from shade_codec import LAYOUT, COUNTS


def layer(args):
    path, j = args
    obs = np.load(path / f"L{j}.npy")
    assert obs.shape == (COUNTS[j] + 1, 12, 680)
    d = geometry(j)
    labels = known(j)
    old = train(d, records=[(obs[0], labels)])
    t = estimate(d, old, obs[0])
    offsets = (t.reshape(labels.shape) - labels).mean(1)
    shift = (offsets - offsets.mean()).repeat(170)
    rx = soft_train(labels, t)
    aligned = train_align(d, labels, obs[0])
    ax = soft_train(labels, align_estimate(d, aligned, obs[0]))
    trials = []
    for u in obs[1:]:
        z = estimate(d, old, u)
        a = align_estimate(d, aligned, u)
        original = CODE.read(z) or CODE.read(z - shift)
        soft = soft_read(rx, z)
        clean = soft_read(ax, a)
        direct = CODE.read(a)
        results = [original, soft, direct, clean]
        # Never use a known answer to pick between disagreeing candidates.
        valid = {v for v in results if v is not None}
        combined = next(iter(valid)) if len(valid) == 1 else None
        trials.append(results + [combined])
    return trials


def replay(folder, pool):
    results = pool.map(layer, [(folder, j) for j in range(4)])
    # Only the scoring process has the file seed and simulated settings.
    trial = json.loads((folder / "meta.json").read_text())
    seed = trial["seed"]
    original = contents(seed)
    packets = CODE.group(original, seed)
    stats = {}
    for i, name in enumerate(("baseline", "soft", "alignment", "both", "union")):
        collected = [record[i] for layer in results for record in layer]
        v = CODE.recover(collected)
        rejected = [sum(r[i] is None for r in layer) for layer in results]
        wrong = sum(
            record[i] != packets[index] and record[i] is not None
            for j, layer in enumerate(results)
            for record, index in zip(
                layer, [t for t, k in enumerate(LAYOUT) if k == j], strict=True
            )
        )
        stats[name] = dict(
            rejected=rejected,
            total=sum(rejected),
            wrong_patches=wrong,
            wrong_file=v is not None and v != (seed, original),
            exact=v == (seed, original),
        )
    print(folder.name, [v["total"] for v in stats.values()], flush=True)
    return dict(**trial, strategies=stats)


def main(root, tag):
    OUT.mkdir(exist_ok=True)
    jobs = sorted(p.parent for p in (Path(root) / tag).glob("*/meta.json"))
    if not jobs:
        raise ValueError("Generate observations first")
    with mp.get_context("spawn").Pool(4) as pool:
        rows = []
        for folder in jobs:
            rows.append(replay(folder, pool))
            (OUT / (tag + ".json")).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
