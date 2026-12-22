"""Compare redistributing the parity budget and learning the reader on the fly."""

from pathlib import Path
from multiprocessing import get_context
import sys
import json
import numpy as np
from comp_capture import SOURCE, OUT, capture, geometry, known, contents
from comp_joint import Joint, read_layer
from shade_codec import COUNTS
from pickup_trial import PITCH, mac


def other_models(i):
    """Unseen combinations selected by earlier optical fit, without file scores."""
    used = {v["model"] for s in SOURCE for v in s["layers"]}
    choices = []
    for j in range(4):
        rows = sorted(
            (m for m in mac.getdata() if m["layer"] == j and m["id"] not in used),
            key=lambda m: m["score"],
        )
        # Three closest unused candidates, then quartiles of remaining set.
        index = i if i < 3 else 3 + int((len(rows) - 4) * (i - 2) / 4)
        choices.append(dict(model=rows[index]["id"]))
    return dict(layers=choices)


def capacity(codec):
    area = np.pi * (58**2 - 24**2) * 1e12
    length = max(p * (n + 2) for p, n in zip(PITCH, COUNTS))
    return (area / 320) * codec.payload / (length * 2040 * 1e9)


def decode_layer(task):
    path, j = task
    return read_layer(geometry(j), known(j), np.load(path / f"L{j}.npy"))


def read_group(pool, path, codec):
    estimates = pool.map(decode_layer, [(path, j) for j in range(4)])
    pieces = codec.decode(np.concatenate(estimates))
    return pieces, codec.recover(pieces)


def trial(pool, root, codec, seed, index, noise, off):
    folder = root / f"j{seed}_{int(noise * 10000)}_{off}_{codec.width}_{codec.parity}"
    folder.mkdir(exist_ok=True, parents=True)
    source = SOURCE[index] if index < 3 else other_models(index - 3)
    data = contents(seed, codec)
    states = codec.encode(data, seed)
    blocks = np.split(states, np.cumsum(COUNTS)[:-1])
    tasks = [
        (j, v["model"], seed, noise, off, blocks[j], folder)
        for j, v in enumerate(source["layers"])
    ]
    clips = pool.map(capture, tasks)
    pieces, result = read_group(pool, folder, codec)
    wrong = sum(
        row is not None and row != (seed, x)
        for row, x in zip(pieces, codec.blocks(data), strict=True)
    )
    summary = dict(
        seed=seed,
        models=[v["model"] for v in source["layers"]],
        power=noise,
        registration=off,
        width=codec.width,
        parity=codec.parity,
        gb=capacity(codec),
        bytes_tested=len(data),
        clips=clips,
        rejected=pieces.count(None),
        wrong_blocks=wrong,
        exact=result == (seed, data),
        wrong_file=result is not None and result != (seed, data),
    )
    print(folder.name, summary["rejected"], summary["exact"], flush=True)
    (folder / "meta.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(folder, name, width, parity):
    codec = Joint(int(width), int(parity))
    root = Path(folder) / name
    jobs = [(160000000 + j * 1000000, j, 0.01, 1) for j in range(3)]
    if name == "combined" or name == "margin":
        jobs = [(160000000 + j * 1000000, j, 0.01, 3) for j in range(3)]
    elif name == "validation":
        jobs = [(400000000 + j * 1000000, j % 3, 0.01, 3) for j in range(6)]
        jobs += [(400000000 + j * 1000000, j, 0.01, 1) for j in range(3)]
    elif name == "materials":
        jobs = [(410000000 + j * 1000000, 3 + j, 0.01, 3) for j in range(6)]
    elif name == "reserve":
        jobs = [(400000000 + j * 1000000, j, 0.0125, 3) for j in range(3)]
        jobs += [(440000000 + j * 1000000, j, 0.0125, 3) for j in range(3)]
    elif name == "stress":
        jobs = [
            (400000000 + j * 1000000, j, noise, off)
            for noise, off in ((0.0125, 3), (0.01, 5))
            for j in range(3)
        ]
    elif name != "mixed":
        raise ValueError(name)
    rows = []
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        for job in jobs:
            rows.append(trial(pool, root, codec, *job))
            (OUT / (name + ".json")).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
