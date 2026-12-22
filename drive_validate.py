"""Independent file recovery, saved detector readout, all four layers."""

import json
import sys
from dataclasses import replace, asdict
import numpy as np
from drive_write import OUT, Design, program, reference
from drive_search import evaluate
from drive_refine import best
from drive_channel import capture, train, test, estimate, decode
from shape_parity import protection


def verify(name):
    configs = {
        "grooves": [(1, t) for t in [160, 170, 180, 190]],
        "extra": [(2, t) for t in [300, 350, 500]],
    }
    results = []
    for tracks, target in configs[name]:
        main = best(tracks, target)
        for layer in range(4):
            d = replace(main, layer=layer)
            seeds = range(
                308500 + 100 * layer, 308500 + 100 * layer + (16 if tracks == 1 else 5)
            )
            row = evaluate(d, seeds)
            results.append(row)
            print(
                tracks,
                target,
                layer,
                row["success"],
                len(seeds),
                round(100 * row["ber"], 4),
                round(row["rate"], 3),
                round(row["mean_mw_estimate"], 2),
                flush=True,
            )
            (OUT / f"verify_{name}.json").write_text(
                json.dumps(results, indent=1) + "\n"
            )


def freeze(target):
    d = replace(best(1, target), layer=0)
    with protection(d.check):
        rx = train(d)
        s, x, files, bits = capture(d, 730910)
        r = test(d, rx, (s, x, files, bits))
        print("recording", r)
        np.savez_compressed(
            OUT / "blind.npz", trace=s, **rx, design=json.dumps(asdict(d))
        )
        (OUT / "original.bin").write_bytes(b"".join(files))
        commands, area = program(d)
        config = dict(
            design=asdict(d),
            integrated_max_area_nm2=area,
            relative_levels=(commands / reference()).tolist(),
            nominal_grid_nm=d.pitch,
        )
        (OUT / "selected.json").write_text(json.dumps(config, indent=2) + "\n")


def replay(src, dest):
    from pathlib import Path

    z = np.load(src)
    d = Design(**json.loads(str(z["design"])))
    with protection(d.check):
        b = decode(d, estimate(d, z, z["trace"]))
    if None in b:
        raise ValueError("File did not decode")
    Path(dest).write_bytes(b"".join(b))


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        replay(*sys.argv[2:])
    elif sys.argv[1] == "freeze":
        freeze(int(sys.argv[2]))
    else:
        verify(sys.argv[1])
