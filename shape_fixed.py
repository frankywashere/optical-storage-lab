"""One constant write power per dictionary. Only pulse start and duration vary."""

import json
import numpy as np
from scipy.spatial.distance import cdist
from shape_rank import rows, placements, embed, reorder, farthest, OUT
from shape_channel import book, metrics, trial, Run
from shape_decoder import Weighted


def choices(ticks, gap, nbits, keep=2):
    ids, off = placements(ticks, gap, "single")
    z = embed(ids, off, ticks, "split")
    power = rows()[ids, 4]
    candidates = []
    for a in np.unique(power):
        ii = np.flatnonzero(power == a)
        if len(ii) < 2**nbits:
            continue
        pick = ii[farthest(z[ii], 2**nbits)]
        d = cdist(z[pick], z[pick])
        np.fill_diagonal(d, np.inf)
        score = np.percentile(d.min(1), 10)
        candidates.append((score, a, pick))
    for score, a, pick in sorted(candidates, reverse=True)[:keep]:
        s = reorder(z, pick)
        yield dict(
            ticks=ticks,
            gap=gap,
            kind="constant",
            sector="split",
            bits=nbits,
            power=a,
            score=score,
            selected=[[int(i), float(o)] for i, o in zip(ids[s], off[s])],
            unique_recipes=len(np.unique(ids[s])),
        )


def scan():
    result = []
    for ticks, gap, bits in [
        (7, 2, 5),
        (8, 2, 6),
        (6, 2, 5),
        (7, 2, 6),
        (6, 1, 5),
        (5, 1, 4),
        (5, 1, 5),
        (6, 1, 6),
    ]:
        for r in choices(ticks, gap, bits):
            b = book(r)
            rx = Weighted(b, res=28, memory=True, run=Run(order=2, iterations=4))
            ts = [trial(rx, seed, stack=True) for seed in range(90601, 90604)]
            m = metrics(b, ts)
            print(
                ticks,
                bits,
                gap,
                round(r["power"], 2),
                r["unique_recipes"],
                round(m["net_GB"], 2),
                round(100 * m["ber"], 4),
                m["recovered"],
                flush=True,
            )
            result.append(dict(**r, **m))
            (OUT / "fixed.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    scan()
