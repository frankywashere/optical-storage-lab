"""Fresh test cases with previous-symbol heat and more than one track of reader data."""

import json
from shape_channel import OUT, book, find, trial, metrics, Run
from shape_decoder import Weighted


def run():
    results = []
    for ticks, bits, gap in [
        (7, 5, 2),
        (7, 6, 2),
        (6, 5, 2),
        (5, 4, 2),
        (8, 6, 2),
        (8, 7, 2),
        (5, 5, 1),
        (6, 5, 1),
        (6, 6, 1),
        (5, 4, 1),
        (4, 4, 1),
    ]:
        for kind in ["all", "single"]:
            r = find(ticks, bits, gap, kind)
            b = book(r)
            rx = Weighted(b, res=28, memory=True, run=Run(order=2, iterations=4))
            ts = [trial(rx, seed, stack=True) for seed in range(86001, 86005)]
            m = metrics(b, ts)
            print(
                ticks,
                bits,
                gap,
                kind,
                round(m["net_GB"], 2),
                round(100 * m["ber"], 4),
                m["recovered"],
                flush=True,
            )
            results.append(dict(**r, **m))
            (OUT / "tune.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    run()
