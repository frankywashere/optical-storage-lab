"""One refinement only. Compare both recording geometries at the same process limits."""

from itertools import product
import json
from drive_search import plan, evaluate, OUT
from drive_write import Design


def candidate(t):
    if t == 1:
        for gb in [160, 170, 180, 190]:
            for shape, parity, gamma, stag in product(
                [(7.5, 1.25), (9.0, 1.18)], [32, 48], [0.9, 1.0, 1.18], [False, True]
            ):
                yield plan(gb, 3, 7.69, *shape, check=parity, gamma=gamma, stagger=stag)
    else:
        for gb in [250, 275, 300, 325, 350, 400, 500]:
            for b, shape, parity in product(
                [2, 3, 4], [(5.0, 1.25), (6.0, 1.25), (7.5, 1.18)], [32, 48]
            ):
                yield plan(
                    gb,
                    b,
                    7.69,
                    *shape,
                    check=parity,
                    tracks=2,
                    relief=30.0,
                    stagger=True,
                )


def run(t):
    out = []
    for d in candidate(t):
        try:
            r = evaluate(d, seeds=(460710, 460711))
        except ValueError as e:
            if str(e) not in (
                "insufficient rate",
                "insufficient interval",
                "two pulse envelopes overlap",
            ):
                raise
            continue
        out.append(r)
    (OUT / f"refine{t}.json").write_text(json.dumps(out, indent=1) + "\n")
    for target in sorted(set(round(o["gb"]) for o in out)):
        chosen = [o for o in out if round(o["gb"]) == target]
        best = min(chosen, key=lambda o: (-o["success"], o["ber"]))
        print(
            t,
            target,
            len(chosen),
            sum(r["success"] == 2 for r in chosen),
            round(100 * best["ber"], 3),
            [
                best["design"][k]
                for k in ("bits", "width", "top", "gamma", "check", "stagger")
            ],
            flush=True,
        )


def best(t, target):
    data = json.loads((OUT / f"refine{t}.json").read_text())
    cand = [o for o in data if round(o["gb"]) == target]
    return Design(**min(cand, key=lambda o: (-o["success"], o["ber"]))["design"])


if __name__ == "__main__":
    import sys

    run(int(sys.argv[1]))
