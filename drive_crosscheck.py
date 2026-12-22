"""Close the speed gap for slower two-row designs. No adaptive loops."""

from drive_search import evaluate, plan, OUT
from drive_refine import best
from dataclasses import replace
from itertools import product
import json


def crosscheck():
    found = []
    for target in [200, 225, 250, 275, 300, 350, 500]:
        choices = []
        for bits, (width, top) in product(
            [2, 3, 4], [(4.0, 1.35), (5.0, 1.25), (6.0, 1.25), (7.5, 1.18)]
        ):
            d = plan(
                target,
                bits,
                11.535,
                width,
                top,
                tracks=2,
                relief=30.0,
                gamma=1.18,
                stagger=True,
            )
            if d.pitch - d.speed * d.width < 22 or d.rate < 10:
                continue
            choices.append(evaluate(d, seeds=(713304, 713305)))
        a = min(choices, key=lambda z: z["ber"])
        print(
            "extra",
            target,
            len(choices),
            sum(z["success"] == 2 for z in choices),
            round(100 * a["ber"], 3),
            flush=True,
        )
        found.extend(choices)
    (OUT / "fast_extra.json").write_text(json.dumps(found, indent=1) + "\n")
    out = []
    for target in [350, 500]:
        for relief in [0.0, 30.0, 60.0]:
            for tight in [False, True]:
                d = replace(
                    best(2, target),
                    relief=relief,
                    noise=0.003 if tight else 0.01,
                    jitter=1 if tight else 3,
                )
                q = evaluate(d, seeds=range(890012, 890018))
                out.append(q)
                print(
                    target,
                    relief,
                    tight,
                    q["success"],
                    round(100 * q["ber"], 3),
                    flush=True,
                )
    (OUT / "stress_extra.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    crosscheck()
