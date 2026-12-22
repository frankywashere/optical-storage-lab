"""Confirm parity choices at new seeds and include a more demanding sampling test."""

import json
import sys
from shape_parity import protection
from shape_verify import experiment, pc, OUT


def confirm(name):
    spec = {"dense": (6, 6, 1, 2.1), "guard": (7, 6, 2, "single")}[name]
    results = []
    for checks in [40, 48]:
        with protection(checks):
            for label, kw in [
                ("new", dict(n=32)),
                ("fine", dict(res=40, order=3, n=4)),
                ("placement", dict(noise=pc.Noise(0.01, 6), n=4)),
                ("dose", dict(noise=pc.Noise(0.02, 3), n=4)),
            ]:
                print(name, checks, label, flush=True)
                m = experiment(spec, seed=920010, **kw)
                results.append(dict(**m, parity=checks, label=label))
                (OUT / f"holdout_{name}.json").write_text(
                    json.dumps(results, indent=1) + "\n"
                )


if __name__ == "__main__":
    confirm(sys.argv[1])
