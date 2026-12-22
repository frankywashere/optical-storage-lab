"""A summed read of just the target groove. Neighbouring tracks still carry random data."""

import json
from shape_stress import CONFIG
from shape_verify import OUT, experiment


def compare():
    out = {}
    for name in ["standard", "tight", "push"]:
        out[name] = experiment(
            CONFIG[name], seed=444010, n=32, stack=False, sector="sum"
        )
        (OUT / "simple.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    compare()
