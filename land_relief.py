"""A sensitivity check for coherent reflections from different stripe heights."""

from dataclasses import asdict, replace
import json
from land500 import Case, OUT, N, train, trial
from land_decode import local_model


def check():
    a = Case(
        500, 4, stagger=True, write_hole=0.68, photons=2800000, jitter=1, dose=0.003
    )
    b = replace(a, gb=350, bits=3, photons=120000, jitter=3, dose=0.01)
    d = Case(275, 2, stagger=True)
    out = []
    for base in [a, b, d]:
        for offset in [0, 10, 30, 60, 90]:
            c = replace(base, relief_deg=offset)
            w = train(c)
            local = local_model(c, w)
            rows = [trial(c, w, seed, local) for seed in range(990050, 990080)]
            res = dict(
                case=asdict(c),
                dx_nm=c.dx,
                error_rate=sum(r["errors"] for r in rows) / (len(rows) * N * c.bits),
                recovered=sum(r["exact"] for r in rows),
                trials=rows,
            )
            out.append(res)
            print(c.gb, offset, res["recovered"], round(100 * res["error_rate"], 5))
    (OUT.parent / "land_relief.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    check()
