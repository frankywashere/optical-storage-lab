"""Cost of the ideal 500 GB result in detector counts and write precision."""

from dataclasses import asdict, replace
import json
from land500 import Case, OUT, N, train, trial
from land_decode import local_model


def experiments():
    a = Case(500, 4, stagger=True, write_hole=0.68, photons=0, jitter=0, dose=0)
    for p in [0, 175000, 700000, 1400000, 2800000, 5600000]:
        yield "read_only", replace(a, photons=p)
    for j, d in [(3, 0), (0, 0.01), (3, 0.01), (1.5, 0.005), (1, 0.003)]:
        yield "write_only", replace(a, jitter=j, dose=d)
    for j, d in [(3, 0.01), (1.5, 0.005), (1, 0.003), (0.5, 0.002)]:
        for p in [1400000, 2800000]:
            yield "combined", replace(a, photons=p, jitter=j, dose=d)
    for gb in [350, 400, 450, 500]:
        for k in [3, 4]:
            yield (
                "density",
                replace(
                    a, gb=gb, bits=k, photons=175000 * gb / 500, jitter=3, dose=0.01
                ),
            )
    for gb, k, p, j, d in [
        (350, 3, 120000, 3, 0.01),
        (350, 3, 120000, 6, 0.02),
        (500, 4, 175000, 3, 0.01),
        (500, 4, 2800000, 1, 0.003),
    ]:
        yield "fine", replace(a, gb=gb, bits=k, photons=p, jitter=j, dose=d, res=16)


def main():
    data = []
    for kind, c in experiments():
        w = train(c)
        local = local_model(c, w)
        rows = [trial(c, w, seed, local) for seed in range(201040, 201070)]
        res = dict(
            group=kind,
            **asdict(c),
            dx_nm=c.dx,
            error_rate=sum(r["errors"] for r in rows) / (len(rows) * N * c.bits),
            recovered=sum(r["exact"] for r in rows),
            trials=rows,
        )
        data.append(res)
        print(
            kind,
            c.gb,
            c.bits,
            c.jitter,
            c.dose,
            c.photons,
            res["recovered"],
            round(100 * res["error_rate"], 5),
        )
    (OUT.parent / "land_limits.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
