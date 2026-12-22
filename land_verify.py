"""Extra independent validation with lost area and full-pupil writing."""

from dataclasses import asdict, replace
import json
from land500 import Case, OUT, N, train, trial, B
from land_decode import local_model


def check():
    a = Case(
        500, 4, stagger=True, write_hole=0.68, photons=2800000, jitter=1, dose=0.003
    )
    b = replace(a, gb=350, bits=3, photons=120000, jitter=3, dose=0.01)
    configs = {
        "350": (b, 1.0),
        "350_spare": (b, 0.95),
        "500": (a, 1.0),
        "500_spare": (a, 0.95),
        "500_spare_low": (a, 0.90),
        "500_clear": (replace(a, write_hole=0), 1.0),
        "500_moderate": (replace(a, photons=175000, jitter=3, dose=0.01), 1.0),
        "500_relaxed": (replace(a, photons=1400000), 1.0),
    }
    out = {}
    for name, (base, frac) in configs.items():
        c = replace(base, gb=base.gb / frac)
        w = train(c)
        local = local_model(c, w)
        rows = [trial(c, w, seed, local) for seed in range(708000, 708200)]
        res = dict(
            case=asdict(c),
            target_gb=base.gb,
            usable_area=frac,
            dx_nm=c.dx,
            payload_bytes=B * c.bits * len(rows),
            error_rate=sum(r["errors"] for r in rows) / (len(rows) * N * c.bits),
            recovered=sum(r["exact"] for r in rows),
            trials=rows,
        )
        out[name] = res
        print(
            name,
            res["recovered"],
            round(100 * res["error_rate"], 5),
            res["payload_bytes"],
        )
    (OUT.parent / "land_verify.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    check()
