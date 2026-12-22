"""Compare two strict L2 fits under identical test seeds after screening."""

from calib_confirm import (
    adjust,
    redundancy,
    ladder,
    from_ladder,
    train,
    capture,
    recover,
)
from calib_files import design, OUT, execute, getdata, N
import json
from calib_screen import PIND


def task(data):
    m, check = data
    d = adjust(design(180, 2), check, False)
    start = 28_200_000
    with redundancy(check):
        trace = ladder(d, m, start)
        p, _ = from_ladder(d, trace)
        decoder = train(d, records=[capture(d, m, p, start + 1)])
        rows = []
        for seed in range(start + 2, start + 50):
            s, _, files, bits = capture(d, m, p, seed)
            pred, out, retries = recover(d, decoder, s)
            rows.append(
                dict(
                    seed=seed,
                    ok=files == out,
                    retries=retries,
                    errors=int((pred != bits).sum()),
                )
            )
    return dict(
        model=m,
        gb=d.gb,
        probe=trace.tolist(),
        powers_relative_to_4x=(p / PIND[1, 2]).tolist(),
        success=sum(r["ok"] for r in rows),
        ber=sum(r["errors"] for r in rows) / (48 * d.bits * N),
        trials=rows,
    )


def main():
    # Screen-selected contrast case. Scores are diagnostics, not an unbiased
    # estimate of failure across all materials.
    materials = {
        m["id"]: m for m in getdata() if m["layer"] == 2 and m["strict_score"] <= 1.0
    }
    results = json.loads((OUT / "population.json").read_text())
    cases = [r for r in results if r["id"] in materials and r["base"] == 180]
    pair = [materials[pick(cases, key=lambda r: r["ber"])["id"]] for pick in (min, max)]
    out = execute([(m, c) for m in pair for c in [32, 64]], "pair", task)
    for r in out:
        print(r["model"]["id"], r["gb"], r["success"], r["ber"])


if __name__ == "__main__":
    main()
