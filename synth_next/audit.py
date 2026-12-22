"""Check saved cases, their inputs, and equivalent paired sensor calculations."""

import csv
import sys
import math
from bench import HERE, compare, np, digest


def run(full):
    with (HERE / "benchmark.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8
    for L in range(4):
        obs = np.load(HERE / "fixtures" / f"l{L}" / f"view{59 * L}.npy")
        assert (
            obs.shape == (2, 24, 6384)
            and obs.dtype == np.float64
            and np.isfinite(obs).all()
        )
        checks = list(compare(L, (64, 144) if full else (2, 4)))
        for i, (old, total) in enumerate([(0, 64), (64, 144)]):
            saved = rows[2 * L + i]
            assert tuple(
                map(
                    int, (saved[k] for k in ["layer", "index", "old", "total", "slips"])
                )
            ) == (L, 59 * L, old, total, 0)
            assert saved["order"] == ["reference", "fast"][(i + L) % 2]
            assert all(
                0 < float(saved[k]) < math.inf for k in ("fast_s", "reference_s")
            )
            assert saved["view_sha256"] == digest(obs)
            for k in ("sum_sha256", "average_sha256"):
                assert len(bytes.fromhex(saved[k])) == 32
                if full:
                    assert saved[k] == checks[i][k]
    ref = sum(float(r["reference_s"]) for r in rows)
    fast = sum(float(r["fast_s"]) for r in rows)
    print("Saved acquisition time", ref, fast, ref / fast)
    print(
        "Matched cumulative sums, averages and slips on all layers at",
        "64 and 144 passes" if full else "2 and 4 passes",
    )


if __name__ == "__main__":
    assert sys.argv[1:] in ([], ["full"])
    run(bool(sys.argv[1:]))
