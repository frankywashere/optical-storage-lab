"""Retune each layer on additional candidate coating behaviours."""

from adaptive import A, C, E, I
from coatings import MODELS, check, precalc, best, OUT, save
from multiprocessing import get_context


def test(job):
    rank, model = job
    j = model["layer"]
    # Select a single material in this worker. The model number also keys the cached file.
    import coatings

    coatings.best = lambda layer: model if layer == j else best(layer)
    path = OUT / "cache" / f"mdl_{model['id']}_2.00000000_8.npy"
    if not path.exists():
        precalc((2.0, model, 8))
    results = []
    for b, c, k, g, p in (A, C) if j < 3 else (E, I):
        r = check(
            (2.0, b, c, k, 1.0, g, p, j, b, 16, 30000000 + rank * 100000, 12, 8, 4)
        )
        results.append(dict(set_id=rank, **r))
    path.unlink()
    return results


def jobs():
    for j in range(4):
        group = sorted((r for r in MODELS if r["layer"] == j), key=lambda m: m["score"])
        for i, index in enumerate(
            [
                1,
                2,
                len(group) // 4,
                len(group) // 2,
                3 * len(group) // 4,
                len(group) - 1,
            ]
        ):
            yield i, group[index]


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as pool:
        results = pool.map(test, list(jobs()), chunksize=1)
    save("alternatives.csv", sum(results, []))
