"""Alternate the two first repair attempts on a fixed sample of difficult strips."""

from audit import position, expected

from time import perf_counter
from revise import (
    np,
    HERE,
    g,
    P,
    W,
    parse,
    fit,
    refine,
    observe,
    fast_decode,
    write_csv,
)


def run():
    layer = 2
    loc = HERE / "recording"
    labels = np.load(loc / "label2.npy")

    def fetch(j):
        return np.load(loc / f"v2_{j}_10.npy")

    d, model, predict = refine(fit(layer, [fetch(j) for j in range(-5, 0)], labels))
    old = parse(HERE / "check/initial2.bin", layer)
    assert old == parse(HERE / "fast/initial2.bin", layer)
    ids = [j for j, row in enumerate(old) if None in row]
    sample = [ids[int(q)] for q in np.linspace(0, len(ids) - 1, 32)]
    assert len(set(sample)) == 32
    results = []
    pending = []
    for t, j in enumerate([sample[0]] + sample):
        v = g.retime(fetch(j // 2), P)
        if j % 2:
            v = np.roll(v, 12, axis=1)
        _, err, raw = observe(d, model, v)
        row = dict(strip=j, prior=9 - old[j].count(None))
        for mode in ["fast", "ref"] if t % 2 else ["ref", "fast"]:
            buf = np.empty((9, W[layer] * 8))
            start = perf_counter()
            if mode == "fast":
                answer, _ = fast_decode(
                    d, j, err, raw, 24, predict, old[j], capture=buf
                )
            else:
                answer, _ = g.adjust.decode(
                    d,
                    j,
                    err,
                    raw,
                    rounds=24,
                    predictor=predict,
                    prior=old[j],
                    capture=buf,
                )
            row[mode + "_s"] = perf_counter() - start
            row[mode + "_packets"] = 9 - answer.count(None)
            pending.append((j, answer))
        if t:
            results.append(row)
    _, blocks = expected(layer, 18)
    for j, got in pending:
        for i, u in enumerate(got):
            if u is None:
                assert old[j][i] is None
                continue
            a, b = position(j, i, 18)
            assert u == (layer * 1000000 + 9 * j + i).to_bytes(4, "big") + blocks[a][b]
    write_csv(HERE / "fast/benchmark.csv", results)
    totals = {k: sum(r[k] for r in results) for k in results[0] if k != "strip"}
    print(totals, "speedup", totals["ref_s"] / totals["fast_s"])


if __name__ == "__main__":
    run()
