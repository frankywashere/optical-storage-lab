"""Check each likelihood update from the optical observations under both implementations."""

from pathlib import Path
import sys
from time import perf_counter
from hashlib import sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "region_next"))
sys.path.insert(0, str(ROOT))
from audit import expected, position
from area_rx import fit, P, np, g, inspect_strip, write_csv
import rowfix
from kernel_next import predict

FOLDER = ROOT / "region_next/recording"


def layer(L):
    count = 6 if L == 1 else 10

    def read(i):
        return np.load(FOLDER / f"v{L}_{i}_{count}.npy")

    params = fit(L, [read(i) for i in range(-5, 0)], np.load(FOLDER / f"label{L}.npy"))
    old = rowfix.refine(params)[2]
    d, model, new = predict.refine(params)
    assert getattr(new, "native_used", False), "The benchmark requires Clang"
    rows = []
    packets = []
    warmup = True

    def compare(prob, err):
        nonlocal warmup
        rep = len(rows)
        outputs = [None, None]
        timing = [None, None]
        for lane in (0, 1) if rep % 2 == 0 else (1, 0):
            fn = (old, new)[lane]
            start = perf_counter()
            outputs[lane] = fn(prob, err)
            timing[lane] = perf_counter() - start
        a, b = outputs
        assert np.isfinite(b).all()
        mismatch = np.count_nonzero(a.view(np.uint64) != b.view(np.uint64))
        assert mismatch == 0, (L, j, rep, mismatch, np.max(abs(a - b)))
        if warmup:
            warmup = False
        else:
            rows.append(
                dict(
                    layer=L,
                    strip=j,
                    index=rep,
                    reference_s=timing[0],
                    vector_s=timing[1],
                    different=int(mismatch),
                    entries=b.size,
                )
            )
        return b

    for j in [0, 73, 142, 215, 286, 359]:
        v = g.retime(read(j // 2), P)
        if j % 2:
            v = np.roll(v, 12, axis=1)
        result, shift, n = inspect_strip(d, model, compare, j, v, [None] * 9, 16)
        packets.extend([(j, i, u) for i, u in enumerate(result)])
    # Reveal expected bytes only after decoding.
    _, encoded = expected(L, 18)
    selected = []
    for j, i, u in packets:
        if u is None:
            continue
        a, b = position(j, i, 18)
        assert u == (L * 1000000 + 9 * j + i).to_bytes(4, "big") + encoded[a][b]
        selected.append(dict(layer=L, strip=j, lane=i, digest=sha256(u).hexdigest()))
    print(
        L,
        len(rows),
        sum(r["reference_s"] for r in rows),
        sum(r["vector_s"] for r in rows),
        len(selected),
    )
    return rows, selected


if __name__ == "__main__":
    records = []
    accepted = []
    for L in range(4):
        rows, packets = layer(L)
        records.extend(rows)
        accepted.extend(packets)
    write_csv(HERE / "paired.csv", records)
    write_csv(HERE / "accepted.csv", accepted)
    print(
        "Combined",
        len(records),
        sum(r["reference_s"] for r in records) / sum(r["vector_s"] for r in records),
        len(accepted),
    )
