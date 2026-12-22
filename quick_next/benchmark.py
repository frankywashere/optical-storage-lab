"""Warm single-worker timing of rapid_protocol.inspect_strip against the drop-in."""

import csv
from time import perf_counter
from speed import rap, HERE, OUT, W, g, load
import fast_strip as fst


def trial(tag, L, runs=1):
    d, model, pred, s = load(tag, L, 20)
    functions = (rap.inspect_strip, fst.inspect_strip)
    for fn in functions:
        fn(d, model, pred, 0, s[0], [None] * 9, 32)
    rows = []
    returned = {}
    for trial_number in range(runs):
        for j, v in enumerate(s):
            result = {}
            for op in (0, 1) if (j + L + trial_number) % 2 == 0 else (1, 0):
                fn = functions[op]
                start = perf_counter()
                out, h, n = fn(d, model, pred, j, v, [None] * 9, 32)
                dt = perf_counter() - start
                result[op] = out, h, n, dt
                if (op, j) in returned:
                    assert returned[op, j] == out
                returned[op, j] = out
            q, r = result[0], result[1]
            rows.append(
                dict(
                    tag=tag,
                    layer=L,
                    repeat=trial_number,
                    j=j,
                    fft_s=q[3],
                    quick_s=r[3],
                    fft_shift=q[1],
                    quick_shift=r[1],
                    fft_rounds=q[2],
                    quick_rounds=r[2],
                    fft_mask="".join("1" if u else "0" for u in q[0]),
                    quick_mask="".join("1" if u else "0" for u in r[0]),
                )
            )
    # Hold out the known file until both methods finish decoding.
    w = W[L]
    original = (OUT / tag / f"file{L}.bin").read_bytes()
    truth = g.slow_outer.encode(
        [original[i : i + w] for i in range(0, len(original), w)], 3, total=180, width=w
    )
    assert len(original) == 177 * w and len(truth) == 180
    for op in range(2):
        packets = [u for j in range(20) for u in returned[op, j]]
        for i, (u, t) in enumerate(zip(packets, truth, strict=True)):
            assert u is None or u == (L * 1000000 + i).to_bytes(4, "big") + t
        decoded = g.slow_outer.decode(
            [None if u is None else u[4:] for u in packets], 3, total=180, width=w
        )
        if packets.count(None) <= 3:
            assert decoded is not None and b"".join(decoded) == original
        else:
            print("Unrecoverable", tag, L, op, packets.count(None), flush=True)
            assert decoded is None
    return rows


if __name__ == "__main__":
    with (HERE / "benchmark.csv").open("w") as fp:
        wr = None
        for tag in ("lean", "verify"):
            for L in range(4):
                rows = trial(tag, L)
                if wr is None:
                    wr = csv.DictWriter(fp, fieldnames=rows[0])
                    wr.writeheader()
                wr.writerows(rows)
                fp.flush()
                print(
                    tag,
                    L,
                    *(
                        sum(q[k + "_mask"].count("1") for q in rows)
                        for k in ("fft", "quick")
                    ),
                    *(
                        round(sum(q[k + "_s"] for q in rows), 3)
                        for k in ("fft", "quick")
                    ),
                    flush=True,
                )
