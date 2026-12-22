"""Bounded residual timing and tracking error experiment at 160 nm."""

from collections import Counter
from dataclasses import replace
import multiprocessing as mp
import json
import numpy as np
from scipy import fft
from balance_study import (
    OUT,
    closest,
    design,
    adjust,
    calibrate,
    change,
    expose,
    estimate,
    codec,
)


def shift(signal, nm):
    # Apply a sub-sample timing offset to a periodic, already noisy detector trace.
    freq = fft.rfftfreq(signal.shape[1], 40.0)
    return fft.irfft(fft.rfft(signal) * np.exp(2j * np.pi * freq * nm), axis=1)


def run(pair):
    m, across = pair
    d = replace(adjust(design(180, m["layer"]), 64, False), pitch=160.0, noise=0.01)
    seed = 86000000 + m["id"] * 1000
    p, rx = calibrate(d, m, seed)
    rows = []
    for i in range(12):
        f = np.random.default_rng([seed, 214, i]).bytes(codec.B)
        marks = codec.write(f)
        # Introduce a cross-track error only when reading the unknown data.
        signal = expose(
            replace(d, read_offset=across), m, p, marks, seed + 2 + i, change("skew", i)
        )
        for along in [0, 11, 23, 37] if across == 0 else [0, 23]:
            delta = along if i % 2 == 0 else -along
            measured = shift(signal, delta) if along else signal
            # A fixed retry list, independent of the true offset and payload.
            for attempt, offset in enumerate((0, -20, 20, -40, 40, -10, 10, -30, 30)):
                s = shift(measured, offset) if offset else measured
                data = codec.restore(
                    codec.centers(estimate(d, rx, s), "balanced"), "balanced", codec.B
                )
                if data is not None:
                    break
            rows.append(
                dict(
                    model=m["id"],
                    seed=seed,
                    i=i,
                    along=delta,
                    across=across,
                    first=attempt == 0 and data == f,
                    coarse=attempt < 5 and data == f,
                    attempts=attempt + 1,
                    ok=data == f,
                    wrong=data is not None and data != f,
                )
            )
    return rows


if __name__ == "__main__":
    with mp.get_context("spawn").Pool(5) as pool:
        results = [
            r
            for batch in pool.imap(
                run, [(m, y) for y in [0, 20, 40, 60] for m in closest()]
            )
            for r in batch
        ]
    OUT.mkdir(exist_ok=True)
    (OUT / "alignment.json").write_text(json.dumps(results, indent=2) + "\n")
    for key in sorted(Counter((t["across"], abs(t["along"])) for t in results)):
        group = [t for t in results if (t["across"], abs(t["along"])) == key]
        print(
            key,
            len(group),
            *(sum(t[k] for t in group) for k in ("first", "coarse", "ok", "wrong")),
        )
