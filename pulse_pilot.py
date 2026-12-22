"""Measure a common energy shift from known reference marks on the same scan."""

from dataclasses import replace
from functools import lru_cache
import json
import numpy as np
import packet
from mixed_marks import SYMS, rotate_bits
from pulse_channel import Reader, Noise
from pulse_memory import Thermal
from pulse_guard import SAFE
from pulse_study import FAST, OUT
from pulse_replay import summed


def prefix(book):
    return np.random.default_rng(232).permutation(np.tile(np.arange(2**book.bits), 2))


@lru_cache(maxsize=3)
def references(book):
    a = prefix(book)

    def at(x):
        r = Reader(book, estimated_bias=x)
        return np.sqrt(
            r.render({0: (a, r.ideal[a])}).sum(axis=(-2, -1)) * r.run.full_count
        )

    return at(0.0), (at(0.01) - at(-0.01)) / 0.02


def estimate(book, samples):
    base, slope = references(book)
    # The two marks at either end have unknown adjacent data.
    ii = slice(2, len(base) - 2)
    residual = np.sqrt(samples[ii]) - base[ii]
    delta = np.sum(residual * slope[ii]) / np.sum(slope[ii] ** 2)
    return float(np.clip(delta, -0.04, 0.04))


def decode(book, samples, correct=True):
    start = len(prefix(book))
    bias = estimate(book, samples) if correct else 0.0
    reader = Reader(book, estimated_bias=bias)
    got = reader.recover({0: samples[..., None, None]}, sector="sum")[start:]
    try:
        return bias, [packet.decode(col) for col in rotate_bits(got, inverse=True).T]
    except ValueError:
        return bias, None


def scenario(book, common, scatter, seeds):
    tx = Thermal(replace(book, gain=1 + common))
    ref = prefix(book)
    n = SYMS / (SYMS + len(ref))
    rows = []
    for seed in seeds:
        counts, files, _ = tx.write_read(seed, Noise(scatter, 3.0), False, ref)
        total = summed(counts)
        _, control = decode(book, total, False)
        est, received = decode(book, total)
        rows.append(
            dict(
                seed=seed,
                estimated=est,
                unadjusted_exact=control == files,
                adjusted_exact=received == files,
            )
        )
    result = dict(
        ticks=book.ticks,
        common=common,
        scatter=scatter,
        pilot_marks=len(ref),
        net_GB=n * book.projection()["net_GB"],
        single_pass_MBps=n * book.projection()["net_MBps_single"],
        control=sum(r["unadjusted_exact"] for r in rows),
        corrected=sum(r["adjusted_exact"] for r in rows),
        trials=rows,
    )
    print(
        book.ticks,
        common,
        scatter,
        result["control"],
        result["corrected"],
        np.mean([r["estimated"] for r in rows]),
        flush=True,
    )
    return result


if __name__ == "__main__":
    out = []
    for book in (FAST, SAFE):
        for i, (common, scatter) in enumerate(
            [(-0.02, 0.01), (0.02, 0.01), (0, 0.01), (0, 0.02)]
        ):
            out.append(
                scenario(book, common, scatter, range(77101 + i * 10, 77107 + i * 10))
            )
            (OUT / "pilot.json").write_text(json.dumps(out, indent=2) + "\n")
