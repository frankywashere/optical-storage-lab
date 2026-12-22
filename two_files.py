"""Read one packet from lengths and a different one from pit depth with no edge map."""

from pathlib import Path
from functools import lru_cache
import json
import numpy as np
from pit_levels import DEPTH, TICKS, PHOTONS, reflected, mark
import packet

PITS = 2040
SEEDS = (3712, 5281, 7207)
SCALE = DEPTH[0]


def record(lengths, h):
    return np.repeat(
        np.column_stack([mark(h), np.zeros_like(h)]).ravel(), lengths.ravel()
    )


@lru_cache(maxsize=20)
def calibration(delta, order, reach):
    # Separate noiseless training pattern, known to the instrument only.
    rng = np.random.default_rng(911)
    lengths = rng.integers(2, 6, size=(1800, 2))
    h = SCALE * (2 + delta * rng.choice([-1.0, 1.0], size=len(lengths)))
    field = record(lengths, h)
    signal = reflected(field, order, reach).sum(axis=1)
    threshold = (signal[field != 0].max() + signal[field == 0].min()) / 2
    isolated = np.zeros(64, complex)
    isolated[28:33] = mark(SCALE * (2 - delta))
    side = reflected(isolated, order, reach) @ np.array([1.0, -1.0])
    return threshold, np.sign(side[27] + side[28] - side[32] - side[33])


def unpack(x):
    try:
        return packet.decode(x)
    except ValueError:
        return None


def recover(data, delta, order, reach):
    # Reads only detector counts with a calibrated decision threshold and timing.
    threshold, sign = calibration(delta, order, reach)
    pit = data.sum(axis=1) < threshold * PHOTONS
    if not pit[0] or pit[-1]:
        return None, None
    edges = np.flatnonzero(pit[1:] != pit[:-1]) + 1
    runs = np.diff(np.r_[0, edges, len(pit)])
    if len(runs) != 2 * PITS:
        return None, None
    codes = np.clip(runs - 2, 0, 3)
    primary = unpack(np.column_stack([codes >> 1, codes & 1]).ravel().astype(np.uint8))
    start = np.r_[0, edges[1::2]]
    end = edges[::2]
    d = data[:, 0] - data[:, 1]
    score = d[start] + d[start - 1] - d[end - 1] - d[end]
    secondary = unpack((score * sign < 0).astype(np.uint8))
    return primary, secondary


def trial(seed, delta=0.4, sigma=0.0, flat=False, order=6, reach=10):
    rng = np.random.default_rng(seed)
    first, second = rng.bytes(880), rng.bytes(211)
    lengths = 2 + packet.encode(first).reshape(-1, 2) @ np.array([2, 1])
    label = packet.encode(second).astype(int)
    if flat:
        label[:] = 0
    h = SCALE * (2 + delta * (2 * label - 1)) + rng.normal(0, sigma, PITS)
    field = record(lengths, h)
    detector = rng.poisson(PHOTONS * reflected(field, order, reach))
    a, b = recover(detector, delta, order, reach)
    return dict(
        seed=seed,
        target_nm=[SCALE * (2 - delta), SCALE * (2 + delta)],
        depth_sigma_nm=sigma,
        flat=flat,
        order=order,
        reach=reach,
        track_ticks=len(field),
        length_file_ok=a == first,
        depth_file_ok=b == second,
        ideal_annulus_gb=(len(first) + len(second)) * TICKS / len(field) / 1e9,
    )


if __name__ == "__main__":
    out = Path(__file__).parent / "pit_results"
    out.mkdir(exist_ok=True)
    combos = [
        (0.4, 0.0, True, 6, 10),
        (0.4, 0.0, False, 6, 10),
        (0.4, 0.5, False, 6, 10),
        (0.4, 1.0, False, 6, 10),
        (0.4, 2.0, False, 6, 10),
        (0.4, 0.0, False, 8, 14),
        (0.4, 1.0, False, 8, 14),
        (2 / 3, 0.0, False, 6, 10),
    ]
    results = []
    for args in combos:
        block = [trial(s, *args) for s in SEEDS]
        results += block
        print(
            args,
            sum(q["length_file_ok"] for q in block),
            sum(q["depth_file_ok"] for q in block),
            np.mean([q["ideal_annulus_gb"] for q in block]),
            flush=True,
        )
    (out / "joint.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    # Screen closer pairs, then check one candidate with new files and a finer grid.
    screen = [
        trial(seed, delta, sigma)
        for delta in (0.04, 0.08, 0.12, 0.20, 0.30)
        for sigma in (0.0, 0.5, 1.0, 2.0)
        for seed in SEEDS
    ]
    (out / "spacing.json").write_text(
        json.dumps(screen, indent=2, allow_nan=False) + "\n"
    )
    held = []
    for sigma, flat in [(0.0, True), (0.0, False), (1.0, False), (2.0, False)]:
        rows = [trial(seed, 0.12, sigma, flat, 8, 14) for seed in range(10600, 10610)]
        held += rows
        print(
            sigma,
            flat,
            sum(q["length_file_ok"] for q in rows),
            sum(q["depth_file_ok"] for q in rows),
            sum(q["length_file_ok"] and q["depth_file_ok"] for q in rows),
            np.mean([q["ideal_annulus_gb"] for q in rows]),
        )
    (out / "heldout.json").write_text(
        json.dumps(held, indent=2, allow_nan=False) + "\n"
    )
