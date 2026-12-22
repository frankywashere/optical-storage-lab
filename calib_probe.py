"""Blind read-after-write calibration and independent verification."""

from dataclasses import replace
import numpy as np
from scipy.special import j0, j1
from calib_files import PIND, design, getdata, capture, imprint, execute
from drive_write import N, NY, NX, program, reference
from drive_channel import coefficient, observe, train, test

# One 2040-site test region holds 21 different doses x 16 repeats,
# leaving two empty sites along the row and one empty row between probes.
RUNG = np.linspace(0.35, 1.25, 21)
ROWS, COLS = np.meshgrid(np.arange(0, NY, 2), np.arange(1, NX - 1, 3), indexing="ij")
assert ROWS.size == len(RUNG) * 16


def ladder(d, m, seed):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(np.repeat(np.arange(1, 22), 16)).reshape(ROWS.shape)
    states = np.zeros((NY, NX), int)
    states[ROWS, COLS] = indices
    settings = np.r_[0.0, RUNG] * PIND[1, d.layer]
    mask = imprint(d, m, settings, states, rng)
    scale = -m["field"] / coefficient(d.layer, 0.0).real
    signal = observe(d, mask * scale, rng)
    # A simulated reference for an unwritten row. Use far sample positions
    # for the known phase between rows. No optical model of the dye here.
    blank = observe(d, np.zeros_like(mask), None)[0, 0]
    data = 1.0 - signal[ROWS, 4 * COLS] / blank
    return np.array([np.mean(data[indices == k]) for k in range(1, 22)])


def from_ladder(d, measurements):
    # Target the isolated signals of filled round marks using the previous
    # design's area schedule. Choose one fixed field loss, 0.60, for all.
    # Integrate the diffraction spot with the encircled energy 1-J0²-J1².
    a = program(replace(d, res=8, dt=0.25))[1]
    u = (
        2
        * np.pi
        * 0.85
        / 405
        * np.sqrt(a / np.pi * np.linspace(0.0, 1.0, d.size) ** d.gamma)
    )
    demand = 1 - (1 - 0.60 * (1 - j0(u) ** 2 - j1(u) ** 2)) ** 2
    values = np.maximum.accumulate(np.maximum(measurements, 0))
    relative = np.r_[0.0, np.interp(demand[1:], values, RUNG)]
    return relative * PIND[1, d.layer], demand


def run_read(d, m, p, seed, n, two):
    # For the practical design one calibration patch remains after the ladder.
    records = [capture(d, m, p, seed + 1)]
    if two:
        records.insert(0, capture(d, m, p, seed))
    rx = train(d, records=records)
    tests = []
    for s in range(seed + 2, seed + 2 + n):
        result = test(d, rx, capture(d, m, p, s))
        tests.append(dict(seed=s, **result))
    return dict(
        n=n,
        passes=sum(r["ok"] for r in tests),
        ber=sum(r["errors"] for r in tests) / (d.bits * N * n),
        powers_relative_to_4x=(p / PIND[1, d.layer]).tolist(),
        trials=tests,
    )


def probe(d, m, start, n):
    measurement = ladder(d, m, start)
    power, goals = from_ladder(d, measurement)
    out = run_read(d, m, power, start, n, False)
    return dict(
        **out,
        measured=measurement.tolist(),
        targets=goals.tolist(),
        clipped=bool(goals[-1] > measurement.max()),
    )


def alternate(d):
    # Sensitivity to the original powers' unknown normalization. Set 1.0
    # to the reference at 2x for 180 and interpolate at 3x for 225.
    ref = PIND[0, d.layer] if d.tracks == 1 else PIND[:, d.layer].mean()
    return program(d)[0] / reference() * ref


def task(args):
    m, gb, start, n = args
    d = design(gb, m["layer"])
    return dict(
        id=m["id"],
        layer=d.layer,
        gb=gb,
        alternate=run_read(d, m, alternate(d), start, n, True),
        probe=probe(d, m, start, n),
    )


def main():
    a = execute(
        [
            (m, gb, 3_000_000 + 100 * gb + 100_000 * m["layer"], 3)
            for m in getdata()
            for gb in [180, 225]
        ],
        "probe",
        task,
    )
    for gb in [180, 225]:
        for layer in range(4):
            b = [r for r in a if r["gb"] == gb and r["layer"] == layer]
            print(
                gb,
                layer,
                len(b),
                [sum(r[k]["passes"] == 3 for r in b) for k in ["alternate", "probe"]],
                sum(r["probe"]["clipped"] for r in b),
                flush=True,
            )


if __name__ == "__main__":
    main()
