"""Test the two original formats under the two-speed material hypotheses."""

import json
import multiprocessing as mp
from dataclasses import replace
from functools import lru_cache
import numpy as np
from numba import njit
from scipy.optimize import brentq
from drive_write import N, NX, NY, SIGMA, program, reference, local
from drive_refine import best
from drive_confirm import fast
from drive_channel import observe, coefficient, train, test
from land500 import pack
from calib_screen import OUT, PIND
import packet


@lru_cache(None)
def design(gb, layer):
    d = best(1, 180) if gb == 180 else fast(225)
    return replace(d, layer=layer)


@lru_cache(6)
def pulse(speed, width, dt, tau, diff):
    # Midpoint integration as in calib_screen. Keep >8 cooling times and
    # wide lateral support to prevent clipping the large unadjusted marks.
    x = np.arange(-380.0, 381.0, 4.0)
    y = np.arange(0.0, 305.0, 4.0)
    n = round(width / dt)
    assert np.isclose(n * dt, width)
    m = n + int(np.ceil(tau * 8 / dt)) + 2
    age = dt * (0.5 + np.arange(m))
    var = SIGMA**2 + 2 * diff * age
    pre = np.exp(-age / tau) * dt * SIGMA**2 / var
    h = np.zeros((len(x), len(y), m), dtype=np.float32)
    yy = pre * np.exp(-0.5 * y[:, None] ** 2 / var)
    for i in range(n):
        loc = ((i + 0.5) * dt - width / 2) * speed
        xx = np.exp(-0.5 * (x[:, None] - loc) ** 2 / var)
        h[:, :, i:] += xx[:, None, : m - i] * yy[None, :, : m - i]
    # A safe upper bound for each interpolated position.
    peak = h.max(-1)
    return h, np.maximum.reduce(
        [peak[:-1, :-1], peak[1:, :-1], peak[:-1, 1:], peak[1:, 1:]]
    )


def lookup(d, m):
    return pulse(d.speed, d.width, d.dt, m["tau"], m["diff"])


def control(d, m, retune):
    # Legacy design used 4x P_IND as the reference in drive_search.budget.
    # This is only one choice of absolute scaling for its dimensionless pulses.
    p, area = program(replace(d, res=8, dt=0.25))
    if not retune:
        return p / reference() * PIND[1, d.layer]
    # Give an ideal controller the isolated area response of this hypothetical
    # coating. Target exactly the old maximum converted area and gamma, with no
    # access to the subsequent bit patterns.
    h, peak = lookup(d, m)
    maximum = float(h.max())
    high = 4.0 / maximum
    mask = h.max(-1) * high >= 1.0
    sample = h[mask]
    weights = np.where(np.nonzero(mask)[1] == 0, 16.0, 32.0)

    def size(a):
        dose = np.maximum(sample * a - 1.0, 0.0).sum(-1) * d.dt / m["reaction"]
        return float(np.sum(weights * -np.expm1(-dose)))

    assert size(high) >= area
    target = area * np.linspace(0, 1, d.size) ** d.gamma
    return (
        np.array(
            [0.0]
            + [brentq(lambda a: size(a) - t, 0.0, high, xtol=1e-7) for t in target[1:]]
        )
        / m["gain"]
    )


@njit(cache=True)
def deposit(
    dest,
    h,
    peak,
    energy,
    xerr,
    yerr,
    pitch,
    s,
    width,
    dt,
    v,
    stagger,
    tracks,
    scale,
    bounds,
    threshold=None,
):
    # Add only the incremental reaction above threshold. Previous-row
    # exposures have cooled. Neighboring dose adds before saturation.
    nrow, ncol = energy.shape
    for row in range(nrow):
        shift = s // 2 if stagger and row % 2 else 0
        for j in range(ncol):
            p = energy[row, j]
            if p <= 0:
                continue
            prev = (j - 1) % ncol
            q = energy[row, prev]
            sep = pitch + xerr[row, j] - xerr[row, prev]
            lag = sep / v / dt
            offset = int(lag)
            f = lag - offset
            hlen = h.shape[2]
            end = max(0, hlen - offset - 1) if q > 0 else 0
            # At most this much heating remains in the preceding pulse.
            # Do not attempt to clip where an overlap could still matter.
            for iy in range(
                -int(270 * s * tracks / 320), int(270 * s * tracks / 320) + 1
            ):
                u = iy * 320.0 / (s * tracks)
                y = abs(u - yerr[row, j]) / 4.0
                yp = abs(u - yerr[row, prev]) / 4.0
                if y >= peak.shape[1]:
                    continue
                for ix in range(-int(300 * s / pitch), int(300 * s / pitch) + 1):
                    pos = ix * pitch / s - xerr[row, j]
                    x = (pos + 380) / 4.0
                    xp = x + sep / 4.0
                    if x < 0 or x >= peak.shape[0]:
                        continue
                    head = (
                        end if (0 <= xp < peak.shape[0] and yp < peak.shape[1]) else 0
                    )
                    # Optional static conversion threshold field, shared by
                    # all pulses incident on the same point of the coating.
                    limit = 1.0
                    if threshold is not None:
                        limit = threshold[
                            (row * s + iy) % dest.shape[0],
                            (j * s + shift + ix) % dest.shape[1],
                        ]
                    b = peak[int(x), int(y)] * p
                    # conservative bound even for the most slowly cooling
                    # shortlisted film, based on the tail of its pulse
                    if b < limit and (head == 0 or b + q * bounds[offset] < limit):
                        continue
                    total = 0.0
                    for t in range(head):
                        old = q * (
                            (1 - f) * local(h, xp, yp, t + offset)
                            + f * local(h, xp, yp, t + offset + 1)
                        )
                        total += max(0.0, p * local(h, x, y, t) + old - limit) - max(
                            0.0, old - limit
                        )
                    if b >= limit:
                        for t in range(head, hlen):
                            total += max(0.0, p * local(h, x, y, t) - limit)
                    dest[
                        (row * s + iy) % dest.shape[0],
                        (j * s + shift + ix) % dest.shape[1],
                    ] += total * dt / scale


def imprint(d, m, powers, states, rng):
    h, peak = lookup(d, m)
    x, y = rng.normal(0, d.jitter, (2, NY, NX))
    if (d.pitch + x - np.roll(x, 1, axis=1)).min() < d.width * d.speed:
        raise ValueError("pulse overlap")
    w = powers[states] * m["gain"] * rng.normal(1, d.noise, (NY, NX))
    w[1::2] *= d.land_gain if d.tracks == 2 else 1.0
    dose = np.zeros((NY * d.res, NX * d.res))
    bounds = np.maximum.accumulate(h.max((0, 1))[::-1])[::-1].copy()
    threshold = m.get("threshold")
    if threshold is not None and (
        threshold.shape != dose.shape
        or not np.isfinite(threshold).all()
        or threshold.min() <= 0
    ):
        raise ValueError("Invalid coating threshold field")
    deposit(
        dose,
        h,
        peak,
        w,
        x,
        y,
        d.pitch,
        d.res,
        d.width,
        d.dt,
        d.speed,
        d.stagger,
        d.tracks,
        m["reaction"],
        bounds,
        threshold,
    )
    return -np.expm1(-dose)


def capture(d, m, powers, seed):
    rng = np.random.default_rng(seed)
    assert packet.R == d.check
    files = [rng.bytes(243 - d.check) for _ in range(d.bits)]
    bits = np.column_stack([packet.encode(f) for f in files])
    states = pack(bits).reshape(NY, NX)
    mask = imprint(d, m, powers, states, rng)
    # Use the fitted field coefficient for custom recording too. The optical
    # input in observe() is linear in c*mask before taking intensity.
    assert d.phase == 0
    ratio = -m["field"] / coefficient(d.layer, d.phase).real
    return observe(d, mask * ratio, rng), states, files, bits


@lru_cache(None)
def old_reader(d):
    return train(d)


def assess(d, m, retune, n, start):
    p = control(d, m, retune)
    pair = [capture(d, m, p, start + i) for i in range(2)]
    reader = train(d, records=pair)
    tests = []
    for seed in range(start + 2, start + 2 + n):
        data = capture(d, m, p, seed)
        row = dict(seed=seed, **test(d, reader, data))
        if not retune:
            row["old_ok"] = test(d, old_reader(d), data)["ok"]
        tests.append(row)
    return dict(
        powers_relative_to_4x=(p / PIND[1, d.layer]).tolist(),
        peak_over_4x_optimum=float(
            p[-1] / (PIND[1, d.layer] * [1.24, 1.35, 1.14, 1.30][d.layer])
        ),
        passes=sum(r["ok"] for r in tests),
        n=n,
        ber=sum(r["errors"] for r in tests) / (N * d.bits * n),
        trials=tests,
    )


def task(arg):
    m, gb, n, seed, fine = arg
    d = design(gb, m["layer"])
    if fine:
        d = replace(d, res=16, dt=0.125)
    return dict(
        id=m["id"],
        layer=d.layer,
        gb=gb,
        fixed=assess(d, m, False, n, seed),
        retuned=assess(d, m, True, n, seed),
    )


def getdata():
    return json.loads((OUT / "survivors.json").read_text())


def execute(tasks, name, fun=task, workers=4):
    with mp.get_context("spawn").Pool(workers) as pool:
        out = []
        for i, row in enumerate(pool.imap(fun, tasks), 1):
            out.append(row)
            if i % 50 == 0:
                print(name, i, len(tasks), flush=True)
    (OUT / (name + ".json")).write_text(json.dumps(out, indent=1) + "\n")
    return out


def main():
    data = getdata()
    # Same payload and placement seeds across alternatives within a layer.
    # Two calibration records per model, no unknown data used for training.
    rows = execute(
        [
            (m, gb, 3, 11200000 + 100 * gb + 100000 * m["layer"], False)
            for m in data
            for gb in (180, 225)
        ],
        "trials",
    )
    for gb in [180, 225]:
        for layer in range(4):
            a = [r for r in rows if r["gb"] == gb and r["layer"] == layer]
            print(
                gb,
                layer,
                len(a),
                [sum(r[key]["passes"] == 3 for r in a) for key in ["fixed", "retuned"]],
                flush=True,
            )


if __name__ == "__main__":
    main()
