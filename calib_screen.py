"""Two-speed screen against optical constraints from a SONY-NQ1-001 sample.
The input is a repeated 8T mark + 8T space proxy, not the JIS random recording.
No coefficients or model choices are tuned using the file tests.
"""

from pathlib import Path
import json
from itertools import product
from functools import lru_cache
import numpy as np
from scipy import fft
from scipy.special import j1
from numba import njit

from bdxl_calibration import records
import calib_castle
import calib_n1
from medium import WL, NA, T
from drive_write import SIGMA

OUT = Path(__file__).resolve().parent / "calib_results"
OUT.mkdir(exist_ok=True)
TAU = (1.0, 1.5, 2.0, 2.5, 3.25, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 16.0, 20.0)
DIFF = (75.0, 150.0, 300.0, 600.0, 1200.0, 2400.0)
REACTION = np.array([0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
# The scale converts incident mW to the unit-threshold heating model. Its
# grid is parameterized by peak dimensionless heating in the 2x waveform.
PEAKS = np.geomspace(1.04, 4.0, 80)
RATIOS = np.linspace(0.9, 1.1, 5)
LIMIT = np.array([0.025, 0.025, 0.05, 0.05])
STRICT = np.array([0.010, 0.010, 0.025, 0.025])
INFO = np.asarray(records[::2], float).reshape(2, 4, 6)
PIND = INFO[:, :, 2] / 20
MOD = INFO[:, :, 3] / 200
KAPPA = INFO[:, :, 4] / 20
TARGET = np.concatenate([MOD, KAPPA]).T
NAMES = [
    "layer",
    "tau",
    "diff",
    "reaction",
    "gain",
    "field",
    "m2",
    "m4",
    "k2",
    "k4",
    "score",
    "strict_score",
]


@lru_cache(None)
def weights(fine, T=T):
    # Optical read of a single written row at the mark and space centres.
    x = np.arange(16 * 4 * fine) * T / (4 * fine)
    y = np.arange(17 * fine + 1) * 16.0 / fine
    matrix = []
    for pos in [4 * T, 12 * T]:
        q = 0.0
        for j in range(-4, 5):
            t = (
                2
                * np.pi
                * NA
                / WL
                * np.hypot(x[None, :] - pos + j * 16 * T, y[:, None])
            )
            q += np.divide(2 * j1(t), t, out=np.ones_like(t), where=t != 0) ** 2
        q *= np.pi * (NA / WL) ** 2 * (T / (4 * fine)) * (16.0 / fine)
        q[1:] *= 2
        matrix.append(q)
    return np.asarray(matrix)


def wave(speed, layer, steps, ratio):
    # Integrate edges at 1/32 T or finer even when using larger heat timesteps.
    wf = [calib_n1.waveform, calib_castle.waveform][speed]
    os = max(32 // steps, 1)
    t = (np.arange(16 * steps * os) + 0.5) / (steps * os)
    return wf(layer, t, ratio).reshape(-1, os).mean(1)


def kernel(speed, tau, diff, fine=1, T=T, velocities=(7.69, 15.38)):
    # At a fixed offset u = t - x/v, past deposition at age a has moved
    # a distance v*(u-a) from this point. Use midpoint deposition in each bin.
    v = velocities[speed]
    steps = [32, 16][speed] * fine
    dt = T / (steps * v)
    size = 16 * steps
    age = (0.5 + np.arange(np.ceil(8 * tau / dt))) * dt
    index = np.arange(-6 * steps, 6 * steps + int(np.ceil(5 * tau / dt)))
    u = index * dt
    y = np.arange(17 * fine + 1) * 16.0 / fine
    var = SIGMA**2 + 2 * diff * age
    xy = np.exp(-0.5 * ((u[:, None] - age) * v) ** 2 / var)
    yk = np.exp(-0.5 * y[:, None] ** 2 / var) * np.exp(-age / tau) * dt * SIGMA**2 / var
    # Fold histories that span more than one clock period of the pattern.
    filt = np.zeros((len(y), len(u), size), np.float32)
    for j in range(0, len(age), size):
        sl = slice(j, j + size)
        filt[:, :, : len(age[sl])] += yk[:, None, sl] * xy[None, :, sl]
    gather = (
        index[None, :] + np.arange(64 * fine)[:, None] * (steps // (4 * fine)) - 1
    ) % size
    return fft.rfft(filt), gather, dt, steps


def history(k, speed, layer, ratio, wave=wave):
    filt, gather, dt, steps = k
    z = fft.irfft(filt * fft.rfft(wave(speed, layer, steps, ratio).astype("f")))
    return z[:, np.arange(len(gather[0])), gather]


@njit(cache=True)
def integrate(h, base, gains, dt, w, reaction, ratios):
    # Integrate [g H - 1]+ over time for an ordered vector of gains. Each
    # time bin adds a linear function above a single gain breakpoint.
    n = len(gains)
    out = np.zeros((len(reaction), n, len(ratios), 2))
    for y in range(h.shape[0]):
        for x in range(h.shape[1]):
            for i, r in enumerate(ratios):
                acc = np.zeros(n)
                count = np.zeros(n)
                for t in range(h.shape[2]):
                    a = (h[y, x, t] - base[y, x, t]) * r + base[y, x, t]
                    if a * gains[-1] <= 1:
                        continue
                    b = np.searchsorted(gains, 1 / a)
                    if b < n:
                        acc[b] += a
                        count[b] += 1
                s = 0.0
                c = 0.0
                for b, g in enumerate(gains):
                    s += acc[b]
                    c += count[b]
                    if c == 0:
                        continue
                    dose = max(s * g - c, 0.0) * dt
                    for j, scale in enumerate(reaction):
                        d = -np.expm1(-dose / scale)
                        out[j, b, i, 0] += d * w[0, y, x]
                        out[j, b, i, 1] += d * w[1, y, x]
    return out


def fit(layer, tau, diff, gains, fields, reactions, MOD=MOD, TARGET=TARGET):
    # fields[reaction,gain,speed,ratio,mark/space]. Compute the common
    # reflectance amplitude from the two nominal contrast constraints.
    q = fields[..., 0]
    s = fields[..., 1]
    z = np.sqrt(1 - MOD[:, layer])
    denom = q[..., 2] - s[..., 2] * z
    field = np.clip(((1 - z) / np.maximum(denom, 1.0e-9)).mean(-1), 0.0, 1.0)
    f = field[..., None, None]
    contrast = 1 - ((1 - f * q) / (1 - f * s)) ** 2
    # Fit r*m versus r on the five local nominal power ratios per Annex G.
    j = contrast * RATIOS
    slope = (j * (RATIOS - 1)).sum(-1) / ((RATIOS - 1) ** 2).sum()
    slope_inv = 1 / np.maximum(slope - j.mean(-1), 1.0e-10)
    k = np.where(slope > j.mean(-1), slope * slope_inv, 0.0)
    predictions = np.concatenate([contrast[..., 2], k], axis=-1)
    delta = np.abs(predictions - TARGET[layer])
    shape = field.shape
    data = [np.full(shape, x) for x in [layer, tau, diff]]
    data.extend(
        [
            np.broadcast_to(reactions[:, None], shape),
            np.broadcast_to(gains[None, :], shape),
            field,
        ]
    )
    data.extend([predictions[..., i] for i in range(4)])
    data.extend([(delta / tol).max(-1) for tol in [LIMIT, STRICT]])
    return np.stack(data, -1).reshape(-1, len(data))


def grid(pair, fine=1, custom=None):
    tau, diff = pair
    ref = []
    for speed in [0, 1]:
        k = kernel(speed, tau, diff, fine)
        for layer in range(4):
            if custom is not None and layer != custom["layer"]:
                continue
            h = history(k, speed, layer, 1.0)
            base = history(k, speed, layer, 0.0)
            h *= PIND[speed, layer]
            base *= PIND[speed, layer]
            if speed == 0:
                if custom is None:
                    g = PEAKS / float(h.max())
                    reaction = REACTION
                else:
                    g = np.array([custom["gain"]])
                    reaction = np.array([custom["reaction"]])
                ref.append([layer, g, reaction, []])
            cfg = ref[layer if custom is None else 0]
            cfg[-1].append(
                integrate(h, base, cfg[1], k[2], weights(fine), cfg[2], RATIOS)
            )
    return np.vstack(
        [
            fit(layer, tau, diff, g, np.stack(a, axis=2), reaction)
            for layer, g, reaction, a in ref
        ]
    )


def asdict(a):
    row = dict(zip(NAMES, map(float, a)))
    row["layer"] = int(row["layer"])
    return row


def summarize(table):
    summary = []
    for layer in range(4):
        data = table[table[:, 0] == layer]
        val = data[data[:, -2] <= 1]
        row = dict(
            layer=layer,
            checked=len(data),
            accepted=len(val),
            strict=int((data[:, -1] <= 1).sum()),
            best=asdict(data[np.argmin(data[:, -2])]),
            ranges={},
        )
        if len(val):
            row["ranges"] = {
                key: [float(val[:, i].min()), float(val[:, i].max())]
                for i, key in enumerate(NAMES[1:6], 1)
            }
        summary.append(row)
    return summary


def main():
    import multiprocessing as mp

    pairs = list(product(TAU, DIFF))
    first = grid(pairs[0])
    with mp.get_context("spawn").Pool(4) as pool:
        rows = [first]
        for i, chunk in enumerate(pool.imap(grid, pairs[1:]), 2):
            rows.append(chunk)
            if i % 10 == 0:
                print("kernel", i, flush=True)
    data = np.vstack(rows)
    info = summarize(data)
    np.savez_compressed(OUT / "grid.npz", fields=NAMES, rows=data)
    (OUT / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    for r in info:
        print(r, flush=True)


if __name__ == "__main__":
    main()
