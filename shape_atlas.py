"""Pulse-derived candidate dictionary. The transfer law is synthetic, not a media recipe."""

from pathlib import Path
from itertools import product
import csv
import numpy as np
from numba import njit
from medium import T, V
import pulse_channel as pc

OUT = Path(__file__).parent / "shape_results"
OUT.mkdir(exist_ok=True)
D = T / 16
STEP = D / V
PHYS = pc.Physics(dt=STEP / 2)
X = np.arange(-224.0, 225.0, 7.0)
Y = np.arange(0.0, 161.0, 8.0)
G = np.meshgrid(X, Y)
FIELDS = "id first_dt middle_dt last_dt first_power middle_power last_power energy left50 right50 width50 area centroid rms_x rms_y skewness peak endpoint".split()


def wave(widths, powers):
    """Centres relative to the middle of an entire pulse envelope."""
    d = np.array(widths)
    e = np.array(powers) * d / 9
    t = (d.cumsum() - 0.5 * (d + d.sum())) * STEP
    return tuple(
        (float(a), float(b * STEP), float(f / e.sum()))
        for a, b, f in zip(t, d, e)
        if b > 0
    ), float(e.sum())


@njit
def integrate(h, levels, dt, react):
    # Nonnegative source slices. Evaluate only pixels that can heat above threshold.
    n = levels.shape[0]
    result = np.zeros((n, h.shape[0]), np.float32)
    for p in range(h.shape[0]):
        for t in range(h.shape[1]):
            a, b, c = h[p, t]
            if (a + b + c) * 4.1 <= 1:
                continue
            for i in range(n):
                v = a * levels[i, 0] + b * levels[i, 1] + c * levels[i, 2]
                if v > 1:
                    result[i, p] += v - 1.0
    return -np.expm1(-dt / react * result)


def block(widths, levels):
    bases = []
    for i, w in enumerate(widths):
        if w == 0:
            bases.append(np.zeros_like(bases[0]))
            continue
        pulses, e = wave(widths, np.eye(3)[i])
        pc.PULSES["atlas_unit"] = pulses
        bases.append(pc.heat(*G, PHYS, [("atlas_unit", e, 0)]).reshape(-1, G[0].size).T)
    h = np.ascontiguousarray(np.stack(bases, axis=-1), dtype=np.float32)
    return integrate(
        h, np.array(levels, dtype=np.float32), PHYS.dt, PHYS.reaction
    ).reshape(-1, len(Y), len(X))


def groups():
    # Power is in normalized units per 9/16 of a clock tick.
    # Single windows, plus hot leading and trailing windows around a cooler middle.
    for d in range(9, 42):
        yield (d, 0, 0), [(p, 0, 0) for p in np.arange(1.1, 3.851, 0.05)]
    for a, b, c in product([9, 12, 15, 18], [9, 12, 15, 18, 21], [9, 12, 15, 18]):
        levels = []
        for p, q, r in product(
            np.linspace(1.45, 3.45, 9), np.linspace(1.45, 3.45, 9), [0.0, 0.35, 0.7]
        ):
            u, v = p * (9 / a) ** 0.56, q * (9 / c) ** 0.56
            levels.append((u, r * min(u, v), v))
        yield (a, b, c), levels


def interpolate(x1, y1, x2, y2):
    return x1 + (x2 - x1) * (0.5 - y1) / (y2 - y1)


def metrics(mask):
    line = mask[0]
    index = np.flatnonzero(line >= 0.5)
    if len(index) < 2 or np.ptp(index) + 1 != len(index):
        return None
    i, j = index[0], index[-1]
    if i == 0 or j == len(X) - 1:
        return None
    left = interpolate(X[i - 1], line[i - 1], X[i], line[i])
    right = interpolate(X[j], line[j], X[j + 1], line[j + 1])
    width = 2 * np.interp(0.5, mask.max(axis=1)[::-1], Y[::-1])
    w = mask.astype(np.float64)
    w[0] *= 0.5
    n = w.sum()
    x = (w * G[0]).sum() / n
    sx = np.sqrt((w * (G[0] - x) ** 2).sum() / n)
    sy = np.sqrt((w * G[1] ** 2).sum() / n)
    skew = (w * ((G[0] - x) / sx) ** 3).sum() / n
    return (
        left,
        right,
        width,
        n * 2 * 7 * 8,
        x,
        sx,
        sy,
        skew,
        line.max(),
        max(mask[:, 0].max(), mask[:, -1].max(), mask[-1].max()),
    )


def generate():
    rows = []
    masks = []
    count = 0
    for widths, levels in groups():
        for powers, mask in zip(levels, block(widths, levels)):
            count += 1
            m = metrics(mask)
            if m is None:
                continue
            # A single connected mark, finite tails, stays inside groove pitch.
            if m[1] - m[0] < T or m[2] > 230 or m[-1] > 0.003:
                continue
            rows.append((len(rows), *widths, *powers, wave(widths, powers)[1], *m))
            masks.append(mask.astype(np.float32))
    with (OUT / "atlas.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    np.savez_compressed(
        OUT / "atlas.npz", masks=np.stack(masks), rows=np.array(rows), total=count
    )
    print("scanned", count, "retained", len(rows), "isolated shapes")
    return rows


if __name__ == "__main__":
    generate()
