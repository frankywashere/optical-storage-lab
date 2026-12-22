"""Optimistic, fully cooled single-pulse model for TL. No device interface."""

from dataclasses import replace
from functools import lru_cache
import json
import numpy as np
from numba import njit

from calib_files import pulse
from drive_channel import observe, coefficient, electrons, REF
from balance_medium import gradient, terrain
from pickup_trial import read_variants
from tl_screen import OUT, PIND

RETURNS = (0.029, 0.029, 0.030)
READ_MW = (1.2, 1.2, 1.1)
STEPS = 512


@njit(cache=True)
def dose_table(heat, full, reaction, dt):
    # For every position, accumulate the piecewise linear integral of
    # max(0, power * heat - 1). Interpolate between knots at readout.
    nx, ny, nt = heat.shape
    out = np.zeros((nx, ny, STEPS + 1), np.float32)
    for x in range(nx):
        for y in range(ny):
            slope = np.zeros(STEPS + 1)
            count = np.zeros(STEPS + 1)
            for t in range(nt):
                a = heat[x, y, t] * full
                if a <= 1.0:
                    continue
                k = int(STEPS / a) + 1
                slope[k] += a / STEPS
                count[k] += 1
            h = n = 0.0
            for k in range(STEPS + 1):
                h += slope[k]
                n += count[k]
                out[x, y, k] = max(0.0, k * h - n) * dt / reaction
    return out


@lru_cache(6)
def profile(index):
    m = json.loads((OUT / "screen.json").read_text())[index]["models"][0]
    assert m["score"] <= 1
    h, _ = pulse(7.375, 7.5, 0.25, m["tau"], m["diff"])
    max_power = 1.25 * float(PIND[1, index])
    table = dose_table(h, m["gain"] * max_power * 1.25, m["reaction"], 0.25)
    area = -np.expm1(-table.astype("f8"))
    area[:, 0] *= 0.5
    areas = area.sum((0, 1)) * 32
    return m, max_power, table, areas


@njit(cache=True)
def deposit(table, levels, dx, dy, threshold, pitch, s, stagger, spacing=320.0):
    h, w = threshold.shape
    total = np.zeros_like(threshold)
    for r in range(levels.shape[0]):
        shift = s // 2 if stagger and r % 2 else 0
        for c in range(levels.shape[1]):
            if levels[r, c] <= 0:
                continue
            for iy in range(-int(280 * s / spacing), int(280 * s / spacing) + 1):
                y = abs(spacing * iy / s - dy[r, c]) / 4
                j = int(y)
                if j >= table.shape[1] - 1:
                    continue
                b = y - j
                row = (r * s + iy) % h
                for ix in range(-int(324 * s / pitch), int(324 * s / pitch) + 1):
                    x = (380 + pitch * ix / s - dx[r, c]) / 4
                    i = int(x)
                    if x < 0 or i >= table.shape[0] - 1:
                        continue
                    a = x - i
                    col = (c * s + shift + ix) % w
                    v = threshold[row, col]
                    k = levels[r, c] / v
                    if k > STEPS:
                        raise ValueError("Dose table too short")
                    u = min(int(k), STEPS - 1)
                    f = k - u
                    if (
                        table[i, j, u + 1]
                        + table[i + 1, j, u + 1]
                        + table[i, j + 1, u + 1]
                        + table[i + 1, j + 1, u + 1]
                    ) == 0:
                        continue
                    for p in (0, 1):
                        z = u + p
                        top = (1 - a) * table[i, j, z] + a * table[i + 1, j, z]
                        bot = (1 - a) * table[i, j + 1, z] + a * table[i + 1, j + 1, z]
                        total[row, col] += (
                            v * ((1 - b) * top + b * bot) * (f if p else 1 - f)
                        )
    return -np.expm1(-total)


def traces(name, d, patches, seed, custom=None, return_power=None):
    i = d.layer
    index = i + 3 * int(name.startswith("ritek"))
    m, peak, table, areas = profile(index) if custom is None else custom
    # Generous assumption. The exact isolated response is known to the
    # writer. Only a public test pattern and detector samples go to read().
    area = 85 * d.pitch
    if "_tuned" in name:
        # Keep the full ladder below clipping in this second trial.
        area = min(area, 0.95 * areas[int(STEPS / 1.25)])
    targets = area * np.linspace(0, 1, 32) ** 1.18
    power = np.interp(targets, areas, np.linspace(0, 1.25, STEPS + 1))
    power[0] = 0.0
    power = np.rint(1023 * np.minimum(1.0, power)) / 1023
    clean = name.endswith("_clean")
    d = replace(d, dt=0.25)
    slope = gradient(d, m, peak * power[16])
    if return_power is None:
        return_power = RETURNS[i] * READ_MW[i]
    n = electrons(d) / 4 * return_power / REF[i]
    raw = []
    for k, patch in enumerate(patches):
        rng = np.random.default_rng([611, seed + k])
        shape = patch.shape
        cmd = power[patch] * STEPS / 1.25
        if clean:
            dx = dy = np.zeros(shape)
            threshold = np.ones((shape[0] * d.res, shape[1] * d.res))
        else:
            cmd *= rng.normal(1, d.noise, shape)
            errors = rng.normal(0, 3, (2, shape[0], 4))
            passes = np.maximum(patch.astype(int) - 1, 0) // 8
            dx, dy = (
                rng.normal(0, 1, (2, *shape))
                + errors[:, np.arange(shape[0])[:, None], passes]
            )
            threshold = 1 + slope * terrain(d, seed + k)
        change = deposit(table, cmd, dx, dy, threshold, d.pitch, d.res, d.stagger)
        light = observe(d, change * (-m["field"] / coefficient(i, 0.0).real), None)
        if clean:
            raw.append(light)
        else:
            shots = rng.poisson(np.maximum(0, n * light), size=(16, *light.shape)) / n
            raw.append(shots + rng.normal(0, 0.001, shots.shape))
    if clean:
        scans = np.stack(raw)
        clips = 0
    else:
        _, scans, clips = next(read_variants(d, np.stack(raw), False, 0.8))
    return scans, dict(
        media=m["media"],
        layer=i,
        model_score=m["score"],
        distinct_commands=int(len(np.unique(power))),
        clips=clips,
    )
