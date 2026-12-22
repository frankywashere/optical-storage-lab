"""Deterministic 8-level palette generation for 2 ns BDXL model.
Inputs are individual coating fit records. Power unit is that fit's isolated P50.
Output includes a blank as the first level. No writes or monte carlo here.
"""

from pathlib import Path
import sys
from functools import lru_cache
import numpy as np
from scipy.special import j0, j1
from scipy.optimize import brentq
import json

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "short_mark"))
from formation import unit, dose

RADII = np.arange(0.0, 302.0, 2.0)
POWERS = np.linspace(0.0, 1.85, 371)
V = RADII * 2 * np.pi * 0.85 / 405
AIRY = np.divide(2 * j1(V), V, where=V != 0, out=np.ones_like(V)) ** 2


@lru_cache(None)
def bank(tau, diff, reaction):
    x = np.arange(-4.0, 16.0, 0.25)
    h, w = unit(x, 0.0, 2.0, 0.01, tau=tau, diffusion=diff, reaction=reaction)
    pc = brentq(lambda p: dose(h, w, p).max() - np.log(2), 0, 50)
    h, w = unit(0.0, RADII, 2.0, 0.02, tau=tau, diffusion=diff, reaction=reaction)
    # Sorted suffix sums convert a whole array of powers at a time.
    out = np.empty((len(POWERS), len(RADII)))
    for ix, curve in enumerate((pc * h).T):
        idx = np.argsort(curve)
        thresh = np.divide(
            1.0, POWERS, out=np.full_like(POWERS, np.inf), where=POWERS > 0
        )
        ne = np.searchsorted(curve[idx], thresh)

        def suffix(a):
            return np.r_[np.cumsum(a[idx][::-1])[::-1], 0.0][ne]

        out[:, ix] = -np.expm1(-np.maximum(0.0, POWERS * suffix(w * curve) - suffix(w)))
    return out


@lru_cache(None)
def distances(pitch, spacing, stagger):
    angle = np.arange(24) * np.pi / 12
    x, y = RADII[:, None] * np.cos(angle), RADII[:, None] * np.sin(angle)
    d = []
    for i in range(-4, 5):
        for j in range(-5, 6):
            if not i and not j:
                continue
            a = (j + 0.5 * (i % 2) * stagger) * pitch
            b = i * spacing
            if np.hypot(a, b) < 600:
                d.append(np.hypot(x - a, y - b))
    return np.array(d)


def choose(
    m, top=None, pitch=192.0, spacing=160.0, stagger=True, freq=0.002, neighbours=True
):
    """Equalize mean central-profile increments at a selected spatial frequency."""
    if top is None:
        top = np.interp(
            np.log2(m["reaction"]),
            [-3, -2, -1, 0, 1, 2, 3, 4],
            [1.48, 1.45, 1.35, 1.2, 1.0, 0.85, 0.7, 0.55],
        )
    if not 0 < top <= POWERS[-1] or min(spacing, pitch) < 130.0:
        raise ValueError("Use 0 < top <= 1.85 and pitch and spacing >= 130 nm")
    c = bank(m["tau"], m["diff"], m["reaction"])
    w = AIRY * j0(2 * np.pi * freq * RADII) * RADII
    atten = 1.0
    for iteration in range(4 if neighbours else 1):
        read = np.einsum("pr,r->p", c, w * atten)
        read = np.maximum.accumulate(read)
        p = np.interp(
            np.linspace(0.0, 1.0, 8) * np.interp(top, POWERS, read), read, POWERS
        )
        p[0] = 0.0
        if not neighbours or iteration == 3:
            break
        z = p / 0.005
        lo = np.minimum(z.astype(int), len(POWERS) - 2)
        mean = np.mean(c[lo] + (c[lo + 1] - c[lo]) * (z - lo)[:, None], axis=0)
        d = distances(pitch, spacing, stagger)
        atten = np.prod(1.0 - np.interp(d, RADII, mean, right=0.0), axis=0).mean(axis=1)
    if not np.all(np.diff(p) > 0.0):
        raise ValueError("Top power too weak to support all levels")
    return p


if __name__ == "__main__":
    models = json.loads((ROOT / "calib_results" / "survivors.json").read_text())
    pal = {r["id"]: choose(r).round(5).tolist() for r in models}
    (Path(__file__).parent / "palettes.json").write_text(
        json.dumps(pal, indent=1) + "\n"
    )
    for i in [169, 185, 270, 60, 53, 112, 140, 150, 255, 64, 0, 8, 11, 24, 77, 130]:
        print(i, pal.get(i))
