"""Two-row extension of short_mark/reader.py with explicit distances in nm."""

import os, sys, math
from pathlib import Path
from numba import njit
from functools import lru_cache
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "short_mark"))
from coatings import heat, thresholds, MODELS, best
from reader import (
    ch as ch,
    NX as NX,
    NY as NY,
    NOMINAL as NOMINAL,
    STRESS as STRESS,
    design as design,
    observation as observation,
)
from formation import REF
from drive_write import OPC
from medium import PATH as PATH

P0 = 0.10
DP = 0.005
NP = 375
WD = 0.015
NW = 8


@njit(cache=True)
def library_plane(h, w, pc):
    # For a given point and pulse width the unsaturated dose is piecewise
    # linear in power. Accumulate the breakpoints so all powers cost one pass.
    out = np.empty((NP, h.shape[1]), dtype=np.float32)
    for j in range(h.shape[1]):
        a = np.zeros(NP)
        b = np.zeros(NP)
        for i in range(h.shape[0]):
            v = h[i, j] * pc
            if v * (P0 + (NP - 1) * DP) <= 1.0:
                continue
            k = max(0, math.ceil((1 / v - P0) / DP))
            if k < NP:
                a[k] += v * w[i]
                b[k] += w[i]
        slope = 0.0
        intercept = 0.0
        for k in range(NP):
            slope += a[k]
            intercept += b[k]
            out[k, j] = max(0.0, slope * (P0 + k * DP) - intercept)
    return out


@njit(cache=True)
def stamp(g, ny, nx, s, pitch, dx, bits, ps, ws, xs, ys, spacing):
    radius = dx * (g.shape[-2] - 1)
    rho = np.zeros((ny * s, nx * s))
    clip = 0
    for i in range(ny):
        for j in range(nx):
            if bits[i, j] == 0 or ps[i, j] == 0:
                continue
            p = (ps[i, j] - P0) / DP
            w = ws[i, j] / WD + NW
            if p < 0 or p >= NP - 1 or w < 0 or w >= 2 * NW:
                clip += 1
                p = max(0.0, min(NP - 1.0000001, p))
                w = max(0.0, min(2 * NW - 0.0000001, w))
            a = int(p)
            b = int(w)
            fp = p - a
            fw = w - b
            vertical = math.ceil((radius + abs(ys[i, j])) * s / spacing)
            for ii in range(-vertical, vertical + 1):
                y = abs(ii * spacing / s - ys[i, j]) / dx
                if y >= g.shape[-2] - 1:
                    continue
                iy = int(y)
                fy = y - iy
                r = (i * s + ii) % (ny * s)
                half = math.ceil((radius + abs(xs[i, j])) * s / pitch)
                for jj in range(-half, half + 1):
                    x = (jj * pitch / s - xs[i, j] + radius) / dx
                    if x < 0 or x >= g.shape[-1] - 1:
                        continue
                    ix = int(x)
                    fx = x - ix
                    inc = 0.0
                    for l in range(2):
                        for m in range(2):
                            q = g[b + l, a + m]
                            u = (1 - fx) * q[iy, ix] + fx * q[iy, ix + 1]
                            v = (1 - fx) * q[iy + 1, ix] + fx * q[iy + 1, ix + 1]
                            inc += (
                                ((1 - fy) * u + fy * v)
                                * (fw if l else 1 - fw)
                                * (fp if m else 1 - fp)
                            )
                    rho[r, (j * s + jj) % (nx * s)] += inc
    return -np.expm1(-rho), clip


MAP = {m["id"]: m for m in MODELS}
BEST = [best(i)["id"] for i in range(4)]


def key(m):
    return m["tau"], m["diff"], m["reaction"]


def path(m, dx):
    return OUT / "cache" / ("_".join(map(str, (*key(m), dx))) + ".npy")


def build(task):
    mid, dx = task
    m = MAP[mid]
    loc = path(m, dx)
    loc.parent.mkdir(exist_ok=True)
    if loc.exists():
        return
    pc = float(thresholds(m, 2.0)(0.0))
    r = 304 // dx * dx
    x, y = np.meshgrid(np.arange(-r, r + 0.1, dx), np.arange(0, r + 0.1, dx))
    tmp = loc.with_suffix("." + str(os.getpid()) + ".tmp")
    tab = np.lib.format.open_memmap(
        tmp, mode="w+", dtype="f4", shape=(2 * NW + 1, NP, *x.shape)
    )
    for i in range(-NW, NW + 1):
        h, w = heat(m, x, y, 2.0 + i * WD, 0.0125 if dx == 5 else 0.025)
        tab[i + NW] = library_plane(h, w, pc).reshape(NP, *x.shape)
    assert (
        tab[:, :, :, -1].max() == tab[:, :, :, 0].max() == tab[:, :, -1, :].max() == 0
    )
    tab.flush()
    del tab
    tmp.replace(loc)
    print("built", mid, dx, flush=True)


@lru_cache(3)
def table(mid, dx):
    if not path(MAP[mid], dx).exists():
        build((mid, dx))
    return np.load(path(MAP[mid], dx), mmap_mode="r")


@lru_cache(None)
def power_ref(mid):
    m = MAP[mid]
    return float(thresholds(m, 2.0)(0.0)) * REF / (m["gain"] * OPC[m["layer"]])


DEVELOP = BEST + [53, 112, 140, 150, 255, 64, 0, 8, 11, 24, 77, 130]
if __name__ == "__main__":
    from multiprocessing import get_context

    dx = int(sys.argv[1])
    ids = {"all": list(MAP), "dev": DEVELOP, "best": BEST + [150, 255]}[sys.argv[2]]
    ids = {key(MAP[mid]): mid for mid in ids}
    with get_context("spawn").Pool(5) as pool:
        pool.map(build, [(mid, dx) for mid in ids.values()], chunksize=1)
