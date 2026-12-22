"""Numerically equivalent mark renderer. Skip zero tails and reuse interpolation along a row."""

from core import np
from thermal import P0, DP, WD, NW, NP
from numba import njit
import math


@njit(cache=True)
def render(g, ny, nx, s, pitch, dx, bits, ps, ws, xs, ys, spacing):
    m = g.shape[2] - 1
    rho = np.zeros((ny * s, nx * s))
    tmp = np.empty(2 * m + 1)
    ix = np.empty(200, np.int64)
    frac = np.empty(200)
    dest = np.empty(200, np.int64)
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
            c00 = (1 - fp) * (1 - fw)
            c01 = fp * (1 - fw)
            c10 = (1 - fp) * fw
            c11 = fp * fw
            top = math.ceil((m * dx + abs(ys[i, j])) * s / spacing)
            half = math.ceil((m * dx + abs(xs[i, j])) * s / pitch)
            assert half < 99
            n = 0
            for jj in range(-half, half + 1):
                x = (jj * pitch / s - xs[i, j] + m * dx) / dx
                if x < 0 or x >= 2 * m:
                    continue
                ix[n] = int(x)
                frac[n] = x - int(x)
                dest[n] = (j * s + jj) % (nx * s)
                n += 1
            for ii in range(-top, top + 1):
                y = abs(ii * spacing / s - ys[i, j]) / dx
                if y >= m:
                    continue
                iy = int(y)
                fy = y - iy
                r = (i * s + ii) % (ny * s)
                for k in range(2 * m + 1):
                    lower = (
                        g[b, a, iy, k] * c00
                        + g[b, a + 1, iy, k] * c01
                        + g[b + 1, a, iy, k] * c10
                        + g[b + 1, a + 1, iy, k] * c11
                    )
                    upper = (
                        g[b, a, iy + 1, k] * c00
                        + g[b, a + 1, iy + 1, k] * c01
                        + g[b + 1, a, iy + 1, k] * c10
                        + g[b + 1, a + 1, iy + 1, k] * c11
                    )
                    tmp[k] = lower * (1 - fy) + upper * fy
                for k in range(n):
                    rho[r, dest[k]] += (
                        tmp[ix[k]] * (1 - frac[k]) + tmp[ix[k] + 1] * frac[k]
                    )
    return -np.expm1(-rho), clip


if __name__ == "__main__":
    from overlay import f, cropped
    from core import g
    import time

    for mid in g.IDS:
        rng = np.random.default_rng(mid)
        shape = (24, 500)
        args = [
            *shape,
            12,
            143,
            8,
            rng.integers(8, size=shape),
            rng.uniform(0.17, 1.50, shape),
            rng.normal(0, 0.0125, shape),
            rng.normal(32, 40, shape),
            rng.normal(0, 3.75, shape),
            160.0,
        ]
        start = time.time()
        x, z = f.stamp(f.table(mid, 8), *args)
        middle = time.time()
        y, u = render(cropped(mid, 8, 285), *args)
        print(mid, np.max(abs(x - y)), middle - start, time.time() - middle, flush=True)
        assert np.allclose(x, y, rtol=0, atol=3e-14) and z == u == 0
