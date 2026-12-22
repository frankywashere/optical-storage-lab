"""Drop-in row correction with a fixed-pitch vectorized neighbour calculation."""

import ctypes as ct
import functools
import inspect
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np

from numba import njit

N = 12 * 1596


@njit(cache=True)
def reweight(vals, rem, err, keep, adj, amount):
    # Reuse two exact statistics from the neighbour kernel. Preserve rowfix.remove's
    # ridge regression, solver and update order.
    for r in range(12):
        start = r * 1596
        a = np.zeros((1596, 7))
        for x in range(1, 1595):
            i = start + x
            if not keep[i]:
                continue
            a[x, 0] = 1
            a[x, 1] = vals[i + 1] - vals[i - 1]
            a[x, 2] = vals[i + 1] + vals[i - 1]
            if r > 0:
                a[x, 3] = vals[i - 1596]
                a[x, 4] = vals[i - 1596 + 2 * (r % 2) - 1]
            if r < 11:
                a[x, 5] = vals[i + 1596]
                a[x, 6] = vals[i + 1596 + 2 * (r % 2) - 1]
        c = np.linalg.solve(a.T @ a + 150 * np.eye(7), a.T @ rem[start : start + 1596])
        for x in range(1596):
            i = start + x
            if not keep[i]:
                continue
            delta = 0.0
            for j in range(7):
                delta += c[j] * a[x, j]
            delta = max(-0.6, min(0.6, amount * delta))
            for k in range(8):
                adj[i, k] += delta * err[i, k]
    return adj


@functools.lru_cache(1)
def native():
    compiler = shutil.which("clang")
    if compiler is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        lib = Path(td) / "neighbours.dylib"
        try:
            subprocess.run(
                [
                    compiler,
                    "-O3",
                    "-ffp-contract=off",
                    "-shared",
                    "-fPIC",
                    str(Path(__file__).with_name("neighbours.c")),
                    "-o",
                    str(lib),
                ],
                check=True,
            )
            fn = ct.CDLL(str(lib)).predict
        except (subprocess.CalledProcessError, OSError):
            return None
        fn.argtypes = [ct.c_void_p] * 9
        fn.restype = None
        return fn


def prepare(p, keep):
    w = p["weights"]
    if (
        w.ndim != 3
        or w.shape[-1] != 7
        or p["nb"].shape != (N, w.shape[1])
        or p["rows"].shape != (N,)
    ):
        return None
    nb = p["nb"].reshape(12, 1596, -1)
    keep = keep.astype(np.int32)
    starts = [0]
    taps = []
    offsets = []
    bases = []
    for r in range(12):
        rows = p["rows"][r * 1596 : (r + 1) * 1596]
        if not np.all(rows == rows[0]):
            return None
        b = int(rows[0])
        bases.append(p["base"][b])
        indices = np.arange(1596) + r * 1596
        centre = nb[r, 1000, :]
        valid = centre >= 0
        delta = centre[valid] - (r * 1596 + 1000)
        if (
            not len(delta)
            or delta.min() + r * 1596 < -16
            or delta.max() + (r + 1) * 1596 + 4 > N + 16
        ):
            return None
        ix = indices[:, None] + delta
        legal = (ix >= 0) & (ix < N) & (keep[ix.clip(0, N - 1)] == 1)
        if np.any(nb[r, :, ~valid] != -1) or not np.array_equal(
            np.where(legal, ix, -1), nb[r][:, valid]
        ):
            return None
        taps.extend(w[b, valid, :])
        offsets.extend(delta)
        starts.append(len(taps))
    a = np.asarray(taps, dtype=np.float64)
    return (
        np.column_stack((a, a[:, 0] ** 2)),
        np.asarray(offsets, np.int32),
        keep,
        np.asarray(starts, np.int32),
        np.asarray(bases, np.float64),
    )


def refine(params, amount=1.0):
    from rowfix import refine as fallback

    d, model, pred = params
    keep = d.rx.frame.keep.ravel()
    old = fallback(params, amount)
    if len(keep) != N or not inspect.isfunction(pred):
        return old
    p = inspect.getclosurevars(pred).nonlocals.get("params")
    if not isinstance(p, dict) or not {"weights", "base", "nb", "rows"} <= p.keys():
        return old
    args = prepare(p, keep)
    fn = native()
    if args is None or fn is None:
        return old

    def updated(prob, err):
        if not all(
            z.shape == (N, 8) and z.dtype == np.float64 and z.flags.c_contiguous
            for z in (prob, err)
        ):
            return old[2](prob, err)
        q = np.zeros((5, N + 32))
        out = np.empty_like(err)
        fn(*(z.ctypes.data for z in (prob, err, *args, q, out)))
        return reweight(q[1, 16 : 16 + N], q[0, 16 : 16 + N], err, keep, out, amount)

    updated.native_used = True
    return d, model, updated
