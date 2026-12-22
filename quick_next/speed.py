from pathlib import Path
import sys, os

HERE = Path(__file__).resolve().parent
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "scratch")
for k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
sys.path.insert(0, str(HERE.parent / "rapid_next"))
import rapid_protocol as rap
from core import g, W, P, OUT, np
from fourier import convert


def load(tag, L, n):
    with np.load(OUT / tag / f"passes{L}.npz") as a:
        s = [g.retime(a[f"r{i}_8"], P) for i in range(5 + n)]
        k = a["known"]
    d = g.fit(L, W[L], s[:5], k, (10, 40, 28), 1e-4)
    convert(d)
    pred = g.adjust.correction(d, s[:5], k, radius=4.2)
    model = [d.rx.frame.keep.ravel() & (d.rx.row == r) for r in range(2)]
    return d, model, pred, s[5:]


def baseline():
    import cProfile, pstats

    d, m, p, s = load("lean", 0, 5)
    rap.inspect_strip(d, m, p, 0, s[0], [None] * 9, 32)
    pr = cProfile.Profile()
    pr.enable()
    for i, u in enumerate(s):
        rap.inspect_strip(d, m, p, i, u, [None] * 9, 32)
    pr.disable()
    pstats.Stats(pr).sort_stats("tottime").print_stats(30)


if __name__ == "__main__":
    baseline()
