"""Matched 24-row reproductions for 455.79 GB with 25% extra scatter."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "aperture_next"))
from band import scene
from optical import np, get_context

SCR = HERE / "scratch"
OUT = HERE / "results"
for d in (SCR, OUT):
    d.mkdir(exist_ok=True)
WIDTHS = (684, 684, 676, 676)


def generate(L):
    s, k, t, sl = scene(L, 148, 1.25, 4, 8820000, 4, WIDTHS[L], 24, 0)
    assert sl == 0
    np.savez(SCR / f"stress{L}.npz", signals=s, pilots=k)
    (SCR / f"stress{L}.bin").write_bytes(b"".join(t))
    print(L, s.shape, flush=True)


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as p:
        p.map(generate, range(4))
