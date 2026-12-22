"""Four-layer BDXL experiment, using the prior optical and coding models."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
SCR = HERE / "scratch"
for folder in (SCR, OUT):
    folder.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "robust_next"))
import groups as g
from groups import np, band as band, get_context
import clues

W = (688, 676, 688, 688)
P = 143
SEED = 11130000
g.OUT = clues.OUT = OUT
from spatial import save

save.__globals__["OUT"] = OUT
g.specs["stress"] = (P, W, 1.25, 32, SEED)


def score(layer):
    g.generate(("stress", layer))
    # Use the same single calibration setting as the prior 'edge' test.
    single("stress", layer)


def single(tag, L):
    folder = OUT / tag
    w = g.specs[tag][1][L]
    p = g.specs[tag][0]
    with np.load(folder / f"optical{L}.npz") as fp:
        s, k = fp["signals"], fp["pilots"]
    original = (folder / f"file{L}.bin").read_bytes()
    truth = g.slow_outer.encode(
        [original[i : i + w] for i in range(0, len(original), w)], 3, total=180, width=w
    )
    marks = []
    decisions = []
    for j, h, b, history in g.recover(L, w, s, k, p, 1):
        for i, u in enumerate(b):
            index = j * 9 + i
            assert u is None or (
                u[4:] == truth[index]
                and int.from_bytes(u[:4], "big") == L * 1000000 + index
            )
            decisions.append(None if u is None else u[4:])
        marks.append(
            dict(
                strip=j,
                shift=h,
                first=history[-1],
                missing="".join(str(i) for i, u in enumerate(b) if u is None) or "-",
            )
        )
        print(tag, L, j, history[-1], flush=True)
    save(marks, f"{tag}/log{L}")
    (folder / f"decoded{L}.bin").write_bytes(
        b"".join(b"\x00" + bytes(w) if u is None else b"\x01" + u for u in decisions)
    )
    print("first", L, 180 - decisions.count(None), flush=True)
    if decisions.count(None) > 3:
        clues.check(tag, L)


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as pool:
        pool.map(score, range(4))
