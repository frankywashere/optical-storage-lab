"""Acquire lower initial read counts from the same five-pulse writes."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "synth_next"))
from sensor import Sensor, np


def run(L, n):
    loc = HERE / "scratch" / "views"
    loc.mkdir(exist_ok=True, parents=True)
    sensor = Sensor("full", 5, L)
    ref = ROOT / "region_next" / "recording"
    assert np.array_equal(sensor.labels, np.load(ref / f"label{L}.npy"))
    for i in range(-5, 180):
        dst = loc / f"v{L}_{i}_{n}.npy"
        if dst.exists():
            continue
        v = sensor.read(i, n)
        if n < 10 and i in (-5, 0, 78, 179):
            assert np.array_equal(sensor.read(i, 10), np.load(ref / f"v{L}_{i}_10.npy"))
        np.save(dst, v)
        sensor.drop(i)
        if i % 30 == 29:
            print("short", L, n, i + 1, flush=True)
    assert not sensor.slips


if __name__ == "__main__":
    for layer in (0, 3):
        run(layer, 8)
