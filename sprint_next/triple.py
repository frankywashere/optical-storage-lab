"""Acquire a full region with three write pulses per mark. Decode before comparing with any source."""

from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "region_next"))
from area_rx import play, Sensor, np, get_context, save_result, score, write_csv
from revise import repair, savepack


def run(L):
    sensor = Sensor("full", 3, L)
    measurements = HERE / "scratch" / "three"
    dest = HERE / "three"
    for p in [measurements, dest]:
        p.mkdir(exist_ok=True, parents=True)
    np.save(measurements / f"label{L}.npy", sensor.labels)

    def read(i, n):
        v = sensor.read(i, n)
        np.save(measurements / f"v{L}_{i}_{n}.npy", v)
        return v

    def callback(got, levels, n, stamp):
        savepack(dest / f"before{L}_{n}.bin", got, L)
        hist = repair("full", L, got, measurements, levels, compiled=True)
        savepack(dest / f"after{L}_{n}.bin", got, L)
        write_csv(dest / f"gain{L}_{n}.csv", hist)
        print("assist", L, n, hist[-1], flush=True)

    start = perf_counter()
    got, ledger, clock = play(
        "full",
        L,
        [(64, 26), (144, 36)],
        read,
        sensor.labels,
        sensor.drop,
        limit=3,
        correct_rows=True,
        callback=callback,
    )
    assert sensor.slips == 0
    save_result("full", L, got, dest, ledger, clock)
    score("full", 3, L, got, dest)
    print("finished", L, perf_counter() - start, flush=True)


if __name__ == "__main__":
    layers = list(map(int, sys.argv[1:])) or [2, 3, 0, 1]
    with get_context("spawn").Pool(len(layers)) as pool:
        pool.map(run, layers)
