"""Rebuild the calibration labels and reference frames used by spin_next."""

from test_speed import ROOT, Sensor, np
import sys


def prepare(layer, smoke=False):
    out = ROOT / "region_next" / "recording"
    out.mkdir(exist_ok=True)
    sensor = Sensor("full", 5, layer)
    n = (10, 6, 12, 10)[layer]

    def store(name, a):
        p = out / name
        if p.exists():
            assert np.array_equal(np.load(p), a), p
        else:
            np.save(p, a)

    store(f"label{layer}.npy", sensor.labels)
    for i in [*range(-5, 1), *([] if smoke else [35, 71, 107, 143, 179])]:
        store(f"v{layer}_{i}_{n}.npy", sensor.read(i, n))
        sensor.drop(i)
    assert sensor.slips == 0
    print("Prepared layer", layer)


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        prepare(0, True)
    elif len(sys.argv) == 1:
        for layer in range(4):
            prepare(layer)
    else:
        raise SystemExit("Usage: python spin_next/prepare.py [smoke]")
