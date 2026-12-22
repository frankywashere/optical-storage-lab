"""10% faster rotation with the fixed five-pulse design and selective retries."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "sprint_next"))
from reuse import run, Sensor, np, get_context
from scipy import fft


def layer(L):
    sensor = Sensor("full", 5, L)
    base = sensor.base
    sensor.base = HERE / "scratch" / f"whole{L}"
    sensor.base.mkdir(exist_ok=True, parents=True)
    speed = 1.1
    sensor.scale /= speed
    d = sensor.plan.d
    f = fft.rfftfreq(6384, d.pitch / (4 * d.read_speed)) * 1000 / d.bandwidth
    ratio = np.sqrt((1 + f**4) / (1 + (f * speed) ** 4))

    def read(k, n):
        name = f"view{k}.npy"
        if k not in sensor.sums:
            a = np.load(base / name)
            np.save(sensor.base / name, fft.irfft(fft.rfft(a) * ratio))
        return sensor.read(k, n)

    data = run((L, HERE, "full", "steady", "metal", False), observation=read)
    assert sensor.slips == 0
    return data


if __name__ == "__main__":
    with get_context("spawn").Pool(4) as pool:
        file = b"".join(pool.map(layer, range(4)))
    assert file == (ROOT / "sprint_next/gpu/recovered.bin").read_bytes()
    (HERE / "full/recovered.bin").write_bytes(file)
    print("byte match", len(file))
