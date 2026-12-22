"""Fast nested acquisition for area_rx paired reads at normal speed."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "region_next"))
from area_rx import Sensor as Baseline, f, P, np
from numba import njit

interp = f.interp


@njit(cache=True)
def expose(v, x0, slope, t, bow, scale, flux):
    for j in range(v.shape[0]):
        for i in range(v.shape[1]):
            x = i - 4 * (x0[j] + slope[j] * t[i] + bow[j, i])
            flux[j, i] = max(0.0, interp(v[j], x)) * scale
    return flux


@njit(cache=True)
def add_noise(raw, counts, scale):
    for j in range(raw.shape[0]):
        for i in range(raw.shape[1]):
            raw[j, i] = counts[j, i] / scale + raw[j, i]


@njit(cache=True)
def accumulate(raw, where, centres, q, z):
    n = raw.shape[1]
    for j in range(raw.shape[0]):
        # Half-site advance on odd rows. Negative indices wrap at the left.
        shift = (j % 2) * 2
        a = 0
        for k in range(len(centres) - 1):
            b = n if k == len(centres) - 2 else centres[k + 1] + 1
            u = where[j, k]
            v = where[j, k + 1]
            for i in range(a, b):
                x = i + u * (1 - q[i]) + v * q[i]
                z[j, i - shift] += interp(raw[j], x)
            a = b


class Sensor(Baseline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fixed = self.frame.anchors
        self.centres = self.fixed * 4 + 2 * (len(f.MARK) - 1)
        n = 6384
        self.t = np.linspace(-0.5, 0.5, n)
        i = np.arange(n)
        k = np.searchsorted(self.centres[1:-1], i)
        self.q = np.clip(
            (i - self.centres[k]) / (self.centres[k + 1] - self.centres[k]), 0.0, 1.0
        )
        self.template = f.reference(P)
        self.scale = f.ch.electrons(self.plan.d) / 4
        self.flux = np.empty((24, n))

    def read(self, index, n):
        if self.slow != 1:
            return super().read(index, n)
        assert n % 2 == 0
        views = np.load(self.base / f"view{index}.npy")
        assert views.shape == (2, 24, 6384) and self.plan.looks == 1
        phase = np.random.default_rng([self.seed, index + 5, 999]).uniform(
            -np.pi, np.pi, (24, 1)
        )
        # A single look makes both phase arrays match FixedPhase. Reuse the
        # same sine wave across passes, conserving the original arithmetic.
        s = np.sin(phase + (2 * np.pi * 1.35 * 3) * self.t)
        bow = 0.03 * (0.75 * s + 0.25 * s)
        old, z = self.sums.get(index, (0, np.zeros_like(views)))
        assert old < n
        for side, v in enumerate(views):
            for order in range(old // 2, n // 2):
                r = np.random.default_rng([self.seed, index + 5, 1000 + side, order])
                x0 = r.uniform(-3, 3, 24)
                slope = r.uniform(-0.75, 0.75, 24) * 3
                # FixedPhase advances both uniform draws before replacing
                # the results. Preserve the same position in the random stream.
                r.random(48)
                flux = expose(v, x0, slope, self.t, bow, self.scale, self.flux)
                counts = r.poisson(flux)
                raw = r.normal(0, 0.001, v.shape)
                add_noise(raw, counts, self.scale)
                h, _ = f.locate(raw[None], self.fixed, self.template)
                actual = 4 * (
                    x0[:, None]
                    + slope[:, None] * self.t[self.centres]
                    + bow[:, self.centres]
                )
                self.slips += int(np.count_nonzero(abs(h[0] - actual) > 2))
                accumulate(raw, h[0], self.centres, self.q, z[side])
        self.sums[index] = (n, z)
        return (z / (n // 2)).astype("f4")
