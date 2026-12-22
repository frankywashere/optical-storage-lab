"""Explore an unmeasured repeated-exposure rule, with no exact-coating access for the writer."""

from core import np, band, get_context, sys, g, save, W, P, SEED
from optical import f
import probe, spatial
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from thermal import P0, DP


@lru_cache(8)
def cropped(mid, dx, top):
    a = f.table(mid, dx)
    # Drop only identically zero borders in the tabulated single-pulse optical dose.
    # Each table cell increases monotonically with pulse power.
    outside = np.max(a[:, top], axis=0)
    ii, jj = np.where(outside > 0)
    radius = a.shape[2] - 1
    keep = min(radius, max(ii.max(), abs(jj - radius).max()) + 1)
    return a[:, :, : keep + 1, radius - keep : radius + keep + 1]


@dataclass
class Exposure:
    passes: int = 1
    rho: float = 0.0
    accum: float = 1.0

    def write(self, plan, frame, x, commands, rng, radial=0.0):
        d = plan.d
        pw, wd, pos = f.NOMINAL
        assert plan.noise != "stress" and not plan.phasewalk
        base = commands / f.power_ref(plan.mid)
        base[1::2] *= plan.land
        survival = None
        clip = 0
        # Constant power ramp and an optional mark-specific correlated component
        # are shared across repeat passes. Each flash retains the specified RMS.
        same = rng.normal(size=(4, *x.shape)) if self.rho else 0.0
        for t in range(self.passes):
            a, b, h, v = (
                np.sqrt(1 - self.rho) * rng.normal(size=(4, *x.shape))
                + np.sqrt(self.rho) * same
            )
            ps = base * (1 + pw * a)
            sx = h * pos
            sx[1::2] += frame.keep[1::2] * d.pitch / 2
            top = min(374, int((ps.max() - P0) / DP) + 2)
            stamp, cl = f.stamp(
                cropped(plan.mid, plan.dx, top),
                *x.shape,
                d.res,
                d.pitch,
                plan.dx,
                x,
                ps,
                b * wd,
                sx,
                v * pos,
                160.0,
            )
            clip += cl
            if survival is None:
                survival = 1.0 - stamp
            elif self.accum == 1.0:
                survival *= 1.0 - stamp
            else:
                survival *= (1.0 - stamp) ** self.accum
        mask = (1 - survival) * (
            -f.MAP[plan.mid]["field"] / f.ch.coefficient(d.layer, 0.0).real
        )
        return f.optics(mask, d, radial), clip


@contextmanager
def using(exposure, gamma=1.18, ratio=0.7):
    old = band.slots, band.configure, probe.write, f.write
    band.slots = g.group_slot

    def setup(*args, **kwargs):
        c, plan, frame, bank = old[1](*args, **kwargs, gamma=gamma, contrast=ratio)
        assert (np.diff(bank) > 0).all()
        return c, plan, frame, bank

    try:
        band.configure = setup
        f.write = probe.write = exposure.write
        yield
    finally:
        band.slots, band.configure, probe.write, f.write = old


def collect(L, n, ex, slow, looks, seed=SEED, ratio=0.7, gamma=1.18):
    with using(ex, gamma, ratio):
        return band.scene(L, P, 1.25, slow, seed, n, W[L], 24, 0.02, looks)


def trial(job):
    L, passes, rho, acc, slow, reads, ratio, gamma = job
    ex = Exposure(passes, rho, acc)
    s, k, t, sl = collect(L, 2, ex, slow, reads, ratio=ratio, gamma=gamma)
    pil = [g.retime(z, P) for z in s[:5]]
    d = g.fit(L, W[L], pil, k, (8, 34, 24), 0.0001)
    sc = []
    for j, z in enumerate(s[5:]):
        a = g.retime(z, P)
        h = g.smart.infer(d, a)
        er, lik = d.initial(g.translate(a, h))
        sc.append(spatial.score(lik, d, t[9 * j : 9 * j + 9]))
    row = dict(
        layer=L,
        flashes=passes,
        rho=rho,
        after=acc,
        slow=slow,
        reads=reads,
        contrast=ratio,
        gamma=gamma,
        slips=sl,
        bit_score=float(np.mean(sc)),
        min_score=float(min(sc)),
    )
    print(job, sl, np.round(sc, 5), flush=True)
    return row


if __name__ == "__main__":
    jobs = [(L, n, 0, 1, 4, 64, 0.7, 1.18) for n in [1, 3, 6] for L in (0, 2)]
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        save(pool.map(trial, jobs, chunksize=1), "exposure")
