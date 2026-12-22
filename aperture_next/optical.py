"""Synthetic BDXL writer with fixed address and controlled laser errors."""

from pathlib import Path
import sys
from multiprocessing import get_context

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "capacity_next"))
from pooling import scan, f, Case, paired, np, make, slots
from paired_channel import Plan
from dataclasses import replace
from hybrid import Both as Both
from experiment import margins as margins
import csv as csv

OUT = ROOT / "results"
CACHE = ROOT / "scratch"
for loc in [OUT, CACHE]:
    loc.mkdir(exist_ok=True)
IDS = (140, 141, 152, 255)
BASE = (632, 636, 616, 616)
NOM = f.NOMINAL


class Slower(Plan):
    @property
    def d(self):
        return replace(super().d, read_speed=super().d.read_speed / self.factor)


def configure(
    layer,
    pitch,
    width,
    scale,
    slow,
    seed,
    n,
    looks=64,
    contrast=0.7,
    gamma=1.18,
    marker=14,
):
    mid = IDS[layer]
    f.NOMINAL = tuple(x * scale for x in NOM)
    c = Case(
        mid, pitch, width, seed + mid, n, 25, looks, marker=marker, rule=str(contrast)
    )
    p, frame, bank = scan.setup(c)
    if gamma != 1.18:
        curves, cl = scan.probe(p, f.Frame(3), c.seed, 0.03)
        assert cl == 0
        for i, z in enumerate(np.maximum.accumulate(curves, axis=1)):
            bank[i, 1:] = np.interp(
                min(0.16, z[-1]) * contrast * (np.arange(1, 8) / 7) ** gamma, z, scan.P
            )
    plan = Slower(**vars(p))
    object.__setattr__(plan, "factor", slow)
    Slower.factor = slow
    return c, plan, frame, bank


def generate(
    layer,
    pitch,
    scale,
    slow,
    seed,
    n,
    width,
    drift=0.0,
    looks=64,
    contrast=0.70,
    gamma=1.18,
    marker=14,
):
    c, plan, frame, bank = configure(
        layer, pitch, width, scale, slow, seed, n, looks, contrast, gamma, marker
    )
    _, tx = make(c.seed, width)
    signals = []
    labels = []
    truth = []
    slips = clips = 0

    def process(c):
        nonlocal slips, clips
        for j in range(-5, n):
            rng = np.random.default_rng([c.seed, j + 5])
            x, _ = f.fill(frame, None, rng)
            if j < 0:
                labels.append(x.astype("u1"))
            else:
                for lane, s in enumerate(frame.slices):
                    g, k = slots(j, lane)
                    u = (layer * 1000000 + j * 9 + lane).to_bytes(4, "big") + tx[g][k]
                    x[s], _ = f.encoded(u, 3)
                    truth.append(u)
            cmd = bank if j < 0 else bank * (1 + drift * (j + 1) / n)
            sig, cl, slip = scan.expose(c, plan, frame, x, cmd, rng)
            clips += cl
            slips += slip
            signals.append(sig)
        return {}

    scan.test = process
    paired.experiment((c, 25, "moving"))
    assert not clips
    return np.stack(signals), np.stack(labels), truth, slips


def store(job):
    tag, args = job
    L = args[0]
    path = CACHE / f"{tag}_{L}"
    if not Path(str(path) + ".npz").exists():
        s, k, t, sl = generate(*args)
        Path(str(path) + ".bin").write_bytes(b"".join(t))
        np.savez(Path(str(path) + ".npz"), signals=s, pilots=k, slips=sl)
        print("captured", tag, L, sl, flush=True)


def screen():
    for label, pitch, scale, slow in [
        ("noise", 155, 1.25, 1),
        ("tighter", 145, 1, 1),
        ("long", 145, 1, 8),
        ("steady", 155, 1, 1),
        ("slower", 155, 1.25, 8),
    ]:
        for L in range(4):
            yield label, (L, pitch, scale, slow, 7250000, 3, BASE[L])


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        pool.map(store, list(screen()), chunksize=1)
