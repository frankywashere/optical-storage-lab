"""Read recovery from explicitly selected, arbitrary pulse recipes on the original grooves."""

from dataclasses import dataclass
from functools import lru_cache
import json
import numpy as np
from numba import njit
from shape_atlas import PHYS, OUT, D, T, wave
from shape_rank import rows
import pulse_channel as pc
from mixed_marks import Run, intensity, SYMS
from medium import multiply


@dataclass(frozen=True)
class Alphabet:
    ticks: int
    selections: tuple
    tick: float = T
    cap: int = 128

    @property
    def bits(self):
        n = len(self.selections)
        assert n.bit_count() == 1
        return n.bit_length() - 1

    @property
    def pitch(self):
        return self.ticks * T

    projection = pc.Book.projection

    def rows(self):
        for i, (idx, pos) in enumerate(self.selections):
            a = rows()[idx]
            key = f"shape_{idx}"
            pc.PULSES[key], e = wave(a[1:4], a[4:7])
            yield i, key, e, pos

    def recipe(self, name, energy, cal):
        return energy, 0.0


def book(r):
    return Alphabet(r["ticks"], tuple(map(tuple, r["selected"])))


def find(ticks, bits, gap=2, kind="all", sector="split"):
    return next(
        r
        for r in json.loads((OUT / "books.json").read_text())
        if (r["ticks"], r["bits"], r["gap"], r["kind"], r["sector"])
        == (ticks, bits, gap, kind, sector)
    )


@lru_cache(2)
def basis(ticks, res, previous, phys):
    # Cumulative heat of a unit drive from slot start to each possible endpoint.
    # Each step is 1/32 T, with pulse boundaries on the 1/16 T grid.
    x, y, _ = pc.mesh(pc.Book(ticks=ticks), res)
    x = x.ravel() + ticks * T * previous
    y = y.ravel()
    n = ticks * 32
    tail = round(10 / phys.dt)
    age = np.arange(n + tail) * phys.dt
    var = phys.sigma**2 + 2 * phys.diffusion * age
    decay = phys.sigma**2 / var * np.exp(-age / phys.cooling) / 18
    basis = np.zeros((n // 2 + 1, n + tail, x.size), np.float32)
    for i in range(n):
        p = (i + 0.5 - n / 2) * D / 2
        count = n + tail - i
        heat = decay[:count, None] * np.exp(
            -0.5 * ((x - p) ** 2 + y * y)[None, :] / var[:count, None]
        )
        basis[1 + i // 2, i:] += heat
    np.cumsum(basis, axis=0, out=basis)
    return basis


def schedule(b):
    a = rows()[[i[0] for i in b.selections]]
    shifts = np.array([i[1] for i in b.selections])
    w = a[:, 1:4].astype(int)
    start = b.ticks * 8 + shifts / D - w.sum(axis=1) / 2
    np.testing.assert_allclose(np.round(start), start, atol=1e-6)
    assert start.min() >= 0 and (start + w.sum(1)).max() <= b.ticks * 16
    return np.rint(start).astype(int), w, a[:, 4:7]


def thermal(b, res, phys=PHYS, previous=False):
    start, w, level = schedule(b)
    q = basis(b.ticks, res, previous, phys)
    h = np.zeros((len(start), *q.shape[1:]), np.float32)
    for j in range(3):
        end = start + w[:, j]
        h += (q[end] - q[start]) * level[:, j, None, None]
        start = end
    return h


@lru_cache(4)
def surfaces(b, res, phys):
    h = thermal(b, res, phys)
    c = pc.changed(h.swapaxes(0, 1), phys).reshape(-1, res, res)
    diff = (
        (
            pc.changed(h.swapaxes(0, 1), phys, 1.005)
            - pc.changed(h.swapaxes(0, 1), phys, 0.995)
        )
        / 0.01
    ).reshape(c.shape)
    gy, gx = np.gradient(c, 320 / res, (b.pitch + 100) / res, axis=(1, 2))
    return np.stack([c, diff, -gx, -gy])


@njit
def additional(prev, now, ratio):
    # Extra heat contribution for overlapping temperature histories.
    k, n, p = now.shape
    result = np.zeros((k, k, p), dtype=np.float32)
    for j in range(k):
        for t in range(n):
            for x in range(p):
                v = now[j, t, x]
                if v <= 0:
                    continue
                for i in range(k):
                    u = prev[i, t, x]
                    if u + v > 1:
                        result[i, j, x] += min(v, u, 1.0, u + v - 1.0) * ratio
    return result


def memory(b, res, phys):
    # Nominal pair effect on the conversion map, including saturation.
    h = thermal(b, res, phys)
    prev = thermal(b, res, phys, True)
    past = pc.changed(prev.swapaxes(0, 1), phys)
    current = pc.changed(h.swapaxes(0, 1), phys)
    tail = prev[:, b.ticks * 32 :]
    delta = additional(tail, h[:, : tail.shape[1]], phys.dt / phys.reaction)
    return (1 - past[:, None, :]) * (
        1 - (1 - current[None, :, :]) * np.exp(-delta)
    ) - current[None, :, :]


@lru_cache(6)
def kernels(b, res, phys, reach, order, with_memory):
    ff = pc.transfer(T, b.ticks, res, reach, order)

    def project(mask):
        weights = mask.reshape(-1, res * res).astype(np.complex64)
        return {
            tr: multiply(weights, F).reshape(
                *mask.shape[:2], 2 * reach + 1, b.ticks, -1
            )
            for tr, F in ff.items()
        }

    t = project(surfaces(b, res, phys))
    extra = project(memory(b, res, phys)) if with_memory else None
    return t, extra


class Read(pc.Reader):
    def __init__(
        self,
        b,
        res=24,
        phys=PHYS,
        run=Run(order=2),
        memory=False,
        phase=0.31 * np.pi,
        r=0.60,
    ):
        self.book, self.run, self.cap = b, run, 128
        tbl, self.pairs = kernels(b, res, phys, run.reach, run.order, memory)
        self.table = {i: v[0] for i, v in tbl.items()}
        self.deriv = {(i, k): v[k + 1] for i, v in tbl.items() for k in range(3)}
        self.states = (np.arange(2**b.bits)[:, None] >> np.arange(b.bits)) & 1
        self.ideal = np.full(len(self.states), r * np.exp(1j * phase) - 1, np.complex64)
        self.sky = np.ones((2, *self.table[0].shape[2:]), np.complex64)
        self.sides = np.zeros_like(self.sky)
        for tr, g in self.table.items():
            for col, j in enumerate(range(-run.reach, run.reach + 1)):
                a = g[:, col].mean(0)
                field = np.stack([a, a.conj()]) * self.ideal[0]
                if tr:
                    self.sides += field
                if tr or j:
                    self.sky += field
        core = self.table[0][:, run.reach]
        self.templates = intensity(
            self.sky[0] + core * self.ideal[0],
            self.sky[1] + core.conj() * self.ideal[0],
            run.order,
        )

    def render(self, tracks):
        if self.pairs is not None and len(tracks[0]) == 3:
            from pulse_memory import Thermal

            return Thermal.render(self, tracks)
        return super().render(tracks)


def trial(rx, seed, noise=pc.Noise(), sector="split", stack=False, decoder=None):
    t = rx.trial(seed, noise, stack, receiver=decoder, sector=sector)
    return dict(
        seed=seed,
        errors=sum(t["errors_by_dimension"]),
        ok=t["all_files"],
        good=t["files_recovered"],
    )


def metrics(b, trials):
    return dict(
        **b.projection(),
        recovered=sum(t["ok"] for t in trials),
        ber=sum(t["errors"] for t in trials) / (len(trials) * b.bits * SYMS),
        trials=trials,
    )


def scan():
    recs = []
    for i, r in enumerate(json.loads((OUT / "books.json").read_text())):
        b = book(r)
        if b.bits == 7 and b.ticks < 7:
            continue
        rx = Read(b, res=24, run=Run(order=2, iterations=2))
        ts = [trial(rx, seed, sector=r["sector"]) for seed in range(75081, 75084)]
        result = dict(**r, **metrics(b, ts))
        print(
            b.ticks,
            r["gap"],
            r["kind"],
            r["sector"],
            b.bits,
            r["shaped"],
            round(result["net_GB"], 1),
            round(100 * result["ber"], 3),
            result["recovered"],
            flush=True,
        )
        recs.append(result)
        (OUT / "screen.json").write_text(json.dumps(recs, indent=1) + "\n")


if __name__ == "__main__":
    scan()
