"""Neighbour-aware forward channel. The decoder sees counts only."""

from functools import lru_cache
import numpy as np
from medium import V, multiply
from mixed_marks import intensity
from pulse_channel import (
    Reader,
    Physics,
    mesh,
    transfer,
    heat,
    changed,
    impulses,
)


def events(book, cal=Physics()):
    rows = [None] * 2**book.bits
    for i, name, width, shift in book.rows():
        energy, centre = book.recipe(name, width, cal)
        rows[i] = (name, energy, shift - centre)
    return rows


def add_previous(x, y, t, prev, phys):
    # Sample a preceding pulse's decaying heat exactly at current time ticks.
    name, energy, pos = prev
    when, wt = impulses(name, phys)
    H = np.zeros(len(x))
    for tau, f in zip(when + pos / V, wt):
        age = t - tau
        if age.min() <= 0:
            raise ValueError("overlapping pulse schedules")
        var = phys.sigma**2 + 2 * phys.diffusion * age
        H += (
            energy
            * f
            * phys.sigma**2
            / var
            * np.exp(-age / phys.cooling - 0.5 * ((x - V * tau) ** 2 + y * y) / var)
        )
    return H


@lru_cache(maxsize=4)
def pair_maps(book, phys, cal, res):
    """Exact two-event conversion on the nominal grid, up to a negligible
    temperature tail. Include both prior heating and finite material remaining.
    """
    x, y, _ = mesh(book, res)
    ev = events(book, cal)
    prev = [(n, e, z - book.pitch) for n, e, z in ev]
    m_prev = [changed(heat(x, y, phys, [p]), phys) for p in prev]
    delta = np.empty((len(ev), len(ev), x.size), dtype=np.float32)
    for j, (name, energy, pos) in enumerate(ev):
        t0 = pos / V + impulses(name, phys)[0].min()
        heat_bound = max(
            e * np.exp(-(t0 - u / V - impulses(n, phys)[0].max()) / phys.cooling)
            for n, e, u in prev
        )
        if heat_bound >= 1:
            raise ValueError("earlier mark still reacting")
        H = heat(x, y, phys, [ev[j]])
        m = changed(H, phys).ravel()
        it, iy, ix = np.nonzero(H >= 1 - heat_bound)
        temp = H[it, iy, ix]
        for i, p in enumerate(prev):
            Hprev = add_previous(x[iy, ix], y[iy, ix], t0 + it * phys.dt, p, phys)
            d = np.maximum(temp + Hprev - 1.0, 0.0) ** phys.power
            dose = np.bincount(iy * x.shape[1] + ix, weights=d, minlength=x.size)
            update = -np.expm1(-phys.dt / phys.reaction * dose)
            delta[i, j] = (1 - m_prev[i].ravel()) * update - m
    return delta


@lru_cache(maxsize=2)
def pair_tables(book, phys, cal, res, reach, order):
    delta = pair_maps(book, phys, cal, res)
    ff = transfer(book.tick, book.ticks, res, reach, order)
    weights = delta.reshape(-1, delta.shape[-1]).astype(np.complex64)
    return {
        tr: multiply(weights, F).reshape(
            *delta.shape[:2], 2 * reach + 1, book.ticks, -1
        )
        for tr, F in ff.items()
    }


class Thermal(Reader):
    """Apply pair corrections at nominal energies during acquisition.
    Random dose and position changes enter as local first derivatives.
    """

    def __init__(self, book, phys=Physics(), cal=Physics(), res=32, **kwargs):
        super().__init__(book, phys=phys, cal=cal, res=res, **kwargs)
        self.pairs = pair_tables(book, phys, cal, res, self.run.reach, self.run.order)

    def render(self, tracks):
        if len(tracks[0]) == 2:
            # Detector is calibrated on isolated states, unaware of pair terms.
            return super().render(tracks)
        n = len(tracks[0][0])
        a, b = np.ones((2, n, *self.sky.shape[1:]), np.complex64)
        for tr, (states, contrast, jitter) in tracks.items():
            for col, j in enumerate(range(-self.run.reach, self.run.reach + 1)):
                s = np.roll(states, -j)
                g = self.table[tr][s, col] + self.pairs[tr][np.roll(s, 1), s, col]
                for k, variation in enumerate(jitter):
                    g += (
                        self.deriv[tr, k][s, col]
                        * np.roll(variation, -j)[:, None, None]
                    )
                c = np.roll(contrast, -j)[:, None, None]
                a += g * c
                b += g.conj() * c
        return intensity(a, b, self.run.order)
