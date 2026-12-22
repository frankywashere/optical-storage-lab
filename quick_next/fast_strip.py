"""One-strip decoder for the 24-row rapid_next geometry. No external state or file I/O."""

import numpy as np
from numba import njit
from scipy.fft import rfft2, irfft2
from math import log, exp
from struct import pack
import core  # noqa: F401  Registers optical project modules on the search path.
from decoder import ecc, mix, encoded, packet
from spatial import taps_for
from recenter import operator


def kernel(d):
    taps = taps_for((10, 40, 28))
    v, dy, dx = taps.T
    coeff = d.model[0]
    filters = np.zeros((2, 2, 24, 3192))
    for b, (_, c) in enumerate(coeff):
        shift = (dy % 2) * (2 - 4 * b)
        filters[b, v, dy, (dx + shift) // 2] = c
    return rfft2(filters)


@njit(cache=True, fastmath=True)
def nonlinear(z, c):
    h, w = z.shape
    buf = np.empty(7)
    out = np.empty_like(z)
    for y in range(h):
        for x in range(w):
            m = x - 1 if x else w - 1
            n = x + 1 if x + 1 < w else 0
            below = y + 1 if y + 1 < h else 0
            above = y - 1 if y else h - 1
            a = m if y % 2 == 0 else n
            buf[0] = z[y, x]
            buf[1] = z[y, m]
            buf[2] = z[y, n]
            buf[3] = z[below, x]
            buf[4] = z[below, a]
            buf[5] = z[above, x]
            buf[6] = z[above, a]
            t = c[0] + buf[0]
            v = 8
            for l in range(7):
                t += buf[l] * c[l + 1]
                for r in range(l, 7):
                    t += c[v] * buf[l] * buf[r]
                    v += 1
            u = buf[0] * buf[0]
            for l in range(7):
                t += buf[l] * (c[36 + l] * buf[l] * buf[l] + c[43 + l] * u)
            out[y, x] = t + c[50] * u * u
    return out.ravel()


def signal(d, amp, shift):
    if not hasattr(d, "_quick_kernel"):
        d._quick_kernel = kernel(d)
    if shift:
        a = amp.reshape(48, -1).copy()
        a[1::2] = np.roll(a[1::2], 1, axis=1)
        with np.errstate(all="ignore"):
            a = operator(shift, rows=24) @ a
        a[1::2] = np.roll(a[1::2], -1, axis=1)
        amp = np.abs(a.reshape(amp.shape))
    coeff, c, _, _ = d.model
    freq = rfft2(amp)
    h = d._quick_kernel
    vals = irfft2(h[:, 0] * freq[0] + h[:, 1] * freq[1])
    y = np.empty((12, 1596))
    for b in range(2):
        y[b::2] = vals[b, 6 + b : 18 : 2, ::2] + coeff[b][0]
    return nonlinear(y, c)


@njit(cache=True, fastmath=True)
def fit_shift(z, l, r, subset, row, mu, sd):
    ll = np.zeros(31)
    inv = 1 / sd
    for i in subset:
        v = z[i]
        a, b = (r[i] - l[i]) / 30.0, (r[i] + l[i] - 2 * v) / 450.0
        h = row[i]
        for j in range(-15, 16):
            val = v + j * (a + j * b)
            total = 0.0
            for k in range(8):
                u = (val - mu[h, k]) * inv[h, k]
                total += inv[h, k] * exp(-0.5 * u * u)
            # Values below 1e-280 are rare. Use a stable log-sum in those cases.
            if total < 1.0e-280:
                peak = -1.0e300
                for k in range(8):
                    u = (val - mu[h, k]) * inv[h, k]
                    peak = max(peak, -0.5 * u * u)
                total = 0.0
                for k in range(8):
                    u = (val - mu[h, k]) * inv[h, k]
                    total += inv[h, k] * exp(-0.5 * u * u - peak)
                ll[j + 15] += peak
            ll[j + 15] += log(total)
    return np.argmax(ll) - 15


@njit(cache=True, fastmath=True)
def centres(ref, sd, z):
    m = ref.copy()
    inv = 1 / sd
    prob = np.empty(8)
    for _ in range(6):
        a = 120 * ref
        b = np.full(8, 120.0)
        for v in z:
            total = 0.0
            for k in range(8):
                u = (v - m[k]) * inv[k]
                p = inv[k] * exp(-0.5 * u * u)
                prob[k] = p
                total += p
            if total < 1.0e-280:
                peak = -1.0e300
                for k in range(8):
                    u = (v - m[k]) * inv[k]
                    peak = max(peak, -0.5 * u * u)
                total = 0.0
                for k in range(8):
                    u = (v - m[k]) * inv[k]
                    p = inv[k] * exp(-0.5 * u * u - peak)
                    prob[k] = p
                    total += p
            for k in range(8):
                p = prob[k] / total
                a[k] += p * v
                b[k] += p
        m = a / b
    return m


def observe(d, model, v):
    assert v.shape == (2, 24, 6384)
    amp = np.sqrt(np.maximum(v[:, :, ::2].astype(float), 0))
    z = signal(d, amp, 0)
    cf, c, _, sd = d.model
    row = d.rx.row
    use = d.ids.ravel()
    mu = np.empty((2, 8))
    for r in range(2):
        a = z[use[row[use] == r]]
        ref = d.mu[r]
        scale = a.std() / np.sqrt(ref.var() + np.mean(sd[r] ** 2))
        mu[r] = a.mean() + (ref - ref.mean()) * scale
    h = fit_shift(z, signal(d, amp, -15), signal(d, amp, 15), use[::5], row, mu, sd)
    raw = z if h == 0 else signal(d, amp, h)
    new = np.stack([centres(mu[r], sd[r], raw[model[r]]) for r in range(2)])
    d.model = cf, c, new, sd
    err = (raw[:, None] - new[row]) / sd[row]
    lik = -0.5 * err**2 - np.log(sd[row])
    return h, err, lik


# Cubic interpolation of each power-of-two interval of the check update
# function. A fixed number of mantissa bits gives high resolution near zero.
BITS = 8
DROP = 52 - BITS
START = 986 << BITS


def phi_table():
    x = (np.arange(START, 1028 << BITS, dtype=np.uint64) << DROP).view(np.float64)
    y = np.log1p(2 / np.expm1(x))
    slope = -1 / np.sinh(x)
    a = y[:-1]
    delta = np.diff(y)
    width = np.diff(x)
    b = slope[:-1] * width
    e = slope[1:] * width
    return np.stack([a, b, 3 * delta - 2 * b - e, -2 * delta + b + e], axis=1)


PHI = phi_table()


@njit(cache=True, inline="always")
def phi(x, lut):
    u = np.float64(max(1.0e-11, min(x, 28.0))).view(np.uint64)
    i = (u >> DROP) - START
    t = (u & ((1 << DROP) - 1)) * (1.0 / (1 << DROP))
    return lut[i, 0] + t * (lut[i, 1] + t * (lut[i, 2] + t * lut[i, 3]))


@njit(cache=True)
def checks(post, begin, edge, n, msg, lut):
    values = np.empty(64)
    for _ in range(n):
        for c in range(len(begin) - 1):
            start, stop = begin[c], begin[c + 1]
            total = 0.0
            parity = False
            for k in range(start, stop):
                i = edge[k]
                u = post[i] - msg[k]
                post[i] = u
                parity ^= u < 0
                p = phi(abs(u), lut)
                total += p
                values[k - start] = p
            for k in range(start, stop):
                i = edge[k]
                u = phi(total - values[k - start], lut)
                msg[k] = -u if parity ^ (post[i] < 0) else u
                post[i] += msg[k]
        if ecc._valid(post, begin, edge):
            return True
    return False


@njit(cache=True, fastmath=True)
def margins(ll, ids, order, out):
    vals = np.empty(8)
    for l in range(len(ids)):
        for i in range(len(ids[l])):
            ix = ids[l, i]
            peak = ll[ix, 0]
            for k in range(1, 8):
                peak = max(peak, ll[ix, k])
            for k in range(8):
                vals[k] = exp(ll[ix, k] - peak)
            a, b, c, d, e, f, g, h = vals
            tiny = 1.0e-18
            x = log((a + d + e + h + tiny) / (b + c + f + g + tiny))
            y = log((a + b + g + h + tiny) / (c + d + e + f + tiny))
            z = log((a + b + c + d + tiny) / (e + f + g + h + tiny))
            out[l, order[3 * i]] = max(-25.0, min(25.0, x))
            out[l, order[3 * i + 1]] = max(-25.0, min(25.0, y))
            out[l, order[3 * i + 2]] = max(-25.0, min(25.0, z))


@njit(cache=True, fastmath=True)
def normalize(ll):
    for i in range(len(ll)):
        peak = ll[i, 0]
        for k in range(1, 8):
            peak = max(peak, ll[i, k])
        z = 0.0
        for k in range(8):
            v = exp(ll[i, k] - peak)
            ll[i, k] = v
            z += v
        for k in range(8):
            ll[i, k] /= z


@njit(cache=True)
def transfer(ll, ix, order, t):
    for i in range(len(ix)):
        a, b, c = t[order[i * 3]], t[order[i * 3 + 1]], t[order[i * 3 + 2]]
        r = ix[i]
        ll[r, 1] -= a
        ll[r, 2] -= a + b
        ll[r, 3] -= b
        ll[r, 4] -= b + c
        ll[r, 5] -= a + b + c
        ll[r, 6] -= a + c
        ll[r, 7] -= c


def decode(d, j, err, raw, rounds, predict, old, *, hint=None, capture=None):
    k = (d.size + 8) * 8
    begin, edge = ecc._graph((d.size + 8) * 8, 6120)
    assert np.diff(begin).max() <= 64
    order = mix(3)
    addr = d.layer * 1000000 + j * 9
    out = list(old)
    ids = d.ids
    taken = {}
    hdr = np.unpackbits(
        np.frombuffer(
            b"".join(pack(">II", d.size, addr + i) for i in range(9)), dtype="u1"
        )
    ).reshape(9, 64)
    known = np.r_[0:32, 64:96]
    messages = np.zeros((9, len(edge)))
    ext = np.zeros((9, 6120))
    optical = np.empty_like(ext)
    ll = raw
    for it in range(rounds + 1):
        margins(ll, ids, order, optical)
        optical[:, known] = 32.0 * (1.0 - 2.0 * hdr)
        joint = ll.copy()
        for i in range(9):
            if out[i] is None:
                if hint is not None:
                    optical[i, 96:k] += hint[i]
                post = optical[i] + ext[i]
                if checks(
                    post, begin, edge, 3 if it < rounds else 26, messages[i], PHI
                ):
                    out[i] = packet(post, d.size, addr + i)
                if capture is not None:
                    capture[i] = post[96:k]
                if out[i] is None:
                    ext[i] = post - optical[i]
                    t = np.clip(0.9 * ext[i], -9.0, 9.0)
                    if hint is not None:
                        t[96:k] += hint[i]
                    t[known] = optical[i, known]
                    transfer(joint, ids[i], order, t)
                    continue
            if i not in taken:
                taken[i] = encoded(out[i], 3)[0].ravel()
            joint[ids[i]] = -1000
            joint[ids[i], taken[i]] = 0
        if None not in out or it == rounds:
            break
        normalize(joint)
        update = raw + predict(joint, err)
        ll = update if it == 0 else 0.65 * update + 0.35 * ll
    return out, it


def inspect_strip(d, model, predict, j, v, old, rounds):
    h, err, ll = observe(d, model, v)
    out, n = decode(d, j, err, ll, rounds, predict, old)
    return out, h, n
