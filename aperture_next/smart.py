"""Learn from known strips. Estimate power and displacement from the observation."""

from wavelength_trials import precision
from optical import f, scan, np, BASE, Both
from wavefit import retime, load
from wavecompare import wide
from recenter import relocate
from scipy.special import logsumexp
from numba import njit


@njit(cache=True)
def apply(a, c, b):
    n = a.shape[-1]
    out = np.zeros((12, n // 4))
    for y in range(12):
        row = y % 2
        for j in range(n // 4):
            z = b[row]
            idx = 0
            for v in range(2):
                for i in range(-5, 6):
                    end = 22 if abs(i) <= 2 else 16
                    shift = (2 - 4 * row) if i % 2 else 0
                    for k in range(-end, end + 1, 2):
                        z += c[row, idx] * a[v, (y - i) % 12, (4 * j - shift - k) % n]
                        idx += 1
            out[y, j] = z
    return out.ravel()


def train(L, p, w, s, k):
    scan.select(14)
    f.features = wide
    pilots = [retime(x, p) for x in s[:5]]
    d = Both(pilots, k, w + 4)
    d.layer = L
    coeff, c, d.mu, sd = d.model
    weights = np.stack([a[1] for a in coeff])
    bias = np.array([a[2] - np.sum(a[0] * a[1]) for a in coeff])
    saved = d.initial(pilots[0])[0]

    def initial(sig):
        mu = d.model[2]
        z = apply(np.sqrt(np.maximum(sig.astype(float), 0)), weights, bias)
        est = z + f.multiply(f.adjacent(z, d.rx.frame.shape), c)
        err = (est[:, None] - mu[d.rx.row]) / sd[d.rx.row]
        return err, -0.5 * err**2 - np.log(sd[d.rx.row])

    d.initial = initial
    assert np.allclose(saved, d.initial(pilots[0])[0], atol=1e-7)
    precision.setup(d, pilots, k)
    return d


def infer(d, s, *, matched=True):
    a, b, m, sd = d.model
    d.model = a, b, d.mu, sd
    row = d.rx.row
    use = d.ids.ravel()
    subset = use[::5]

    def raw(sig):
        # The historical replay used the original zero point even after
        # fitting new means. Use the active reference for new estimates.
        origin = d.model[2] if matched else d.mu
        return d.initial(sig)[0][:, 0] * sd[row, 0] + origin[row, 0]

    z = raw(s)
    means = []
    for r in range(2):
        v = z[use[row[use] == r]]
        ref = d.mu[r]
        scale = v.std() / np.sqrt(ref.var() + np.mean(sd[r] ** 2))
        means.append(v.mean() + (ref - ref.mean()) * scale)
    mu = np.array(means)
    d.model = a, b, mu, sd
    l, r = (raw(relocate(s, q))[subset] for q in (-15, 15))
    val = z[subset]
    mean, dev = mu[row[subset]], sd[row[subset]]
    score = []
    for x in range(-15, 16):
        t = x / 15
        expected = val + 0.5 * t * ((r - l) + t * (r + l - 2 * val))
        score.append(
            logsumexp(
                -0.5 * ((expected[:, None] - mean) / dev) ** 2 - np.log(dev), axis=1
            ).mean()
        )
    return int(np.argmax(score)) - 15


def read(d, j, p, obs, *, matched=True):
    s = retime(obs, p)
    shift = infer(d, s, matched=matched)
    b, loops = precision.restore(d, j, s, shift, [None] * 9, 16)
    left = b.count(None)
    if left:
        a, u, _, sd = d.model
        d.model = a, u, d.mu, sd
        b, t = precision.restore(d, j, s, shift, b, 16)
        loops += t
    return b, left, shift, loops


def bench(job):
    import time

    tag, L, p = job
    w = BASE[L]
    s, k, t = load(tag, L)
    begin = time.monotonic()
    d = train(L, p, w, s, k)
    dur = time.monotonic() - begin
    out = []
    for j, sig in enumerate(s[5:]):
        b, left, shift, it = read(d, j, p, sig)
        out.extend(b)
    original = [t[i : i + w + 4] for i in range(0, len(t), w + 4)]
    assert all(a is None or a == b for a, b in zip(out, original, strict=True))
    print(
        tag,
        L,
        len(out) - out.count(None),
        round(dur, 2),
        round(time.monotonic() - begin - dur, 2),
        flush=True,
    )


if __name__ == "__main__":
    for job in [
        ("grid145_1_1p25", 0, 145),
        ("grid145_1_1p25", 2, 145),
        ("grid140_4_1", 0, 140),
        ("tighter", 0, 145),
    ]:
        bench(job)
