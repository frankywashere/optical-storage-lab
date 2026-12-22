"""Estimate relative timing by enforcing the known passband on paired scans."""

from optical import np, scan, f, margins, CACHE, OUT, get_context, screen, sys, csv
from functools import lru_cache
from scipy import fft, ndimage


@lru_cache(16)
def projection(m, rows=12):
    x = np.arange(rows) * 160
    y = np.r_[x - 25, x + 25]
    w = np.exp((2j * np.pi / (160 * rows)) * np.outer(y, np.arange(-m, m + 1)))
    # Accelerate can set invalid FPE flags on finite products.
    with np.errstate(all="ignore"):
        proj = np.eye(len(y)) - (w @ np.linalg.pinv(w)).real
        assert np.allclose(proj @ proj, proj) and np.allclose(proj @ w, 0)
    return proj


def retime(sig, pitch, win=384, reg=0.012):
    # Reunite the two views in the same time coordinate system.
    rows = sig.shape[1]
    dim = 2 * rows
    a = np.sqrt(np.maximum(sig.reshape(dim, -1).astype(float), 0))
    if not np.isfinite(a).all() or np.ptp(a) < 1e-10:
        raise ValueError("No usable optical signal")
    a[1::2] = np.roll(a[1::2], 2, axis=1)
    n = a.shape[1]
    centres = np.arange(0, n, win // 3)
    seg = np.lib.stride_tricks.sliding_window_view(
        np.pad(a, ((0, 0), (win // 2, win // 2)), mode="wrap"), win, axis=1
    )[:, centres].transpose(1, 0, 2)
    spec = fft.rfft((seg - seg.mean(2, keepdims=True)) * np.hanning(win), axis=2)
    freq = fft.rfftfreq(win)
    fx = freq * 4 / pitch
    # Project out all radial modes the pupil could actually have transmitted.
    limit = rows * 160 * np.sqrt(np.maximum(0, (1.7 / 405) ** 2 - fx**2))
    mode = np.floor(limit).astype(int)
    A = np.zeros((len(centres), dim, dim))
    b = np.zeros((len(centres), dim))
    for m in range(mode.max() + 1):
        use = (mode == m) & (freq > 0.018) & (fx < 1.7 / 405)
        if not np.any(use):
            continue
        v = spec[:, :, use]
        proj = projection(m, rows)
        deriv = v * (2j * np.pi * freq[use])
        A += np.einsum("xik,xjk->xij", deriv.conj(), deriv).real * proj
        b += np.einsum("xik,xjk,ij->xi", deriv.conj(), v, proj, optimize=True).real
    A += reg * np.eye(dim) * np.trace(A, axis1=1, axis2=2)[:, None, None] / dim
    d = -np.linalg.solve(A, b[..., None])[..., 0].clip(-0.5, 0.5)
    d -= d.mean(1, keepdims=True)
    z = np.stack(
        [
            ndimage.map_coordinates(
                y,
                [np.arange(n) + np.interp(np.arange(n), centres, col)],
                order=3,
                mode="grid-wrap",
            )
            for y, col in zip(a, d.T)
        ]
    )
    z[1::2] = np.roll(z[1::2], -2, axis=1)
    return (z * z).reshape(sig.shape).astype("f4")


def load(tag, L):
    with np.load(CACHE / f"{tag}_{L}.npz") as fp:
        s, k = fp["signals"], fp["pilots"]
    truth = (CACHE / f"{tag}_{L}.bin").read_bytes()
    return s, k, truth


def estimate(s, k, p, w, t, mode, feature=scan.combined):
    scan.select(14)
    f.features = feature
    if mode:
        s = [retime(a, p, mode) for a in s]
    dec = scan.Joint(s[:5], k, w + 4)
    gmi = []
    for j, sig in enumerate(s[5:]):
        e, r = dec.initial(sig)
        lab = margins(r)[dec.ids].reshape(9, -1)
        key = np.stack(
            [
                f.encoded(t[i * (w + 4) : (i + 1) * (w + 4)], 3)[1]
                for i in range(j * 9, j * 9 + 9)
            ]
        )
        gmi.append(1 - np.logaddexp(0.0, lab * (2.0 * key - 1)).mean() / np.log(2))
    return np.mean(gmi)


def check(job):
    tag, (L, p, scale, slow, seed, n, w) = job
    s, k, t = load(tag, L)
    scores = {str(mode): estimate(s, k, p, w, t, mode) for mode in (0, 384, 768)}
    print(tag, L, *[round(x, 5) for x in scores.values()], flush=True)
    return dict(tag=tag, layer=L, **scores)


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        rows = pool.map(check, list(screen()), chunksize=1)
    with (OUT / "timing.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
