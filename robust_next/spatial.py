"""Wider pupil inversion. Each filter learns from the same five pilot images."""

from scenes import WIDTHS, SCR, HERE, OUT, sys
from optical import np, scan, f, get_context, csv
from wavefit import retime
from band import translate
import smart
from numba import njit
from experiment import margins
from types import SimpleNamespace

sys.path.insert(0, str(HERE.parent / "parityboost_next"))
import adjust as adjust

smart.relocate = translate


@njit(cache=True)
def gather(a, taps, x, b):
    # Contiguous memory via padded time axes. Output only the six rows of each parity.
    for h in range(6):
        for j in range(1596):
            for i in range(len(taps)):
                v, dy, dx = taps[i, 0], taps[i, 1], taps[i, 2]
                shift = (2 - 4 * b) if dy % 2 else 0
                x[1596 * h + j, i] = a[
                    v, (2 * h + b + 6 - dy) % 24, 4 * j + 64 - shift - dx
                ]


def taps_for(span):
    y, m, n = span
    return np.array(
        [
            (v, i, k)
            for v in range(2)
            for i in range(-y, y + 1)
            for edge in [m if abs(i) <= 2 else n]
            for k in range(-edge, edge + 1, 2)
        ]
    )


def plane(sig):
    return np.pad(
        np.sqrt(np.maximum(sig.astype(float), 0)),
        ((0, 0), (0, 0), (64, 64)),
        mode="wrap",
    )


def fit(L, w, pilots, k, span=(8, 30, 22), reg=1.0e-5):
    scan.select(14)
    frame = scan.Weave(3)
    d = SimpleNamespace(layer=L, size=w + 4, rx=f.Receiver(frame))
    d.ids = np.stack(
        [
            np.arange(np.prod(frame.shape)).reshape(frame.shape)[s].ravel()
            for s in frame.slices
        ]
    )
    use = frame.keep.ravel()
    row = d.rx.row
    taps = taps_for(span)
    assert span[0] <= 11 and span[1] <= 60
    xn = 1596 * 6
    train = np.empty((xn * 3, len(taps)))
    scratch = train[:xn]
    padded = [plane(s) for s in pilots]
    target = k[:3].reshape(3, -1).astype(float) / 7 - 0.5
    z = np.empty((5, len(row)))
    coeff = []
    for b in range(2):
        for n in range(3):
            gather(padded[n], taps, train[n * xn : (n + 1) * xn], b)
        sel = row == b
        valid = np.tile(use[sel], 3)
        t = target[:, sel].ravel()[valid]
        x = train[valid]
        avg = x.mean(0)
        x -= avg
        c = f.ridge(x, t - t.mean(), reg)
        del x
        with np.errstate(all="ignore"):
            base = t.mean() - avg @ c
            coeff.append((base, c))
            z[:3, sel] = (train @ c + base).reshape(3, -1)
            for n in (3, 4):
                gather(padded[n], taps, scratch, b)
                z[n, sel] = scratch @ c + base
    del train
    # Copy the same nonlinear correction and pilot histogram procedure as framed.Receiver.
    a = np.vstack([f.adjacent(x, frame.shape)[use] for x in z[:3]])
    corr = f.ridge(a, (target - z[:3])[:, use].ravel(), 1.0e-3)

    def refine(x):
        return x + f.multiply(f.adjacent(x, frame.shape), corr)

    vals = np.concatenate([refine(x)[use] for x in z[3:]])
    bins = np.concatenate([(8 * row + y.ravel())[use] for y in k[3:]])
    freq = np.bincount(bins, minlength=16)
    mu = np.bincount(bins, weights=vals) / freq
    sd = (
        np.sqrt(np.bincount(bins, weights=(vals - mu[bins]) ** 2) / freq)
        .clip(0.002)
        .reshape(2, 8)
    )
    d.mu = mu.reshape(2, 8)
    d.model = coeff, corr, d.mu, sd

    def initial(sig):
        y = np.empty(len(row))
        padded = plane(sig)
        for b, (base, c) in enumerate(coeff):
            gather(padded, taps, scratch, b)
            with np.errstate(all="ignore"):
                y[row == b] = scratch @ c + base
        err = (refine(y)[:, None] - d.model[2][row]) / sd[row]
        return err, -0.5 * err**2 - np.log(sd[row])

    d.initial = initial
    return d


def data(L):
    with np.load(SCR / f"stress{L}.npz") as fp:
        s, k = fp["signals"], fp["pilots"]
    w = WIDTHS[L]
    q = (SCR / f"stress{L}.bin").read_bytes()
    return (
        [retime(v, 148) for v in s],
        k,
        [q[a : a + w + 4] for a in range(0, len(q), w + 4)],
    )


def score(likes, d, truth):
    lab = margins(likes)[d.ids].reshape(9, -1)
    key = np.stack([f.encoded(t, 3)[1] for t in truth])
    return 1 - np.logaddexp(0.0, lab * (2.0 * key - 1)).mean() / np.log(2)


def probe(job):
    L, span, reg = job
    s, k, t = data(L)
    d = fit(L, WIDTHS[L], s[:5], k, span, reg)
    scores = []
    shifts = []
    for j, v in enumerate(s[5:]):
        h = smart.infer(d, v)
        shifts.append(h)
        err, raw = d.initial(translate(v, h))
        scores.append(score(raw, d, t[j * 9 : j * 9 + 9]))
    print(job, np.round(scores, 5), np.mean(scores), shifts, flush=True)
    return dict(
        layer=L,
        rows=2 * span[0] + 1,
        inner=span[1],
        outer=span[2],
        reg=reg,
        mean=np.mean(scores),
        shifts=" ".join(map(str, shifts)),
    )


def save(rows, name):
    with (OUT / (name + ".csv")).open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    spans = [(5, 22, 16), (6, 30, 20), (8, 34, 24), (10, 40, 28)]
    jobs = [
        (L, span, r) for r in [1.0e-5, 1.0e-6, 1.0e-4] for L in (0, 2) for span in spans
    ]
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        save(pool.map(probe, jobs, chunksize=1), "taps")
