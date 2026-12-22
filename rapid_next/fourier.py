"""Apply the same trained detector as circular convolutions with two output parities."""

from core import np, P, W, g, OUT
from spatial import f, taps_for
from scipy.fft import rfft2, irfft2
from time import perf_counter


def convert(d):
    taps = taps_for((10, 40, 28))
    row = d.rx.row
    coeff, corr, _, sd = d.model
    kernels = np.zeros((2, 2, 24, 3192))
    # Only even sample indices enter the original 4x grid. Sum on the 2x grid.
    v, dy, dx = taps.T
    assert (dx % 2 == 0).all()
    for b, (bias, c) in enumerate(coeff):
        shift = (dy % 2) * (2 - 4 * b)
        kernels[b, v, dy, (dx + shift) // 2] = c
    h = rfft2(kernels)

    def initial(sig):
        y = np.empty(len(row))
        a = np.sqrt(np.maximum(sig[:, :, ::2].astype(float), 0))
        filtered = irfft2((rfft2(a) * h).sum(1))
        for b, (bias, _) in enumerate(coeff):
            y[row == b] = filtered[b, 6 + b : 18 : 2, ::2].ravel() + bias
        est = y + f.multiply(f.adjacent(y, d.rx.frame.shape), corr)
        err = (est[:, None] - d.model[2][row]) / sd[row]
        return err, -0.5 * err**2 - np.log(sd[row])

    d.initial = initial


if __name__ == "__main__":
    import csv

    results = []
    for L in range(4):
        with np.load(OUT / "verify" / f"passes{L}.npz") as a:
            s = [g.retime(a[f"r{i}_8"], P) for i in range(10)]
            d = g.fit(L, W[L], s[:5], a["known"], (10, 40, 28), 1e-4)
        old = d.initial
        convert(d)

        def run(op):
            op(s[0])
            t = perf_counter()
            data = np.array([op(v)[0] for v in s[5:]])
            return data, perf_counter() - t

        a, ta = run(old)
        b, tb = run(d.initial)
        delta = np.max(abs(a - b))
        assert delta < 1e-7
        results.append(
            dict(
                layer=L,
                checks=a.size,
                max_error=delta,
                old_s=ta,
                new_s=tb,
                filter_speedup=ta / tb,
            )
        )
        print(results[-1], flush=True)
    with (OUT / "fourier.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
