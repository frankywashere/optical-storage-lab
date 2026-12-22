"""Check numerical agreement of the optimized kernels and replay with a partially accepted prefix."""

from speed import load, rap, g, np, HERE
from numba import njit
import fast_strip as fast
from decoder import precision
import csv


@njit(cache=True)
def sample(x, lut):
    y = np.empty_like(x)
    for i in range(x.size):
        y[i] = fast.phi(x[i], lut)
    return y


def check_phi():
    x = np.r_[0.0, np.geomspace(1e-13, 80.0, 1000000)]
    ref = np.log1p(2 / np.expm1(x.clip(1.0e-11, 28)))
    diff = np.max(abs(sample(x, fast.PHI) - ref))
    assert diff < 1.0e-10
    print(
        "check function",
        len(x),
        "samples. Largest absolute difference",
        diff,
        flush=True,
    )
    return dict(stage="Check function", n=len(x), max_abs=diff)


def kernels():
    d, m, p, s = load("lean", 0, 6)
    err_max = lik_max = margins_max = 0.0
    n = 0
    for j, v in enumerate(s):
        hh = g.smart.infer(d, v)
        a, b, mu, sd = d.model
        sig = g.translate(v, hh)
        z = d.initial(sig)[0][:, 0] * sd[d.rx.row, 0] + mu[d.rx.row, 0]
        new = np.stack([g.centres(mu[r], sd[r], z[m[r]]) for r in range(2)])
        d.model = a, b, new, sd
        err, lik = d.initial(sig)
        h, e, ll = fast.observe(d, m, v)
        assert h == hh
        err_max = max(err_max, float(np.max(abs(e - err))))
        lik_max = max(lik_max, float(np.max(abs(ll - lik))))
        y = np.empty((9, 6120))
        fast.margins(lik, d.ids, np.arange(6120), y)
        margins_max = max(
            margins_max,
            float(np.max(abs(y - precision.margins(lik)[d.ids].reshape(y.shape)))),
        )
        n += err.size
    assert max(err_max, lik_max, margins_max) < 1.0e-8
    # Retain alternating packets from an earlier read. Detect any loss or changes.
    ref = rap.inspect_strip(d, m, p, 0, s[0], [None] * 9, 32)[0]
    assert None not in ref
    old = [u if i % 2 else None for i, u in enumerate(ref)]
    out, h, nr = fast.inspect_strip(d, m, p, 0, s[0], old, 32)
    assert out == ref
    print(
        "Recovered all nine packets while retaining four accepted earlier.", flush=True
    )
    yield dict(stage="Standardized readings", n=n, max_abs=err_max)
    yield dict(stage="Log likelihoods", n=n, max_abs=lik_max)
    yield dict(stage="Bit margins", n=len(s) * 9 * 6120, max_abs=margins_max)


if __name__ == "__main__":
    rows = [check_phi(), *kernels()]
    with (HERE / "numerics.csv").open("w") as fp:
        wr = csv.DictWriter(fp, fieldnames=rows[0])
        wr.writeheader()
        wr.writerows(rows)
