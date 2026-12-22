"""Estimate row-dependent errors by correlating uncertain residuals with nearby symbols."""

from area_rx import np, g, P, W, SEEDS, HERE, OUT, write_csv, fit, inspect_strip, sys
from numba import njit


@njit(cache=True)
def remove(prob, err, keep, adj, amount):
    n = err.shape[0]
    vals = np.zeros(n)
    rem = np.zeros(n)
    for i in range(n):
        if not keep[i]:
            continue
        for k in range(8):
            vals[i] += prob[i, k] * (k - 3.5) / 2.3
            rem[i] += prob[i, k] * err[i, k]
    for r in range(12):
        start = r * 1596
        a = np.zeros((1596, 7))
        for x in range(1, 1595):
            i = start + x
            if not keep[i]:
                continue
            a[x, 0] = 1
            a[x, 1] = vals[i + 1] - vals[i - 1]
            a[x, 2] = vals[i + 1] + vals[i - 1]
            if r > 0:
                a[x, 3] = vals[i - 1596]
                a[x, 4] = vals[i - 1596 + 2 * (r % 2) - 1]
            if r < 11:
                a[x, 5] = vals[i + 1596]
                a[x, 6] = vals[i + 1596 + 2 * (r % 2) - 1]
        c = np.linalg.solve(a.T @ a + 150 * np.eye(7), a.T @ rem[start : start + 1596])
        for x in range(1596):
            i = start + x
            if not keep[i]:
                continue
            delta = 0.0
            for j in range(7):
                delta += c[j] * a[x, j]
            delta = max(-0.6, min(0.6, amount * delta))
            for k in range(8):
                adj[i, k] += delta * err[i, k]
    return adj


def refine(params, amount=1.0):
    d, model, predict = params
    keep = d.rx.frame.keep.ravel()

    def updated(prob, err):
        return remove(prob, err, keep, predict(prob, err), amount)

    return d, model, updated


def sample(L, N, amount, n=20):
    folder = HERE / "scratch" / f"test{N}"

    def view(j):
        return np.load(folder / f"v{L}_{j}_16.npy")

    pilots = [view(i) for i in range(-5, 0)]
    args = refine(fit(L, pilots, np.load(folder / f"label{L}.npy")), amount)
    true, tx = g.make(SEEDS["test"] + g.IDS[L], W[L])
    records = []
    for j in range(n):
        if j % 2 == 0:
            v = g.retime(view(j // 2), P)
        sig = v if j % 2 == 0 else np.roll(v, 12, axis=1)
        b, h, it = inspect_strip(*args, j, sig, [None] * 9, 18)
        for i, u in enumerate(b):
            assert (
                u is None
                or u == (L * 1000000 + 9 * j + i).to_bytes(4, "big") + tx[0][9 * j + i]
            )
        records.append(
            dict(
                layer=L,
                flashes=N,
                amount=amount,
                j=j,
                correct=9 - b.count(None),
                iterations=it,
            )
        )
        if j % 4 == 3:
            print(L, N, j + 1, sum(x["correct"] for x in records), flush=True)
    write_csv(OUT / f"row-{N}-{L}.csv", records)


if __name__ == "__main__":
    for L in map(int, sys.argv[3:]):
        sample(L, int(sys.argv[1]), float(sys.argv[2]))
