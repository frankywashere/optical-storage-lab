"""Use known pilots to learn how neighboring shades affect error and noise."""

from decoder import np, decode, check, model, HERE, CACHE, csv, sys
from prep import INPUT, train, retime, widths
from numba import njit


def offsets(frame, radius):
    y, x = np.indices(frame.shape)
    ok = frame.keep.ravel()
    ny, nx = frame.shape
    nb = []
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            if (dx == dy == 0) or (dx - 0.5 * (dy % 2)) ** 2 + dy**2 > radius**2:
                continue
            ix = x + dx - (1 - y % 2) * (dy % 2)
            iy = y + dy
            k = np.clip(iy * nx + ix, 0, len(ok) - 1).ravel()
            nb.append(np.where(ok[k] & ((iy >= 0) & (iy < ny)).ravel(), k, -1))
    return np.stack(nb, axis=1)


def build(layer, radius):
    with np.load(INPUT / f"stress{layer}.npz") as src:
        sig, k = src["signals"][:5], src["pilots"]
    dec, _ = train(sig, k, layer, 148, widths[layer])
    params = fit(dec, [retime(ss, 148) for ss in sig], k, radius)
    np.savez(CACHE / f"fit{layer}_{radius}.npz", **params)


def fit(dec, pilots, k, radius=3.1):
    """Learn from retimed five optical pilots and their known symbols."""
    nb = offsets(dec.rx.frame, radius)
    valid = dec.rx.frame.keep.ravel()
    vals = []
    for ss, x in zip(pilots[3:5], k[3:5]):
        e = dec.initial(ss)[0]
        err = e[np.arange(len(e)), x.ravel()]
        z = x.ravel().astype(float) - 3.5
        vals.append(
            np.vstack(
                [
                    np.column_stack(
                        [err, z / 2.3, (z * z - 5.25) / 4.58, err * z / 2.3]
                    ),
                    np.zeros((1, 4)),
                ]
            )
        )
    coeff = []
    for r in range(2):
        rows = valid & (dec.rx.row == r)
        x = np.concatenate([v[nb[rows]] for v in vals])
        target = np.vstack([v[:-1][rows] for v in vals])
        a = np.column_stack(
            [
                x.reshape(len(target), -1),
                target[:, 1:2] * x[:, :, 0],
                target[:, 1:2] * x[:, :, 1],
            ]
        )
        with np.errstate(all="ignore"):
            h = a.T @ a / len(a)
            b = a.T @ target[:, 0] / len(a)
            c = np.linalg.solve(h + 0.055 * np.eye(len(b)), b)
            sq = (target[:, 0] - a @ c) ** 2
            z = x[:, :, 1]
            var = np.linalg.solve(
                z.T @ z / len(z) + 0.25 * np.eye(z.shape[1]),
                z.T @ (sq - sq.mean()) / len(z),
            )
        n = nb.shape[1]
        weights = np.column_stack(
            [c[: n * 4].reshape(n, 4), c[4 * n : 5 * n], c[5 * n :], var]
        )
        assert np.isfinite(weights).all()
        coeff.append((weights, sq.mean()))
    return dict(
        nb=nb,
        rows=dec.rx.row,
        weights=np.stack([x[0] for x in coeff]),
        base=np.array([x[1] for x in coeff]),
    )


@njit(cache=True)
def adj(prob, err, nb, rows, weights, base, strength, varweight):
    n = len(prob)
    q = np.zeros((n, 5))
    update = np.zeros_like(err)
    for i in range(n):
        for k in range(8):
            z = k - 3.5
            q[i, 0] += prob[i, k] * err[i, k]
            q[i, 1] += prob[i, k] * z / 2.3
            q[i, 2] += prob[i, k] * (z * z - 5.25) / 4.58
            q[i, 3] += prob[i, k] * err[i, k] * z / 2.3
            q[i, 4] += prob[i, k] * err[i, k] ** 2
        q[i, 4] -= q[i, 0] ** 2
    for i in range(n):
        r = rows[i]
        mean = 0.0
        delta = 0.0
        var = base[r]
        for l in range(nb.shape[1]):
            j = nb[i, l]
            if j == -1:
                continue
            for v in range(4):
                mean += weights[r, l, v] * q[j, v]
            delta += weights[r, l, 4] * q[j, 0] + weights[r, l, 5] * q[j, 1]
            var += (
                weights[r, l, 0] ** 2 * q[j, 4] + varweight * weights[r, l, 6] * q[j, 1]
            )
        var = max(0.25, min(1.25, var))
        for k in range(8):
            z = (k - 3.5) / 2.3
            update[i, k] = 0.5 * (
                err[i, k] ** 2 - (err[i, k] - mean - strength * delta * z) ** 2 / var
            )
    return update


def correction(dec, pilots, k, radius=3.1):
    params = fit(dec, pilots, k, radius)

    def predictor(prob, err):
        return adj(
            prob,
            err,
            params["nb"],
            params["rows"],
            params["weights"],
            params["base"],
            1,
            1,
        )

    return predictor


def run(name):
    radius, amplitude, variance = {
        "full": (3.1, 1, 1),
        "flat": (3.1, 0.0, 0.0),
        "large": (4.2, 1, 1),
        "mix": (4.2, 0.5, 0.5),
        "mild": (3.1, 1, 1),
        "trial": (4.2, 1, 1),
        "small": (3.1, 1, 1),
    }[name]
    rows = []
    with (HERE / f"{name}.csv").open("w") as fp:
        for L in range(4):
            path = CACHE / f"fit{L}_{radius}.npz"
            if not path.exists():
                build(L, radius)
            d = model(L)
            with np.load(path) as src:
                params = [src[k] for k in ("nb", "rows", "weights", "base")]

            def project(prob, err):
                return adj(prob, err, *params, amplitude, variance)

            for j in range(4):
                with np.load(CACHE / f"obs{L}_{j}.npz") as src:
                    err, raw, shift = src["err"], src["raw"], int(src["shift"])
                out, peaks = decode(
                    d,
                    j,
                    err,
                    raw,
                    rounds=32 if name in ("mild", "trial") else 24,
                    checks=3,
                    predictor=project,
                    weight=0.65 if name in ("mild", "trial") else 0.90,
                    scale=0.84 if name == "small" else 1.0,
                )
                check(L, j, out)
                row = dict(
                    method=name,
                    layer=L,
                    strip=j,
                    shift=shift,
                    correct=peaks[-1],
                    wrong=0,
                    miss="".join(str(i) for i, p in enumerate(out) if p is None) or "-",
                    history=" ".join(map(str, peaks)),
                )
                if not rows:
                    w = csv.DictWriter(fp, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                fp.flush()
                rows.append(row)
                print(L, j, peaks[-1], flush=True)
    print(name, sum(r["correct"] for r in rows))


if __name__ == "__main__":
    run(sys.argv[1])
