"""Retune the estimated echo delay on each individual data strip."""

from leakage import (
    HERE,
    Joint,
    data,
    mix,
    suppress,
    convolve,
    np,
    get_context,
    csv,
    time,
)


def follow(y, pilots):
    # No target values, imposed echo parameters, or clean signals enter this function.
    fit, params = suppress(y, pilots)
    outputs = []
    for i in (0, 1):
        reader = Joint(fit[i, :5], pilots[i], 600)
        gain, delay, sigma = params[i]
        mean = fit[1 - i, :5].mean()
        decoded = []
        moves = []
        for strip in range(5, y.shape[1]):
            # Trial local correction using the other layer's pilot-cleaned estimate.
            other = fit[1 - i, strip] - mean
            valid = reader.rx.frame.keep.ravel()
            trial = []
            for change in [0, -1, 1, -2, 2, -3, 3, -4, 4]:
                sig = y[i, strip] - gain * convolve(other, delay + change, sigma)
                _, ll = reader.initial(sig)
                v = ll[valid]
                mx = v.max(axis=1)
                quality = np.mean(mx + np.log(np.exp(v - mx[:, None]).sum(axis=1)))
                trial.append((quality, change, sig))
            score, step, signal = max(trial, key=lambda x: x[0])
            decoded.extend(reader.read(signal)[2])
            moves.append(step)
        outputs.append((decoded, moves))
    return outputs


def check(base):
    cap = [data(base + i, 5) for i in range(2)]
    clean = np.stack([z[0] for z in cap])
    reference = [z[1] for z in cap]
    rows = []
    for walk in (0, 1, 2, 4):
        y = mix(clean, 0.10, 5, 0, walk)
        results = follow(y, reference)
        for i, (observed, steps) in enumerate(results):
            expected = cap[i][2]
            n = sum(u == v for u, v in zip(observed, expected, strict=True))
            wrong = sum(
                u is not None and u != v
                for u, v in zip(observed, expected, strict=True)
            )
            actual = [int(round(walk * np.cos(2 * np.pi * j / 7))) for j in range(5)]
            rows.append(
                dict(
                    layer=base + i,
                    seed=cap[i][3],
                    gain=0.10,
                    walk=walk,
                    packets=len(expected),
                    follow=n,
                    wrong=wrong,
                    actual=" ".join(map(str, actual)),
                    estimated=" ".join(map(str, steps)),
                )
            )
            print(base + i, walk, n, "estimated", steps, "true", actual, flush=True)
    return rows


if __name__ == "__main__":
    start = time.monotonic()
    with get_context("spawn").Pool(2) as pool, (HERE / "follow.csv").open("w") as file:
        for i, rows in enumerate(pool.imap(check, [0, 2])):
            if i == 0:
                w = csv.DictWriter(file, fieldnames=list(rows[0]))
                w.writeheader()
            w.writerows(rows)
    print(time.monotonic() - start)
