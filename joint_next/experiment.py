"""Blind decoder and side-by-side scoring on a frozen calibrated channel."""

import sys, time, csv
from multiprocessing import get_context
from capture import np, f, Weave, cases, name, HERE, fmt
from levels import mix
import balance_ldpc as ecc

lab = f.labels(3)[1]


def posterior(ll):
    return np.exp(ll - ll.max(axis=1, keepdims=True))


def margins(ll):
    e = posterior(ll)
    odds = np.log(
        (1e-18 + np.einsum("ij,jk->ik", e, ~lab))
        / (1e-18 + np.einsum("ij,jk->ik", e, lab))
    )
    return odds.clip(-25, 25)


def offsets(frame):
    """Six nearest neighbours on staggered rows plus sites two hops away."""
    rows, cols = frame.shape
    y, x = np.indices(frame.shape)
    nb = []
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dy == 0 and dx == 0:
                continue
            if abs(dx - 0.5 * (dy % 2)) + abs(dy) > 2.7:
                continue
            iy, ix = y + dy, x + dx - (1 - y % 2) * (dy % 2)
            flat = np.clip(iy, 0, rows - 1) * cols + np.clip(ix, 0, cols - 1)
            ok = (
                frame.keep.ravel()[flat]
                & (iy >= 0)
                & (iy < rows)
                & (ix >= 0)
                & (ix < cols)
            )
            nb.append(np.where(ok, flat, -1).ravel())
    return np.stack(nb, axis=1)


def feedback(old, size):
    total = np.empty_like(old)
    total[mix(3)] = old
    ecc._iterate(total, *ecc._graph((size + 8) * 8, len(old)), 6)
    return (total[mix(3)] - old).clip(-6, 6).reshape(-1, 3)


class Joint:
    def __init__(self, signals, pilots, size):
        frame = Weave(3)
        self.size = size
        self.rx = f.Receiver(frame)
        self.model = self.rx.fit(list(zip(signals[:5], pilots)))
        self.ids = np.stack(
            [
                np.arange(np.prod(frame.shape)).reshape(frame.shape)[s].ravel()
                for s in frame.slices
            ]
        )
        self.nb = offsets(frame)
        self.gain = np.zeros_like(self.nb, dtype=float)
        self.adjust = np.zeros_like(self.gain)
        # Last two pilots calibrate the histograms and local cross-covariance.
        errors = []
        for sig, x in zip(signals[3:5], pilots[3:]):
            e, _ = self.initial(sig)
            errors.append(np.r_[e[np.arange(len(e)), x.ravel()], 0.0])
        for p in [0, 1]:
            q = (self.rx.row == p) & frame.keep.ravel()
            X = np.vstack([v[self.nb[q]] for v in errors])
            y = np.hstack([v[:-1][q] for v in errors])
            A = np.einsum("ij,ik->jk", X, X) / len(y)
            b = np.einsum("ij,i->j", X, y) / len(y)
            c = np.linalg.solve(A + np.eye(len(A)) * 0.03, b)
            assert np.isfinite(c).all()
            self.gain[q] = c
            self.adjust[q] = b * c
        self.predictability = float(
            np.sum(self.adjust, axis=1)[frame.keep.ravel()].mean()
        )

    def initial(self, sig):
        a, c, mu, sd = self.model
        z = self.rx.refine(f.features(sig, self.rx, "wide"), a, c)
        err = (z[:, None] - mu[self.rx.row]) / sd[self.rx.row]
        return err, -0.5 * err**2 - np.log(sd[self.rx.row])

    def retry(self, err, initial, llr, ll, packets):
        # Incorporate only *other* bits' code messages into neighbours.
        joint = ll.copy()
        for i, (idx, b) in enumerate(zip(self.ids, packets)):
            if b is None:
                joint[idx] -= 0.8 * np.einsum(
                    "ij,kj->ik", feedback(llr[i], self.size), lab
                )
            else:
                joint[idx] = -1000.0
                joint[idx, f.encoded(b, 3)[0].ravel()] = 0.0
        prob = posterior(joint)
        prob /= prob.sum(axis=1, keepdims=True)
        v = np.einsum("ij,ij->i", err, prob)
        w = np.einsum("ij,ij->i", err**2, prob) - v**2
        pred = np.sum(self.gain * np.r_[v, 0][self.nb], axis=1)
        var = (1 - np.sum(self.adjust * np.r_[1 - w, 0][self.nb], axis=1)).clip(
            0.30, 1.25
        )
        return initial + 0.5 * (err**2 - (err - pred[:, None]) ** 2 / var[:, None])

    def read(self, sig):
        err, initial = self.initial(sig)
        ll = initial
        soft = margins(ll)[self.ids].reshape(9, -1)
        old = [f.decode(g, 3, self.size) for g in soft]
        packets = list(old)
        stages = [sum(x is not None for x in old)]
        curr = soft
        for r in range(3):
            if not all(v is not None for v in packets):
                revised = self.retry(err, initial, curr, ll, packets)
                ll = revised if r == 0 else 0.7 * revised + 0.3 * ll
                curr = margins(ll)[self.ids].reshape(9, -1)
                for i, v in enumerate(packets):
                    if v is None:
                        packets[i] = f.decode(curr[i], 3, self.size)
            stages.append(sum(x is not None for x in packets))
        return soft, old, packets, stages


def run(job):
    mid, profile, pitch, size, seed, n = job
    with np.load(name(job).with_suffix(".npz")) as obs:
        signals, pilots, clips = obs["signals"], obs["pilots"], int(obs["clips"])
    decoder = Joint(signals, pilots, size)
    # No labels or simulation parameters other than known packet size enter read().
    answers = [decoder.read(sig) for sig in signals[5:]]
    assert np.allclose(
        answers[0][0],
        decoder.rx.margins(signals[5], decoder.model),
        rtol=1e-12,
        atol=1e-12,
    )
    key = name(job).with_suffix(".bin").read_bytes()
    assert len(key) == 9 * n * size
    original = final = wrong0 = wrong1 = raw = 0
    stages = np.zeros(4, dtype=int)
    lost_rows = []
    for t, (soft, old, new, success) in enumerate(answers):
        stages += success
        lost_rows.append(9 - success[-1])
        for i in range(9):
            j = (9 * t + i) * size
            expected = key[j : j + size]
            original += int(old[i] == expected)
            final += int(new[i] == expected)
            wrong0 += int(old[i] is not None and old[i] != expected)
            wrong1 += int(new[i] is not None and new[i] != expected)
            raw += int(np.count_nonzero(f.encoded(expected, 3)[1] != (soft[i] < 0)))
    assert stages[0] == original + wrong0 and stages[-1] == final + wrong1
    plan = fmt(mid, profile, pitch, size, False)
    gb = Weave(3).gb(plan, 2)
    return dict(
        mid=mid,
        profile=profile,
        pitch=pitch,
        user=size - 4,
        seed=seed,
        clips=clips,
        gb=gb,
        packets=9 * n,
        first_ber=raw / (9 * n * 6120),
        baseline=original,
        wrong0=wrong0,
        after1=stages[1],
        after2=stages[2],
        joint=final,
        wrong1=wrong1,
        rescued=final - original,
        pilot_variance_fraction=decoder.predictability,
        failed_per_strip=" ".join(map(str, lost_rows)),
    )


if __name__ == "__main__":
    stage = sys.argv[1]
    jobs = list(cases(stage))
    start = time.monotonic()
    with (
        get_context("spawn").Pool(2) as pool,
        (HERE / (stage + ".csv")).open("w") as out,
    ):
        for i, j in enumerate(pool.imap(run, jobs)):
            if not i:
                writer = csv.DictWriter(out, fieldnames=j)
                writer.writeheader()
            writer.writerow(j)
            out.flush()
            print(
                j["mid"],
                j["pitch"],
                j["baseline"],
                j["after1"],
                j["after2"],
                j["joint"],
                round(j["pilot_variance_fraction"], 3),
                round(time.monotonic() - start, 1),
                flush=True,
            )
