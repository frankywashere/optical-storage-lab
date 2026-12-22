"""Estimate lateral motion using only two recorded observations and the pilot model."""

import paired
from scan import np, Joint, sys, run, Case
from functools import lru_cache
from medium import multiply
from scipy.special import logsumexp


@lru_cache(None)
def operator(step, rows=12, off=25):
    # The simulated 12-row strip has periodic radial boundaries. Local polynomial
    # interpolation of the six closest samples of field amplitude around each row.
    pos = np.arange(rows) * 160
    pos = np.r_[pos - off, pos + off].astype(float)
    period = rows * 160
    kernel = np.zeros((len(pos), len(pos)))
    for i, target in enumerate(pos):
        x = (pos - target + period / 2) % period - period / 2
        idx = np.argsort(abs(x))[:6]
        for j in idx:
            others = idx[idx != j]
            kernel[i, j] = np.prod((-step - x[others]) / (x[j] - x[others]))
    assert np.allclose(kernel.sum(axis=1), 1)
    return kernel


def relocate(sig, step):
    if step == 0:
        return sig
    a = np.sqrt(np.maximum(sig.astype(float), 0)).reshape(24, -1)
    # Reverse the standard odd-row half-site shift before radial interpolation.
    a[1::2] = np.roll(a[1::2], 2, axis=1)
    a = multiply(operator(step), a)
    a[1::2] = np.roll(a[1::2], -2, axis=1)
    return (a * a).reshape(sig.shape)


class Center(Joint):
    estimates = []

    def read(self, sig):
        # Interpolate the refined readout across hypothetical offsets, then choose
        # the shift whose values best fit the measured pilot distributions.
        # No offset label, packet contents or ground-truth model ID enter this code.
        _, _, _, sd = self.model
        use = self.ids.ravel()[::5]
        sd = sd[self.rx.row[use]]
        left, zero, right = (
            self.initial(relocate(sig, d))[0][use] for d in (-15, 0, 15)
        )
        scores = []
        for d in range(-15, 16):
            t = d / 15
            z = zero + 0.5 * t * ((right - left) + t * (right + left - 2 * zero))
            scores.append(logsumexp(-0.5 * z * z - np.log(sd), axis=1).mean())
        step = int(np.argmax(scores)) - 15
        self.estimates.append(step)
        return super().read(relocate(sig, step))


def trial(job):
    paired.scan.Joint = Center
    Center.estimates.clear()
    out = paired.experiment(job)
    return dict(**out, estimated=" ".join(map(str, Center.estimates)))


def cases(name):
    if name == "recenter":
        yield from paired.jobs("drift")
    elif name == "unseen":
        for m in [140, 141, 152, 255]:
            for d in (-8, 13):
                yield (
                    Case(
                        m,
                        155,
                        616,
                        2650000 + m,
                        4,
                        25,
                        64,
                        marker=14,
                        rule="soft" if m < 152 else "0.70",
                    ),
                    25,
                    d,
                )
    else:
        raise ValueError(name)


if __name__ == "__main__":
    run(sys.argv[1], cases(sys.argv[1]), int(sys.argv[2]), trial)
