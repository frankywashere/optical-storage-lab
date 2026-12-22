"""Hold the common timing disturbance fixed between the two groups of reads.
Both groups have independent pass noise and equal light, even at zero offset."""

import scan
from scan import f, np, Case, HARD, run, sys, replace

opt = scan.optic
ordinary = f.capture


class FixedPhase:
    def __init__(self, rng, phase):
        self.src = rng
        self.phase = phase

    def uniform(self, lo, hi, size):
        y = self.src.uniform(lo, hi, size)
        if lo == -np.pi and size == self.phase.shape:
            return self.phase
        return y

    def __getattr__(self, s):
        return getattr(self.src, s)


def experiment(job):
    c, offset, drift = job
    # Both groups see the identical material and common wow. Set each group's
    # delays from its own reproducible stream, independent of photon draw count.
    step = 0

    def paired_scan(spec, plan, frame, x, bank, rng):
        nonlocal step
        cmd = bank[np.arange(len(x))[:, None] % 2, x]
        detune = drift if step >= 5 else 0
        if detune == "moving":
            detune = np.random.default_rng([c.seed, step, 1173]).uniform(-10, 10)

        def generate(mask, d, radial=0):
            if offset == 0:
                return [opt(mask, d, detune)] * 2
            return [opt(mask, d, detune + s * offset) for s in [-1, 1]]

        f.optics = generate
        try:
            sources, cl = f.write(plan, frame, x, cmd, rng)
        finally:
            f.optics = opt
        state = np.random.default_rng([c.seed, step, 999]).uniform(
            -np.pi, np.pi, (1, 12, 1)
        )
        moments = []
        errors = 0
        for i, src in enumerate(sources):
            r = FixedPhase(np.random.default_rng([c.seed, step, 1000 + i]), state)
            raw, d = ordinary(replace(plan, looks=c.looks // 2), src, r, 0.03, 3)
            sig, loc, _ = f.align(raw, frame, plan.pitch)
            actual = d[:, :, frame.anchors * 4 + 2 * (len(f.MARK) - 1)]
            moments.append(sig.astype("f4"))
            errors += np.count_nonzero(abs(loc - actual) > 2)
        step += 1
        return np.stack(moments), cl, int(errors)

    scan.expose = paired_scan
    return dict(**scan.test(c), offset_nm=offset, drift_nm=drift)


def jobs(name):
    for m in HARD["nominal"]:
        if name == "paired":
            for off in (0, 25):
                yield Case(m, 155, 616, 2630000 + m, 5, off, 32), off, 0
        elif name == "drift":
            for d in (0, 5, 10):
                yield (
                    Case(
                        m,
                        155,
                        616,
                        2640000 + m,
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
    run(sys.argv[1], jobs(sys.argv[1]), int(sys.argv[2]), experiment)
