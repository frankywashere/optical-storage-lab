"""Generalize the readout to a larger scene. Decode the middle 12 rows only."""

from optical import (
    scan,
    f,
    np,
    paired,
    make,
    slots,
    BASE,
    configure,
    OUT,
    CACHE,
    sys,
    get_context,
    csv,
    Both,
    replace,
)
from wavefit import retime
from wavecompare import wide, packets
import recenter
from medium import multiply
from types import SimpleNamespace

standard = recenter.relocate


def translate(sig, step):
    if sig.shape[1] == 12:
        return standard(sig, step)
    if not step:
        return sig
    rows = sig.shape[1]
    a = np.sqrt(np.maximum(sig.astype(float), 0)).reshape(rows * 2, -1)
    a[1::2] = np.roll(a[1::2], 2, axis=1)
    a = multiply(recenter.operator(step, rows=rows), a)
    a[1::2] = np.roll(a[1::2], -2, axis=1)
    return (a * a).reshape(sig.shape)


def centre(sig, rx, mode):
    rows = sig.shape[1]
    start = (rows - 12) // 2
    z = wide(sig, rx, mode)
    return z.reshape(rows, 1596, -1)[start : start + 12].reshape(12 * 1596, -1)


def scene(layer, pitch, scale, slow, seed, n, w, rows=24, drift=0.0, looks=64):
    c, plan, frame, bank = configure(layer, pitch, w, scale, slow, seed, n, looks)
    _, tx = make(c.seed, w)
    extra = (rows - 12) // 2
    assert extra >= 0 and extra % 2 == 0
    fmt = SimpleNamespace(
        keep=np.repeat(frame.keep[:1], rows, axis=0), anchors=frame.anchors
    )
    signals = []
    labels = []
    truth = []
    slips = 0
    for j in range(-5, n):
        step = j + 5
        rng = np.random.default_rng([c.seed, step])
        x, _ = f.fill(frame, None, rng)
        if j < 0:
            labels.append(x.astype("u1"))
        else:
            for lane, s in enumerate(frame.slices):
                g, k = slots(j, lane)
                u = (layer * 1000000 + j * 9 + lane).to_bytes(4, "big") + tx[g][k]
                x[s], _ = f.encoded(u, 3)
                truth.append(u)
        if extra:
            other, _ = f.fill(frame, None, np.random.default_rng([c.seed, step, 332]))
            assert extra == 6
            x = np.vstack([other[:extra], x, other[extra:]])
        cmd = bank[np.arange(rows)[:, None] % 2, x] * (
            1 if j < 0 else 1 + drift * (j + 1) / n
        )
        off = (
            0 if j < 0 else np.random.default_rng([c.seed, step, 1173]).uniform(-10, 10)
        )

        def views(mask, d, radial=0):
            return [scan.optic(mask, d, off + sign * 25) for sign in (-1, 1)]

        f.optics = views
        try:
            src, cl = f.write(plan, fmt, x, cmd, rng)
        finally:
            f.optics = scan.optic
        assert cl == 0
        phase = np.random.default_rng([c.seed, step, 999]).uniform(
            -np.pi, np.pi, (1, rows, 1)
        )
        sig = []
        for i, b in enumerate(src):
            r = paired.FixedPhase(
                np.random.default_rng([c.seed, step, 1000 + i]), phase
            )
            raw, d = paired.ordinary(replace(plan, looks=looks // 2), b, r, 0.03, 3)
            z, loc, _ = f.align(raw, frame, plan.pitch)
            actual = d[:, :, frame.anchors * 4 + 2 * (len(f.MARK) - 1)]
            slips += int(np.count_nonzero(abs(loc - actual) > 2))
            sig.append(z.astype("f4"))
        signals.append(np.stack(sig))
    return np.stack(signals), np.stack(labels), truth, slips


def train(s, k, L, p, w):
    recenter.relocate = translate
    scan.select(14)
    f.features = centre
    sig = [retime(v, p) for v in s]
    d = Both(sig[:5], k, w + 4)
    d.layer = L
    return d, sig[5:]


def trial(args):
    L, p, scale, slow, seed, n, w, rows = args
    s, k, truth, sl = scene(*args)
    d, data = train(s, k, L, p, w)
    out = [v for j, sig in enumerate(data) for v in packets(d, j, sig)]
    assert all(a is None or a == b for a, b in zip(out, truth, strict=True))
    score = len(out) - out.count(None)
    tag = f"band{p}_{scale}_{slow}_{L}_{rows}"
    print(tag, score, sl, flush=True)
    np.savez(CACHE / (tag + ".npz"), signals=s, pilots=k)
    (CACHE / (tag + ".bin")).write_bytes(b"".join(truth))
    return dict(
        layer=L,
        pitch=p,
        scale=scale,
        slow=slow,
        rows=rows,
        seed=seed + scan.HARD["nominal"][L],
        width=w,
        packets=len(out),
        correct=score,
        wrong=0,
        slips=sl,
    )


def cases():
    for p, scale, slow in [(145, 1, 1), (155, 1.25, 1), (150, 1.25, 4)]:
        for L, w in enumerate(BASE):
            yield (L, p, scale, slow, 7400000, 3, w, 24)


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        r = pool.map(trial, list(cases()), chunksize=1)
    with (OUT / "band.csv").open("w") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(r[0]))
        wr.writeheader()
        wr.writerows(r)
