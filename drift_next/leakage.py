"""Sensitivity of split 155/160 nm BDXL to a correlated adjacent layer signal."""

import sys, os, csv, time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for k in [
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
]:
    os.environ[k] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "scratch" / "numba")
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "adaptive_next"))
from rate import Weave, f
from fusion import Joint
import numpy as np
from scipy.ndimage import gaussian_filter1d
from dataclasses import replace

SOURCE = ROOT / "adaptive_next" / "results" / "record"
MID = [140, 141, 152, 255]
PITCH = [155, 155, 160, 160]


def convolve(x, shift, sigma):
    if sigma:
        x = gaussian_filter1d(x, sigma, axis=-1, mode="wrap")
    return np.roll(x, shift, axis=-1)


def mix(clean, strength, shift, blur, walk):
    """Known only to the forward model. Vary the offset across data strips after calibration."""
    noise = clean.copy()
    for i, d in enumerate([shift, -shift]):
        b = clean[1 - i]
        avg = b[:5].mean()
        leak = convolve(b - avg, d, blur)
        if walk:
            for j in range(len(leak) - 5):
                step = int(round(walk * np.cos(2 * np.pi * j / 7)))
                leak[j + 5] = np.roll(leak[j + 5], step, axis=-1)
        noise[i] += strength * leak
    return noise


def parameters(y, x):
    """Fit cross-layer transfer on public pilot labels without using payloads."""
    keep = Weave(3).keep.copy()
    for k in range(1, 13):
        keep &= np.roll(Weave(3).keep, k, axis=1) & np.roll(Weave(3).keep, -k, axis=1)
    lab = x.astype(float)
    pilot = np.zeros_like(y[0, :5], dtype=float)
    pilot[:, :, ::4] = (lab - lab[:, :, keep[0]].mean()) * keep[None]
    kernel = np.fft.rfft(pilot, axis=-1).conj()
    pair = np.fft.irfft(
        (np.fft.rfft(y[:, :5].astype(float), axis=-1) * kernel[None]).sum(axis=(1, 2)),
        axis=-1,
    )
    region = np.arange(-30, 31)
    best = None
    for sigma in (0, 2, 4, 8):
        basis = convolve(pair[1], 0, sigma)
        for shift in range(-14, 15):
            k = basis[region - shift]
            gain = np.clip((k @ pair[0, region]) / (k @ k), 0, 0.5)
            residual = pair[0, region] - gain * k
            err = residual @ residual
            if best is None or err < best[0]:
                best = (err, gain, shift, sigma)
    return best[1:]


def suppress(y, labels):
    estimated = [parameters(y, labels[1]), parameters(y[::-1], labels[0])]
    z = y.copy()
    for _ in range(4):
        out = y.copy()
        for i, (gain, d, sigma) in enumerate(estimated):
            b = z[1 - i]
            out[i] -= gain * convolve(b - b[:5].mean(), d, sigma)
        z = out
    return z, estimated


def read(signals, pilots):
    reader = Joint(signals[:5], pilots, 600)
    return [u for signal in signals[5:] for u in reader.read(signal)[2]]


def data(j, n):
    with np.load(SOURCE / f"region{j}.npz") as arc:
        s = arc["signals"][: 5 + n].copy()
        k = arc["known"]
    b = (SOURCE / f"region{j}.bin").read_bytes()
    key = [
        (j * 1000000 + t).to_bytes(4, "big") + b[t * 596 : (t + 1) * 596]
        for t in range(9 * min(n, 118))
    ]
    if n == 120:
        import slow_outer

        parity = [
            slow_outer.encode(
                [u[4:] for u in key[lane::9]], parity=2, total=120, width=596
            )
            for lane in range(9)
        ]
        key.extend(
            (j * 1000000 + t).to_bytes(4, "big") + parity[t % 9][t // 9]
            for t in range(118 * 9, 120 * 9)
        )
    return s, k, key, 2010000 + MID[j]


def fresh(j, n):
    from rate import setting, train, scan, create

    m = MID[j]
    seed = 3650000 + m
    plan = replace(setting(m, "nominal"), pitch=PITCH[j])
    frame = Weave(3)
    bank, pilots, clip = train(plan, frame, seed)
    labels = np.stack([p[1] for p in pilots]).astype("u1")
    _, tx = create(seed, 596)
    sig = [p[0] for p in pilots]
    key = []
    for i in range(n):
        rng = np.random.default_rng([seed, i + 5])
        x, _ = f.fill(frame, None, rng)
        for lane, sl in enumerate(frame.slices):
            u = (j * 1000000 + i * 9 + lane).to_bytes(4, "big") + tx[lane][i]
            key.append(u)
            x[sl], _ = f.encoded(u, 3)
        z, cl, _ = scan(plan, frame, x, bank, rng)
        clip += cl
        sig.append(z)
    assert clip == 0
    return np.asarray(sig, dtype="f4"), labels, key, seed


def trials(name):
    if name == "screen":
        for gain in (0, 0.01, 0.025, 0.05, 0.10, 0.2):
            yield gain, 5, 0, 0
        for sigma in (2, 4, 8):
            yield 0.1, 5, sigma, 0
        for walk in (1, 2, 4):
            yield 0.1, 5, 0, walk
    if name == "fresh":
        for gain in (0, 0.05, 0.1, 0.2):
            yield gain, -8, 0, 0
        yield 0.10, -8, 4, 0
        yield 0.10, -8, 0, 2
    if name == "long":
        yield 0.10, 5, 0, 0


def run(job):
    stage, base = job
    n = {"screen": 5, "fresh": 8, "long": 120}[stage]
    captures = [(fresh if stage == "fresh" else data)(base + i, n) for i in range(2)]
    syms = [z[1] for z in captures]
    clean = np.stack([z[0] for z in captures])
    results = []
    for gain, shift, blur, walk in trials(stage):
        y = mix(clean, gain, shift, blur, walk)
        z, est = suppress(y, syms)
        for i in range(2):
            raw, out = [read(v[i], syms[i]) for v in (y, z)]
            _, _, expected, seed = captures[i]
            a, b = [
                sum(u == v for u, v in zip(expected, x, strict=True))
                for x in (raw, out)
            ]
            wrong = sum(
                u is not None and u != v
                for x in (raw, out)
                for u, v in zip(x, expected, strict=True)
            )
            g, d, sigma = est[i]
            extra = {}
            if n == 120:
                import slow_outer

                truth = [[u[4:] for u in expected[k::9][:118]] for k in range(9)]
                for label, dec in [("raw", raw), ("corrected", out)]:
                    words = [
                        [
                            None
                            if u is None
                            or int.from_bytes(u[:4], "big")
                            != (base + i) * 1000000 + j * 9 + k
                            else u[4:]
                            for j, u in enumerate(dec[k::9])
                        ]
                        for k in range(9)
                    ]
                    groups = [
                        slow_outer.decode(v, parity=2, total=120, width=596)
                        for v in words
                    ]
                    extra[label + "_groups"] = sum(
                        u == v for u, v in zip(groups, truth, strict=True)
                    )
                    extra[label + "_silent"] = sum(
                        u is not None and u != v
                        for u, v in zip(groups, truth, strict=True)
                    )
                    extra[label + "_losses"] = " ".join(
                        str(v.count(None)) for v in words
                    )
            results.append(
                dict(
                    layer=base + i,
                    seed=seed,
                    mid=MID[base + i],
                    pitch=PITCH[base + i],
                    gain=gain,
                    shift=shift * (-1) ** i,
                    sigma=blur,
                    walk=walk,
                    fit_gain=g,
                    fit_shift=d,
                    fit_sigma=sigma,
                    packets=9 * n,
                    raw=a,
                    corrected=b,
                    wrong=wrong,
                    **extra,
                )
            )
            print(base + i, gain, blur, walk, a, b, round(g, 4), d, sigma, flush=True)
    return results


def main(stage):
    t = time.monotonic()
    with (
        get_context("spawn").Pool(2) as pool,
        (HERE / (stage + ".csv")).open("w") as file,
    ):
        for i, rows in enumerate(pool.imap(run, [(stage, 0), (stage, 2)])):
            if i == 0:
                w = csv.DictWriter(file, fieldnames=list(rows[0]))
                w.writeheader()
            w.writerows(rows)
            file.flush()
    print("elapsed", time.monotonic() - t, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
