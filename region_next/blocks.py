"""One power calibration for a full 360-strip region. Use both halves of every data window."""

from pathlib import Path
from types import SimpleNamespace
import sys, time, os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "rapid_next"))
from core import g, np, band, get_context, P, W
from overlay import Exposure, using, f
from accelerate import render
from optical import scan
from pooling import slots as longslot
from scipy import fft

SCR = HERE / "scratch"
OUT = HERE / "results"
for path in (SCR, OUT):
    path.mkdir(exist_ok=True)
SEEDS = {"test": 15190000, "full": 16570000}


def folder(name, N, L):
    return SCR / f"{name}-{N}-{L}"


def slot(name, j, i):
    if name == "test":
        return 0, 9 * j + i
    return longslot(j, i)


def optics(mask, d, offset):
    # The circular pupil passes only a small rectangle of this spectrum. Sample
    # the filtered field at four bins/site, retaining all intensity harmonics.
    assert d.relief == 0 and d.res == 12 and d.pitch == 143 and d.read_speed == 3.845
    rows, cols = mask.shape
    H = rows // d.res
    B = cols // d.res * 4
    max_y = int(H * 160 * 1.7 / 405)
    max_x = int(cols / d.res * d.pitch * 1.7 / 405)
    assert max_x * 2 < B // 2
    y = np.arange(-max_y, max_y + 1)
    a = (
        fft.rfft2(mask)[y, : max_x + 1]
        * f.mtf(mask.shape, d.pitch, d.res)[y, : max_x + 1]
    )
    freq = fft.rfftfreq(B, d.pitch / (4 * d.read_speed)) * 1000
    h = np.sinc(freq * 0.001 * d.pitch / d.read_speed / 4) / np.sqrt(
        1 + (freq / d.bandwidth) ** 4
    )
    c = f.ch.coefficient(d.layer, d.phase)

    def at(q):
        z = np.zeros((H, B // 2 + 1), complex)
        phase = np.exp(2j * np.pi * q * y / (160 * H))
        for r, idx in enumerate(y):
            z[idx % H, : max_x + 1] += a[r] * phase[r] * (B * H / (rows * cols))
        return fft.irfft(fft.rfft(abs(1 + c * fft.irfft2(z)) ** 2) * h)

    return np.stack([at(offset + sign * 25) for sign in (-1, 1)])


def generate(args):
    name, N, L, begin, end, step = args
    seed = SEEDS[name]
    path = folder(name, N, L)
    path.mkdir(exist_ok=True)
    count = 20 if name == "test" else 360
    t = time.monotonic()
    w = W[L]

    def shifted(grid, ny, nx, s, pitch, dx, x, ps, ws, xs, ys, spacing):
        a, b = jitter.normal(0, 5, (2, ny, 1))
        return render(grid, ny, nx, s, pitch, dx, x, ps, ws, xs + a, ys + b, spacing)

    jitter = np.random.default_rng([seed, L, 416])
    original = f.stamp
    f.stamp = shifted
    with using(Exposure(N, 0.1, 1)):
        c, plan, frame, bank = band.configure(L, P, w, 1.25, 1, seed, count, 64)
        assert np.allclose(f.NOMINAL, [0.0125, 0.0125, 3.75])
        src, tx = g.make(c.seed, w)
        fmt = SimpleNamespace(
            keep=np.repeat(frame.keep[:1], 24, axis=0), anchors=frame.anchors
        )
        if begin <= 0:
            np.save(path / "bank.npy", bank)
            (path / "source.bin").write_bytes(
                b"".join(b"".join(group) for group in src[: count // 20])
            )

        def strip(j):
            a, _ = f.fill(frame, None, np.random.default_rng([c.seed, j + 5]))
            if j >= 0:
                for lane, sl in enumerate(frame.slices):
                    group, k = slot(name, j, lane)
                    u = (L * 1000000 + j * 9 + lane).to_bytes(4, "big") + tx[group][k]
                    a[sl], _ = f.encoded(u, 3)
            return a

        for idx in range(begin, end, step):
            dest = path / f"view{idx}.npy"
            if dest.exists():
                continue
            key = [c.seed, idx + 5, 962]
            rng = np.random.default_rng([*key, 0])
            jitter = np.random.default_rng([*key, 416])
            if idx < 0:
                a = strip(idx)
                np.save(path / f"known{idx}.npy", a.astype("u1"))
                b, _ = f.fill(frame, None, np.random.default_rng([*key, 332]))
                drift = 1.0
                off = 0.0
            else:
                a, b = strip(2 * idx), strip(2 * idx + 1)
                drift = 1 + 0.02 * (idx + 1) / (count // 2)
                off = np.random.default_rng([*key, 1173]).uniform(-10, 10)
            x = np.vstack((b[6:], a, b[:6]))
            cmd = bank[np.arange(24)[:, None] % 2, x] * drift
            f.optics = lambda mask, d, r: mask
            try:
                mask, clip = f.write(plan, fmt, x, cmd, rng)
            finally:
                f.optics = scan.optic
            assert clip == 0
            views = optics(mask, plan.d, off)
            if idx in [-5, 0]:
                expected = np.stack(
                    [scan.optic(mask, plan.d, off + q) for q in [-25, 25]]
                )
                diff = np.max(abs(expected - views))
                assert diff < 1e-12, diff
                print("equivalence", name, N, L, idx, diff, flush=True)
            tmp = dest.with_suffix(f".{os.getpid()}.npy")
            np.save(tmp, views)
            tmp.replace(dest)
            if idx % 10 == 9 or idx == end - 1:
                print(
                    "views", name, N, L, idx, round(time.monotonic() - t, 1), flush=True
                )
    f.stamp = original
    return L


if __name__ == "__main__":
    name, N, n, limit = sys.argv[1:5]
    layers = list(map(int, sys.argv[5:])) or list(range(4))
    jobs = [(name, int(N), L, -5, int(limit), 1) for L in layers]
    with get_context("spawn").Pool(int(n)) as pool:
        pool.map(generate, jobs, chunksize=1)
