"""Shared simulated marks at several read speeds. Reader sees averaged measurements only."""

from core import g, np, band, get_context, sys, SCR, P, W, SEED
from overlay import using, Exposure, f
from accelerate import render
from types import SimpleNamespace
from dataclasses import replace
from optical import paired, scan
import hashlib

SETTINGS = {
    "six": (6, 0.0, 1.0, SEED, 20, (1, 2, 4)),
    "repeat": (6, 0.10, 1.0, 12150000, 20, (1, 2, 4)),
    "shifted": (6, 0.10, 1.0, 13510000, 20, (1,)),
}


def record(job):
    tag, L = job
    passes, rho, acc, seed, count, speeds = SETTINGS[tag]
    folder = SCR / tag
    folder.mkdir(exist_ok=True)
    w = W[L]
    old = f.stamp
    jitter = np.random.default_rng([seed, L, 416])

    def shifted(grid, ny, nx, s, pitch, dx, x, ps, ws, xs, ys, spacing):
        # The entire row moves together on each write pass, including calibration.
        errors = jitter.normal(0, 5, (2, ny, 1))
        return render(
            grid,
            ny,
            nx,
            s,
            pitch,
            dx,
            x,
            ps,
            ws,
            xs + errors[0],
            ys + errors[1],
            spacing,
        )

    f.stamp = shifted if tag == "shifted" else render
    with using(Exposure(passes, rho, acc)) as _:
        c, plan, frame, bank = band.configure(L, P, w, 1.25, 1, seed, count, 64)
        assert plan.d.read_speed == 3.845
        src, tx = g.make(c.seed, w)
        b = folder / f"file{L}.bin"
        b.write_bytes(b"".join(src[0]))
        fmt = SimpleNamespace(
            keep=np.repeat(frame.keep[:1], 24, axis=0), anchors=frame.anchors
        )
        np.savetxt(folder / f"commands{L}.txt", bank)
        print("powers", tag, L, np.round(bank[0], 3), flush=True)
        for step in range(count + 5):
            j = step - 5
            rng = np.random.default_rng([c.seed, step])
            x, _ = f.fill(frame, None, rng)
            if j >= 0:
                for i, sl in enumerate(frame.slices):
                    u = (L * 1000000 + j * 9 + i).to_bytes(4, "big") + tx[0][j * 9 + i]
                    x[sl], _ = f.encoded(u, 3)
            else:
                np.save(folder / f"pilot{L}_{step}.npy", x.astype("u1"))
            other, _ = f.fill(frame, None, np.random.default_rng([c.seed, step, 332]))
            x = np.vstack((other[:6], x, other[6:]))
            cmd = bank[np.arange(24)[:, None] % 2, x] * (
                1 if j < 0 else 1 + 0.02 * (j + 1) / count
            )
            off = (
                0
                if j < 0
                else np.random.default_rng([c.seed, step, 1173]).uniform(-10, 10)
            )

            def optics(mask, d, r):
                # Same thermal mask, radial tracking and photon collection for every speed.
                return mask

            f.optics = optics
            try:
                mask, clips = f.write(plan, fmt, x, cmd, rng)
            finally:
                f.optics = scan.optic
            assert clips == 0
            digest = hashlib.sha256(mask.tobytes()).hexdigest()
            for slow in speeds:
                od = replace(plan.d, read_speed=3.845 / slow)
                signals = np.stack(
                    [scan.optic(mask, od, off + sign * 25) for sign in (-1, 1)]
                )
                np.savez(
                    folder / f"raw{L}_{step}_{slow}.npz", views=signals, mask=digest
                )
            if step % 5 == 4:
                print("written", tag, L, step, flush=True)
    f.stamp = old


def observations(folder, L, step, slow, seed, pairs, frame):
    # Give every policy the exact same first passes so retries incur only the increment.
    from optical import Slower as PlanAtSpeed

    phase = np.random.default_rng([seed, step, 999]).uniform(-np.pi, np.pi, (1, 24, 1))
    with np.load(folder / f"raw{L}_{step}_{slow}.npz") as fp:
        views = fp["views"]
        digest = str(fp["mask"])
    plan = PlanAtSpeed(g.IDS[L], P, looks=32, res=12)
    object.__setattr__(plan, "factor", slow)
    outputs = {n: [] for n in pairs}
    slips = {n: 0 for n in pairs}
    for i, v in enumerate(views):
        r = paired.FixedPhase(np.random.default_rng([seed, step, 1000 + i]), phase)
        raw, d = paired.ordinary(plan, v, r, 0.03, 3)
        for count in pairs:
            n = count // 2
            z, loc, _ = f.align(raw[:n], frame, P)
            actual = d[:n, :, frame.anchors * 4 + 2 * (len(f.MARK) - 1)]
            slips[count] += int(np.count_nonzero(abs(loc - actual) > 2))
            outputs[count].append(z.astype("f4"))
    return {n: np.stack(q) for n, q in outputs.items()}, slips, digest


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        pool.map(
            record, [(tag, L) for tag in sys.argv[2:] for L in range(4)], chunksize=1
        )
