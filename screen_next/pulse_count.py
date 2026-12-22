"""Paired write-count screen on short windows of rapid_next's return5 file."""

import csv
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from multiprocessing import get_context
from time import perf_counter

for lib in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[lib] = "1"
HERE = Path(__file__).resolve().parent
REF = HERE.parent / "rapid_next" / "results" / "return5"
sys.path.insert(0, str(HERE.parent / "rapid_next"))
from burst import g, np, f, band, scan, W, P, Exposure, using, render, observations
from fourier import convert
from spatial import score
from rapid_protocol import inspect_strip

SEED = 13510000
STRIPS = (0, 9, 18)
COUNTS = (8, 16)


def generate(pulses, L, folder):
    """Keep a common random prefix for every calibration, pilot and payload strip."""
    w = W[L]
    jitter = np.random.default_rng([SEED, L, 416])
    errors = [jitter.normal(0, 5, (6, 2, ny, 1)) for ny in [12] * 2 + [24] * 25]
    idx = 0

    def shifted(grid, ny, nx, s, pitch, dx, x, ps, ws, xs, ys, spacing):
        nonlocal idx
        visit, flash = divmod(idx, pulses)
        idx += 1
        dr = errors[visit][flash]
        assert dr.shape == (2, ny, 1)
        return render(
            grid, ny, nx, s, pitch, dx, x, ps, ws, xs + dr[0], ys + dr[1], spacing
        )

    old = f.stamp
    f.stamp = shifted
    try:
        with (
            using(Exposure(pulses, 0.10, 1.0)),
            np.load(REF / f"passes{L}.npz") as reference,
        ):
            c, plan, frame, bank = band.configure(L, P, w, 1.25, 1, SEED, 20, 64)
            assert idx == 2 * pulses and plan.d.read_speed == 3.845
            src, tx = g.make(c.seed, w)
            assert b"".join(src[0]) == (REF / f"file{L}.bin").read_bytes()
            masks = (REF / f"masks{L}.txt").read_text().splitlines()
            fmt = SimpleNamespace(
                keep=np.repeat(frame.keep[:1], 24, axis=0), anchors=frame.anchors
            )
            labels, truths, signals, digests, slips = [], {}, {}, {}, {}
            for step in (*range(5), *(j + 5 for j in STRIPS)):
                idx = (step + 2) * pulses
                j = step - 5
                rng = np.random.default_rng([c.seed, step])
                x, _ = f.fill(frame, None, rng)
                if j < 0:
                    labels.append(x.astype("u1"))
                else:
                    truths[j] = []
                    for i, sl in enumerate(frame.slices):
                        u = (L * 1000000 + j * 9 + i).to_bytes(4, "big") + tx[0][
                            j * 9 + i
                        ]
                        x[sl], _ = f.encoded(u, 3)
                        truths[j].append(u)
                other, _ = f.fill(
                    frame, None, np.random.default_rng([c.seed, step, 332])
                )
                x = np.vstack((other[:6], x, other[6:]))
                cmd = bank[np.arange(24)[:, None] % 2, x] * (
                    1 if j < 0 else 1 + 0.02 * (j + 1) / 20
                )
                off = (
                    0
                    if j < 0
                    else np.random.default_rng([c.seed, step, 1173]).uniform(-10, 10)
                )
                f.optics = lambda mask, d, r: mask
                try:
                    mask, clips = f.write(plan, fmt, x, cmd, rng)
                finally:
                    f.optics = scan.optic
                assert not clips and idx == (step + 3) * pulses
                digest = hashlib.sha256(mask.tobytes()).hexdigest()
                views = np.stack(
                    [scan.optic(mask, plan.d, off + sign * 25) for sign in (-1, 1)]
                )
                path = folder / f"raw{L}_{step}_1.npz"
                np.savez(path, views=views, mask=digest)
                signals[step], slips[step], digests[step] = observations(
                    folder, L, step, 1, c.seed, COUNTS, frame
                )
                path.unlink()
                if pulses == 6:
                    assert masks[step] == digest, (L, step, digest, masks[step])
                    for count in COUNTS:
                        key = f"r{step}_{count}"
                        if key in reference.files:
                            assert np.array_equal(
                                reference[key], signals[step][count]
                            ), (L, step, key)
            assert np.array_equal(labels, reference["known"])
            return signals, np.stack(labels), truths, digests, slips, bank
    finally:
        f.stamp = old


def trial(job):
    pulses, L = job
    t = perf_counter()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        signals, labels, truths, digests, slips, bank = generate(pulses, L, Path(tmp))
    rows = []
    for count in COUNTS:
        pilots = [g.retime(signals[i][count], P) for i in range(5)]
        d = g.fit(L, W[L], pilots, labels, (10, 40, 28), 1e-4)
        convert(d)
        predictor = g.adjust.correction(d, pilots, labels, radius=4.2)
        model = [d.rx.frame.keep.ravel() & (d.rx.row == r) for r in range(2)]
        for j in STRIPS:
            v = g.retime(signals[j + 5][count], P)
            b, h, iterations = inspect_strip(d, model, predictor, j, v, [None] * 9, 32)
            _, ll = d.initial(g.translate(v, h))
            val = score(ll, d, truths[j])
            assert all(p is None or p == q for p, q in zip(b, truths[j], strict=True))
            missing = "".join(str(i) for i, u in enumerate(b) if u is None) or "-"
            rows.append(
                dict(
                    pulses=pulses,
                    layer=L,
                    reads=count,
                    j=j,
                    seed=SEED + g.IDS[L],
                    width=W[L],
                    pitch=P,
                    accepted=9 - b.count(None),
                    wrong=0,
                    missing=missing,
                    bit_score=float(val),
                    shift=h,
                    rounds=iterations,
                    pilot_slips=sum(slips[i][count] for i in range(5)),
                    slips=slips[j + 5][count],
                    mask=digests[j + 5],
                    source=hashlib.sha256(b"".join(truths[j])).hexdigest(),
                    recovered=hashlib.sha256(
                        b"".join(u for u in b if u is not None)
                    ).hexdigest(),
                    command_min=float(bank[:, 1].min()),
                    command_max=float(bank[:, -1].max()),
                )
            )
        tail = rows[-len(STRIPS) :]
        print(
            "pulses",
            pulses,
            "L",
            L,
            "reads",
            count,
            [r["accepted"] for r in tail],
            np.round([r["bit_score"] for r in tail], 4),
            round(perf_counter() - t, 2),
            flush=True,
        )
    return rows


if __name__ == "__main__":
    jobs = [(n, L) for ns in ((3, 4), (6, 5), (1, 2)) for L in (0, 2, 1, 3) for n in ns]
    with get_context("spawn").Pool(2) as pool, (HERE / "results.csv").open("w") as fp:
        for i, rows in enumerate(pool.imap(trial, jobs, chunksize=1)):
            if i == 0:
                output = csv.DictWriter(fp, fieldnames=rows[0])
                output.writeheader()
            output.writerows(rows)
            fp.flush()
