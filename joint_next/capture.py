"""Generate exactly the same calibrated and marker-aligned inputs as density_next.
The two files per condition separate the observations from the scoring key.
"""

from pathlib import Path
import os, sys

HERE = Path(__file__).resolve().parent
for k in [
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
]:
    os.environ[k] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "scratch" / "numba")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "density_next"))
from packtest import f, fmt, select
from weave import Weave, calibration
from thermal import path
import numpy as np
from multiprocessing import get_context
import time

BASE = HERE / "scratch"


def cases(stage):
    if stage == "boundary":
        for pitch in [155, 160, 165]:
            for mid in [152, 140, 141, 255]:
                yield mid, "buffered", pitch, 600, 1520000 + mid, 4
        for pitch in [160, 170]:
            for mid in [275, 269, 264, 256]:
                yield mid, "stress", pitch, 460, 1530000 + mid, 4
    elif stage == "check":
        for pitch in [155, 160]:
            for mid in [140, 141, 152, 255]:
                yield mid, "buffered", pitch, 600, 7010000 + mid, 8
    else:
        raise ValueError(stage)


def name(job):
    mid, profile, pitch, size, seed, n = job
    return BASE / f"{mid}_{profile}_{pitch}_{size}_{seed}_{n}"


def write(job):
    mid, profile, pitch, size, seed, n = job
    select(20)
    frame = Weave(3)
    plan = fmt(mid, profile, pitch, size, False)
    assert path(f.MAP[mid], plan.dx).is_file(), (
        "Please prepare shared thermal table first"
    )
    assert plan.d.bits == 3 and plan.d.tracks == 2 and plan.d.stagger
    bank, extra, clips = calibration(plan, frame, "soft", seed, 0.03)
    assert extra == 2 and np.all(np.diff(bank, axis=-1) > 0)
    signals = []
    pilots = []
    truth = []
    for i in range(5 + n):
        rng = np.random.default_rng([seed, i])
        seq = (
            None
            if i < 5
            else (plan.size, plan.j * 1000000 + (i - 5) * len(frame.slices))
        )
        x, data = f.fill(frame, seq, rng)
        cmd = bank[np.arange(len(x))[:, None] % 2, x]
        base, cl = f.write(plan, frame, x, cmd, rng)
        clips += cl
        raw, _ = f.capture(plan, base, rng, 0.03, 3)
        sig, _, _ = f.align(raw, frame, plan.pitch)
        del raw, _
        signals.append(sig)
        if i < 5:
            pilots.append(x.astype("u1"))
        else:
            truth.extend(u for u, code in data)
    assert len(truth) == 9 * n
    key = name(job)
    key.with_suffix(".bin").write_bytes(b"".join(truth))
    np.savez(
        key.with_suffix(".npz"),
        signals=np.stack(signals),
        pilots=np.stack(pilots),
        clips=clips,
    )
    return (job, clips)


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True)
    start = time.monotonic()
    with get_context("spawn").Pool(2) as pool:
        for j in pool.imap(write, cases(sys.argv[1])):
            print(j, round(time.monotonic() - start, 2), flush=True)
