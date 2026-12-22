"""Repeated and off-centre 405 nm BDXL scans, on the same write model as split spacing."""

from pathlib import Path
import sys, os

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "read_next"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
for k in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[k] = "1"
sys.path.insert(0, str(ROOT / "adaptive_next"))
from fusion import f, Joint, Weave, HARD, setting, create, panel
from dataclasses import replace, dataclass
from probe import calibrate, probe, P
from packtest import select
import numpy as np
from multiprocessing import get_context
import csv, time, slow_outer


project = f.features
optic = f.optics


def combined(sig, d, mode):
    if sig.ndim == 2:
        return project(sig, d, mode)
    return np.hstack([project(s, d, mode) for s in sig])


@dataclass(frozen=True)
class Case:
    mid: int
    pitch: int
    width: int
    seed: int
    strips: int
    shift: int = 0
    looks: int = 32
    fine: bool = False
    marker: int = 20
    profile: str = "nominal"
    rule: str = "soft"
    adaptive: bool = False


def setup(c):
    select(c.marker)
    f.features = combined
    frame = Weave(3)
    plan = replace(
        setting(c.mid, c.profile),
        size=c.width + 4,
        pitch=c.pitch,
        dx=5 if c.fine else 8,
        res=16 if c.fine else 12,
    )
    # The two standard power probes are always acquired at the original speed, centred.
    if c.rule == "soft":
        powers, extra, clips = calibrate(plan, f.Frame(3), c.rule, c.seed, 0.03)
    else:
        curves, clips = probe(plan, f.Frame(3), c.seed, 0.03)
        powers = []
        extra = 2
        for a in curves:
            z = np.maximum.accumulate(a)
            goal = min(0.16, z[-1]) * float(c.rule)
            powers.append(
                np.r_[0, np.interp(goal * (np.arange(1, 8) / 7) ** 1.18, z, P)]
            )
        powers = np.asarray(powers)
    assert extra == 2 and not clips and np.all(np.diff(powers, axis=1) > 0)
    return replace(plan, looks=c.looks), frame, powers


def expose(c, plan, frame, x, bank, rng):
    cmd = bank[np.arange(len(x))[:, None] % 2, x]
    if c.shift:
        # Expose once. Two physical read positions have the same underlying thermal mask.
        def both(mask, d, radial=0):
            return [optic(mask, d, -c.shift), optic(mask, d, c.shift)]

        f.optics = both
    try:
        src, clips = f.write(plan, frame, x, cmd, rng)
    finally:
        f.optics = optic
    if not c.shift:
        src = [src]
    viewed = []
    slips = 0
    for a in src:
        raw, delay = f.capture(
            replace(plan, looks=c.looks // len(src)), a, rng, 0.03, 3
        )
        sig, where, _ = f.align(raw, frame, plan.pitch)
        # Diagnostic only. The receiver does not use the true delays.
        actual = delay[:, :, frame.anchors * 4 + 2 * (len(f.MARK) - 1)]
        slips += int(np.count_nonzero(abs(where - actual) > 2))
        viewed.append(sig.astype("f4"))
    return (viewed[0] if len(viewed) == 1 else np.stack(viewed)), clips, slips


def write(c):
    plan, frame, bank = setup(c)
    original, tx = create(c.seed, c.width)
    for j in range(-5, c.strips):
        rng = np.random.default_rng([c.seed, 5 + j])
        x, _ = f.fill(frame, None, rng)
        truth = []
        if j >= 0:
            for lane, sl in enumerate(frame.slices):
                packet = (plan.j * 1000000 + 9 * j + lane).to_bytes(4, "big") + tx[
                    lane
                ][j]
                x[sl], _ = f.encoded(packet, 3)
                truth.append(packet)
        sig, cl, slip = expose(c, plan, frame, x, bank, rng)
        yield plan, frame, original, j, sig, cl, slip, x, truth


def test(c):
    pilots = []
    known = []
    basic = final = errors = slips = clips = wrong = 0
    bits = 0.0
    cross = 0.0
    got = [[None] * c.strips for i in range(9)]
    for plan, frame, orig, j, sig, cl, slip, x, truth in write(c):
        slips += slip
        clips += cl
        if j < 0:
            pilots.append(sig)
            known.append(x)
            continue
        if j == 0:
            dec = Joint(pilots, known, c.width + 4)
        soft, old, new, stages = dec.read(sig)
        if c.strips == 120 and j % 30 == 29:
            print("progress", c.mid, j + 1, basic, final, flush=True)
        actual = np.stack([f.labels(3)[1][x[s]].ravel() for s in frame.slices])
        cross += np.logaddexp(0, soft * (2.0 * actual - 1)).sum()
        bits += actual.size
        errors += np.count_nonzero(actual != (soft < 0))
        for lane, (u, v, w) in enumerate(zip(truth, old, new, strict=True)):
            basic += u == v
            final += u == w
            wrong += sum(y is not None and y != u for y in (v, w))
            if (
                w is not None
                and int.from_bytes(w[:4], "big") == plan.j * 1000000 + 9 * j + lane
            ):
                got[lane][j] = w[4:]
    good = -1
    if c.strips == 120:
        result = [
            slow_outer.decode(row, parity=2, total=120, width=c.width) for row in got
        ]
        good = sum(a == b for a, b in zip(result, orig, strict=True))
        assert all(a is None or a == b for a, b in zip(result, orig, strict=True))
    assert wrong == 0 and clips == 0
    return dict(
        **vars(c),
        layer=plan.j,
        projected=frame.gb(plan, 2) * 118 / 120,
        packets=9 * c.strips,
        basic=basic,
        final=final,
        wrong=wrong,
        slips=slips,
        clips=clips,
        ber=errors / bits,
        score=1 - cross / (bits * np.log(2)),
        groups=good,
        losses=" ".join(str(t.count(None)) for t in got),
    )


def cases(name):
    if name == "side":
        for mid in [152, 140, 255, 141]:
            for shift, looks in [
                (0, 32),
                (30, 32),
                (50, 32),
                (20, 32),
                (0, 64),
                (0, 128),
            ]:
                yield Case(mid, 155, 616, 2510000 + mid, 3, shift, looks)
    elif name == "combine":
        for mid in (152, 255, 140, 141):
            for pitch, width, looks, rule in [
                (155, 616, 32, "soft"),
                (155, 616, 32, "0.70"),
                (155, 636, 64, "soft"),
                (155, 636, 64, "0.70"),
                (150, 596, 64, "soft"),
                (150, 596, 64, "0.70"),
                (155, 616, 64, "soft"),
            ]:
                yield Case(
                    mid, pitch, width, 2520000 + mid, 4, 25, looks, marker=12, rule=rule
                )
    elif name in ("proof", "guard", "fine", "hold"):
        for mid in panel() if name == "hold" else HARD["nominal"]:
            layer = f.MAP[mid]["layer"]
            prefix, n = {
                "proof": (2590000, 120),
                "guard": (2550000, 6),
                "fine": (2560000, 4),
                "hold": (2580000, 4),
            }[name]
            yield Case(
                mid,
                155,
                636 if layer < 2 else 616,
                prefix + mid,
                n,
                25,
                64,
                marker=14,
                rule="soft" if layer < 2 else "0.70",
                fine=(name == "fine"),
            )
    elif name == "recheck":
        for mid in HARD["nominal"]:
            yield Case(mid, 155 if mid in (140, 141) else 160, 596, 2010000 + mid, 3)
    else:
        raise ValueError(name)


def run(name, jobs, workers, func=test):
    jobs = list(jobs)
    start = time.monotonic()
    with (
        get_context("spawn").Pool(workers) as pool,
        (OUT / (name + ".csv")).open("w") as fh,
    ):
        for i, r in enumerate(pool.imap(func, jobs)):
            if i == 0:
                w = csv.DictWriter(fh, fieldnames=list(r))
                w.writeheader()
            w.writerow(r)
            fh.flush()
            print(
                i + 1,
                len(jobs),
                r["mid"],
                r["pitch"],
                r["width"],
                r["shift"],
                r["looks"],
                round(r["score"], 4),
                r["basic"],
                r["final"],
                r["slips"],
                round(time.monotonic() - start, 2),
                flush=True,
            )


if __name__ == "__main__":
    run(sys.argv[1], cases(sys.argv[1]), int(sys.argv[2]))
