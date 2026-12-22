"""Keep the 405 nm reader, fixed payload and split spacing. Change the four timing patterns."""

from pathlib import Path
import sys, os, csv, time
from dataclasses import replace
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
for key in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
]:
    os.environ[key] = "1"
cache = str(HERE / "scratch" / "numba")
os.environ["NUMBA_CACHE_DIR"] = cache
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "adaptive_next"))
from fusion import f, Joint, HARD, Weave, setting, create

os.environ["NUMBA_CACHE_DIR"] = cache
from rate import calibrate
import numpy as np
import slow_outer
from thermal import path

SEQ = [
    "00011100011001111000",
    "00011110011000",
    "001110001100",
    "00001111000",
    "000111000",
    "0011100",
]


def measure(job):
    start_time = time.monotonic()
    seq, c, m, n, seed = job
    f.MARK = np.array([int(i) * 7 for i in seq])
    frame = Weave(3)
    layer = f.MAP[m]["layer"]
    p = (155, 155, 160, 160)[layer] if c == "nominal" else 165
    width = 596 if c == "nominal" else 456
    plan = replace(setting(m, c), pitch=p, size=width + 4)
    assert path(f.MAP[m], plan.dx).is_file(), "build shared thermal table first"
    bank, extra, clip = calibrate(plan, f.Frame(3), "soft", seed, 0.03)
    assert extra == 2 and np.all(np.diff(bank, axis=1) > 0)
    ref, tx = create(seed, width)
    marks = 0
    err2 = worst = 0.0
    slips = wrong = first = joint = raw = 0
    pilots = []
    scans = []
    accepted = [[None] * 120 for _ in range(9)]
    for i in range(-5, n):
        rng = np.random.default_rng([seed, i + 5])
        x, _ = f.fill(frame, None, rng)
        start = plan.j * 1000000 + 9 * i
        truth = []
        if i >= 0:
            for k, sl in enumerate(frame.slices):
                u = (start + k).to_bytes(4, "big") + tx[k][i]
                x[sl], bits = f.encoded(u, 3)
                truth.append((u, bits))
        cmd = bank[np.arange(len(x))[:, None] % 2, x]
        signal, cnt = f.write(plan, frame, x, cmd, rng)
        clip += cnt
        y, dt = f.capture(plan, signal, rng, 0.03, 3)
        obs, where, _ = f.align(y, frame, p)
        diff = np.abs(where - dt[:, :, frame.anchors * 4 + (len(seq) - 1) * 2]) / 4
        marks += diff.size
        err2 += (diff**2).sum()
        worst = max(worst, diff.max())
        slips += np.count_nonzero(diff > 0.5)
        obs = obs.astype("f4")
        if i < 0:
            pilots.append(x.astype("u1"))
            scans.append(obs)
            continue
        if i == 0:
            dec = Joint(scans, pilots, width + 4)
        margins, a, b, _ = dec.read(obs)
        if (i + 1) % 30 == 0:
            print(
                "mid",
                m,
                "strip",
                i + 1,
                "elapsed",
                round(time.monotonic() - start_time, 1),
                flush=True,
            )
        for k, (u, bits) in enumerate(truth):
            raw += np.count_nonzero((margins[k] < 0) != bits)
            wrong += int(a[k] is not None and a[k] != u) + int(
                b[k] is not None and b[k] != u
            )
            first += int(a[k] == u)
            joint += int(b[k] == u)
            if b[k] is not None and int.from_bytes(b[k][:4], "big") == start + k:
                accepted[k][i] = b[k][4:]
    losses = [row[:n].count(None) for row in accepted]
    good = -1
    if n == 120:
        groups = [
            slow_outer.decode(row, total=120, parity=2, width=width) for row in accepted
        ]
        good = sum(u == v for u, v in zip(groups, ref, strict=True))
        assert all(u is None or u == v for u, v in zip(groups, ref, strict=True))
    return dict(
        pattern="b" + seq,
        length=len(seq),
        cols=frame.shape[1],
        case=c,
        mid=m,
        layer=layer,
        pitch=p,
        seed=seed,
        bytes=width,
        gb_equiv=frame.gb(plan, 2) * 118 / 120,
        positions=marks,
        rms_nm=p * np.sqrt(err2 / marks),
        worst_nm=p * worst,
        slips=slips,
        packets=n * 9,
        raw_bits_wrong=raw,
        first=first,
        joint=joint,
        wrong=wrong,
        clips=clip,
        groups=good,
        losses=" ".join(map(str, losses)),
    )


def tasks(stage, seq):
    which = {
        "screen": (SEQ, 2, 6110000),
        "full": ([seq], 120, 6120000),
        "fresh": ([seq], 8, 6130000),
        "stress": ([seq], 120, 6140000),
    }
    chosen, n, offset = which[stage]
    for s in chosen:
        for c in ("nominal", "stress"):
            if (
                stage == "full"
                and c == "stress"
                or stage == "stress"
                and c == "nominal"
            ):
                continue
            for m in HARD[c]:
                yield s, c, m, n, offset + 1000 * (c == "stress") + m


if __name__ == "__main__":
    stage = sys.argv[1]
    seq = sys.argv[2] if len(sys.argv) > 2 else None
    jobs = list(tasks(stage, seq))
    t = time.monotonic()
    with (
        get_context("spawn").Pool(2) as pool,
        (HERE / (stage + ".csv")).open("w") as out,
    ):
        for i, row in enumerate(pool.imap(measure, jobs)):
            if not i:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(
                stage,
                i + 1,
                row["length"],
                row["mid"],
                row["slips"],
                row["first"],
                row["joint"],
                round(time.monotonic() - t, 1),
                flush=True,
            )
