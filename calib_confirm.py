"""Fresh runs on preselected coatings, with byte ranking and extra parity."""

from contextlib import contextmanager
from dataclasses import replace
import sys
import numpy as np
import packet
from drive_channel import decide, estimate, train
from land500 import rotate
from calib_files import capture, getdata, execute, design, N
from calib_probe import ladder, from_ladder
from shape_parity import protection
import shape_verify


@contextmanager
def redundancy(count):
    check = shape_verify._CHECK
    with protection(count):
        try:
            shape_verify._CHECK = packet._CHECK
            yield
        finally:
            shape_verify._CHECK = check


def margins(d, z):
    # The bit least safe at a boundary is the one toggled there in Gray code.
    idx = np.arange(d.size)
    gray = idx ^ (idx >> 1)
    toggle = gray[1:] ^ gray[:-1]
    margin = np.column_stack(
        [
            np.abs(z[:, None] - (np.where(toggle == (1 << j))[0] + 0.5)).min(1)
            for j in range(d.bits)
        ]
    )
    return rotate(margin, -1)


def recover(d, rx, signal):
    z = estimate(d, rx, signal)
    margin = margins(d, z)
    bits = decide(d, z)
    files = []
    retries = []
    for stream, conf in zip(bits.T, margin.T):
        order = np.argsort(conf.reshape(-1, 8).min(1))
        for k in [0, *range(4, d.check + 1, 4)]:
            try:
                payload = (
                    packet.decode(stream)
                    if k == 0
                    else shape_verify.erased(stream, order[:k])
                )
                files.append(payload)
                retries.append(k)
                break
            except ValueError:
                pass
        else:
            files.append(None)
            retries.append(-1)
    return bits, files, retries


def adjust(d, checks, fine):
    return replace(
        d,
        check=checks,
        read_speed=d.read_speed if checks == 32 else d.speed,
        res=16 if fine else 8,
        dt=0.125 if fine else 0.25,
    )


def task(args):
    m, gb, start, n, checks, fine, noise = args
    d = replace(adjust(design(gb, m["layer"]), checks, fine), noise=noise)
    with redundancy(d.check):
        measure = ladder(d, m, start)
        p, goals = from_ladder(d, measure)
        rx = train(d, records=[capture(d, m, p, start + 1)])
        trials = []
        for seed in range(start + 2, start + 2 + n):
            signal, _, original, true_bits = capture(d, m, p, seed)
            bits, files, tries = recover(d, rx, signal)
            trials.append(
                dict(
                    seed=seed,
                    ok=original == files,
                    hard=original == files and max(tries) == 0,
                    retries=tries,
                    errors=int((bits != true_bits).sum()),
                )
            )
    return dict(
        id=m["id"],
        layer=d.layer,
        base=gb,
        gb=d.gb,
        rate=d.rate,
        checks=d.check,
        resolution=d.res,
        noise=noise,
        n=n,
        passes=sum(r["ok"] for r in trials),
        hard=sum(r["hard"] for r in trials),
        ber=sum(r["errors"] for r in trials) / (n * d.bits * N),
        payload=n * d.bits * (243 - d.check),
        trials=trials,
    )


def closest():
    data = getdata()
    return [
        min((m for m in data if m["layer"] == layer), key=lambda q: q["score"])
        for layer in range(4)
    ]


def main(name):
    if name == "repeat":
        # New 48 payloads & two fresh calibration patches per layer. The
        # closest two-speed fit in each layer is selected without file data.
        tasks = [
            (m, gb, 15_000_000 + 100_000 * m["layer"] + gb * 100, 48, c, False, 0.01)
            for m in closest()
            for gb in (180, 225)
            for c in (32, 64)
        ]
    if name == "check":
        tasks = [
            (m, gb, 17_000_000 + 100_000 * m["layer"] + gb * 100, 8, c, fine, noise)
            for m in closest()
            for gb in (180, 225)
            for c in (32, 64)
            for fine, noise in [(True, 0.01), (False, 0.02)]
        ]
    if name == "population":
        tasks = [
            (m, gb, 19_000_000 + 100_000 * m["layer"] + gb * 100, 3, 64, False, 0.01)
            for m in getdata()
            for gb in (180, 225)
        ]
    rows = execute(tasks, name, task)
    for gb in (180, 225):
        for c in [32, 64]:
            for noise in [0.01, 0.02]:
                sub = [
                    r
                    for r in rows
                    if r["base"] == gb and r["noise"] == noise and r["checks"] == c
                ]
                if not sub:
                    continue
                print(
                    gb,
                    c,
                    noise,
                    round(sub[0]["gb"], 3),
                    round(sub[0]["rate"], 3),
                    sum(r["hard"] for r in sub),
                    sum(r["passes"] for r in sub),
                    sum(r["n"] for r in sub),
                    sum(r["passes"] == r["n"] for r in sub),
                    len(sub),
                    flush=True,
                )


if __name__ == "__main__":
    main(sys.argv[1])
