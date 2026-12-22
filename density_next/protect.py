"""Actually write parity as optical data. Recover missing packets by strip position."""

import sys
import numpy as np
from packtest import f, fmt, select, launch
from probe import calibrate
import slow_outer

N = 120
K = 118
LANES = 9


def contents(seed, width):
    rng = np.random.default_rng([seed, 7082])
    raw = [[rng.bytes(width) for _ in range(K)] for _ in range(LANES)]
    return raw, [
        slow_outer.encode(row, parity=N - K, total=N, width=width) for row in raw
    ]


def restore(by_position, width):
    return [
        slow_outer.decode(row, parity=N - K, total=N, width=width)
        for row in by_position
    ]


def group(task):
    mid, profile, pitch, size, seed = task
    select(20)
    plan = fmt(mid, profile, pitch, size, False)
    frame = f.Frame(3)
    rx = f.Receiver(frame)
    width = size - 4
    powers, extra, clips = calibrate(plan, frame, "soft", seed, 0.03)
    assert extra == 2 and np.all(np.diff(powers, axis=1) > 0)
    truth, tx = contents(seed, width)
    recv = [[None] * N for _ in range(LANES)]
    pilots = []
    raw_errors = 0
    slips = 0
    low = 1.0
    wrong = 0
    for j in range(-5, N):
        rng = np.random.default_rng([seed, j + 5])
        x, _ = f.fill(frame, None, rng)
        if j >= 0:
            payload = []
            for lane, window in enumerate(frame.slices):
                packet = (plan.j * 1000000 + j * LANES + lane).to_bytes(4, "big") + tx[
                    lane
                ][j]
                x[window], bits = f.encoded(packet, 3)
                payload.append((packet, bits))
        cmd = powers[np.arange(len(x))[:, None] % 2, x]
        base, cl = f.write(plan, frame, x, cmd, rng)
        clips += cl
        samples, dt = f.capture(plan, base, rng, 0.03, 3)
        sig, where, strength = f.align(samples, frame, pitch)
        low = min(low, strength.min())
        true = dt[:, :, frame.anchors * 4 + (len(f.MARK) - 1) * 2]
        slips += int(np.sum(abs(where - true) > 2))
        if j < 0:
            pilots.append((sig, x))
            continue
        if j == 0:
            model = rx.fit(pilots)
        for lane, ((packet, bits), (out, ll)) in enumerate(
            zip(payload, rx.read(sig, model, size), strict=True)
        ):
            raw_errors += np.count_nonzero(bits != (ll < 0))
            if out is not None:
                wrong += int(packet != out)
                # A rejected/misaddressed packet is treated as a known erasure.
                if (
                    int.from_bytes(out[:4], "big")
                    == plan.j * 1000000 + j * LANES + lane
                ):
                    recv[lane][j] = out[4:]
    losses = [row.count(None) for row in recv]
    got = restore(recv, width)
    match = [row == origin for row, origin in zip(got, truth, strict=True)]
    silent = sum(
        row is not None and row != orig for row, orig in zip(got, truth, strict=True)
    )
    missing = " ".join(
        f"{lane}/{pos}"
        for lane, row in enumerate(recv)
        for pos, data in enumerate(row)
        if data is None
    )
    gb = frame.gb(plan, extra)
    print(
        profile,
        pitch,
        mid,
        "lost",
        losses,
        "recovered",
        sum(match),
        "of",
        LANES,
        flush=True,
    )
    return [
        dict(
            profile=profile,
            pitch=pitch,
            user=width,
            mid=mid,
            layer=plan.j,
            seed=seed,
            gb=gb,
            protected_gb=gb * K / N,
            packets=N * LANES,
            missing=sum(losses),
            max_in_lane=max(losses),
            ok_lanes=sum(match),
            bytes_checked=K * LANES * width,
            raw_ber=raw_errors / (6120 * N * LANES),
            wrong=wrong,
            silent=silent,
            low=low,
            slips=slips,
            clips=clips,
            erased=missing,
        )
    ]


def tasks(stage):
    if stage == "blocks":
        for mid in [140, 141, 152, 255]:
            yield mid, "buffered", 165, 600, 1300000 + mid
        for mid in [275, 269, 264, 256]:
            yield mid, "stress", 180, 460, 1310000 + mid
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    launch(sys.argv[1], group, tasks(sys.argv[1]), int(sys.argv[2]))
