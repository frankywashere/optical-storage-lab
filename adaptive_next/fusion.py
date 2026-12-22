"""Combine a pilot-selected packet size with interleaving and a joint read retry."""

from rate import (
    OUT,
    HERE,
    HARD,
    RATE,
    Weave,
    train,
    scan,
    panel,
    policy,
    pilot_score,
    f,
    run,
    setting,
    create,
)
import sys
from dataclasses import replace
import numpy as np

sys.path.insert(0, str(HERE.parent / "joint_next"))
from experiment import Joint


def recover(signals, labels, profile, base, *, retry=True):
    # Reader knows the format family, public pilots, and local packet positions.
    # Infer mode by trial decode on the first strip. No true width or answers are supplied.
    rx = f.Receiver(Weave(3))
    model = rx.fit(list(zip(signals[:5], labels, strict=True)))
    first = rx.margins(signals[5], model)
    width_id = None
    for lane, ll in enumerate(first):
        for mode, n in enumerate(RATE[profile]):
            u = f.decode(ll, 3, n + 4)
            if (
                u is not None
                and int.from_bytes(u[:4], "big") == (mode << 30) + base + lane
            ):
                width_id = mode
                break
        if width_id is not None:
            break
    if width_id is None and retry:
        # No packet in the initial strip passed. Retry the four legal rates with
        # the joint decoder, demanding consistent CRC and matching local address.
        candidates = []
        for mode, n in enumerate(RATE[profile]):
            _, _, out, _ = Joint(signals[:5], labels, n + 4).read(signals[5])
            if any(
                u is not None
                and int.from_bytes(u[:4], "big") == (mode << 30) + base + lane
                for lane, u in enumerate(out)
            ):
                candidates.append(mode)
        if len(candidates) == 1:
            width_id = candidates[0]
    if width_id is None:
        empty = [None] * ((len(signals) - 5) * 9)
        return -1, empty, empty
    decoder = Joint(signals[:5], labels, RATE[profile][width_id] + 4)
    simple = []
    combined = []
    for sig in signals[5:]:
        _, a, b, _ = decoder.read(sig)
        simple.extend(a)
        combined.extend(b)
    return width_id, simple, combined


def simulate(job):
    mid, profile, pitch, seed, n, save, *retry = job
    plan = replace(setting(mid, profile), pitch=pitch)
    frame = Weave(3)
    bank, pilots, cl = train(plan, frame, seed)
    score = min(pilot_score(f.Receiver(frame), pilots))
    mode = policy(profile, score)
    width = RATE[profile][mode]
    gb = frame.gb(replace(plan, size=width + 4), 2) * 118 / 120
    reference, tx = create(seed, width)
    signals = [p[0] for p in pilots]
    labels = np.stack([p[1] for p in pilots]).astype("u1")
    truth = []
    for j in range(n):
        rng = np.random.default_rng([seed, j + 5])
        x, _ = f.fill(frame, None, rng)
        for lane, sl in enumerate(frame.slices):
            u = ((mode << 30) + plan.j * 1000000 + 9 * j + lane).to_bytes(
                4, "big"
            ) + tx[lane][j]
            truth.append(u)
            x[sl], _ = f.encoded(u, 3)
        sig, clips, _ = scan(plan, frame, x, bank, rng)
        cl += clips
        signals.append(sig)
    # Same finite-precision inputs for both decoders and the saved example.
    signals = np.asarray(signals, dtype="f4")
    if save:
        target = OUT if save is True else OUT / save
        target.mkdir(exist_ok=True)
        np.savez_compressed(
            target / f"region{plan.j}.npz", signals=signals, known=labels
        )
        (target / f"region{plan.j}.bin").write_bytes(
            b"".join(u[4:] for u in truth[: 118 * 9])
        )
    observed, a, b = recover(
        signals, labels, profile, plan.j * 1000000, retry=bool(retry)
    )
    counts = [sum(u == v for u, v in zip(truth, ans, strict=True)) for ans in (a, b)]
    wrong = [
        sum(v is not None and v != u for u, v in zip(truth, ans, strict=True))
        for ans in (a, b)
    ]
    assert all(x is None or x == y for x, y in zip(a, b, strict=True))
    detail = {}
    if n == 120:
        import slow_outer

        for key, answer in [("basic", a), ("retry", b)]:
            received = [[None] * 120 for _ in range(9)]
            for k, u in enumerate(answer):
                if (
                    u is not None
                    and int.from_bytes(u[:4], "big")
                    == (observed << 30) + plan.j * 1000000 + k
                ):
                    received[k % 9][k // 9] = u[4:]
            restored = [
                slow_outer.decode(v, parity=2, total=120, width=width) for v in received
            ]
            good = sum(u == v for u, v in zip(reference, restored, strict=True))
            assert all(
                v is None or u == v for u, v in zip(reference, restored, strict=True)
            )
            detail[key + "_groups"] = good
            detail[key + "_losses"] = " ".join(str(v.count(None)) for v in received)
    return [
        dict(
            case=profile,
            mid=mid,
            layer=plan.j,
            seed=seed,
            pitch=pitch,
            score=score,
            mode=mode,
            detected=observed,
            width=width,
            gb_equiv=gb,
            packets=len(truth),
            first=counts[0],
            joint=counts[1],
            wrong0=wrong[0],
            wrong1=wrong[1],
            clips=cl,
            **detail,
        )
    ]


def cases(name):
    if name == "combined":
        for c, p in [
            ("nominal", 160),
            ("nominal", 155),
            ("stress", 170),
            ("stress", 160),
        ]:
            for m in HARD[c]:
                yield m, c, p, 1890000 + 1000 * (c == "stress") + m, 8, False
    elif name == "seek":
        for job in cases("combined"):
            if job[2] == 155:
                yield (*job, True)
    elif name == "limit":
        for c, p in [("nominal", 155), ("stress", 165)]:
            for m in HARD[c]:
                yield m, c, p, 1970000 + 1000 * (c == "stress") + m, 120, False, True
    elif name in ("split", "transfer"):
        # Fixed in advance from the first complete 155 nm trial. No per-model
        # retuning on new signals. Each layer uses its ordinary calibration.
        cs = ["nominal"] if name == "split" else ["nominal", "stress"]
        for c in cs:
            for m in HARD[c] if name == "split" else panel():
                p = (155, 155, 160, 160)[f.MAP[m]["layer"]] if c == "nominal" else 165
                seed = (
                    (2010000 if name == "split" else 2040000)
                    + 1000 * (c == "stress")
                    + m
                )
                yield m, c, p, seed, 120 if name == "split" else 4, False, True
    elif name == "record":
        for m, c, p, seed, n, _, _ in cases("split"):
            yield m, c, p, seed, n, "record", True
    elif name == "extra":
        for m in panel():
            for c, p in [("nominal", 160), ("stress", 170)]:
                yield m, c, p, 1910000 + 1000 * (c == "stress") + m, 4, False
    elif name == "replay":
        for m in (169, 185, 152, 255):
            yield m, "nominal", 160, 1930000 + m, 1, True
    else:
        raise ValueError(name)


if __name__ == "__main__":
    run(sys.argv[1], simulate, cases(sys.argv[1]), int(sys.argv[2]))
