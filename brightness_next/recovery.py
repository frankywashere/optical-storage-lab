"""Optically test one consecutive 118 + 2 packet group per configuration."""

from verify_levels import (
    PITCH,
    BASE,
    Base,
    path,
    MAP,
    probe,
    fmt,
    build_model,
    capture_payload,
    budget,
    base_info,
    mapping,
    np,
    run,
)
import slow_outer


def test(task):
    profile, mid, mode, seed = task
    plan = fmt(mid, profile, PITCH[profile], BASE[profile], False)
    assert path(MAP[mid], 8).exists()
    curves, clips = probe(plan, Base(3), seed, 0.03)
    bank, model, scores, c, slips = build_model(plan, mode, seed, curves)
    clips += c
    width = plan.size - 4
    source = np.random.default_rng([seed, 9111])
    truth = [source.bytes(width) for _ in range(118)]
    packets = slow_outer.encode(truth, parity=2, total=120, width=width)
    packets.extend(source.bytes(width) for _ in range(6))
    recv = []
    errors = wrong = 0
    for j in range(14):
        tx = [
            (plan.j * 1000000 + k).to_bytes(4, "big") + packets[k]
            for k in range(9 * j, 9 * j + 9)
        ]
        out, c, sl, e = capture_payload(plan, mode, seed, bank, model, tx, j)
        clips += c
        slips += sl
        errors += e
        for u, v in zip(tx, out):
            if len(recv) >= 120:
                break
            wrong += int(v is not None and v != u)
            recv.append(v[4:] if v is not None and v[:4] == u[:4] else None)
    assert len(recv) == 120
    result = slow_outer.decode(recv, parity=2, total=120, width=width)
    return [
        dict(
            **base_info(plan, profile, seed, mode, bank, scores),
            user=width,
            gb=budget(plan),
            files=120,
            exact=sum(v == u for u, v in zip(packets, recv)),
            wrong=wrong,
            erasures=recv.count(None),
            group_exact=int(result == truth),
            silent=int(result is not None and result != truth),
            group_bytes=width * 118,
            ber_all_126=errors / (126 * len(mapping(mode)[0])),
            clips=clips,
            slips=slips,
        )
    ]


if __name__ == "__main__":
    tests = [
        (profile, mid, mode, 2980000 + mid)
        for profile, mid in [("buffered", 152), ("stress", 275)]
        for mode in [(3, 3), (4, 4)]
    ]
    run("recovery", test, tests)
