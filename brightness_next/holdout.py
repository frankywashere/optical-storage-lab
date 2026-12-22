"""Select brightness independently on each row type using public pilots only."""

from verify_levels import (
    PITCH,
    BASE,
    BEST,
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
import sys

EIGHT = (3, 3)
SIXTEEN = (4, 4)


def decide(low, high):
    return tuple(4 if h - l > 0.10 else 3 for l, h in zip(low, high))


def payload(profile, mode, score):
    # Penalize the measured information in a noisier constellation before
    # applying a 20 byte staircase. Includes the 4-byte address.
    target = BASE[profile]
    quality = np.mean(score) - 0.1 * (np.mean(mode) - 3.0)
    floor = {"buffered": 2.60, "stress": 2.12}[profile]
    return target + 20 * max(0, min(4, int((quality - floor) / 0.08)))


def experiment(task):
    profile, mid, n, seed = task
    plan = fmt(mid, profile, PITCH[profile], BASE[profile], False)
    assert path(MAP[mid], 8).exists()
    curves, c = probe(plan, Base(3), seed, 0.03)
    # Fresh pilots for each alphabet. Write-once media cannot recycle the strips.
    learned = {
        k: build_model(plan, k, seed + (i + 1) * 100000, curves)
        for i, k in enumerate((EIGHT, SIXTEEN))
    }
    pick = decide(learned[EIGHT][2], learned[SIXTEEN][2])
    mixed = pick not in learned
    if mixed:
        learned[pick] = build_model(plan, pick, seed + 300000, curves)
    # Two probe strips, five training strips for each mode and one held-out
    # pilot per mode. One reserved strip describes the mode and packet size.
    options = [
        ("fixed8", EIGHT, BASE[profile], 2),
        ("fixed16", SIXTEEN, BASE[profile], 2),
        ("rate8", EIGHT, payload(profile, EIGHT, learned[EIGHT][2]), 4),
        (
            "adaptive",
            pick,
            payload(profile, pick, learned[pick][2]),
            10 + 6 * int(mixed),
        ),
    ]
    rows = []
    observed = {}
    for policy, mode, size, extra in options:
        plan = fmt(mid, profile, PITCH[profile], size, False)
        bank, model, scores, _, _ = learned[mode]
        if (mode, size) not in observed:
            errs = ok = wrong = clip = slip = 0
            for j in range(n):
                packets = [
                    (plan.j * 1000000 + 9 * j + k).to_bytes(4, "big")
                    + np.random.default_rng([seed, 90002, j, k]).bytes(size - 4)
                    for k in range(9)
                ]
                out, cl, sl, e = capture_payload(
                    plan, mode, seed, bank, model, packets, j
                )
                errs += e
                clip += cl
                slip += sl
                for u, v in zip(packets, out):
                    ok += int(u == v)
                    wrong += int(v is not None and u != v)
            observed[mode, size] = errs, ok, wrong, clip, slip
        errs, ok, wrong, clip, slip = observed[mode, size]
        tests = learned.values() if policy == "adaptive" else [learned[mode]]
        clip += c + sum(t[3] for t in tests)
        slip += sum(t[4] for t in tests)
        rows.append(
            dict(
                policy=policy,
                **base_info(plan, profile, seed, mode, bank, scores),
                user=size - 4,
                group_strips=125 + extra,
                gb=budget(plan, extra),
                bits=len(mapping(mode)[0]),
                files=9 * n,
                exact=ok,
                wrong=wrong,
                ber=errs / (9 * n * len(mapping(mode)[0])),
                clips=clip,
                slips=slip,
            )
        )
    return rows


def jobs():
    for profile in ("buffered", "stress"):
        for mid in BEST + [150]:
            yield profile, mid, 4, 2510000 + mid + 1000 * int(profile == "stress")


if __name__ == "__main__":
    run("holdout", experiment, jobs(), int(sys.argv[1]) if len(sys.argv) > 1 else 2)
