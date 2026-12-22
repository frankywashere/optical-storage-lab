"""Audit the codec, file counts, decisions and capacities independently from the optical run."""

from verify_levels import (
    MAP,
    BEST,
    FRAME,
    HERE,
    MODES,
    HARD,
    BASE,
    PITCH,
    Levels,
    encode,
    decode,
    mapping,
    f,
    np,
)
import csv
from collections import defaultdict
from math import pi, isclose
import sys


def rows(name):
    with (HERE / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def mode_of(q):
    return tuple(int(q[k]).bit_length() - 1 for k in ("groove", "land"))


def check_codec():
    rng = np.random.default_rng(3291)
    for mode in MODES:
        perm, mask = mapping(mode)
        assert len(perm) == 1020 * sum(mode) == mask.sum()
        for n in [460, 600, 680]:
            p = rng.bytes(n)
            x, bits = encode(p, mode)
            assert x.shape == (12, 170)
            for pty, b in enumerate(mode):
                assert x[pty::2].min() == 0 and x[pty::2].max() == 2**b - 1
            ll = (1.0 - 2.0 * bits.astype(float)) * 15
            assert decode(ll, mode, n) == p
            assert decode(ll, mode, n + 1) is None
            if mode[0] == mode[1]:
                y, c = f.encoded(p, mode[0])
                assert np.array_equal(x, y) and np.array_equal(bits, c)
    marks = np.zeros(FRAME.shape, int)
    for s in FRAME.slices:
        marks[s] += 1
    assert marks.max() == 1 and marks.sum() == 9 * 2040 and FRAME.shape == (12, 1620)
    # Validate the new eight-level receiver against the original on a random fixture.
    pilots = [
        (rng.uniform(0.4, 1.0, size=(12, 6480)), rng.integers(0, 8, size=FRAME.shape))
        for _ in range(5)
    ]
    old = f.Receiver(FRAME)
    new = Levels(FRAME)
    signal = rng.uniform(0.4, 1.0, size=(12, 6480))
    old_scores = old.margins(signal, old.fit(pilots))
    cube = new.cube(signal, new.train(pilots, (3, 3)), (3, 3))
    for s, v in zip(FRAME.slices, old_scores, strict=True):
        assert np.allclose(cube[s][mapping((3, 3))[1]], v, atol=1.0e-10, rtol=1.0e-10)
    print(
        "Uniform codec and 8-level receiver agree with previous versions. Both mixed codecs recover known bytes. Nine disjoint packet placements confirmed."
    )


def common(records):
    for q in records:
        m = mode_of(q)
        assert int(q["layer"]) == MAP[int(q["mid"])]["layer"]
        for p, side in enumerate(["groove", "land"]):
            table = [float(x) for x in q[side + "_table"].split()]
            assert (
                len(table) == 2 ** m[p]
                and table[0] == 0
                and np.diff(table).min() > 0
                and table[-1] <= 1.6
            )
        if "bits" in q:
            assert int(q["bits"]) == 1020 * sum(m)
        assert int(q["pitch_nm"]) == PITCH[q["profile"]]
        assert int(q["clips"]) == int(q["slips"]) == int(q["wrong"]) == 0
        assert 0 <= int(q["exact"]) <= int(q["files"])
        strips = int(q.get("group_strips", 127))
        sets = int(
            pi
            * (58**2 - 24**2)
            * 1.0e12
            / (160 * int(q["pitch_nm"]) * 12 * 1620 * strips)
        )
        gb = sets * 4 * 118 * 9 * int(q["user"]) / 1.0e9
        assert isclose(gb, float(q["gb"]), abs_tol=1e-8)


def screen():
    samples = rows("screen")
    common(samples)
    assert len(samples) == 96
    sums = defaultdict(list)
    for q in samples:
        assert int(q["mid"]) in HARD[q["profile"]]
        assert int(q["user"]) - BASE[q["profile"]] + 4 in [0, 40, 80]
        assert int(q["files"]) == 18
        sums[(q["profile"], int(q["user"]), mode_of(q))].append(q)
    assert len(sums) == 24
    for k, group in sorted(sums.items()):
        assert len(group) == 4 and {int(q["layer"]) for q in group} == set(range(4))
        print(
            "screen",
            k,
            sum(int(q["exact"]) for q in group),
            "/72",
            round(float(group[0]["gb"]), 3),
            "GB",
            round(np.mean([float(q["ber"]) for q in group]), 5),
            "raw BER",
        )


def holdout():
    samples = rows("holdout")
    assert len(samples) == 40
    common(samples)
    grouped = defaultdict(dict)
    for q in samples:
        assert int(q["mid"]) in BEST + [150] and int(q["files"]) == 36
        grouped[(q["profile"], q["mid"])][q["policy"]] = q
    assert len(grouped) == 10
    for (profile, mid), d in grouped.items():
        assert len(d) == 4 and int(mid) not in HARD[profile]
        chosen = tuple(
            4 if float(d["fixed16"][k]) - float(d["fixed8"][k]) > 0.10 else 3
            for k in ["pilot_g", "pilot_l"]
        )
        assert mode_of(d["adaptive"]) == chosen
        assert mode_of(d["rate8"]) == mode_of(d["fixed8"]) == (3, 3)
        assert mode_of(d["fixed16"]) == (4, 4)
        for policy, q in d.items():
            expected = {
                "fixed8": 127,
                "fixed16": 127,
                "rate8": 129,
                "adaptive": 135 + 6 * (chosen[0] != chosen[1]),
            }
            assert expected[policy] == int(q["group_strips"])
            add = 0
            if policy in ["adaptive", "rate8"]:
                base = 2.6 if profile == "buffered" else 2.12
                score = (float(q["pilot_l"]) + float(q["pilot_g"])) * 0.5 - 0.05 * (
                    sum(mode_of(q)) - 6
                )
                add = 20 * min(4, max(0, int((score - base) / 0.08)))
            assert int(q["user"]) == BASE[profile] - 4 + add
    for profile in HARD:
        for policy in ["fixed8", "fixed16", "rate8", "adaptive"]:
            cases = [
                group[policy]
                for (pr, mid), group in grouped.items()
                if pr == profile and int(mid) in BEST
            ]
            assert {int(q["layer"]) for q in cases} == set(range(4))
            other = grouped[(profile, "150")][policy]
            print(
                "holdout",
                profile,
                policy,
                sum(int(q["exact"]) for q in cases),
                "/144",
                round(sum(float(q["gb"]) for q in cases) / 4, 4),
                "GB",
                "users",
                ",".join(q["user"] for q in cases),
                "modes",
                ",".join(str(mode_of(q)) for q in cases),
                "plus #150",
                other["exact"],
                "/36",
                mode_of(other),
            )


def recovery():
    import slow_outer

    data = [bytes([i]) * 596 for i in range(118)]
    packets = slow_outer.encode(data, parity=2, total=120, width=596)
    for n in range(4):
        restored = slow_outer.decode(
            [None] * n + packets[n:], parity=2, total=120, width=596
        )
        assert restored == (data if n <= 2 else None)
    print("Outer code repaired one and two missing packets and rejected three.")
    samples = rows("recovery")
    assert len(samples) == 4
    common(samples)
    for r in samples:
        assert int(r["files"]) == 120 and int(r["erasures"]) == 120 - int(r["exact"])
        assert int(r["group_exact"]) == int(int(r["erasures"]) <= 2)
        assert int(r["silent"]) == 0 and int(r["group_bytes"]) == 118 * int(r["user"])
        print(
            "group", r["mid"], mode_of(r), r["exact"], "/120", "exact", r["group_exact"]
        )


if __name__ == "__main__":
    check_codec()
    screen()
    holdout()
    if "--short" not in sys.argv:
        recovery()
    print("All checks passed.")
