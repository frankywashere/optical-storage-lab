"""Direct multilevel extension of short-pulse thermal file test, with soft decoding."""

from reader import (
    np,
    ch,
    design,
    lookup,
    setting,
    stamp,
    observation,
    NX,
    NY,
    DS,
    NOMINAL,
    STRESS,
    save,
    sys,
    time,
)
from dataclasses import replace
from multiprocessing import get_context
import balance_ldpc as ecc
from functools import lru_cache
from struct import pack
from zlib import crc32

N = NX * NY


@lru_cache(None)
def labels(bits):
    i = np.arange(1 << bits)
    gray = i ^ (i >> 1)
    return np.argsort(gray), ((gray[:, None] >> np.arange(bits)) & 1).astype(bool)


@lru_cache(None)
def mix(b):
    return np.random.default_rng([468, b]).permutation(N * b)


def encoded(data, bits):
    head = pack(">I", len(data))
    u = head + pack(">I", crc32(head + data)) + data
    v = np.unpackbits(np.frombuffer(u, dtype="u1"))
    code = ecc.encode(v, N * bits)[mix(bits)]
    seq = labels(bits)[0][code.reshape(N, bits) @ (1 << np.arange(bits))]
    return seq.reshape(NY, NX), code


def decode(margins, bits, size):
    a = np.empty(N * bits)
    a[mix(bits)] = margins
    z = ecc.decode(a, 8 * (size + 8), 60)
    if z is None:
        return None
    buf = np.packbits(z).tobytes()
    if buf[:8] != pack(">II", size, crc32(buf[:4] + buf[8:])):
        return None
    return buf[8:]


def capture(d, duration, p, noise, seed, looks, dx, payload=0, other=None):
    rng = np.random.default_rng(seed)
    if payload:
        f = rng.bytes(payload)
        x, code = encoded(f, d.bits)
    else:
        f = code = None
        x = rng.integers(d.size, size=(NY, NX))
    power, width, pos = noise
    a, b, u, v = rng.normal(size=(4, NY, NX))
    table = lookup(duration, dx) if other is None else other[0]
    mask, clip = stamp(
        table,
        NY,
        NX,
        d.res,
        d.pitch,
        dx,
        x,
        p[x] * (1 + power * a),
        width * b,
        pos * u,
        pos * v,
    )
    if other is not None:
        mask *= other[1]
    return observation(d, mask, rng, looks), x, f, clip, code


def fit(d, pilots):
    rx = ch.train(d, records=pilots[:3])
    vals = np.concatenate([ch.estimate(d, rx, t[0]) for t in pilots[3:]])
    seq = np.concatenate([t[1].ravel() for t in pilots[3:]])
    centers = np.array([vals[seq == i].mean() for i in range(d.size)])
    sd = np.array([vals[seq == i].std() for i in range(d.size)]).clip(0.015)
    return rx, centers, sd


def reliability(d, receiver, s):
    rx, mean, sd = receiver
    z = ch.estimate(d, rx, s)
    ll = -0.5 * ((z[:, None] - mean) / sd) ** 2 - np.log(sd)
    e = np.exp(ll - ll.max(axis=1, keepdims=True))
    bits = labels(d.bits)[1]
    return (
        np.log(
            (1.0e-18 + np.einsum("ij,jk->ik", e, ~bits))
            / (1.0e-18 + np.einsum("ij,jk->ik", e, bits))
        )
        .ravel()
        .clip(-25.0, 25.0)
    )


def trial(job, other=None):
    (
        dur,
        base,
        cap,
        bits,
        gamma,
        pitch,
        payload,
        layer,
        test,
        count,
        seed,
        s,
        dx,
        looks,
    ) = job
    d = replace(design(pitch, layer, s), bits=bits)
    noise = dict(
        nominal=NOMINAL,
        stress=STRESS,
        power=(0.02, 0.01, 3.0),
        position=(0.01, 0.01, 6.0),
        timing=(0.01, 0.02, 3.0),
        extra_time=(0.01, 0.05, 3.0),
    )[test]
    if other is None:
        low, meta = setting(dur, base)
        top, maxmeta = setting(dur, cap)
    else:
        low, meta, top, maxmeta = other[2:]
    p = np.r_[0, low + (top - low) * np.linspace(0, 1, d.size - 1) ** gamma]
    start = seed + layer * 10000

    def rec(i, size):
        return capture(d, dur, p, noise, start + i, looks, dx, size, other)

    # Five public pilots can be shared among 120 patches at a cost of 4%.
    rx = fit(d, [rec(i, 0) for i in range(5)])
    successes = bad = errs = clipped = 0
    scores = []
    for i in range(count):
        trace, x, f, clip, code = rec(10 + i, payload)
        margin = reliability(d, rx, trace)
        errs += int(((margin < 0) != code).sum())
        scores.append(
            1 - np.mean(np.logaddexp(0.0, margin * (code * 2.0 - 1.0))) / np.log(2)
        )
        g = decode(margin, bits, payload)
        successes += int(g == f)
        bad += int(g != f and g is not None)
        clipped += clip
    # exact whole groups, separate layers assumed to have the same pitch
    from medium import PATH

    gb = int(PATH / 4 / (d.pitch * N * 125)) * 120 * payload * 4 / 1e9
    return dict(
        d_ns=dur,
        base=base,
        top=cap,
        bits=bits,
        gamma=gamma,
        pitch_nm=pitch,
        payload=payload,
        layer=layer,
        test=test,
        files=count,
        exact=successes,
        wrong=bad,
        bit_errors=errs,
        ber=errs / (count * bits * N),
        gmi=float(np.mean(scores)),
        clips=clipped,
        gb=gb,
        seed=start,
        res=s,
        dx=dx,
        looks=looks,
        power_first=meta["power_ratio"],
        power_last=maxmeta["power_ratio"],
        min_nm=meta["length_nm"],
    )


def run(name, jobs, workers=4):
    before = time.perf_counter()
    print(name, len(jobs), flush=True)
    with get_context("spawn").Pool(workers) as pool:
        rows = []
        for i, r in enumerate(pool.imap(trial, jobs, chunksize=2)):
            rows.append(r)
            if i % 100 == 0:
                print(i, round(time.perf_counter() - before, 1), flush=True)
    save(name + ".csv", rows)
    print("elapsed", time.perf_counter() - before, flush=True)


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "multi":
        run(
            name,
            [
                (dur, base, cap, bits, gamma, p, size, 2, "nominal", 3, 860000, 8, 5, 4)
                for dur in (1.0, 2.0, DS[-1])
                for base in ("nominal", 40)
                for cap in (135, 150)
                for bits, size in ((2, 430), (3, 620), (4, 780))
                for gamma in (1.0,)
                for p in (
                    105,
                    115,
                    120,
                    125,
                    130,
                    135,
                    140,
                    145,
                    150,
                    160,
                    170,
                    180,
                    190,
                    205,
                )
            ],
        )
    if name == "extend":
        run(
            name,
            [
                (dur, base, cap, bits, gamma, p, size, 2, "nominal", 4, 960000, 8, 5, 4)
                for dur in (2.0, DS[-1])
                for base in ("nominal", 20, 40)
                for cap in (165, 185, 210)
                for bits, size in ((3, 620), (4, 765))
                for gamma in (1.0, 0.87)
                for p in (
                    135,
                    140,
                    145,
                    150,
                    155,
                    160,
                    165,
                    170,
                    180,
                    190,
                    200,
                    210,
                    220,
                )
            ],
        )
    if name == "qualify":
        jobs = [
            (d, base, cap, bits, 1.0, p, size, j, case, 12, 1800000, 12, 5, 4)
            for d in (2.0, DS[-1])
            for base, cap, bits, case, pitches, sizes in [
                ("nominal", 210, 3, "nominal", [140, 145, 150], [620, 645, 660]),
                ("nominal", 185, 3, "nominal", [145, 150], [620]),
                ("nominal", 210, 4, "nominal", [160, 170, 180], [670, 700]),
                ("nominal", 210, 3, "stress", [145, 160], [620]),
                ("stress", 210, 3, "stress", [160, 180, 200], [470, 505]),
                ("stress", 185, 2, "stress", [135, 145, 155], [400, 420]),
            ]
            for p in pitches
            for size in sizes
            for j in range(4)
        ]
        run(name, jobs)
    if name == "holdout":
        plans = [
            ("nominal", 210, 3, 145, 660, "nominal", 120),
            ("nominal", 210, 3, 145, 660, "stress", 12),
            ("nominal", 210, 3, 140, 660, "nominal", 12),
            ("nominal", 210, 3, 145, 660, "power", 12),
            ("nominal", 210, 3, 145, 660, "position", 12),
            ("nominal", 210, 3, 145, 660, "timing", 12),
            ("stress", 210, 3, 160, 505, "stress", 120),
            ("stress", 210, 3, 160, 505, "nominal", 12),
            ("stress", 210, 3, 160, 550, "stress", 24),
            ("nominal", 210, 3, 145, 645, "nominal", 120),
        ]
        run(
            name,
            [
                (d, b, cap, k, 1.0, p, m, j, t, n, 6100000, 12, 5, 4)
                for d in (2.0, DS[-1])
                for b, cap, k, p, m, t, n in plans
                for j in range(4)
            ],
        )
    if name == "fine":
        plans = [
            ("nominal", 145, 660, "nominal"),
            ("stress", 160, 505, "stress"),
            ("nominal", 145, 645, "nominal"),
        ]
        run(
            name,
            [
                (d, b, 210, 3, 1.0, p, m, j, t, 16, 7100000, 20, 4, 4)
                for d in (2.0, DS[-1])
                for b, p, m, t in plans
                for j in range(4)
            ],
        )
    if name == "final":
        plans = [
            ("nominal", 210, 3, 145, 660, "nominal", 120),
            ("nominal", 210, 3, 145, 660, "stress", 24),
            ("nominal", 210, 3, 145, 660, "nominal", 120),
            ("stress", 210, 3, 160, 550, "stress", 120),
            ("stress", 210, 3, 160, 550, "nominal", 120),
            ("stress", 210, 3, 160, 505, "stress", 120),
            ("nominal", 210, 3, 140, 660, "nominal", 24),
        ]
        run(
            name,
            [
                (
                    2.0,
                    b,
                    cap,
                    k,
                    1.0,
                    p,
                    m,
                    j,
                    t,
                    n,
                    11100000,
                    12,
                    5,
                    1 if idx == 2 else 4,
                )
                for idx, (b, cap, k, p, m, t, n) in enumerate(plans)
                for j in range(4)
            ],
        )
