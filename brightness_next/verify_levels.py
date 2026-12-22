"""Matched, framed alternatives to eight levels, using only measured power calibration."""

import os, sys, time, csv
from pathlib import Path
from functools import lru_cache
from multiprocessing import get_context
from struct import pack
from zlib import crc32

HERE = Path(__file__).resolve().parent
for k in (
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
):
    os.environ[k] = "1"
os.environ["NUMBA_CACHE_DIR"] = str(HERE / ".jit")
sys.path.insert(0, str(HERE.parent / "density_next"))
from packtest import f, fmt
from weave import Weave, Base
from probe import P, probe, select
from thermal import path, MAP, BEST as BEST
import thermal
import balance_ldpc as ecc
import numpy as np

FRAME = Weave(3)
HARD = {"buffered": [140, 141, 152, 255], "stress": [275, 269, 264, 256]}
PITCH = {"buffered": 165, "stress": 170}
BASE = {"buffered": 600, "stress": 460}
MODES = [(3, 3), (4, 4), (4, 3), (3, 4)]
L = 12
W = 170

# Use existing shared tables read-only when present. In extracted copies,
# build the needed thermal tables locally with the "warm" command.
if (HERE / "cache").exists():
    thermal.OUT = HERE


def warm():
    thermal.OUT = HERE
    for i in sorted(set(sum(HARD.values(), []) + BEST + [150])):
        thermal.build((i, 8))


@lru_cache(None)
def mapping(mode):
    width = np.repeat(np.tile(mode, L // 2), W)
    bits = int(width.sum())
    mask = (np.arange(4) < width[:, None]).reshape(L, W, 4)
    perm = np.random.default_rng(
        [468, bits // (L * W) if mode[0] == mode[1] else bits]
    ).permutation(bits)
    return perm, mask


def encode(data, mode):
    perm, mask = mapping(mode)
    head = pack(">I", len(data))
    raw = head + pack(">I", crc32(head + data)) + data
    code = ecc.encode(np.unpackbits(np.frombuffer(raw, dtype="u1")), len(perm))[perm]
    m = np.zeros(mask.shape, dtype="u1")
    m[mask] = code
    syms = np.empty((L, W), int)
    for p, b in enumerate(mode):
        syms[p::2] = f.labels(b)[0][m[p::2] @ (1 << np.arange(4))]
    return syms, code


def decode(ll, mode, size):
    perm, _ = mapping(mode)
    m = np.empty_like(ll)
    m[perm] = ll
    raw = ecc.decode(m, (size + 8) * 8, 60)
    if raw is None:
        return None
    buf = np.packbits(raw).tobytes()
    if buf[:8] != pack(">II", size, crc32(buf[:4] + buf[8:])):
        return None
    return buf[8:]


def codebook(curves, mode):
    bank = []
    for curve, b in zip(curves, mode):
        z = np.maximum.accumulate(curve)
        n = (1 << b) - 1
        values = np.r_[
            0, np.interp(min(z[-1], 0.16) * (np.arange(1, n + 1) / n) ** 1.18, z, P)
        ]
        assert np.all(np.diff(values) > 0)
        bank.append(values)
    if mode == (3, 3):
        assert np.allclose(np.array(bank), select(curves, "soft"))
    return bank


class Levels(f.Receiver):
    def train(self, pilots, mode):
        keep = self.frame.keep.ravel()
        raw = [f.features(sig, self, "wide") for sig, _ in pilots]
        labels = [x.ravel() for _, x in pilots]
        hi = (1 << np.array(mode)) - 1
        x = np.vstack(raw[:3])
        idx = np.tile(self.row, 3)
        valid = np.tile(keep, 3)
        y = np.concatenate(labels[:3]) / hi[idx] - 0.5
        coeff = []
        for row in (0, 1):
            k = (idx == row) & valid
            avg = x[k].mean(0)
            base = y[k].mean()
            coeff.append((avg, f.ridge(x[k] - avg, y[k] - base, 1.0e-5), base))
        z = [self.linear(a, coeff) for a in raw[:3]]
        corr = f.ridge(
            np.vstack([f.adjacent(v, self.frame.shape) for v in z])[valid],
            (y - np.concatenate(z))[valid],
            1.0e-3,
        )
        out = []
        z = np.concatenate([self.refine(a, coeff, corr) for a in raw[3:]])
        for row, b in enumerate(mode):
            k = np.tile(keep & (self.row == row), len(raw) - 3)
            v = z[k]
            q = np.concatenate(labels[3:])[k]
            n = np.bincount(q, minlength=1 << b)
            assert n.min() > 0
            m = np.bincount(q, weights=v) / n
            sd = np.sqrt(np.bincount(q, weights=(v - m[q]) ** 2) / n).clip(0.002)
            out.append((m, sd))
        return coeff, corr, out

    def cube(self, sig, model, mode):
        coeff, corr, learned = model
        z = self.refine(f.features(sig, self, "wide"), coeff, corr).reshape(
            self.frame.shape
        )
        cube = np.zeros((*self.frame.shape, 4))
        for row, b in enumerate(mode):
            m, sd = learned[row]
            ll = -0.5 * ((z[row::2, :, None] - m) / sd) ** 2 - np.log(sd)
            e = np.exp(ll - ll.max(axis=2, keepdims=True))
            lab = f.labels(b)[1]
            cube[row::2, :, :b] = np.log(
                (1.0e-18 + np.einsum("ijk,kl->ijl", e, ~lab))
                / (1.0e-18 + np.einsum("ijk,kl->ijl", e, lab))
            )
        return cube.clip(-25, 25)


def pilot_score(cube, patterns, mode):
    score = []
    for row, b in enumerate(mode):
        k = FRAME.keep[row::2]
        bits = f.labels(b)[1][patterns[row::2][k]]
        ll = cube[row::2, :, :b][k]
        score.append(
            b
            - np.mean(np.logaddexp(0, ll * np.where(bits, 1.0, -1.0)).sum(1))
            / np.log(2)
        )
    return score


def channel(plan, mode, bank, rng, packets=None):
    # Sample a complete public pattern even on a data strip so that mechanical
    # error draws from this section of the RNG stream are paired across modes.
    x = np.zeros(FRAME.shape, int)
    cmds = np.empty_like(x, float)
    for p, b in enumerate(mode):
        for i in FRAME.anchors:
            x[p::2, i : i + len(f.MARK)] = (f.MARK > 0) * ((1 << b) - 1)
    for j, s in enumerate(FRAME.slices):
        y = rng.integers(0, 1 << 16, size=(L, W))
        for p, b in enumerate(mode):
            y[p::2] >>= 16 - b
        if packets is not None:
            y = packets[j][0]
        x[s] = y
    for p in (0, 1):
        cmds[p::2] = bank[p][x[p::2]]
    base, cl = f.write(plan, FRAME, x, cmds, rng)
    raw, dt = f.capture(plan, base, rng, 0.03, FRAME.span)
    sig, where, _ = f.align(raw, FRAME, plan.pitch)
    slips = int(
        np.sum(np.abs(dt[:, :, FRAME.anchors * 4 + (len(f.MARK) - 1) * 2] - where) > 2)
    )
    return sig, x, cl, slips


def build_model(plan, mode, seed, curves):
    rx = Levels(FRAME)
    bank = codebook(curves, mode)
    pilots = []
    clips = slips = 0
    for j in range(6):
        sig, x, cl, sl = channel(plan, mode, bank, np.random.default_rng([seed, j]))
        clips += cl
        slips += sl
        if j < 5:
            pilots.append((sig, x))
        else:
            model = rx.train(pilots, mode)
            cube = rx.cube(sig, model, mode)
            scores = pilot_score(cube, x, mode)
    return bank, model, scores, clips, slips


def capture_payload(plan, mode, seed, bank, model, packets, j):
    enc = [encode(p, mode) for p in packets]
    sig, _, cl, sl = channel(
        plan, mode, bank, np.random.default_rng([seed, j + 6]), enc
    )
    cube = Levels(FRAME).cube(sig, model, mode)
    out = []
    errs = 0
    for window, (x, code) in zip(FRAME.slices, enc, strict=True):
        ll = cube[window][mapping(mode)[1]]
        out.append(decode(ll, mode, plan.size))
        errs += np.count_nonzero((ll < 0) != code)
    return out, cl, sl, errs


def budget(plan, extra=2):
    return FRAME.gb(plan, extra) * 118 / 120


def base_info(plan, profile, seed, mode, bank, scores):
    return dict(
        profile=profile,
        mid=plan.mid,
        layer=plan.j,
        seed=seed,
        pitch_nm=plan.pitch,
        looks=plan.looks,
        groove=1 << mode[0],
        land=1 << mode[1],
        pilot_g=scores[0],
        pilot_l=scores[1],
        pilot_mean=np.mean(scores),
        peak_g=bank[0][-1],
        peak_l=bank[1][-1],
        gap_min=min(np.diff(k).min() for k in bank),
        groove_table=" ".join(f"{v:.7f}" for v in bank[0]),
        land_table=" ".join(f"{v:.7f}" for v in bank[1]),
    )


def screen(arg):
    profile, mid, modes, sizes, n, seed = arg
    plan = fmt(mid, profile, PITCH[profile], sizes[0], False)
    assert path(MAP[mid], 8).exists()
    curves, c = probe(plan, Base(3), seed, 0.03)
    rows = []
    for mode in modes:
        bank, model, scores, clips, slips = build_model(plan, mode, seed, curves)
        for size in sizes:
            plan = fmt(mid, profile, PITCH[profile], size, False)
            errs = ok = wrong = 0
            clip = clips + c
            slip = slips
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
            rows.append(
                dict(
                    **base_info(plan, profile, seed, mode, bank, scores),
                    user=size - 4,
                    gb=budget(plan),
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


def jobs(stage):
    if stage == "screen":
        for profile, ids in HARD.items():
            for mid in ids:
                b = BASE[profile]
                yield (profile, mid, MODES, [b, b + 40, b + 80], 2, 1960000 + mid)
    else:
        raise KeyError(stage)


def run(name, fn, tasks, workers=2):
    start = time.monotonic()
    tasks = list(tasks)
    assert 1 <= workers <= 2
    with (
        get_context("spawn").Pool(workers) as pool,
        (HERE / (name + ".csv")).open("w") as stream,
    ):
        for i, rows in enumerate(pool.imap(fn, tasks)):
            if i == 0:
                log = csv.DictWriter(stream, fieldnames=list(rows[0]))
                log.writeheader()
            log.writerows(rows)
            stream.flush()
            print(
                i + 1,
                len(tasks),
                round(time.monotonic() - start, 1),
                rows[0]["mid"],
                [(q["groove"], q["land"], q["user"], q["exact"]) for q in rows],
                flush=True,
            )


if __name__ == "__main__":
    if sys.argv[1] == "warm":
        warm()
    else:
        run(sys.argv[1], screen, jobs(sys.argv[1]))
