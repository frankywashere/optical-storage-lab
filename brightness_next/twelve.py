"""Symbol-level 8, 12 and 16 shade comparison on independent public strips."""

from verify_levels import (
    f,
    np,
    FRAME,
    HARD,
    BASE,
    PITCH,
    HERE,
    fmt,
    MAP,
    path,
    P,
    probe,
    Base,
    Levels,
    codebook,
)
from scipy.special import logsumexp
import csv
import time
import sys
from multiprocessing import get_context

ORDERS = (8, 12, 16)
TRAIN = 5
TEST = 2


def bank_for(curves, levels):
    target = (np.arange(1, levels) / (levels - 1)) ** 1.18
    bank = []
    for a in curves:
        y = np.maximum.accumulate(a)
        bank.append(np.r_[0.0, np.interp(target * min(0.16, y[-1]), y, P)])
    bank = np.array(bank)
    assert np.diff(bank).min() > 0
    if levels in (8, 16):
        assert np.array_equal(bank, codebook(curves, (levels.bit_length() - 1,) * 2))
    return bank


def train(rx, pilots, levels):
    """Same normalized linear and neighboring-mark fit as Levels, for arbitrary sizes."""
    keep = FRAME.keep.ravel()
    raw = [f.features(sig, rx, "wide") for sig, _ in pilots]
    labels = [x.ravel() for _, x in pilots]
    x = np.vstack(raw[:3])
    idx = np.tile(rx.row, 3)
    valid = np.tile(keep, 3)
    y = np.concatenate(labels[:3]) / (levels - 1) - 0.5
    coeff = []
    for row in (0, 1):
        k = (idx == row) & valid
        avg = x[k].mean(0)
        base = y[k].mean()
        coeff.append((avg, f.ridge(x[k] - avg, y[k] - base, 1.0e-5), base))
    z = [rx.linear(a, coeff) for a in raw[:3]]
    corr = f.ridge(
        np.vstack([f.adjacent(v, FRAME.shape) for v in z])[valid],
        (y - np.concatenate(z))[valid],
        1.0e-3,
    )
    z = np.concatenate([rx.refine(a, coeff, corr) for a in raw[3:]])
    out = []
    for row in (0, 1):
        k = np.tile(keep & (rx.row == row), len(raw) - 3)
        v = z[k]
        q = np.concatenate(labels[3:])[k]
        n = np.bincount(q, minlength=levels)
        assert n.min() > 0
        m = np.bincount(q, weights=v) / n
        sd = np.sqrt(np.bincount(q, weights=(v - m[q]) ** 2) / n).clip(0.002)
        out.append((m, sd))
    return coeff, corr, out


def trial(arg):
    profile, mid = arg
    plan = fmt(mid, profile, PITCH[profile], BASE[profile], False)
    assert path(MAP[mid], 8).exists()
    seed = 3610000 + mid
    curves, cl = probe(plan, Base(3), seed, 0.03)
    rx = Levels(FRAME)
    result = []
    for count in ORDERS:
        powers = bank_for(curves, count)
        pilots = []
        clips = cl
        slips = 0
        scores = []
        errors = []
        for j in range(TRAIN + TEST):
            rng = np.random.default_rng([seed, j])
            x = np.zeros(FRAME.shape, int)
            for i in FRAME.anchors:
                x[:, i : i + len(f.MARK)] = (f.MARK > 0) * (count - 1)
            x[FRAME.keep] = (rng.random(np.sum(FRAME.keep)) * count).astype(int)
            cmds = powers[np.arange(len(x))[:, None] % 2, x]
            signal, c = f.write(plan, FRAME, x, cmds, rng)
            clips += c
            raw, dt = f.capture(plan, signal, rng, 0.03, 3)
            sig, where, _ = f.align(raw, FRAME, plan.pitch)
            slips += int(
                np.sum(
                    np.abs(dt[:, :, FRAME.anchors * 4 + (len(f.MARK) - 1) * 2] - where)
                    > 2
                )
            )
            if j < TRAIN:
                pilots.append((sig, x))
                continue
            if j == TRAIN:
                coeff, corr, classes = train(rx, pilots, count)
            z = rx.refine(f.features(sig, rx, "wide"), coeff, corr).reshape(FRAME.shape)
            score = []
            misses = []
            for r, (m, sd) in enumerate(classes):
                k = FRAME.keep[r::2]
                v = z[r::2][k]
                label = x[r::2][k]
                ll = -0.5 * ((v[:, None] - m) / sd) ** 2 - np.log(sd)
                prob_log = ll[np.arange(len(v)), label] - logsumexp(ll, axis=1)
                score.append(np.log2(count) + np.mean(prob_log) / np.log(2))
                misses.append(int(np.sum(ll.argmax(1) != label)))
            scores.append(score)
            errors.append(misses)
        total = int(FRAME.keep.sum()) * TEST
        result.append(
            dict(
                profile=profile,
                mid=mid,
                layer=plan.j,
                pitch=plan.pitch,
                looks=plan.looks,
                levels=count,
                seed=seed,
                symbols=total,
                wrong_symbols=np.sum(errors),
                ser=np.sum(errors) / total,
                bits_per_site=np.mean(scores),
                groove_score=np.mean(scores, axis=0)[0],
                land_score=np.mean(scores, axis=0)[1],
                first_score=np.mean(scores[0]),
                second_score=np.mean(scores[1]),
                raw_alphabet_bits=np.log2(count),
                peak_g=powers[0, -1],
                peak_l=powers[1, -1],
                min_step=np.diff(powers).min(),
                clips=clips,
                slips=slips,
            )
        )
    return result


def audit():
    with (HERE / "twelve.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    for pr, mids in HARD.items():
        for m in ORDERS:
            group = [q for q in rows if q["profile"] == pr and int(q["levels"]) == m]
            assert sorted(int(q["mid"]) for q in group) == sorted(mids)
            for q in group:
                assert (
                    int(q["symbols"]) == 36720
                    and int(q["clips"]) == int(q["slips"]) == 0
                )
                assert float(q["min_step"]) > 0 and float(
                    q["bits_per_site"]
                ) <= np.log2(m)
                for k, l in (
                    ("groove_score", "land_score"),
                    ("first_score", "second_score"),
                ):
                    assert np.isclose(
                        (float(q[k]) + float(q[l])) / 2, float(q["bits_per_site"])
                    )
                assert np.isclose(
                    float(q["ser"]), int(q["wrong_symbols"]) / int(q["symbols"])
                )
            print(
                pr,
                m,
                "levels",
                sum(int(q["symbols"]) for q in group),
                "held-out sites",
                np.mean([float(q["bits_per_site"]) for q in group]),
                "bits per site",
                np.mean([float(q["ser"]) for q in group]),
                "symbol error fraction",
            )


if __name__ == "__main__":
    if "--check" not in sys.argv:
        jobs = [(profile, mid) for profile, ids in HARD.items() for mid in ids]
        start = time.monotonic()
        with (
            get_context("spawn").Pool(2) as pool,
            (HERE / "twelve.csv").open("w") as stream,
        ):
            for i, rows in enumerate(pool.imap(trial, jobs)):
                if not i:
                    log = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    log.writeheader()
                log.writerows(rows)
                stream.flush()
                print(
                    i + 1,
                    rows[0]["mid"],
                    round(time.monotonic() - start, 1),
                    [round(q["bits_per_site"], 4) for q in rows],
                    flush=True,
                )
    audit()
