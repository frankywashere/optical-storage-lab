"""Compare three feedback policies with the same simulated signals and frozen optics."""

import os, sys, csv, time
from pathlib import Path
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ["NUMBA_CACHE_DIR"] = str(HERE / "scratch" / "numba")
sys.path.insert(0, str(HERE.parent / "read_next"))
import scan
from scan import Case, Joint, f, np, HARD


def verified(dec, sig, base):
    packets = dec.read(sig)[2]
    return [
        p
        if p is not None and len(p) == 620 and int.from_bytes(p[:4], "big") == base + k
        else None
        for k, p in enumerate(packets)
    ]


def refresh(dec, sig, packets, original):
    # Extract the pilot-based latent value at a known shade. Only the
    # decoder output may supply labels for previously unknown marks.
    A, B, m, s = original
    idx = []
    x = []
    for i, p in enumerate(packets):
        if p is not None:
            idx.extend(dec.ids[i])
            x.extend(f.encoded(p, 3)[0].ravel())
    if not idx:
        return None
    z = dec.rx.refine(f.features(sig, dec.rx, "wide"), A, B)
    bins = dec.rx.row[idx] * 8 + np.asarray(x)
    count = np.bincount(bins, minlength=16)
    if min(count) < 40:
        return None
    estimate = (np.bincount(bins, weights=z[idx]) / count).reshape(2, 8)
    if np.min(np.diff(estimate, axis=1)) <= 0:
        return None
    return estimate


def center(dec, sig, original):
    A, B, m, s = original
    z = dec.rx.refine(f.features(sig, dec.rx, "wide"), A, B)
    ids = dec.ids.ravel()
    out = []
    for row in [0, 1]:
        actual = z[ids[dec.rx.row[ids] == row]]
        sd = (m[row].var() + (s[row] ** 2).mean()) ** 0.5
        out.append(actual.mean() + (m[row] - m[row].mean()) * (actual.std() / sd))
    return np.array(out)


def ingest(dec, signals, layer):
    original = dec.model
    A, B, m, s = original
    state = m.copy()
    state2 = m.copy()
    rows = []
    for j, sig in enumerate(signals):
        base = layer * 1000000 + 9 * j
        cache = {}

        def attempt(model):
            key = model.tobytes()
            if key not in cache:
                dec.model = (A, B, model, s)
                cache[key] = verified(dec, sig, base)
            return cache[key]

        stale = attempt(m)
        updated = attempt(state)
        feedback = attempt(state2)
        fallback = any(p is None for p in feedback)
        if fallback:
            alt = attempt(center(dec, sig, original))
            assert all(p is None or q is None or p == q for p, q in zip(feedback, alt))
            feedback = [p if p is not None else q for p, q in zip(feedback, alt)]
        for i, items in enumerate([updated, feedback]):
            estimate = refresh(dec, sig, items, original)
            if estimate is not None:
                if i == 0:
                    state = estimate
                else:
                    state2 = estimate
        rows.append((stale, updated, feedback, int(fallback)))
    dec.model = original
    return rows


def specs(stage):
    if stage == "screen":
        yield from [
            ("constant", 0),
            ("ramp", 1.0),
            ("ramp", 2.0),
            ("ramp", -2.0),
            ("step", 1.0),
        ]
    elif stage == "verify":
        yield from [("ramp", 3.0), ("ramp", -3.0), ("step", -1.0), ("step", 2.0)]
    elif stage == "hard":
        yield from [("step", -3.0), ("step", 5.0), ("step", -5.0)]


def make(c):
    plan, frame, bank = scan.setup(c)
    _, tx = scan.create(c.seed, 616)
    known = []
    pilots = []
    for j in range(5):
        rng = np.random.default_rng([c.seed, j])
        x, _ = f.fill(frame, None, rng)
        sig, cl, slip = scan.expose(c, plan, frame, x, bank, rng)
        assert not cl
        known.append(x)
        pilots.append(sig)
    return plan, frame, bank, tx, Joint(pilots, known, 620)


def simulate(task):
    stage, mid = task
    seed = {"screen": 4400000, "verify": 4500000, "hard": 4600000}[stage] + mid
    n = {"screen": 7, "verify": 8, "hard": 4}[stage]
    c = Case(mid, 155, 616, seed, n, 25, 64, marker=14, rule="0.70")
    plan, frame, bank, tx, dec = make(c)
    assert abs(frame.gb(plan, 2) * 118 / 120 - 379.96) < 0.01
    rows = []
    for profile, amount in specs(stage):
        signals = []
        truth = []
        diagnostic = []
        for j in range(n):
            rng = np.random.default_rng([seed, 5 + j])
            x, _ = f.fill(frame, None, rng)
            original = []
            for k, sl in enumerate(frame.slices):
                u = (plan.j * 1000000 + 9 * j + k).to_bytes(4, "big") + tx[k][j]
                original.append(u)
                x[sl], _ = f.encoded(u, 3)
            gain = amount * (j + 1) / n if profile == "ramp" else amount
            sig, cl, slip = scan.expose(
                c, plan, frame, x, bank * (1 + 0.01 * gain), rng
            )
            truth.append(original)
            signals.append(sig)
            diagnostic.append((gain, cl, slip))
        decoded = ingest(dec, signals, plan.j)
        for j, (cases, key, diag) in enumerate(
            zip(decoded, truth, diagnostic, strict=True)
        ):
            a, b, d, fallback = cases
            gain, cl, slips = diag
            exact = [
                sum(p == t for p, t in zip(items, key, strict=True))
                for items in (a, b, d)
            ]
            wrong = sum(
                p is not None and p != t
                for items in (a, b, d)
                for p, t in zip(items, key, strict=True)
            )
            rows.append(
                dict(
                    mid=mid,
                    layer=plan.j,
                    seed=seed,
                    pattern=profile,
                    end_pct=amount,
                    strip=j,
                    gain_pct=gain,
                    packets=9,
                    stale=exact[0],
                    refresh=exact[1],
                    retry=exact[2],
                    fallback=fallback,
                    wrong=wrong,
                    clips=cl,
                    slips=slips,
                )
            )
        print(
            stage,
            mid,
            profile,
            amount,
            [
                sum(r[k] for r in rows[-n:])
                for k in (
                    "stale",
                    "refresh",
                    "retry",
                    "fallback",
                    "wrong",
                    "clips",
                    "slips",
                )
            ],
            flush=True,
        )
    return rows


if __name__ == "__main__":
    start = time.monotonic()
    stage = sys.argv[1]
    with get_context("spawn").Pool(2) as pool, (HERE / f"{stage}.csv").open("w") as fp:
        for i, rows in enumerate(
            pool.imap(simulate, [(stage, m) for m in HARD["nominal"]])
        ):
            if i == 0:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            fp.flush()
            print(i + 1, round(time.monotonic() - start, 1), flush=True)
