"""End-to-end sensitivity sample with the 400.217 GB format and moving dual views."""

from renew import (
    HERE,
    np,
    f,
    HARD,
    scan,
    Case,
    csv,
    sys,
    time,
    get_context,
    center,
    refresh,
)

sys.path.insert(0, str(HERE.parent / "capacity_next"))
import pooling
from hybrid import Both
import paired


def read(dec, j, sig, mu):
    dec.strip = j
    a, b, _, std = dec.model
    dec.model = a, b, mu, std
    result = dec.read(sig)[2]
    return [
        u
        if u is not None
        and len(u) == dec.size
        and int.from_bytes(u[:4], "big") == dec.layer * 1000000 + j * 9 + i
        else None
        for i, u in enumerate(result)
    ]


def acquire(c, tx, pattern):
    plan, frame, bank = scan.setup(c)
    ref = []
    known = []
    truth = []
    data = []
    info = []
    for pos in range(-5, c.strips):
        j = pos if pos < 0 else 120 + pos
        rng = np.random.default_rng([c.seed, j + 5])
        x, _ = f.fill(frame, None, rng)
        pct = 0.0
        if pos >= 0:
            pct = {"steady": 0.0, "ramp": 3.0 * (pos + 1) / c.strips, "step": 2.0}[
                pattern
            ]
            pkts = []
            for k, sl in enumerate(frame.slices):
                g, z = pooling.slots(j, k)
                u = (plan.j * 1000000 + 9 * j + k).to_bytes(4, "big") + tx[g][z]
                x[sl], _ = f.encoded(u, 3)
                pkts.append(u)
            truth.append(pkts)
        sig, cl, slips = scan.expose(c, plan, frame, x, bank * (1 + pct * 0.01), rng)
        if pos < 0:
            assert cl == 0
            known.append(x)
            ref.append(sig)
        else:
            data.append(sig)
            delta = np.random.default_rng([c.seed, 5 + pos, 1173]).uniform(-10, 10)
            info.append((j, pct, cl, slips, delta))
    return np.stack(ref), np.stack(known), data, truth, info


def decode(dec, signals):
    initial = dec.model
    old = initial[2]
    recent = old
    reports = []
    for j, sig in enumerate(signals, start=120):
        stale = read(dec, j, sig, old)
        active = read(dec, j, sig, recent) if not np.array_equal(recent, old) else stale
        retry = any(p is None for p in active)
        if retry:
            alt = read(dec, j, sig, center(dec, sig, initial))
            assert all(a is None or b is None or a == b for a, b in zip(active, alt))
            active = [a if a is not None else b for a, b in zip(active, alt)]
        new = refresh(dec, sig, active, initial)
        if new is not None:
            recent = new
        reports.append((stale, active, int(retry), int(new is not None)))
    dec.model = initial
    return reports


def test(c):
    _, tx = pooling.make(c.seed, c.width)
    result = []
    dec = None
    for scenario in ["steady", "ramp", "step"]:

        def trial(spec):
            return dict(signal=acquire(spec, tx, scenario))

        scan.test = trial
        samples = paired.experiment((c, 25, "moving"))["signal"]
        ref, labels, data, truth, info = samples
        if dec is None:
            init = ref
            Both.layer = f.MAP[c.mid]["layer"]
            dec = Both(ref, labels, c.width + 4)
        else:
            assert np.array_equal(init, ref)
        observed = decode(dec, data)
        for (aa, bb, retry, update), key, (j, pct, cl, slips, delta) in zip(
            observed, truth, info, strict=True
        ):
            stale, active = [
                sum(p == q for p, q in zip(vals, key, strict=True)) for vals in (aa, bb)
            ]
            wrong = sum(
                p is not None and p != q
                for vals in (aa, bb)
                for p, q in zip(vals, key, strict=True)
            )
            result.append(
                dict(
                    layer=dec.layer,
                    mid=c.mid,
                    width=c.width,
                    seed=c.seed,
                    scenario=scenario,
                    j=j,
                    power_pct=pct,
                    offset_nm=delta,
                    packets=9,
                    stale=stale,
                    refreshed=active,
                    retry=retry,
                    update=update,
                    wrong=wrong,
                    clips=cl,
                    slips=slips,
                )
            )
        print(
            c.mid,
            scenario,
            [
                sum(row[k] for row in result[-c.strips :])
                for k in ("stale", "refreshed", "retry", "wrong", "clips", "slips")
            ],
            flush=True,
        )
    return result


if __name__ == "__main__":
    start = time.monotonic()
    cases = [
        Case(mid, 155, w, 4690000 + mid, 5, 25, 64, marker=14, rule="0.70")
        for mid, w in zip(HARD["nominal"], [632, 636, 616, 616])
    ]
    with get_context("spawn").Pool(2) as pool, (HERE / "expanded.csv").open("w") as fp:
        for i, rows in enumerate(pool.imap(test, cases)):
            if not i:
                writer = csv.DictWriter(fp, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            fp.flush()
            print(i, round(time.monotonic() - start, 1), flush=True)
