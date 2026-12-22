"""A complete calibration region per layer. All settings fixed before running."""

from optical import (
    configure,
    make,
    slots,
    BASE,
    scan,
    f,
    np,
    paired,
    OUT,
    CACHE,
    IDS,
    csv,
    sys,
    get_context,
    replace,
)
from smart import train, read
from pooling import slow_outer
import time

PITCH = 145
SCALE = 1.25
SLOW = 4
RAMP = 0.02
SEED = 8520000
REC = OUT / "record"
REC.mkdir(exist_ok=True)


def expose(plan, frame, bank, tx, c, j):
    step = j + 5
    rng = np.random.default_rng([c.seed, step])
    x, _ = f.fill(frame, None, rng)
    if j >= 0:
        for lane, sl in enumerate(frame.slices):
            g, k = slots(j, lane)
            raw = (plan.j * 1000000 + 9 * j + lane).to_bytes(4, "big") + tx[g][k]
            x[sl], _ = f.encoded(raw, 3)
    cmd = bank[np.arange(12)[:, None] % 2, x] * (
        1 if j < 0 else 1 + RAMP * (j + 1) / 360
    )
    off = 0 if j < 0 else np.random.default_rng([c.seed, step, 1173]).uniform(-10, 10)

    def twin(mask, d, radial=0):
        return [scan.optic(mask, d, off + sign * 25) for sign in (-1, 1)]

    f.optics = twin
    try:
        src, cl = f.write(plan, frame, x, cmd, rng)
    finally:
        f.optics = scan.optic
    assert cl == 0
    phase = np.random.default_rng([c.seed, step, 999]).uniform(
        -np.pi, np.pi, (1, 12, 1)
    )
    for rep in range(3):
        views = []
        slips = 0
        for i, a in enumerate(src):
            r = paired.FixedPhase(
                np.random.default_rng([c.seed, step, 1000 + i + 2 * rep]), phase
            )
            raw, d = paired.ordinary(replace(plan, looks=32), a, r, 0.03, 3)
            sig, loc, _ = f.align(raw, frame, plan.pitch)
            actual = d[:, :, frame.anchors * 4 + 2 * (len(f.MARK) - 1)]
            slips += int(np.count_nonzero(abs(loc - actual) > 2))
            views.append(sig.astype("f4"))
        yield np.stack(views), x if j < 0 else None, slips


def prepare(layer):
    w = BASE[layer]
    return configure(layer, PITCH, w, SCALE, SLOW, SEED, 360)


def task(job):
    L, start, end = job
    now = time.monotonic()
    c, plan, frame, bank = prepare(L)
    w = c.width
    _, tx = make(c.seed, w)
    signals = []
    known = []
    pilot_slips = 0
    for j in range(-5, 0):
        a, x, sl = next(expose(plan, frame, bank, tx, c, j))
        signals.append(a)
        known.append(x.astype("u1"))
        pilot_slips += sl
    dec = train(L, PITCH, w, signals, known)
    out = []
    for j in range(start, end):
        stream = expose(plan, frame, bank, tx, c, j)
        sig, _, sl = next(stream)
        b, left, shift, it = read(dec, j, PITCH, sig, matched=False)
        misses = b.count(None)
        extra = []
        for z in range(2):
            if None not in b:
                break
            a, _, more = next(stream)
            sl += more
            extra.append(a)
            new, _, _, loop = read(
                dec, j, PITCH, np.mean([sig, *extra], axis=0), matched=False
            )
            it += loop
            for idx, u in enumerate(new):
                if u is not None:
                    assert b[idx] is None or b[idx] == u
                    b[idx] = u
        for lane, u in enumerate(b):
            g, k = slots(j, lane)
            if u is not None:
                assert (
                    int.from_bytes(u[:4], "big") == L * 1000000 + 9 * j + lane
                    and u[4:] == tx[g][k]
                )
        out.append(
            (
                dict(
                    layer=L,
                    seed=c.seed,
                    width=w,
                    j=j,
                    drift=RAMP * (j + 1) / 360,
                    estimated=shift,
                    loops=it,
                    first_gap=left,
                    misses=misses,
                    extra=len(extra),
                    slips=sl,
                    missing="".join(str(i) for i, u in enumerate(b) if u is None)
                    or "-",
                ),
                b,
            )
        )
        if j < 2 or misses:
            np.savez_compressed(CACHE / f"run{L}_{j}.npz", obs=np.stack([sig, *extra]))
        if (j - start + 1) % 15 == 0:
            print(
                "done",
                L,
                start,
                j,
                "losses",
                sum(row["misses"] for row, b in out),
                sum(b.count(None) for row, b in out),
                "seconds",
                round(time.monotonic() - now),
                flush=True,
            )
    np.savez_compressed(CACHE / f"pilots{L}_{start}.npz", signals=signals, pilots=known)
    packed = np.frombuffer(
        b"".join(p if p is not None else bytes(w + 4) for row, b in out for p in b),
        dtype="u1",
    ).reshape(end - start, 9, w + 4)
    np.save(CACHE / f"survive{L}_{start}.npy", packed)
    table = [row for row, b in out]
    with (CACHE / f"rows{L}_{start}.csv").open("w") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    return L, start, end, pilot_slips


def combine(chunks):
    all_rows = []
    summary = []
    for L, w in enumerate(BASE):
        src, tx = make(SEED + IDS[L], w)
        got = [[None] * 180 for _ in range(18)]
        sections = sorted(a for a in chunks if a[0] == L)
        first = 0
        records = []
        for layer, start, end, ps in sections:
            assert first == start
            first = end
            with np.load(CACHE / f"pilots{L}_{start}.npz") as fp:
                if not start:
                    sig, k = fp["signals"], fp["pilots"]
                else:
                    assert np.array_equal(sig, fp["signals"]) and np.array_equal(
                        k, fp["pilots"]
                    )
            with (CACHE / f"rows{L}_{start}.csv").open() as fp:
                rows = list(csv.DictReader(fp))
            vals = np.load(CACHE / f"survive{L}_{start}.npy")
            for row, arr in zip(rows, vals, strict=True):
                j = int(row["j"])
                assert j == len(records)
                for lane, v in enumerate(arr):
                    g, k0 = slots(j, lane)
                    if str(lane) in row["missing"]:
                        assert not v.any()
                    else:
                        pkt = bytes(v)
                        assert (
                            int.from_bytes(pkt[:4], "big") == L * 1000000 + 9 * j + lane
                        )
                        got[g][k0] = pkt[4:]
                        assert got[g][k0] == tx[g][k0]
                records.append(row)
        assert first == 360
        repaired = [slow_outer.decode(row, parity=3, total=180, width=w) for row in got]
        assert all(a is None or a == b for a, b in zip(repaired, src, strict=True))
        good = 18 - repaired.count(None)
        summary.append(
            dict(
                layer=L,
                width=w,
                packets=3240,
                pilot_slips=ps,
                slips=sum(int(r["slips"]) for r in records),
                before_extra=3240 - sum(int(r["misses"]) for r in records),
                reads=sum(int(r["extra"]) for r in records),
                direct=3240 - sum(row.count(None) for row in got),
                groups=good,
                verified=good * 177 * w,
                wrong=0,
            )
        )
        all_rows.extend(records)
        print(summary[-1], flush=True)
        # Prefix signals and known calibration only. Reference bytes are kept separately.
        subset = {}
        for j in (0, 1):
            with np.load(CACHE / f"run{L}_{j}.npz") as fp:
                subset[f"strip{j}"] = fp["obs"]
        np.savez_compressed(REC / f"layer{L}.npz", signals=sig, pilots=k, **subset)
        (REC / f"original{L}.bin").write_bytes(
            b"".join(
                tx[slots(j, i)[0]][slots(j, i)[1]] for j in (0, 1) for i in range(9)
            )
        )
    for name, records in [("endurance", all_rows), ("recovery", summary)]:
        with (OUT / f"{name}.csv").open("w") as fp:
            wr = csv.DictWriter(fp, fieldnames=list(records[0]))
            wr.writeheader()
            wr.writerows(records)


if __name__ == "__main__":
    jobs = [(L, i, i + 90) for i in range(0, 360, 90) for L in range(4)]
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        chunks = pool.map(task, jobs, chunksize=1)
    combine(chunks)
