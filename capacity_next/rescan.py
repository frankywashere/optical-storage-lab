"""Regenerate the original optical image once. Verify the original reading, then resample."""

from region_replay import read_strip, receiver
from pooling import np, scan, f, paired, slots, make, make_cases, HERE, OUT
from fine import nearby
import sys, csv
from multiprocessing import get_context


def capture(c, plan, frame, bank, tx, j):
    step = 5 + j
    rng = np.random.default_rng([c.seed, step])
    x, _ = f.fill(frame, None, rng)
    for lane, sl in enumerate(frame.slices):
        g, k = slots(j, lane)
        payload = (plan.j * 1000000 + 9 * j + lane).to_bytes(4, "big") + tx[g][k]
        x[sl], _ = f.encoded(payload, 3)
    cmd = bank[np.arange(len(x))[:, None] % 2, x]
    detune = np.random.default_rng([c.seed, step, 1173]).uniform(-10, 10)

    def generate(mask, d, radial=0):
        return [scan.optic(mask, d, detune + sign * 25) for sign in [-1, 1]]

    f.optics = generate
    try:
        sources, cl = f.write(plan, frame, x, cmd, rng)
    finally:
        f.optics = scan.optic
    assert cl == 0
    phase = np.random.default_rng([c.seed, step, 999]).uniform(
        -np.pi, np.pi, (1, 12, 1)
    )
    for rep in range(4):
        viewed = []
        for i, src in enumerate(sources):
            r = paired.FixedPhase(
                np.random.default_rng([c.seed, step, 1000 + i + 2 * rep]), phase
            )
            raw, _ = paired.ordinary(scan.replace(plan, looks=32), src, r, 0.03, 3)
            sig, _, _ = f.align(raw, frame, plan.pitch)
            viewed.append(sig.astype("f4"))
        yield np.stack(viewed)


def combine(out, b):
    for i, p in enumerate(b):
        if p is not None:
            assert out[i] is None or p == out[i]
            out[i] = p


def missing(b):
    return "".join(str(i) for i, p in enumerate(b) if p is None) or "-"


def trial(c):
    plan, frame, bank = scan.setup(c)
    _, tx = make(c.seed, c.width)
    root = HERE / "scratch" / str(c.seed)
    with np.load(root / "pilots.npz") as src:
        dec = receiver(plan.j, src["signals"], src["known"])
    rows = []
    for file in sorted(root.glob("strip*.npy"), key=lambda p: int(p.stem[5:])):
        j = int(file.stem[5:])
        dest = root / f"log{j}.csv"
        if dest.exists():
            with dest.open() as fh:
                rows.extend(list(csv.DictReader(fh)))
            continue
        sig = np.load(file)
        b = read_strip(dec, j, sig)
        if None not in b:
            continue
        row = dict(layer=plan.j, strip=j, first=missing(b))
        improved, steps = nearby(dec, j, sig, b)
        row.update(nearest=missing(improved), attempts=steps)
        final = b[:]
        scans = capture(c, plan, frame, bank, tx, j)
        assert np.array_equal(next(scans), sig), (
            "failed to regenerate original readings"
        )
        seen = [sig]
        for k in range(1, 4):
            if None in final:
                seen.append(next(scans))
                new = read_strip(dec, j, np.mean(seen, axis=0))
                combine(final, new)
            row[f"avg{k + 1}"] = missing(final)
        row["extra"] = len(seen) - 1
        combine(final, improved)
        row["either"] = missing(final)
        for i, p in enumerate(final):
            g, k = slots(j, i)
            assert p is None or p == tx[g][k]
        np.save(root / f"extra{j}.npy", np.stack(seen[1:]))
        with dest.open("w") as fh:
            w = csv.DictWriter(fh, fieldnames=list(row))
            w.writeheader()
            w.writerow(row)
        print(row, flush=True)
        rows.append(row)
    return rows


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        rows = sum(pool.map(trial, list(make_cases("candidate"))), [])
    with (OUT / "rereads.csv").open("w") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
