"""A final read-only retry. Recalibrate from valid packets in the strip itself."""

from optical import np, BASE, OUT, CACHE, sys, make, slots, f, csv, get_context
from smart import train, precision, infer
from endurance import PITCH, SEED, IDS
from wavefit import retime
from recenter import relocate


def rescue(d, j, signals, packets):
    # Only the aligned observations and previously decoded survivors enter this routine.
    s = retime(np.mean(signals, axis=0), PITCH)
    shift = infer(d, s)
    a, b, m, sd = d.model
    out = packets[:]
    attempts = 0
    for delta in (0, -2, 2):
        r = shift + delta
        x = relocate(s, r)
        d.model = a, b, m, sd
        row = d.rx.row
        z = d.initial(x)[0][:, 0] * sd[row, 0] + m[row, 0]
        bins = []
        val = []
        for i, u in enumerate(out):
            if u is None:
                continue
            q = d.ids[i]
            bins.extend(row[q] * 8 + f.encoded(u, 3)[0].ravel())
            val.extend(z[q])
        count = np.bincount(np.asarray(bins, dtype=int), minlength=16)
        if count.min() < 40:
            break
        mu = (np.bincount(bins, weights=val) / count).reshape(2, 8)
        if np.min(np.diff(mu, axis=1)) <= 0:
            break
        d.model = a, b, mu, sd
        new, _ = precision.restore(d, j, s, r, out, 20)
        assert all(x is None or x == y for x, y in zip(out, new))
        out = new
        attempts += 1
        if None not in out:
            break
    return out, attempts


def task(pair):
    L, start = pair
    testfile = CACHE / f"rows{L}_{start}.csv"
    if not testfile.exists():
        return []
    with testfile.open() as fp:
        cases = [r for r in csv.DictReader(fp) if r["missing"] != "-"]
    if not cases:
        return []
    w = BASE[L]
    _, tx = make(SEED + IDS[L], w)
    raw = np.load(CACHE / f"survive{L}_{start}.npy")
    d = None
    rows = []
    for row in cases:
        j = int(row["j"])
        log = CACHE / f"check{L}_{j}.csv"
        if log.exists():
            with log.open() as fp:
                rows.extend(csv.DictReader(fp))
            continue
        if d is None:
            with np.load(CACHE / f"pilots{L}_{start}.npz") as fp:
                d = train(L, PITCH, w, fp["signals"], fp["pilots"])
        pkt = [
            bytes(v) if str(i) not in row["missing"] else None
            for i, v in enumerate(raw[j - start])
        ]
        with np.load(CACHE / f"run{L}_{j}.npz") as fp:
            signals = fp["obs"]
        out, n = rescue(d, j, signals, pkt)
        for i, p in enumerate(out):
            if p is None:
                continue
            g, k = slots(j, i)
            assert (
                int.from_bytes(p[:4], "big") == L * 1000000 + 9 * j + i
                and p[4:] == tx[g][k]
            )
        result = dict(
            layer=L,
            j=j,
            initial=row["missing"],
            after="".join(str(i) for i, v in enumerate(out) if v is None) or "-",
            attempts=n,
            wrong=0,
        )
        np.save(
            CACHE / f"enhance{L}_{j}.npy",
            np.stack([np.frombuffer(p or bytes(w + 4), dtype="u1") for p in out]),
        )
        with log.open("w") as fp:
            wr = csv.DictWriter(fp, fieldnames=list(result))
            wr.writeheader()
            wr.writerow(result)
        print(result, flush=True)
        rows.append(result)
    return rows


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        rows = sum(
            pool.map(task, [(L, i) for L in range(4) for i in range(0, 360, 90)]), []
        )
    with (OUT / "refine.csv").open("w") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
