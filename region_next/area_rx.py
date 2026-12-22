"""Acquire noisy paired scans of an immutable simulated write, then decode without scoring data."""

from blocks import (
    np,
    sys,
    ROOT,
    HERE,
    P,
    W,
    g,
    scan,
    f,
    SEEDS,
    folder,
    slot,
    OUT,
    get_context,
    time,
)
from optical import Slower, paired

sys.path.insert(0, str(ROOT / "quick_next"))
from fast_strip import inspect_strip
import csv


def write_csv(file, rows):
    with file.open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Sensor:
    def __init__(self, name, N, L, slow=1):
        self.base = folder(name, N, L)
        self.seed = SEEDS[name] + g.IDS[L]
        self.N = N
        self.L = L
        self.plan = Slower(g.IDS[L], P, looks=1, res=12)
        object.__setattr__(self.plan, "factor", slow)
        self.slow = slow
        scan.select(14)
        self.frame = scan.Weave(3)
        self.labels = np.stack(
            [np.load(self.base / f"known{i}.npy") for i in range(-5, 0)]
        )
        self.sums = {}
        self.slips = 0

    def read(self, index, n):
        assert n % 2 == 0
        path = self.base / f"view{index}.npy"
        assert path.exists(), path
        views = np.load(path)
        if self.slow > 1:
            # Undo the prior electronic response and apply the response at slower speed.
            # The aperture factor stays fixed. The band-limited intensity never aliases.
            from scipy import fft

            d = self.plan.d
            freq = fft.rfftfreq(views.shape[-1], d.pitch / (4 * d.read_speed)) * 1000
            ratio = np.sqrt(
                (1 + (self.slow * freq / d.bandwidth) ** 4)
                / (1 + (freq / d.bandwidth) ** 4)
            )
            views = fft.irfft(fft.rfft(views) * ratio)
        phase = np.random.default_rng([self.seed, index + 5, 999]).uniform(
            -np.pi, np.pi, (1, 24, 1)
        )
        old, z = self.sums.get(index, (0, np.zeros_like(views)))
        assert old < n
        for side, v in enumerate(views):
            for order in range(old // 2, n // 2):
                r = paired.FixedPhase(
                    np.random.default_rng([self.seed, index + 5, 1000 + side, order]),
                    phase,
                )
                raw, d = paired.ordinary(self.plan, v, r, 0.03, 3)
                q, h, _ = f.align(raw, self.frame, P)
                actual = d[:, :, self.frame.anchors * 4 + 2 * (len(f.MARK) - 1)]
                self.slips += int(np.count_nonzero(abs(h - actual) > 2))
                z[side] += q
        self.sums[index] = (n, z)
        return (z / (n // 2)).astype("f4")

    def drop(self, ix):
        self.sums.pop(ix, None)


def fit(L, pilots, labels):
    scan.select(14)
    pil = [g.retime(s, P) for s in pilots]
    d = g.fit(L, W[L], pil, labels, (10, 40, 28), 1e-4)
    predict = g.adjust.correction(d, pil, labels, radius=4.2)
    del d.initial
    model = [d.rx.frame.keep.ravel() & (d.rx.row == r) for r in range(2)]
    return d, model, predict


def play(
    name,
    L,
    policy,
    read,
    labels,
    drop,
    *,
    limit=2,
    cap=180,
    correct_rows=False,
    callback=None,
):
    # A paired observation has 24 target rows, with strip A centered and strip B wrapped.
    count = 10 if name == "test" else cap
    ngrp = 1 if name == "test" else 18
    ledger = []
    clock = []
    got = [[None] * 9 for j in range(count * 2)]
    seen = [0] * count

    def missing():
        gaps = np.zeros(ngrp, int)
        for j, row in enumerate(got):
            for i in range(9):
                if row[i] is None:
                    gaps[slot(name, j, i)[0]] += 1
        return gaps

    for passes, rounds in policy:
        gaps = missing()
        if max(gaps) <= limit:
            break
        need = [
            j
            for j, row in enumerate(got)
            if any(
                u is None and gaps[slot(name, j, i)[0]] > limit
                for i, u in enumerate(row)
            )
        ]
        blocks = sorted(set(j // 2 for j in need))
        start = time.perf_counter()
        pilots = [read(i, passes) for i in range(-5, 0)]
        t = time.perf_counter()
        params = fit(L, pilots, labels)
        if correct_rows:
            from rowfix import refine

            params = refine(params)
        train = time.perf_counter() - t
        spent = acq = 0
        for a, k in enumerate(blocks):
            t = time.perf_counter()
            signal = read(k, passes)
            acq += time.perf_counter() - t
            t = time.perf_counter()
            aligned = g.retime(signal, P)
            for side in [0, 1]:
                j = k * 2 + side
                old = got[j]
                if None not in old:
                    continue
                im = aligned if not side else np.roll(aligned, 12, axis=1)
                b, h, n = inspect_strip(*params, j, im, old, rounds)
                for i, u in enumerate(b):
                    assert old[i] is None or u == old[i]
                    if u is not None:
                        assert (
                            len(u) == W[L] + 4
                            and int.from_bytes(u[:4], "big") == L * 1000000 + j * 9 + i
                        )
                got[j] = b
                ledger.append(
                    dict(
                        layer=L,
                        j=j,
                        reads=passes,
                        extra=passes - seen[k],
                        iterations=n,
                        shift=h,
                        previous=9 - old.count(None),
                        correct=9 - b.count(None),
                        gaps="".join(str(i) for i, u in enumerate(b) if u is None)
                        or "-",
                    )
                )
            seen[k] = passes
            if None not in got[2 * k] + got[2 * k + 1]:
                drop(k)
            spent += time.perf_counter() - t
            if (a + 1) % 30 == 0:
                print(
                    "progress",
                    L,
                    passes,
                    a + 1,
                    len(blocks),
                    sum(9 - row.count(None) for row in got),
                    round(spent, 1),
                    flush=True,
                )
        del params
        gaps = missing()
        clock.append(
            dict(
                layer=L,
                passes=passes,
                pairs=len(blocks),
                missing=int(sum(gaps)),
                max_loss=int(max(gaps)),
                recoverable=sum(gaps <= 3),
                train_s=round(train, 3),
                reader_s=round(spent, 3),
                sensor_s=round(acq, 3),
                elapsed_s=round(time.perf_counter() - start, 3),
            )
        )
        print("phase", clock[-1], flush=True)
        if callback is not None:
            callback(got, seen, passes, clock[-1])
    return got, ledger, clock


def outcome(name, L, got):
    w = W[L]
    groups = [[None] * 180 for _ in range(1 if name == "test" else 18)]
    for j, row in enumerate(got):
        for lane, u in enumerate(row):
            a, b = slot(name, j, lane)
            if u is not None:
                groups[a][b] = u[4:]
    return [g.slow_outer.decode(row, 3, total=180, width=w) for row in groups]


def schedule(name, N, tag, L):
    if tag == "range4":
        return [(14 if L == 1 else 24, 22), (32 if L == 1 else 48, 32), (96, 40)]
    if tag == "range5":
        return [(6 if L == 1 else 10, 16), (14 if L == 1 else 20, 24), (40, 32)]
    if tag == "range6":
        return [(4 if L == 1 else 8, 16), (10 if L == 1 else 14, 26), (26, 36)]
    if tag == "slow2":
        return [(96, 24), (192, 30)]
    if tag == "long3":
        return [(64, 26), (144, 36)]
    raise ValueError(tag)


def perform(job):
    name, N, L, tag, policy, limit = job
    save = OUT / tag
    save.mkdir(exist_ok=True, parents=True)
    sensor = Sensor(name, N, L, 16 if tag == "slow2" else 1)
    capture = HERE / "scratch" / tag
    capture.mkdir(exist_ok=True)
    np.save(capture / f"label{L}.npy", sensor.labels)

    def read(i, n):
        a = sensor.read(i, n)
        np.save(capture / f"v{L}_{i}_{n}.npy", a)
        return a

    got, ledger, clock = play(
        name,
        L,
        policy,
        read,
        sensor.labels,
        sensor.drop,
        limit=limit,
        correct_rows=tag in ("range5", "range6", "long3", "slow2"),
    )
    assert sensor.slips == 0, sensor.slips
    save_result(name, L, got, save, ledger, clock)
    score(name, N, L, got, save)


def save_result(name, L, got, save, ledger, clock):
    write_csv(save / f"trials{L}.csv", ledger)
    write_csv(save / f"times{L}.csv", clock)
    (save / f"packets{L}.bin").write_bytes(
        b"".join(
            b"\0" + bytes(W[L]) if u is None else b"\1" + u[4:]
            for row in got
            for u in row
        )
    )
    y = outcome(name, L, got)
    if None not in y:
        (save / f"recovered{L}.bin").write_bytes(b"".join(b"".join(x) for x in y))


def score(name, N, L, got, save):
    source = (folder(name, N, L) / "source.bin").read_bytes()
    (save / f"source{L}.bin").write_bytes(source)
    true, tx = g.make(SEEDS[name] + g.IDS[L], W[L])
    for j, row in enumerate(got):
        for i, u in enumerate(row):
            a, b = slot(name, j, i)
            assert u is None or u[4:] == tx[a][b]
    y = outcome(name, L, got)
    assert all(x is None or x == true[k] for k, x in enumerate(y))
    if None not in y:
        assert (save / f"recovered{L}.bin").read_bytes() == source
    print(
        "checked",
        name,
        N,
        L,
        "groups",
        len(y) - y.count(None),
        "of",
        len(y),
        flush=True,
    )


def jobs(name, N, tag, policy, limit=2):
    return [(name, N, L, tag, policy, limit) for L in range(4)]


if __name__ == "__main__":
    n, *args = sys.argv[1:]
    with get_context("spawn").Pool(int(n)) as pool:
        for pulses in map(int, args):
            pool.map(
                perform,
                jobs(
                    "test",
                    pulses,
                    "test" + str(pulses),
                    [(16, 18 if pulses > 2 else 8)],
                    3,
                ),
            )
