"""Use surviving bit confidence across interleaved groups with no extra optical passes."""

from area_rx import (
    np,
    OUT,
    HERE,
    P,
    W,
    g,
    fit,
    write_csv,
    slot,
    score,
    sys,
    get_context,
    outcome,
    csv,
)
from fast_strip import observe, decode as fast_decode
from rowfix import refine
from core import clues


def load(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def parse(path, L):
    w = W[L]
    z = path.read_bytes()
    assert len(z) % (9 * (w + 1)) == 0
    rows = []
    for h in range(0, len(z), w + 1):
        address = L * 1000000 + h // (w + 1)
        if h // (w + 1) % 9 == 0:
            rows.append([])
        data = z[h + 1 : h + 1 + w]
        assert z[h] == 1 or (z[h] == 0 and data == bytes(w))
        rows[-1].append(address.to_bytes(4, "big") + data if z[h] else None)
    return rows


def decisions(name, got):
    groups = [[None] * 180 for _ in range(len(got) // 20)]
    for j, row in enumerate(got):
        for lane, u in enumerate(row):
            a, b = slot(name, j, lane)
            groups[a][b] = None if u is None else u[4:]
    return groups


def savepack(p, got, L):
    p.write_bytes(
        b"".join(
            b"\0" + bytes(W[L]) if u is None else b"\1" + u[4:]
            for row in got
            for u in row
        )
    )


def repair(name, L, got, capture, levels, *, compiled=False):
    groups = decisions(name, got)
    hist = []

    def log(n):
        gaps = [row.count(None) for row in groups]
        hist.append(
            dict(
                step=n,
                gaps=sum(gaps),
                hardest=max(gaps),
                recoverable=sum(x <= 3 for x in gaps),
            )
        )
        print("repair", name, L, hist[-1], flush=True)
        return max(gaps)

    if log(-1) <= 3:
        return hist
    soft = np.zeros((len(got), 9, W[L] * 8))
    signals = {}
    last = {}
    train = {}
    labels = np.load(capture / f"label{L}.npy")
    for j, row in enumerate(got):
        if None not in row:
            continue
        for i in range(9):
            last[j, i] = slot(name, j, i)
        passes = levels[j // 2]
        if passes not in train:
            pilots = [np.load(capture / f"v{L}_{k}_{passes}.npy") for k in range(-5, 0)]
            train[passes] = refine(fit(L, pilots, labels))
        d, model, pred = train[passes]
        v = g.retime(np.load(capture / f"v{L}_{j // 2}_{passes}.npy"), P)
        if j % 2:
            v = np.roll(v, 12, axis=1)
        h, err, raw = observe(d, model, v)
        signals[j] = d, pred, err, raw
    for boost in (0, 4, 7, 11):
        hints = np.zeros_like(soft)
        if boost:
            data = np.zeros((len(groups), 180, W[L] * 8))
            for (j, i), (a, b) in last.items():
                data[a, b] = soft[j, i]
            proposed = {
                a: clues.propose(group, data[a]) * boost
                for a, group in enumerate(groups)
                if group.count(None) > 3
            }
            for (j, i), (a, b) in last.items():
                if a in proposed:
                    hints[j, i] = proposed[a][b]
        for j, (d, predict, err, raw) in signals.items():
            prev = got[j]
            if None not in prev:
                continue
            opts = dict(
                rounds=24 if not boost else 18,
                hint=hints[j] if boost else None,
                capture=None if boost else soft[j],
            )
            if compiled:
                guess, _ = fast_decode(
                    d, j, err, raw, predict=predict, old=prev, **opts
                )
            else:
                guess, _ = g.adjust.decode(
                    d, j, err, raw, predictor=predict, prior=prev, **opts
                )
            for i, u in enumerate(guess):
                assert prev[i] is None or prev[i] == u
                if u is not None:
                    assert int.from_bytes(u[:4], "big") == 1000000 * L + 9 * j + i
            got[j] = guess
        groups = decisions(name, got)
        if log(boost) <= 3:
            break
    return hist


def job(args):
    tag, L, stage = args
    name = "full" if tag.startswith("range") else "test"
    N = int(tag[-1])
    src = OUT / tag
    dest = OUT / (tag + "-" + stage)
    dest.mkdir(exist_ok=True)
    got = parse(src / f"packets{L}.bin", L)
    history = load(src / f"trials{L}.csv")
    if stage != "final":
        initial = sorted(set(int(r["reads"]) for r in history))[: int(stage)]
        history = [r for r in history if int(r["reads"]) in initial]
        for j, r in {int(r["j"]): r for r in history}.items():
            for i in range(9):
                if str(i) in r["gaps"]:
                    got[j][i] = None
            assert 9 - got[j].count(None) == int(r["correct"])
    levels = {int(r["j"]) // 2: int(r["reads"]) for r in history}
    hist = repair(name, L, got, HERE / "scratch" / tag, levels)
    write_csv(dest / f"gain{L}.csv", hist)
    savepack(dest / f"packets{L}.bin", got, L)
    y = outcome(name, L, got)
    if None not in y:
        (dest / f"recovered{L}.bin").write_bytes(b"".join(b"".join(x) for x in y))
    score(name, N, L, got, dest)


if __name__ == "__main__":
    tag, n, mode, *layers = sys.argv[1:]
    with get_context("spawn").Pool(int(n)) as pool:
        pool.map(
            job,
            [(tag, L, mode) for L in list(map(int, layers)) or range(4)],
            chunksize=1,
        )
