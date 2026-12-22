"""Read the shortest prefix first. Retain verified packets. Include only actual reads in a replay."""

from readout import take, pilot, expected, SETTINGS
from core import OUT, SCR, P, W, g, sys, np, save, get_context, clues
from pathlib import Path
import tempfile
import shutil


def inspect_strip(d, model, predict, j, v, old, rounds):
    h = g.smart.infer(d, v)
    a, b, m, sd = d.model
    moved = g.translate(v, h)
    raw = d.initial(moved)[0][:, 0] * sd[d.rx.row, 0] + m[d.rx.row, 0]
    new = np.stack([g.centres(m[r], sd[r], raw[model[r]]) for r in range(2)])
    d.model = a, b, new, sd
    err, lik = d.initial(moved)
    out, hist = g.adjust.decode(
        d, j, err, lik, rounds=rounds, predictor=predict, prior=old
    )
    return out, h, len(hist) - 1


def run(tag, L, policy, read, labels, folder, keep=False, fft=False):
    fft = fft or tag == "turbo"
    w = W[L]
    ledger = []
    rows = {}
    good = [None] * 180
    for passes in policy:
        use = [j for j in range(20) if None in good[9 * j : 9 * j + 9]]
        if good.count(None) <= 3:
            break
        pilots = [g.retime(read(i, passes), P) for i in range(5)]
        d = g.fit(L, w, pilots, labels, (10, 40, 28), 1e-4)
        if fft:
            from fourier import convert

            convert(d)
        predictor = g.adjust.correction(d, pilots, labels, radius=4.2)
        model = [d.rx.frame.keep.ravel() & (d.rx.row == r) for r in range(2)]
        for j in use:
            obs = read(j + 5, passes)
            sl = slice(j * 9, j * 9 + 9)
            old = good[sl]
            b, h, iterations = inspect_strip(
                d, model, predictor, j, g.retime(obs, P), old, 12 if passes == 4 else 32
            )
            for i, u in enumerate(b):
                if u is not None:
                    assert (
                        len(u) == w + 4
                        and int.from_bytes(u[:4], "big") == L * 1000000 + j * 9 + i
                    )
                    assert old[i] is None or old[i] == u
            good[sl] = b
            missing = "".join(str(i) for i, u in enumerate(b) if u is None) or "-"
            ledger.append(
                dict(
                    layer=L,
                    j=j,
                    passes=passes,
                    extra=passes - rows.get(j, 0),
                    shift=h,
                    rounds=iterations,
                    before=9 - old.count(None),
                    after=9 - b.count(None),
                    missing=missing,
                )
            )
            rows[j] = passes
        print(
            tag, L, passes, "reads", len(use), "missing", good.count(None), flush=True
        )
    packets = [None if u is None else u[4:] for u in good]
    n = packets.count(None)
    if keep:
        (folder / f"decoded{L}.bin").write_bytes(
            b"".join(b"\x00" + bytes(w) if u is None else b"\x01" + u for u in packets)
        )
        save(ledger, f"{tag}/log{L}")
    if n > 3:
        # The repair helper reads only the final recorded averages for failed strips.
        highest = max(rows.values())
        signals = [read(i, highest) for i in range(5)] + [
            read(j + 5, rows[j]) for j in range(20)
        ]
        with tempfile.TemporaryDirectory() as temp:
            z = Path(temp)
            np.savez(z / f"optical{L}.npz", signals=signals, pilots=labels)
            group, packets, hist = clues.solve(tag, L, z, received=packets)
    else:
        hist = [n]
        group = g.slow_outer.decode(packets, 3, total=180, width=w)
    return group, packets, ledger, hist


def play(tag, L, policy, folder, fft=False):
    with np.load(folder / f"passes{L}.npz") as fp:
        labels = fp["known"]

        def read(i, n):
            return fp[f"r{i}_{n}"]

        return run(tag, L, policy, read, labels, folder, fft=fft)


def config(tag, source, slow):
    g.specs[tag] = (P, W, 1.25, slow, SETTINGS[source][3])


def test(job):
    src, tag, L, slow, policy = job
    config(tag, src, slow)
    folder = OUT / tag
    folder.mkdir(exist_ok=True)
    ks = sorted(set(policy))
    items = list(take(src, L, slow, ks, 20))
    used = {"known": pilot(src, L)}

    def read(i, n):
        key = f"r{i}_{n}"
        q = items[i][0][ks.index(n)]
        used[key] = q
        return q

    group, packets, log, hist = run(tag, L, policy, read, used["known"], folder, True)
    np.savez_compressed(folder / f"passes{L}.npz", **used)
    w = W[L]
    shutil.copyfile(SCR / src / f"file{L}.bin", folder / f"file{L}.bin")
    answers = expected(src, L)
    assert all(x is None or x == y for x, y in zip(packets, answers, strict=True))
    if group is not None:
        assert group == answers[:177]
    (folder / f"boost{L}.bin").write_bytes(
        b"".join(b"\x00" + bytes(w) if u is None else b"\x01" + u for u in packets)
    )
    (folder / f"clues{L}.txt").write_text(" ".join(map(str, hist)) + "\n")
    (folder / f"masks{L}.txt").write_text("".join(m + "\n" for _, _, m in items))
    assert sum(int(sl[[8, 16, 32, 48, 64].index(64)]) for _, sl, m in items) == 0
    print(
        "checked",
        tag,
        L,
        hist,
        sum(r["extra"] for r in log),
        group is not None,
        flush=True,
    )


CONFIGS = {
    "return5": ("shifted", 1, [8, 16, 32, 64]),
    "turbo": ("repeat", 1, [4, 6, 8, 16]),
    "sprint": ("repeat", 1, [4, 6, 8, 16]),
    "scout": ("six", 1, [4, 6, 8, 16]),
    "verify": ("repeat", 1, [8, 16, 32, 64]),
    "lean": ("six", 1, [8, 16, 32, 64]),
    "fast": ("six", 1, [16, 32, 64]),
    "fresh": ("repeat", 1, [16, 32, 64]),
}
if __name__ == "__main__":
    jobs = []
    for tag in sys.argv[2:]:
        src, slow, policy = CONFIGS[tag]
        jobs.extend((src, tag, L, slow, policy) for L in range(4))
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        pool.map(test, jobs, chunksize=1)
