"""Compare decoding strategies on exactly the same simulated recordings."""

from optical import f, np, scan, Both, screen, sys, OUT, get_context, csv
from wavefit import load, retime
from paired_channel import neighbors


def features64(sig, d, mode):
    return scan.combined(sig.astype(float), d, mode)


def wide(sig, d, mode):
    cols = []
    for view in sig:
        a = np.sqrt(np.maximum(view.astype(float), 0))
        for i in range(-5, 6):
            z = neighbors(a, d, i)
            edge = 22 if abs(i) <= 2 else 16
            cols.extend(
                np.roll(z, k, axis=1)[:, ::4].ravel() for k in range(-edge, edge + 1, 2)
            )
    return np.stack(cols, axis=1)


def prepare(sig, pitch, mode):
    return sig if mode in ("base", "only64", "onlywide") else retime(sig, pitch)


def reader(layer, s, k, w, mode):
    scan.select(14)
    f.features = dict(
        base=scan.combined,
        phase=scan.combined,
        exact=features64,
        wide=wide,
        only64=features64,
        onlywide=wide,
    )[mode]
    d = Both(s, k, w + 4)
    d.layer = layer
    return d


def packets(dec, j, sig):
    dec.strip = j
    return dec.read(sig)[2]


def test(job):
    (tag, args), mode = job
    L, p, scale, slow, seed, n, w = args
    raw, k, t = load(tag, L)
    s = [prepare(ss, p, mode) for ss in raw]
    d = reader(L, s[:5], k, w, mode)
    out = [u for j, v in enumerate(s[5:]) for u in packets(d, j, v)]
    answers = [t[i : i + w + 4] for i in range(0, len(t), w + 4)]
    assert all(x is None or x == y for x, y in zip(out, answers, strict=True))
    good = len(out) - out.count(None)
    print(tag, L, mode, good, flush=True)
    return dict(
        scenario=tag,
        layer=L,
        pitch=p,
        width=w,
        scale=scale,
        slow=slow,
        seed=seed + scan.HARD["nominal"][L],
        mode=mode,
        total=len(out),
        good=good,
        wrong=0,
    )


def run(cases, name, cpus):
    with get_context("spawn").Pool(cpus) as pool:
        rows = pool.map(test, cases, chunksize=1)
    with (OUT / (name + ".csv")).open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "controls":
        run(
            [
                (job, mode)
                for mode in ("only64", "onlywide")
                for job in screen()
                if job[0] in ("noise", "tighter")
            ],
            "controls",
            int(sys.argv[1]),
        )
        sys.exit(0)
    run(
        [
            (job, mode)
            for mode in ("exact", "base", "wide")
            for job in screen()
            if job[0] in ("noise", "tighter", "steady")
        ],
        "compare",
        int(sys.argv[1]),
    )
