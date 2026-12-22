"""Use the stronger reader on tighter spacing and on degraded writes."""

from optical import ROOT, BASE, CACHE, store, np, sys, csv, OUT, get_context, IDS
from wavefit import load
from band import train
from wavecompare import packets

sys.path.insert(0, str(ROOT.parent / "precision_next"))
import precision


def measure(d, v, j, pilots, known, expand=True):
    b = packets(d, j, v)
    original = b.count(None)
    if original and expand:
        if not hasattr(d, "prec_nb"):
            precision.setup(d, pilots, known)
        shift = d.estimates[-1]
        if v.shape[1] == 12:
            b = precision.restore(d, j, v, shift, b, 16)[0]
        else:
            from band import translate

            original_reloc = precision.relocate
            precision.relocate = translate
            try:
                b = precision.restore(d, j, v, shift, b, 16)[0]
            finally:
                precision.relocate = original_reloc
    return b, 9 - original


def trial(job):
    tag, args = job
    L, p, scale, slow, seed, n, w = args
    store(job)
    s, k, t = load(tag, L)
    with np.load(CACHE / f"{tag}_{L}.npz") as fp:
        sl = int(fp["slips"])
    d, data = train(s, k, L, p, w)
    from wavefit import retime

    pilots = []
    out = []
    before = 0
    for j, sig in enumerate(data):
        b = packets(d, j, sig)
        before += 9 - b.count(None)
        if None in b:
            if not pilots:
                pilots = [retime(q, p) for q in s[:5]]
                precision.setup(d, pilots, k)
            b = precision.restore(d, j, sig, d.estimates[-1], b, 16)[0]
        out.extend(b)
    truth = [t[i : i + w + 4] for i in range(0, len(t), w + 4)]
    assert all(a is None or a == b for a, b in zip(out, truth, strict=True))
    total = len(out)
    score = total - out.count(None)
    print("decoded", tag, L, before, score, total, flush=True)
    return dict(
        tag=tag,
        layer=L,
        pitch=p,
        scale=scale,
        slow=slow,
        width=w,
        seed=seed + IDS[L],
        total=total,
        regular=before,
        correct=score,
        wrong=0,
        slips=sl,
    )


def cases():
    for name, p, scale, slow, widths in [
        ("grid145_1_1p25", 145, 1.25, 1, BASE),
        ("grid150_4_1p25", 150, 1.25, 4, BASE),
        ("grid140_4_1", 140, 1, 4, BASE),
        ("tall", 148, 1, 4, (664, 672, 648, 648)),
        ("robust", 145, 1.25, 4, BASE),
        ("grid124_4_1", 124, 1, 4, BASE),
        ("grid150_1_1p25", 150, 1.25, 1, BASE),
    ]:
        for L, w in enumerate(widths):
            yield name, (L, p, scale, slow, 7250000, 3, w)


def run(jobs, fn, name, workers):
    with get_context("spawn").Pool(workers) as pool:
        rows = pool.map(fn, list(jobs), chunksize=1)
    with (OUT / (name + ".csv")).open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    run(cases(), trial, "challenge", int(sys.argv[1]))
