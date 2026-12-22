"""Fit and decode each layer without using the payload. Score only after the packet check."""

from spatial import (
    np as np,
    smart,
    adjust,
    fit,
    translate,
    save,
    WIDTHS,
    sys,
    retime,
    data,
    OUT as OUT,
    get_context,
)
from scenes import scene
from optical import IDS


def recover(
    L, w, s, k, span=(10, 40, 28), reg=1.0e-4, rounds=24, radius=4.2, static=False
):
    d = fit(L, w, s[:5], k, span, reg)
    predict = adjust.correction(d, s[:5], k, radius=radius)
    for j, v in enumerate(s[5:]):
        shift = smart.infer(d, v)
        moved = translate(v, shift)
        a, b, m, sd = d.model
        if static:
            d.model = a, b, d.mu, sd
        err, raw = d.initial(moved)
        out, h = adjust.decode(d, j, err, raw, rounds=rounds, predictor=predict)
        first = h[-1]
        if first < 9:
            d.model = a, b, (m if static else d.mu), sd
            err, raw = d.initial(moved)
            out, h = adjust.decode(
                d, j, err, raw, rounds=rounds, predictor=predict, prior=out
            )
        yield out, first, shift


def grade(tag, L, w, p, scale, slow, drift, seed, s, k, t, **kwargs):
    result = []
    for j, (out, first, shift) in enumerate(recover(L, w, s, k, **kwargs)):
        truth = t[j * 9 : j * 9 + 9]
        assert all(
            x is None
            or (
                x == y
                and len(x) == w + 4
                and int.from_bytes(x[:4], "big") == L * 1000000 + j * 9 + i
            )
            for i, (x, y) in enumerate(zip(out, truth, strict=True))
        )
        ok = 9 - out.count(None)
        misses = "".join(str(i) for i, x in enumerate(out) if x is None) or "-"
        result.append(
            dict(
                tag=tag,
                layer=L,
                pitch=p,
                width=w,
                noise=scale,
                slow=slow,
                drift=drift,
                seed=seed + IDS[L],
                strip=j,
                shift=shift,
                first=first,
                ok=ok,
                wrong=0,
                missing=misses,
            )
        )
        print(tag, L, j, first, ok, misses, flush=True)
    assert len(result) * 9 == len(t)
    return result


def trial(job):
    tag, L, w, p, scale, slow, drift, seed, count = job
    if (p, scale, slow, drift, seed, count, w) == (
        148,
        1.25,
        4,
        0,
        8820000,
        4,
        WIDTHS[L],
    ):
        s, k, t = data(L)
    else:
        s, k, t, sl = scene(L, p, scale, slow, seed, count, w, 24, drift)
        assert sl == 0
        s = [retime(x, p) for x in s]
    return grade(tag, L, w, p, scale, slow, drift, seed, s, k, t)


def run(cfg, workers, name):
    jobs = [
        (tag, L, w, *params)
        for tag, widths, *params in cfg
        for L, w in enumerate(widths)
    ]
    with get_context("spawn").Pool(workers) as pool:
        rows = sum(pool.map(trial, jobs, chunksize=1), [])
        save(rows, name)
        for tag, *_ in cfg:
            hits = [x["ok"] for x in rows if x["tag"] == tag]
            print(tag, sum(hits), len(hits) * 9)


if __name__ == "__main__":
    cfg = [
        ("combined", WIDTHS, 148, 1.25, 4, 0, 8820000, 4),
        ("longer", WIDTHS, 148, 1.25, 32, 0, 8820000, 4),
    ]
    run(cfg, int(sys.argv[1]), "combined")
