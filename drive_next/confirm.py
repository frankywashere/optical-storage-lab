"""Apply the strongest primary-screen recipe to new seeds and count payload errors."""

from tune import (
    HERE,
    WIDTHS,
    MENU,
    IDS,
    csv,
    np,
    retime,
    fit,
    score,
    get_context,
    captures,
    smart,
    translate,
    centres,
)
from spatial import adjust


def rank():
    with (HERE / "screen.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    scores = {}
    for key in MENU:
        subset = [float(r["gmi"]) for r in rows if r["name"] == key]
        assert len(subset) == 4
        if key != "base":
            scores[key] = sum(subset) / len(subset)
    return max(scores, key=scores.get)


def compare(job):
    L, name = job
    seed = 17470000
    w = WIDTHS[L]
    s, k, t, sl = captures(L, name, 2, seed)
    pilots = [retime(q, 143) for q in s[:5]]
    d = fit(L, w, pilots, k, (10, 40, 28), 1.0e-4)
    predict = adjust.correction(d, pilots, k, radius=4.2)
    valid = d.rx.frame.keep.ravel()
    row = d.rx.row
    results = []
    for j, sig in enumerate(s[5:]):
        v = retime(sig, 143)
        shift = smart.infer(d, v)
        a, b, m, sd = d.model
        moved = translate(v, shift)
        raw = d.initial(moved)[0][:, 0] * sd[row, 0] + m[row, 0]
        new = np.stack(
            [centres(m[r], sd[r], raw[valid & (row == r)]) for r in range(2)]
        )
        d.model = a, b, new, sd
        er, lik = d.initial(moved)
        post = np.full((9, w * 8), np.nan)
        out, _ = adjust.decode(
            d, j, er, lik, rounds=32, weight=0.9, predictor=predict, capture=post
        )
        assert np.isfinite(post).all()
        truth = t[9 * j : 9 * j + 9]
        assert all(u is None or u == x for u, x in zip(out, truth, strict=True))
        actual = np.unpackbits(
            np.frombuffer(b"".join(u[4:] for u in truth), dtype="u1")
        ).reshape(post.shape)
        errors = (actual != (post < 0)).sum(1)
        assert all(b is None or n == 0 for b, n in zip(out, errors, strict=True))
        mask = "".join("0" if u is None else "1" for u in out)
        gmi = score(lik, d, truth)
        results.append(
            dict(
                name=name,
                L=L,
                mid=IDS[L],
                seed=seed + IDS[L],
                width=w,
                j=j,
                shift=shift,
                slips=sl,
                gmi=gmi,
                mask=mask,
                correct=mask.count("1"),
                bits=actual.size,
                errors=errors.sum(),
                bad=0,
            )
        )
    print(
        name,
        L,
        "GMI",
        np.mean([r["gmi"] for r in results]),
        "matches",
        sum(r["correct"] for r in results),
        "errors",
        sum(r["errors"] for r in results),
        flush=True,
    )
    return results


if __name__ == "__main__":
    key = rank()
    print("Selected", key, flush=True)
    with get_context("spawn").Pool(2) as pool, (HERE / "check.csv").open("w") as fp:
        for j, rows in enumerate(
            pool.imap(compare, [(L, k) for L in (1, 3) for k in ("base", key)])
        ):
            if j == 0:
                wr = csv.DictWriter(fp, fieldnames=list(rows[0]))
                wr.writeheader()
            wr.writerows(rows)
            fp.flush()
