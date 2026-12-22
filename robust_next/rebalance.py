"""Run at the two original densities with extra protection transferred to layers 0 and 1."""

from groups import recover, scene, get_context, save, IDS, sys
from combined import WIDTHS

tests = [
    ("balanced", 148, (672, 668, 688, 692), 1.25, 0.02, 9920000),
    ("reset", 148, WIDTHS, 1.25, 0, 8820000),
    ("balanced_tight", 143, (680, 668, 676, 676), 1, 0.02, 9920000),
    ("target", 143, (716, 706, 730, 732), 1, 0, 9920000),
]


def run(job):
    tag, L, p, w, scale, drift, seed = job
    s, k, truth, sl = scene(L, p, scale, 32, seed, 4, w, 24, drift)
    assert sl == 0
    rows = []
    for j, h, b, hist in recover(L, w, s, k, p):
        assert all(
            a is None or a == t
            for a, t in zip(b, truth[9 * j : 9 * j + 9], strict=True)
        )
        print(tag, L, j, hist, flush=True)
        rows.append(
            dict(
                tag=tag,
                layer=L,
                pitch=p,
                width=w,
                noise=scale,
                slow=32,
                drift=drift,
                seed=seed + IDS[L],
                strip=j,
                shift=h,
                first=hist[0],
                ok=hist[-1],
                wrong=0,
                missing="".join(str(i) for i, x in enumerate(b) if x is None) or "-",
            )
        )
    return rows


if __name__ == "__main__":
    jobs = [
        (tag, L, p, w, scale, drift, seed)
        for tag, p, widths, scale, drift, seed in tests
        for L, w in enumerate(widths)
    ]
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        save(sum(pool.map(run, jobs, chunksize=1), []), "rebalance")
