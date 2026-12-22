"""Can the writer return to the same spiral row? Test extra pass-to-pass misregistration."""

from overlay import Exposure, collect, f, get_context, sys, np, W, P, SEED, g, save
from accelerate import render


def trial(job):
    L, offset, rho = job
    jitter = np.random.default_rng([416, L])

    def shifted(grid, ny, nx, s, pitch, dx, x, ps, ws, xs, ys, spacing):
        errors = jitter.normal(0, offset, (2, ny, 1))
        return render(
            grid,
            ny,
            nx,
            s,
            pitch,
            dx,
            x,
            ps,
            ws,
            xs + errors[0],
            ys + errors[1],
            spacing,
        )

    previous = f.stamp
    f.stamp = shifted
    try:
        # Identical public pilots, data and drift within the set of registration tests.
        s, k, t, sl = collect(L, 2, Exposure(6, rho, 1), 1, 8, seed=SEED)
    finally:
        f.stamp = previous
    hits = []
    for j, h, packets, history in g.recover(L, W[L], s, k, P, 1):
        assert all(
            x is None or x == y
            for x, y in zip(packets, t[j * 9 : j * 9 + 9], strict=True)
        )
        hits.append(history[0])
    print(job, hits, flush=True)
    return dict(
        layer=L,
        extra_nm=offset,
        correlation=rho,
        slips=sl,
        strip0=hits[0],
        strip1=hits[1],
        correct=sum(hits),
        total=18,
        wrong=0,
    )


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        # Both layers use the same label and error distributions across controls.
        jobs = [
            (L, s, rho)
            for s, rho in [(0, 0.0), (5, 0.0), (15, 0.0), (0, 0.5)]
            for L in (0, 2)
        ]
        save(pool.map(trial, jobs, chunksize=1), "registration")
