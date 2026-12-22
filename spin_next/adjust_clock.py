"""Compare practical clock recovery on the 2x observations, without true timing offsets."""

from test_speed import HERE, trial, g, get_context, csv

orig = g.retime


def test(job):
    L, win, reg = job
    g.retime = lambda sig, p: orig(sig, p, win=win, reg=reg)
    try:
        return trial((L, 2, 1, 0, 1, f"w{win}_r{reg}"))
    finally:
        g.retime = orig


if __name__ == "__main__":
    with get_context("spawn").Pool(3) as pool, (HERE / "clock.csv").open("w") as fp:
        w = None
        for win, reg in [
            (768, 0.012),
            (384, 0.06),
            (768, 0.06),
            (1152, 0.03),
            (384, 0.003),
        ]:
            for rows in pool.map(test, [(L, win, reg) for L in [0, 1, 2, 3]]):
                if not w:
                    w = csv.DictWriter(fp, fieldnames=rows[0])
                    w.writeheader()
                w.writerows(rows)
            fp.flush()
