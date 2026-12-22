"""Create one reproducible signal capture and verify file recovery without a source."""

from levels import np, fit, design, replace, capture, decode, reliability, NOMINAL
from formation import OUT
from coatings import powers, best, ch, MODELS
from adaptive import A, E
import sys


def make():
    for j in range(4):
        m = best(j)
        b, c, k, p, size = A if j < 3 else E
        cfg = replace(design(p, j, 12), bits=k)
        tab = np.load(OUT / "cache" / f"mdl_{m['id']}_2.00000000_8.npy", mmap_mode="r")
        other = (tab, -m["field"] / ch.coefficient(j, 0.0).real)
        first, _, last, _ = powers(m, 2.0, b, c)
        levels = np.r_[0, np.linspace(first, last, (1 << k) - 1)]

        def read(i, n):
            return capture(
                cfg, 2.0, levels, NOMINAL, 14100000 + 10000 * j + i, 4, 8, n, other
            )

        pilots = [read(i, 0) for i in range(5)]
        obs, x, data, clip, code = read(10, size)
        assert not clip
        np.savez_compressed(
            OUT / f"trace{j}.npz",
            training=np.stack([r[0] for r in pilots]),
            public=np.stack([r[1] for r in pilots]),
            signal=obs,
        )
        (OUT / f"source{j}.bin").write_bytes(data)


def tuned_examples():
    from broad import thermal_table, selected

    for j, mid in enumerate((169, 185, 150, 255)):
        m = next(x for x in MODELS if x["id"] == mid)
        assert m["layer"] == j
        d, dx, _, broad, scale, table, coef = thermal_table(m, "confirm")
        a, b = selected(m, d, broad)
        levels = np.r_[0, np.linspace(a / scale, b / scale, 3)]
        for p in (145, 150):
            cfg = replace(design(p, j, 12), bits=2)

            def read(i, n):
                return capture(
                    cfg,
                    d,
                    levels,
                    NOMINAL,
                    260000000 + mid * 100000 + 10000 * j + i,
                    4,
                    dx,
                    n,
                    (table, coef),
                )

            pilots = [read(i, 0) for i in range(5)]
            obs, x, data, clip, code = read(10, 425)
            assert not clip
            np.savez_compressed(
                OUT / f"tuned{p}_{j}.npz",
                pitch_nm=p,
                training=np.stack([r[0] for r in pilots]),
                public=np.stack([r[1] for r in pilots]),
                signal=obs,
            )
            (OUT / f"tuned{p}_{j}.bin").write_bytes(data)
            assert recover(j, OUT / f"tuned{p}_{j}.npz") == data


def recover(j, path):
    b, c, k, p, size = A if j < 3 else E
    with np.load(path) as record:
        if "pitch_nm" in record:
            p, k, size = int(record["pitch_nm"]), 2, 425
        cfg = replace(design(p, j, 12), bits=k)
        model = fit(cfg, list(zip(record["training"], record["public"])))
        result = decode(reliability(cfg, model, record["signal"]), k, size)
        if result is None:
            raise ValueError("unrecoverable")
        return result


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
    elif sys.argv[1] == "tuned":
        tuned_examples()
    else:
        j = int(sys.argv[1])
        buf = recover(j, sys.argv[2])
        with open(sys.argv[3], "xb") as f:
            f.write(buf)
