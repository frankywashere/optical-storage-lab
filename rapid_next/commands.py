"""Record the simulated drive settings, comparing with a single pulse on the same seed."""

from core import np, P, W, SCR, save, band
from burst import SETTINGS, f

if __name__ == "__main__":
    rows = []
    for name in ("six", "repeat", "shifted"):
        _, rho, _, seed, count, _ = SETTINGS[name]
        for L, w in enumerate(W):
            c, plan, frame, single = band.configure(L, P, w, 1.25, 1, seed, count, 64)
            assert np.allclose(f.NOMINAL, [0.0125, 0.0125, 3.75])
            multiple = np.loadtxt(SCR / name / f"commands{L}.txt")
            assert np.all(multiple[:, 0] == 0) and (np.diff(multiple) > 0).all()
            for r in range(2):
                for k in range(1, 8):
                    base = single[r, k]
                    part = multiple[r, k]
                    rows.append(
                        dict(
                            name=name,
                            layer=L,
                            row_parity=r,
                            shade=k,
                            single=base,
                            six_each=part,
                            relative_power=part / base,
                            relative_energy=6 * part / base,
                        )
                    )
    save(rows, "commands")
    for k in ("relative_power", "relative_energy"):
        a = [r[k] for r in rows]
        print(k, min(a), max(a))
