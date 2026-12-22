"""On persistent strip gaps, search near the estimated lateral displacement."""

from precision import SCRATCH, HERE, np, scan, setup, restore, Both, f, csv


def rescue(dec, j, sig, shift, b):
    counts = []
    for d in (0, -2, 2, -4, 4):
        if None in b:
            b, _ = restore(dec, j, sig, shift + d, b, 16)
        counts.append(9 - b.count(None))
    return b, counts


def check(name):
    scan.select(14)
    f.features = scan.combined
    with (HERE / f"{name}_long.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    out = []
    dec = None
    for r in rows:
        if int(r["improved"]) == 9:
            continue
        layer, j, seed, shift, size = [
            int(r[k]) for k in ("layer", "strip", "seed", "shift", "width")
        ]
        size += 4
        if dec is None or dec.layer != layer:
            with np.load(SCRATCH / f"{seed}.npz") as src:
                s, k = src["signals"], src["known"]
            dec = Both(s[:5], k, size)
            dec.layer = layer
            setup(dec, s[:5], k)
        old = (SCRATCH / f"base{seed}_{j}.bin").read_bytes()
        start = [
            old[i * size : (i + 1) * size] if str(i) not in r["gaps"] else None
            for i in range(9)
        ]
        final, counts = rescue(dec, j, s[5 + j], shift, start)
        assert counts[0] == int(r["improved"])
        original = (SCRATCH / f"{seed}.bin").read_bytes()
        wrong = sum(
            p is not None and p != original[(j * 9 + i) * size : (j * 9 + i + 1) * size]
            for i, p in enumerate(final)
        )
        assert wrong == 0
        print(seed, j, counts, flush=True)
        out.append(
            dict(
                stage=name,
                layer=layer,
                seed=seed,
                strip=j,
                shift=shift,
                centre=counts[0],
                minus2=counts[1],
                plus2=counts[2],
                minus4=counts[3],
                plus4=counts[4],
                wrong=wrong,
            )
        )
    return out


if __name__ == "__main__":
    rows = check("pilot") + check("fresh")
    with (HERE / "shifts.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
