"""Check both reference choices on the denser 441 GB trial with power drift."""

from smart import train, read
from optical import np, csv, CACHE, OUT
from edge import cases


def test():
    rows = []
    for tag, L, p, scale, seed, n, w, drift in cases():
        if tag != "joint":
            continue
        with np.load(CACHE / f"edge_{tag}_{L}.npz") as fp:
            s, k = fp["signals"], fp["pilots"]
        d = train(L, p, w, s, k)
        t = (CACHE / f"edge_{tag}_{L}.bin").read_bytes()
        for j, sig in enumerate(s[5:]):
            row = dict(layer=L, j=j)
            for method in ["old", "new"]:
                b, miss, shift, it = read(d, j, p, sig, matched=method == "new")
                for i, u in enumerate(b):
                    offset = (j * 9 + i) * (w + 4)
                    assert u is None or u == t[offset : offset + w + 4]
                row[method + "_shift"] = shift
                row[method + "_good"] = 9 - b.count(None)
            rows.append(row)
            print(row, flush=True)
    with (OUT / "reference.csv").open("w") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    test()
