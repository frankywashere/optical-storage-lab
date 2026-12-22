"""Recheck the offset reference on every first-pass miss and two prefix strips per layer."""

from optical import np, BASE, CACHE, OUT, csv, make, slots, IDS, sys, get_context
from smart import train, read
from endurance import PITCH, SEED
from wavefit import retime


def test(L):
    w = BASE[L]
    _, tx = make(SEED + IDS[L], w)
    with np.load(CACHE / f"pilots{L}_0.npz") as src:
        d = train(L, PITCH, w, src["signals"], src["pilots"])
    rows = []
    for file in sorted(
        CACHE.glob(f"run{L}_*.npz"), key=lambda x: int(x.stem.split("_")[1])
    ):
        j = int(file.stem.split("_")[1])
        path = CACHE / f"offset{L}_{j}.csv"
        if path.exists():
            with path.open() as fp:
                rows.extend(csv.DictReader(fp))
            continue
        with np.load(file) as fp:
            obs = fp["obs"]
        vals = dict(layer=L, j=j, views=len(obs))
        for method in ["old", "new"]:
            decoded = [None] * 9
            for r in range(len(obs)):
                b, _, shift, _ = read(
                    d,
                    j,
                    PITCH,
                    np.mean(obs[: r + 1], axis=0),
                    matched=(method == "new"),
                )
                for i, p in enumerate(b):
                    if p is None:
                        continue
                    assert decoded[i] is None or decoded[i] == p
                    decoded[i] = p
                if not r:
                    vals[method + "_shift"] = shift
                    vals[method + "_first"] = 9 - decoded.count(None)
            # Inspect the file only to score the receiver output.
            for i, p in enumerate(decoded):
                if p is not None:
                    g, z = slots(j, i)
                    assert (
                        int.from_bytes(p[:4], "big") == L * 1000000 + j * 9 + i
                        and p[4:] == tx[g][z]
                    )
            vals[method + "_good"] = 9 - decoded.count(None)
        with path.open("w") as fp:
            wr = csv.DictWriter(fp, fieldnames=list(vals))
            wr.writeheader()
            wr.writerow(vals)
        print(vals, flush=True)
        rows.append(vals)
    return rows


if __name__ == "__main__":
    try:
        retime(np.zeros((2, 12, 6384)), 145)
    except ValueError as e:
        assert str(e) == "No usable optical signal"
    else:
        raise AssertionError("Accepted a blank signal")
    with get_context("spawn").Pool(int(sys.argv[1])) as pool:
        r = sum(pool.map(test, range(4)), [])
    with (OUT / "recalibrate.csv").open("w") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(r[0]))
        wr.writeheader()
        wr.writerows(r)
