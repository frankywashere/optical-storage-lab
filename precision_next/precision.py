"""Expand neighbourhood around each symbol. Let pilot data predict residual noise."""

from observations import SCRATCH, HERE, np, f, scan, Both, csv, sys
from experiment import margins, feedback, lab, posterior
from levels import mix
from recenter import relocate


def neighbors(frame):
    y, x = np.indices(frame.shape)
    valid = frame.keep.ravel()
    rows, cols = frame.shape
    index = []
    for j in range(-3, 4):
        for i in range(-3, 4):
            if (i == j == 0) or (i - 0.5 * (j % 2)) ** 2 + j**2 > 9.1:
                continue
            neighbour = ((y + j) % rows) * cols + (
                (x + i - (1 - y % 2) * (j % 2)) % cols
            )
            idx = neighbour.ravel()
            index.append(np.where(valid[idx], idx, -1))
    return np.stack(index, axis=1)


def setup(dec, s, k):
    use = dec.rx.frame.keep.ravel()
    nb = neighbors(dec.rx.frame)
    gain = np.zeros((*nb.shape, 3))
    adj = np.zeros_like(gain)
    xx = []
    for sig, x in zip(s[3:5], k[3:]):
        err = dec.initial(sig)[0]
        ii = np.arange(len(err))
        xx.append(
            np.vstack(
                [
                    np.stack(
                        [
                            err[ii, x.ravel()],
                            (x.ravel().astype(float) - 3.5) / 2.3,
                            ((x.ravel().astype(float) - 3.5) ** 2 - 5.25) / 4.58,
                        ],
                        axis=1,
                    ),
                    np.zeros((1, 3)),
                ]
            )
        )
    for r in range(2):
        q = use & (dec.rx.row == r)
        A = np.vstack([v[nb[q]].reshape(q.sum(), -1) for v in xx])
        target = np.hstack([v[:-1, 0][q] for v in xx])
        with np.errstate(all="ignore"):
            cov = A.T @ A / len(target)
            b = A.T @ target / len(target)
        c = np.linalg.solve(cov + np.eye(len(b)) * 0.08, b)
        assert np.isfinite(c).all()
        gain[q] = c.reshape(-1, 3)
        adj[q] = (c * b).reshape(-1, 3)
    dec.prec_nb = nb
    dec.expanded = gain
    dec.vari = adj.sum(axis=(1, 2))


def retry(dec, err, raw, llr, ll, packets):
    joint = ll.copy()
    for i, (idx, b) in enumerate(zip(dec.ids, packets)):
        if b is None:
            joint[idx] -= 0.8 * np.einsum("ij,kj->ik", feedback(llr[i], dec.size), lab)
        else:
            joint[idx] = -1000.0
            joint[idx, f.encoded(b, 3)[0].ravel()] = 0.0
    prob = posterior(joint)
    prob /= prob.sum(axis=1, keepdims=True)
    z = np.arange(8) - 3.5
    v = np.stack(
        [
            np.einsum("ij,ij->i", err, prob),
            np.einsum("ij,j->i", prob, z / 2.3),
            np.einsum("ij,j->i", prob, (z * z - 5.25) / 4.58),
        ],
        axis=1,
    )
    w = np.einsum("ij,ij->i", err**2, prob) - v[:, 0] ** 2
    pred = np.einsum(
        "ijk,ijk->i", dec.expanded, np.vstack([v, np.zeros((1, 3))])[dec.prec_nb]
    )
    var = (
        1
        - dec.vari
        + np.sum(dec.expanded[:, :, 0] ** 2 * np.r_[w, 0][dec.prec_nb], axis=1)
    ).clip(0.22, 1.1)
    return raw + 0.5 * (err**2 - (err - pred[:, None]) ** 2 / var[:, None])


def restore(dec, j, sig, shift, old, iterations=8, wide=True):
    offset = dec.layer * 1000000 + j * 9
    known = np.zeros((9, 6120))
    for i in range(9):
        target = dec.size.to_bytes(4, "big") + (offset + i).to_bytes(4, "big")
        known[i, np.r_[0:32, 64:96]] = 32 * (
            1.0 - 2.0 * np.unpackbits(np.frombuffer(target, dtype="u1"))
        )
    known = known[:, mix(3)]
    err, raw = dec.initial(relocate(sig, shift))
    ll = raw
    out = list(old)
    count = 0
    for t in range(iterations):
        bits = margins(ll)[dec.ids].reshape(9, -1)
        bits = np.where(known != 0, known, bits)
        if t > 0:
            for i, b in enumerate(out):
                if b is None:
                    p = f.decode(bits[i], 3, dec.size)
                    if p is not None and int.from_bytes(p[:4], "big") == offset + i:
                        out[i] = p
        count = t
        if None not in out or t == iterations - 1:
            break
        update = (
            retry(dec, err, raw, bits, ll, out)
            if wide
            else dec.retry(err, raw, bits, ll, out)
        )
        ll = update if t == 0 else 0.65 * update + 0.35 * ll
    return out, count


def trial(r, dec, s, iterations, wide):
    seed, j, shift, base = [int(r[k]) for k in ("seed", "strip", "shift", "base")]
    size = dec.size
    sig = s[5 + j]
    path = SCRATCH / f"base{seed}_{j}.bin"
    if not path.exists():
        dec.strip = j
        b = dec.read(sig)[2]
        path.write_bytes(b"".join(p or bytes(size) for p in b))
    vals = path.read_bytes()
    old = [
        vals[i * size : (i + 1) * size] if str(i) not in r["gaps"] else None
        for i in range(9)
    ]
    assert sum(v is not None for v in old) == base
    if base < 9:
        out, attempts = restore(dec, j, sig, shift, old, iterations, wide)
    else:
        out, attempts = old, 0
    original = (SCRATCH / f"{seed}.bin").read_bytes()
    wrong = sum(
        p is not None and p != original[(j * 9 + i) * size : (j * 9 + i + 1) * size]
        for i, p in enumerate(out)
    )
    assert wrong == 0
    result = dict(**r, improved=9 - out.count(None), attempts=attempts, wrong=wrong)
    print(seed, j, base, "to", result["improved"], attempts, flush=True)
    return result


def run(name, mode="retry"):
    iterations, wide = {"retry": (8, True), "long": (16, True), "control": (16, False)}[
        mode
    ]
    scan.select(14)
    f.features = scan.combined
    rows = []
    with (HERE / f"{name}.csv").open() as fp:
        inputs = list(csv.DictReader(fp))
    for layer in range(4):
        items = [r for r in inputs if int(r["layer"]) == layer]
        row = items[0]
        with np.load(SCRATCH / f"{row['seed']}.npz") as f1:
            s, k = f1["signals"], f1["known"]
        dec = Both(s[:5], k, int(row["width"]) + 4)
        dec.layer = layer
        # Save receiver packet decisions before adjusting the neighbourhood.
        for r in items:
            path = SCRATCH / f"base{r['seed']}_{r['strip']}.bin"
            if not path.exists():
                j = int(r["strip"])
                dec.strip = j
                b = dec.read(s[5 + j])[2]
                assert b.count(None) == 9 - int(r["base"])
                path.write_bytes(b"".join(p or bytes(dec.size) for p in b))
        setup(dec, s, k)
        for r in items:
            rows.append(trial(r, dec, s, iterations, wide))
    with (HERE / f"{name}_{mode}.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        sum(int(r["base"]) for r in rows),
        sum(r["improved"] for r in rows),
        len(rows) * 9,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
