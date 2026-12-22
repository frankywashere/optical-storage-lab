"""Fixed four-layer test. Each 20 strips contain one complete repair group."""

from combined import (
    get_context,
    sys,
    OUT,
    save,
    np,
    scene,
    retime,
    fit,
    smart,
    adjust,
    translate,
    IDS,
)
from optical import make
from pooling import slow_outer
import band
from pathlib import Path
from scipy.special import softmax

# One stripe group sampled per layer. The full +2% ramp is compressed into these 20 strips.
specs = {
    "original": (148, (684, 684, 676, 676), 1.25, 32, 11130000),
    "edge": (143, (688, 676, 688, 688), 1.0, 32, 11130000),
    "step": (148, (668, 664, 672, 672), 1.25, 32, 10710000),
    "push": (143, (676, 664, 680, 680), 1.0, 32, 10710000),
    "reserve": (148, (648, 648, 656, 656), 1.25, 32, 10120000),
    "higher": (148, (664, 656, 660, 660), 1.25, 32, 9710000),
    "normal": (143, (672, 664, 664, 664), 1.0, 32, 9710000),
}


def group_slot(j, lane):
    return j // 20, (j % 20) * 9 + lane


def generate(args):
    tag, L = args
    p, widths, scale, slow, seed = specs[tag]
    w = widths[L]
    path = OUT / tag
    path.mkdir(exist_ok=True)
    old = band.slots
    band.slots = group_slot
    try:
        s, k, t, sl = scene(L, p, scale, slow, seed, 20, w, 24, 0.02)
    finally:
        band.slots = old
    assert not sl
    src, tx = make(seed + IDS[L], w)
    assert all(v[4:] == u for v, u in zip(t, tx[0], strict=True))
    (path / f"file{L}.bin").write_bytes(b"".join(src[0]))
    np.savez_compressed(path / f"optical{L}.npz", signals=s, pilots=k)
    print("generated", tag, L, flush=True)


def centres(ref, sd, z):
    # Known calibration, equal shade prior. Shrink small bins toward their pilot centres.
    m = ref.copy()
    for _ in range(6):
        q = softmax(-0.5 * ((z[:, None] - m) / sd) ** 2 - np.log(sd), axis=1)
        m = ((q * z[:, None]).sum(0) + 120 * ref) / (q.sum(0) + 120)
    return m


def recover(L, w, s, k, p, limit=5):
    pilots = [retime(u, p) for u in s[:5]]
    d = fit(L, w, pilots, k, (10, 40, 28), 1.0e-4)
    predict = adjust.correction(d, pilots, k, radius=4.2)
    row = d.rx.row
    valid = d.rx.frame.keep.ravel()
    for j, sig in enumerate(s[5:]):
        v = retime(sig, p)
        shift = smart.infer(d, v)
        a, b, m, sd = d.model
        moved = translate(v, shift)
        raw = d.initial(moved)[0][:, 0] * sd[row, 0] + m[row, 0]
        new = np.stack(
            [centres(m[r], sd[r], raw[valid & (row == r)]) for r in range(2)]
        )
        out = [None] * 9
        counts = []
        for ref, offset, weight in [
            (new, 0, 0.9),
            (d.mu, 0, 0.65),
            (m, 0, 0.9),
            (new, -1, 0.65),
            (new, 1, 0.65),
        ][:limit]:
            if None not in out:
                break
            d.model = a, b, ref, sd
            er, lik = d.initial(translate(v, shift + offset))
            out, _ = adjust.decode(
                d, j, er, lik, rounds=32, weight=weight, predictor=predict, prior=out
            )
            counts.append(9 - out.count(None))
        yield j, shift, out, counts


def decode(tag, L, folder):
    p, widths, _, _, _ = specs[tag]
    w = widths[L]
    with np.load(folder / f"optical{L}.npz") as z:
        s, k = z["signals"], z["pilots"]
    assert s.shape == (25, 2, 24, 6384) and k.shape == (5, 12, 1596)
    packets = []
    rows = []
    for j, shift, out, counts in recover(
        L,
        w,
        s,
        k,
        p,
        1 if tag in ("original", "edge") else 2 if tag in ("step", "push") else 5,
    ):
        for lane, u in enumerate(out):
            if u is not None:
                assert (
                    len(u) == w + 4
                    and int.from_bytes(u[:4], "big") == L * 1000000 + j * 9 + lane
                )
        rows.append(
            dict(
                tag=tag,
                layer=L,
                width=w,
                j=j,
                shift=shift,
                attempts=" ".join(map(str, counts)),
                first=counts[0],
                ok=counts[-1],
                missing="".join(str(i) for i, x in enumerate(out) if x is None) or "-",
            )
        )
        print(tag, L, j, counts, flush=True)
        packets.extend(None if u is None else u[4:] for u in out)
    group = slow_outer.decode(packets, parity=3, total=180, width=w)
    return group, packets, rows


def evaluate(pair):
    tag, L = pair
    folder = OUT / tag
    group, packets, rows = decode(tag, L, folder)
    ref = (folder / f"file{L}.bin").read_bytes()
    w = specs[tag][1][L]
    expected = slow_outer.encode(
        [ref[i : i + w] for i in range(0, len(ref), w)], parity=3, total=180, width=w
    )
    assert all(u is None or u == e for u, e in zip(packets, expected, strict=True))
    assert (
        (group is not None and b"".join(group) == ref)
        if packets.count(None) <= 3
        else group is None
    )
    (folder / f"decoded{L}.bin").write_bytes(
        b"".join(b"\x00" + bytes(w) if u is None else b"\x01" + u for u in packets)
    )
    save(rows, tag + f"/log{L}")
    print("done", tag, L, packets.count(None), group is not None, flush=True)


def job(pair):
    generate(pair)
    evaluate(pair)


if __name__ == "__main__":
    if sys.argv[1] == "replay":
        tag = sys.argv[2]
        folder = Path(sys.argv[3])
        with Path(sys.argv[4]).open("wb") as dest:
            for L in range(4):
                group, _, _ = decode(tag, L, folder)
                assert group is not None
                dest.write(b"".join(group))
    else:
        with get_context("spawn").Pool(int(sys.argv[1])) as pool:
            pool.map(
                job, [(tag, L) for tag in sys.argv[2:] for L in range(4)], chunksize=1
            )
