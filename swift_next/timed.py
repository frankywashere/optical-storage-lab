"""Paired speed versus scan count trials on the four-strip 475 GB geometry."""

from pathlib import Path
import hashlib, sys, csv, time
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "robust_next"))
from groups import specs, group_slot, band, recover, IDS, make


def trial(params):
    slow, looks, L = params
    p, widths, scale, _, seed = specs["edge"]
    w = widths[L]
    assert p == 143 and scale == 1 and seed == 11130000
    t0 = time.monotonic()
    sig = []
    old = band.slots
    optic = band.scan.optic

    def identify(mask, d, radial=0):
        sig.append((hashlib.sha256(mask.tobytes()).hexdigest(), d.read_speed))
        return optic(mask, d, radial)

    band.slots = group_slot
    band.scan.optic = identify
    try:
        s, k, t, sl = band.scene(L, p, scale, slow, seed, 4, w, 24, 0.02, looks=looks)
    finally:
        band.slots = old
        band.scan.optic = optic
        band.f.optics = optic
    assert (
        len(sig) == 18
        and sig[::2] == sig[1::2]
        and all(rate == 3.845 / slow for h, rate in sig)
    )
    assert s.shape == (9, 2, 24, 6384)
    src, _ = make(seed + IDS[L], w)
    assert [u[4:] for u in t] == src[0][:36]
    source = hashlib.sha256(b"".join(t)).hexdigest()
    mask = hashlib.sha256("".join(v for v, _ in sig[::2]).encode()).hexdigest()
    got = []
    for j, shift, b, counts in recover(L, w, s, k, p, limit=1):
        assert len(counts) == 1 and len(got) == 9 * j
        got.extend(b)
    assert all(g is None or g == u for g, u in zip(got, t, strict=True))
    success = 36 - got.count(None)
    print(slow, looks, L, success, sl, round(time.monotonic() - t0, 1), flush=True)
    return dict(
        slow=slow,
        looks=looks,
        layer=L,
        mid=IDS[L],
        width=w,
        pitch=p,
        noise=scale,
        drift=0.02,
        rows=24,
        seed=seed + IDS[L],
        speed=sig[0][1],
        packets=len(t),
        correct=success,
        wrong=0,
        slips=sl,
        user_bytes=success * w,
        lost=" ".join(str(i) for i, pkt in enumerate(got) if pkt is None),
        source=source,
        written=mask,
    )


def run(cases, path, workers):
    with get_context("spawn").Pool(workers) as pool:
        with (HERE / path).open("w") as out:
            for i, row in enumerate(
                pool.imap(
                    trial, [(s, k, l) for s, k in cases for l in range(4)], chunksize=1
                )
            ):
                if i == 0:
                    w = csv.DictWriter(out, fieldnames=list(row))
                    w.writeheader()
                w.writerow(row)
                out.flush()


if __name__ == "__main__":
    run([(32, 64), (8, 64), (32, 8)], "trials.csv", 2)
