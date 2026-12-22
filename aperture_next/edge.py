"""Separate challenge with larger payloads on all layers. Test power drift and jitter jointly."""

from optical import np, IDS, CACHE, sys, generate
from smart import train, read
from wavelength_trials import run


def trial(job):
    tag, L, p, scale, seed, n, w, drift = job
    s, k, t, sl = generate(L, p, scale, 4, seed, n, w, drift)
    d = train(L, p, w, s, k)
    good = total = miss = 0
    out = []
    for j, obs in enumerate(s[5:]):
        b, left, shift, it = read(d, j, p, obs, matched=False)
        miss += left
        out.extend(b)
    assert all(x is None or x == y for x, y in zip(out, t, strict=True))
    total = len(out)
    good = total - out.count(None)
    print(tag, L, total - miss, good, total, flush=True)
    np.savez(CACHE / f"edge_{tag}_{L}.npz", signals=s, pilots=k)
    (CACHE / f"edge_{tag}_{L}.bin").write_bytes(b"".join(t))
    return dict(
        tag=tag,
        layer=L,
        seed=seed + IDS[L],
        pitch=p,
        width=w,
        scale=scale,
        drift=drift,
        packets=total,
        first=total - miss,
        correct=good,
        slips=sl,
        wrong=0,
    )


def cases():
    for tag, p, widths, factor, drift in [
        ("extra", 145, (660, 680, 648, 648), 1, 0),
        ("steep", 148, (684, 700, 676, 676), 1, 0),
        ("joint", 148, (664, 672, 648, 648), 1.25, 0.02),
        ("tall", 148, (664, 672, 648, 648), 1, 0),
        ("dense", 143, (680, 692, 664, 664), 1, 0),
        ("goal", 145, (732, 732, 728, 728), 1, 0),
    ]:
        for L, w in enumerate(widths):
            yield tag, L, p, factor, 7750000, 3, w, drift


if __name__ == "__main__":
    run(cases(), trial, "edge", int(sys.argv[1]))
