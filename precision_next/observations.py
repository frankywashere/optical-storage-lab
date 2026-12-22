"""Collect paired observations used by both decoders. No input file to decoder."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "capacity_next"))
from pooling import scan, paired, np, f, make, slots, make_cases, Both
from dataclasses import replace
import csv

SCRATCH = HERE / "scratch"
SCRATCH.mkdir(exist_ok=True)


def acquire(c):
    plan, frame, bank = scan.setup(c)
    _, tx = make(c.seed, c.width)
    signals = []
    known = []
    truth = []
    slips = 0
    for j in range(-5, c.strips):
        rng = np.random.default_rng([c.seed, j + 5])
        x, _ = f.fill(frame, None, rng)
        if j >= 0:
            for lane, sl in enumerate(frame.slices):
                g, k = slots(j, lane)
                packet = (plan.j * 1000000 + 9 * j + lane).to_bytes(4, "big") + tx[g][k]
                truth.append(packet)
                x[sl], _ = f.encoded(packet, 3)
        else:
            known.append(x.astype("u1"))
        sig, cl, slip = scan.expose(c, plan, frame, x, bank, rng)
        assert cl == 0
        slips += slip
        signals.append(sig)
    np.savez(SCRATCH / f"{c.seed}.npz", signals=signals, known=known)
    (SCRATCH / f"{c.seed}.bin").write_bytes(b"".join(truth))
    return {"slips": slips}


def baseline(c, slips):
    layer = f.MAP[c.mid]["layer"]
    with np.load(SCRATCH / f"{c.seed}.npz") as obs:
        s, k = obs["signals"], obs["known"]
    dec = Both(s[:5], k, c.width + 4)
    dec.layer = layer
    rows = []
    for j, sig in enumerate(s[5:]):
        n = len(dec.estimates)
        b = dec.read(sig)[2]
        (SCRATCH / f"base{c.seed}_{j}.bin").write_bytes(
            b"".join(value or bytes(dec.size) for value in b)
        )
        old = (SCRATCH / f"{c.seed}.bin").read_bytes()
        assert all(
            u is None or u == old[(9 * j + i) * dec.size : (9 * j + i + 1) * dec.size]
            for i, u in enumerate(b)
        )
        gaps = "".join(str(i) for i, u in enumerate(b) if u is None) or "-"
        offset = dec.estimates[-1] if len(dec.estimates) > n else 0
        rows.append(
            dict(
                layer=layer,
                mid=c.mid,
                seed=c.seed,
                width=c.width,
                strip=j,
                base=9 - b.count(None),
                gaps=gaps,
                shift=offset,
                run_slips=slips,
            )
        )
        print(rows[-1], flush=True)
    return rows


def run(name):
    n, start, amp, pitch = {
        "pilot": (2, 5810000, 1.25, 155),
        "fresh": (4, 5820000, 1.25, 155),
        "mid": (4, 5830000, 1.1, 155),
        "dense": (3, 5840000, 1.0, 150),
    }[name]
    f.NOMINAL = (0.01 * amp, 0.01 * amp, 3 * amp)
    scan.test = acquire
    with (HERE / f"{name}.csv").open("w") as file:
        for layer, src in enumerate(make_cases("candidate")):
            c = replace(src, seed=src.mid + start, strips=n, pitch=pitch)
            result = paired.experiment((c, 25, "moving"))
            rows = baseline(c, result["slips"])
            if layer == 0:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            file.flush()


if __name__ == "__main__":
    run(sys.argv[1])
