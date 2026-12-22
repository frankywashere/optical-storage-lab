"""Try commands that trade reflected signal between intended neighbouring marks."""

from pathlib import Path
import sys, csv
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
SCR = HERE / "scratch"
SCR.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE.parent / "aperture_next"))
import band
from optical import np, IDS, configure
from wavelength_trials import measure
from wavefit import retime

WIDTHS = (684, 684, 676, 676)


def six(x, mask):
    v = np.where(mask, x / 3.5 - 1, 0.0)
    w = np.roll(v, 1, 1) + np.roll(v, -1, 1)
    for side in (-1, 1):
        q = np.roll(v, side, 0)
        q[-1 if side == -1 else 0] = 0
        w += q
        w[::2] += np.roll(q[::2], 1, 1)
        w[1::2] += np.roll(q[1::2], -1, 1)
    return w * mask / 6.0


class Bank:
    def __init__(self, base, mask, amount, kind):
        self.base, self.mask, self.amount, self.kind = base, mask, amount, kind

    def __getitem__(self, idx):
        y, x = idx
        m = np.broadcast_to(self.mask, x.shape)
        z = six(x, m)
        b = self.base[idx]
        return b * (1 - self.amount * z)


def capture(L, amount, kind, seed, n):
    def setup(*args):
        c, plan, f, b = configure(*args, contrast=amount if kind == "cap" else 0.70)
        return c, plan, f, Bank(b, f.keep[:1], amount if kind == "gain" else 0.0, kind)

    band.configure = setup
    try:
        return band.scene(L, 148, 1.25, 4, seed, n, WIDTHS[L], 24, 0)
    finally:
        band.configure = configure


def decode(s, k, L, w):
    d, data = band.train(s, k, L, 148, w)
    pilots = [retime(x, 148) for x in s[:5]]
    first = 0
    out = []
    for j, sig in enumerate(data):
        pk, count = measure(d, sig, j, pilots, k)
        first += count
        out.extend(pk)
    return first, out


def trial(args):
    name, L, amount, kind, seed, n = args
    w = WIDTHS[L]
    path = SCR / f"{name}_{L}"
    if not path.with_suffix(".npz").exists():
        s, k, truth, sl = capture(L, amount, kind, seed, n)
        np.savez(path.with_suffix(".npz"), signals=s, pilots=k, slips=sl)
        path.with_suffix(".bin").write_bytes(b"".join(truth))
    with np.load(path.with_suffix(".npz")) as fp:
        s, k, sl = fp["signals"], fp["pilots"], int(fp["slips"])
    first, out = decode(s, k, L, w)
    b = path.with_suffix(".bin").read_bytes()
    if seed == 8820000:
        base = HERE.parent / "robust_next" / "scratch" / f"stress{L}.bin"
        if base.exists():
            assert b == base.read_bytes()
        ref = base.with_suffix(".npz")
        if ref.exists():
            with np.load(ref) as fp:
                assert np.array_equal(fp["pilots"], k)
    key = [b[i : i + w + 4] for i in range(0, len(b), w + 4)]
    assert all(p is None or p == q for p, q in zip(out, key, strict=True))
    right = len(out) - out.count(None)
    print(name, L, first, right, "/", len(out), flush=True)
    return dict(
        setting=name,
        layer=L,
        seed=seed + IDS[L],
        width=w,
        amount=amount,
        kind=kind,
        packets=len(out),
        first=first,
        correct=right,
        wrong=0,
        slips=sl,
        mask="".join("1" if v is not None else "0" for v in out),
    )


def jobs(mode):
    if mode == "sweep":
        for name, amount in [("nine", 0.09), ("sixteen", 0.16)]:
            for L in range(4):
                yield (name, L, amount, "gain", 8820000, 4)
    elif mode == "follow":
        for name, amount, kind in [("faint", 0.53, "cap"), ("small", 0.035, "gain")]:
            for L in range(4):
                yield (name, L, amount, kind, 8820000, 4)
    elif mode == "reverse":
        for L in range(4):
            yield ("reverse", L, -0.025, "gain", 8820000, 4)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    mode = sys.argv[1]
    with get_context("spawn").Pool(2) as pool, (HERE / (mode + ".csv")).open("w") as fp:
        for i, row in enumerate(pool.imap(trial, jobs(mode))):
            if not i:
                w = csv.DictWriter(fp, fieldnames=list(row))
                w.writeheader()
            w.writerow(row)
            fp.flush()
