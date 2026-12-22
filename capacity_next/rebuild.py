"""Reproduce the difficult layer in chunks and save exactly the surviving packet bytes."""

from region_replay import read_strip, receiver
from rescan import capture
from pooling import make_cases, make, scan, HERE, np, OUT, slots
from multiprocessing import get_context
import sys, csv


def portion(jobs):
    c = next(make_cases("candidate"))
    plan, frame, bank = scan.setup(c)
    with np.load(HERE / "scratch" / str(c.seed) / "pilots.npz") as pilot:
        dec = receiver(0, pilot["signals"], pilot["known"])
    _, tx = make(c.seed, c.width)
    out = []
    for j in jobs:
        sig = next(capture(c, plan, frame, bank, tx, j))
        b = read_strip(dec, j, sig)
        for lane, p in enumerate(b):
            g, k = slots(j, lane)
            assert p is None or p == tx[g][k]
        out.append((j, b))
    print(jobs[0], jobs[-1], sum(b.count(None) for j, b in out), flush=True)
    return out


if __name__ == "__main__":
    n = int(sys.argv[1])
    with get_context("spawn").Pool(n) as pool:
        data = pool.map(
            portion, [list(range(360 * i // n, 360 * (i + 1) // n)) for i in range(n)]
        )
    recovered = sum(data, [])
    assert [j for j, b in recovered] == list(range(360))
    holes = " ".join(
        f"{j}/{lane}" for j, b in recovered for lane, p in enumerate(b) if p is None
    )
    with (OUT / "2820140.csv").open() as fh:
        (report,) = csv.DictReader(fh)
    assert report["erased"] == holes
    present = np.array([[p is not None for p in b] for j, b in recovered])
    payload = np.frombuffer(
        b"".join(p if p is not None else bytes(632) for j, b in recovered for p in b),
        dtype="u1",
    ).reshape(360, 9, 632)
    np.savez_compressed(
        OUT / "record" / "survivors.npz", present=present, payload=payload
    )
    print("Recomputed", present.sum(), "packets. Same gaps and no incorrect packets.")
