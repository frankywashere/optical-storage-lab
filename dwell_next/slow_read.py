"""Matched read-time experiment on the same 24-row optical scene."""

from pathlib import Path
import sys, hashlib, csv, time
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "aperture_next"))
from optical import IDS, scan
from band import scene, train
from wavefit import retime
from wavelength_trials import measure
from strongest import widths


def trial(job):
    speed, L = job
    start = time.monotonic()
    w = widths[L]
    hashes = []
    optical = scan.optic

    def render(mask, d, radial=0):
        hashes.append((hashlib.sha256(mask.tobytes()).hexdigest(), d.read_speed))
        return optical(mask, d, radial)

    scan.optic = render
    try:
        s, k, t, sl = scene(L, 148, 1.25, speed, 8820000, 4, w, 24, 0)
    finally:
        scan.optic = optical
        scan.f.optics = optical
    assert len(hashes) == 18 and hashes[::2] == hashes[1::2]
    assert all(speed_read == 3.845 / speed for _, speed_read in hashes)
    content = hashlib.sha256(b"".join(t)).hexdigest()
    d, v = train(s, k, L, 148, w)
    pilots = [retime(x, 148) for x in s[:5]]
    decoded = []
    basic = 0
    for j, sig in enumerate(v):
        b, num = measure(d, sig, j, pilots, k)
        basic += num
        decoded.extend(b)
    assert all(x is None or x == y for x, y in zip(decoded, t, strict=True))
    got = len(t) - decoded.count(None)
    masks = hashlib.sha256("".join(h for h, _ in hashes[::2]).encode()).hexdigest()
    loss = " ".join(str(i) for i, x in enumerate(decoded) if x is None)
    row = dict(
        slow=speed,
        layer=L,
        mid=IDS[L],
        width=w,
        pitch=148,
        scale=1.25,
        drift=0,
        rows=24,
        seed=8820000 + IDS[L],
        passes=64,
        read_m_s=hashes[0][1],
        packets=len(t),
        basic=basic,
        correct=got,
        wrong=0,
        slips=sl,
        exact_user_bytes=w * got,
        gaps=loss,
        source=content,
        written=masks,
    )
    print(
        speed,
        L,
        basic,
        got,
        hashes[0][1],
        round(time.monotonic() - start, 1),
        flush=True,
    )
    return row


if __name__ == "__main__":
    jobs = [(fac, L) for fac in [16, 8, 32, 4] for L in range(4)]
    with get_context("spawn").Pool(2) as pool:
        with (HERE / "measurements.csv").open("w") as fp:
            for i, row in enumerate(pool.imap(trial, jobs, chunksize=1)):
                if i == 0:
                    writer = csv.DictWriter(fp, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                fp.flush()
