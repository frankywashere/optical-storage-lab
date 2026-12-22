"""One set of public calibration strips for a longer BDXL region."""

from pathlib import Path
import sys, csv, time
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE.parent / "read_next"))
import scan, paired
from scan import f, np, Case, HARD, slow_outer
from hybrid import Both


def slots(j, lane):
    r, t = divmod(j, 120)
    return 2 * ((lane + 3 * r) % 9) + t % 2, 60 * r + t // 2


def make(seed, width):
    rng = np.random.default_rng([seed, 1228])
    src = [[rng.bytes(width) for _ in range(177)] for i in range(18)]
    return src, [slow_outer.encode(a, parity=3, total=180, width=width) for a in src]


def session(c):
    plan, frame, bank = scan.setup(c)
    src, tx = make(c.seed, c.width)
    pilots = []
    known = []
    erased = []
    clips = slips = bad = 0
    first = decoded = 0
    received = [[None] * 180 for _ in range(18)]
    snapshots = HERE / "scratch" / str(c.seed)
    snapshots.mkdir(exist_ok=True, parents=True)
    partial = []
    count = [0, 0, 0]
    begin = time.monotonic()
    for j in range(-5, c.strips):
        rng = np.random.default_rng([c.seed, j + 5])
        x, _ = f.fill(frame, None, rng)
        truth = []
        if j >= 0:
            for lane, sl in enumerate(frame.slices):
                g, k = slots(j, lane)
                u = (plan.j * 1000000 + 9 * j + lane).to_bytes(4, "big") + tx[g][k]
                truth.append(u)
                x[sl], _ = f.encoded(u, 3)
        sig, cl, slip = scan.expose(c, plan, frame, x, bank, rng)
        clips += cl
        slips += slip
        if j < 0:
            pilots.append(sig)
            known.append(x)
            continue
        if j == 0:
            Both.layer = plan.j
            Both.estimates.clear()
            dec = Both(pilots, known, c.width + 4)
            np.savez_compressed(
                snapshots / "pilots.npz",
                signals=pilots,
                known=np.asarray(known, dtype="u1"),
            )
        assert dec.strip == j
        _, a, b, _ = dec.read(sig)
        # Write the receiver's recovered packet bytes without access to scoring.
        for lane, u in enumerate(b):
            addr = plan.j * 1000000 + 9 * j + lane
            g, k = slots(j, lane)
            if (
                u is not None
                and len(u) == c.width + 4
                and int.from_bytes(u[:4], "big") == addr
            ):
                received[g][k] = u[4:]
            else:
                erased.append((j, lane))
        first += sum(u == v for u, v in zip(a, truth, strict=True))
        correct = sum(u == v for u, v in zip(b, truth, strict=True))
        decoded += correct
        count[j // 120] += correct
        bad += sum(
            v is not None and v != u
            for data in (a, b)
            for u, v in zip(truth, data, strict=True)
        )
        if j < 3 or correct < 9:
            np.save(snapshots / f"strip{j}.npy", sig)
        if (j + 1) % 30 == 0:
            print(
                "progress",
                c.mid,
                j + 1,
                decoded,
                len(erased),
                round(time.monotonic() - begin, 2),
                flush=True,
            )
        if (j + 1) % 120 == 0:
            partial.append(len(Both.estimates))
    assert bad == clips == 0 and decoded + len(erased) == 3240
    fixed = [
        slow_outer.decode(row, parity=3, total=180, width=c.width) for row in received
    ]
    good = sum(x == y for x, y in zip(src, fixed, strict=True))
    assert all(y is None or x == y for x, y in zip(src, fixed, strict=True))
    blocks = int(f.PATH / 4 * 2 / (c.pitch * np.prod(frame.shape) * (c.strips + 7)))
    loss = [row.count(None) for row in received]
    assert all((m <= 3) == (z is not None) for m, z in zip(loss, fixed, strict=True))
    return dict(
        mid=c.mid,
        layer=plan.j,
        seed=c.seed,
        width=c.width,
        pitch=c.pitch,
        cols=frame.shape[1],
        strips=c.strips,
        sets=blocks,
        bytes_per_layer=blocks * 18 * 177 * c.width,
        packets=3240,
        first=first,
        decoded=decoded,
        wrong=bad,
        slips=slips,
        clips=clips,
        retries=len(Both.estimates),
        by_region=" ".join(map(str, count)),
        losses=" ".join(map(str, loss)),
        groups=good,
        bytes_verified=good * 177 * c.width,
        erased=" ".join(f"{j}/{i}" for j, i in erased),
    )


def run_one(c):
    scan.test = session
    res = paired.experiment((c, 25, "moving"))
    with (OUT / f"{c.seed}.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(res))
        writer.writeheader()
        writer.writerow(res)
    print(c.seed, res["decoded"], res["groups"], flush=True)
    return res


def make_cases(name):
    if name == "candidate":
        for mid, w in zip(HARD["nominal"], [632, 636, 616, 616]):
            yield Case(mid, 155, w, 2820000 + mid, 360, 25, 64, marker=14, rule="0.70")
    else:
        raise ValueError(name)


if __name__ == "__main__":
    with get_context("spawn").Pool(int(sys.argv[2])) as pool:
        rows = pool.map(run_one, list(make_cases(sys.argv[1])))
    print(sum(r["bytes_per_layer"] for r in rows) / 1e9, sum(r["groups"] for r in rows))
