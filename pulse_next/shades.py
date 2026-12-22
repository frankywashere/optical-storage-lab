"""How should a capped staircase separate the seven nonblank shades?"""

from pathlib import Path
import sys, csv
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "capacity_next"))
from pooling import scan, paired, np, f, slots, make, Both, make_cases

MENU = {
    "base": (0.70, 1.18),
    "pale": (0.55, 1.18),
    "strong": (0.85, 1.18),
    "even": (0.70, 1.00),
    "steep": (0.70, 1.35),
}
OPTIONS = ["base", "pale", "strong", "even", "steep"]

MENU.update({k: (0.70, 1.18) for k in ("space", "boost", "trim")})
SECOND = ["space", "boost", "trim"]


def targets(option):
    if option == "space":
        return np.array([0.111, 0.239, 0.376, 0.522, 0.675, 0.833, 1.0])
    return (np.arange(1, 8) / 7) ** MENU[option][1]


class Neighbours:
    """Adjust each marked cell's command using the six closest intended values."""

    def __init__(self, bank, keep, strength):
        self.bank, self.keep, self.strength = bank, keep, strength

    def __getitem__(self, idx):
        _, x = idx
        x = np.where(self.keep, x / 3.5 - 1, 0)
        w = np.roll(x, 1, 1) + np.roll(x, -1, 1)
        for m in (-1, 1):
            n = np.roll(x, m, 0)
            if m == -1:
                n[-1] = 0
            else:
                n[0] = 0
            w += n
            w[::2] += np.roll(n[::2], 1, 1)
            w[1::2] += np.roll(n[1::2], -1, 1)
        return self.bank[idx] * (1 + self.strength * self.keep * w / 6)


def session(c, option, factor):
    f.NOMINAL = (0.01 * factor, 0.01 * factor, 3 * factor)
    scan.select(c.marker)
    f.features = scan.combined
    frame = scan.Weave(3)
    plan = scan.replace(
        scan.setting(c.mid, c.profile), size=c.width + 4, pitch=c.pitch, dx=8, res=12
    )
    curves, cl = scan.probe(plan, f.Frame(3), c.seed, 0.03)
    plan = scan.replace(plan, looks=c.looks)
    assert cl == 0
    cap, gamma = MENU[option]
    unroll = np.maximum.accumulate(curves, axis=1)
    powers = np.array(
        [
            np.r_[0, np.interp(min(0.16, z[-1]) * cap * targets(option), z, scan.P)]
            for z in unroll
        ]
    )
    assert np.all(np.diff(powers, axis=1) > 0)
    bank = powers
    if option in ("boost", "trim"):
        bank = Neighbours(powers, frame.keep, 0.035 if option == "boost" else -0.035)
    _, tx = make(c.seed, c.width)
    pilots = []
    known = []
    trials = []
    slips = clips = 0
    for j in range(-5, c.strips):
        rng = np.random.default_rng([c.seed, j + 5])
        x, _ = f.fill(frame, None, rng)
        sent = []
        if j >= 0:
            for lane, sl in enumerate(frame.slices):
                g, k = slots(j, lane)
                b = (plan.j * 1000000 + 9 * j + lane).to_bytes(4, "big") + tx[g][k]
                sent.append(b)
                x[sl], _ = f.encoded(b, 3)
        sig, cl, slip = scan.expose(c, plan, frame, x, bank, rng)
        clips += cl
        slips += slip
        if j < 0:
            pilots.append(sig)
            known.append(x)
            continue
        if j == 0:
            Both.estimates.clear()
            Both.layer = plan.j
            dec = Both(pilots, known, c.width + 4)
        assert j == dec.strip
        soft, old, final, _ = dec.read(sig)
        actual = np.stack([f.labels(3)[1][x[sl]].ravel() for sl in frame.slices])
        score = 1 - np.logaddexp(0, soft * (2.0 * actual - 1)).mean() / np.log(2)
        first = sum(u == v for u, v in zip(sent, old, strict=True))
        count = sum(u == v for u, v in zip(sent, final, strict=True))
        ok = "".join("1" if u == v else "0" for u, v in zip(sent, final, strict=True))
        wrong = sum(
            u != v and v is not None
            for out in (old, final)
            for u, v in zip(sent, out, strict=True)
        )
        trials.append(
            dict(strip=j, first=first, exact=count, mask=ok, wrong=wrong, score=score)
        )
    assert clips == 0 and not any(v["wrong"] for v in trials)
    # Shade means and spreads come from the last two calibration strips.
    mu, sd = dec.model[-2:]
    return dict(
        layer=plan.j,
        mid=c.mid,
        seed=c.seed,
        factor=factor,
        width=c.width,
        style=option,
        cap=cap,
        gamma=gamma,
        clips=clips,
        slips=slips,
        power=" ".join(map(str, powers.ravel())),
        mean=" ".join(map(str, mu.ravel())),
        sd=" ".join(map(str, sd.ravel())),
        events=trials,
    )


def evaluate(job):
    c, option, factor = job
    scan.test = lambda mode: session(mode, option, factor)
    info = paired.experiment((c, 25, "moving"))
    events = info.pop("events")
    print(
        c.seed,
        option,
        factor,
        sum(v["exact"] for v in events),
        "of",
        len(events) * 9,
        round(np.mean([v["score"] for v in events]), 5),
        flush=True,
    )
    return [{**info, **row} for row in events]


def pick():
    rank = {style: [0, 0.0] for style in OPTIONS + SECOND if style != "base"}
    for name in ("screen", "widen"):
        with (HERE / f"{name}.csv").open() as fp:
            rows = list(csv.DictReader(fp))
        assert len(rows) == (40 if name == "screen" else 24)
        for r in rows:
            if r["style"] in rank:
                a = rank[r["style"]]
                a[0] += int(r["exact"])
                a[1] += float(r["score"])
    return max(rank, key=rank.get)


def jobs(name):
    if name in ("screen", "widen"):
        for option in OPTIONS if name == "screen" else SECOND:
            for c in make_cases("candidate"):
                yield scan.replace(c, strips=2, seed=5910000 + c.mid), option, 1.25
    elif name == "confirm":
        choice = pick()
        print("Fresh comparison:", choice, flush=True)
        for factor in (1.25, 1.10):
            for option in ("base", choice):
                for c in make_cases("candidate"):
                    yield (
                        scan.replace(c, strips=3, seed=5920000 + c.mid),
                        option,
                        factor,
                    )
    else:
        raise ValueError(name)


if __name__ == "__main__":
    mode = sys.argv[1]
    with get_context("spawn").Pool(2) as pool, (HERE / f"{mode}.csv").open("w") as fp:
        for i, rows in enumerate(pool.imap(evaluate, jobs(mode))):
            if i == 0:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            fp.flush()
