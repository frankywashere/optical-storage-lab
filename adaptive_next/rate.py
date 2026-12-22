"""Choose data versus correction bytes using only known marks on the local strip."""

import sys
from pathlib import Path
from dataclasses import replace
import numpy as np
import csv, time
from multiprocessing import get_context

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE.parent / "density_next"))
from packtest import f, DEV
from weave import Weave
from probe import calibrate
import slow_outer

HARD = {"nominal": (140, 141, 152, 255), "stress": (275, 269, 264, 256)}
RATE = {"nominal": (596, 616, 636, 656), "stress": (456, 476, 496, 516)}


def setting(mid, case):
    return replace(
        f.layout(mid, "buffered" if case == "nominal" else "stress"),
        pitch=165 if case == "nominal" else 180,
    )


def scan(plan, frame, x, powers, rng, radial=0.0):
    cmd = powers[np.arange(len(x))[:, None] % 2, x]
    base, clips = f.write(plan, frame, x, cmd, rng, radial)
    samples, _ = f.capture(plan, base, rng, 0.03, 3)
    sig, _, score = f.align(samples, frame, plan.pitch)
    return sig, clips, score.min()


def train(plan, frame, seed):
    powers, extra, clips = calibrate(plan, f.Frame(3), "soft", seed, 0.03)
    assert extra == 2 and np.all(np.diff(powers, axis=-1) > 0)
    pilots = []
    for j in range(5):
        rng = np.random.default_rng([seed, j])
        x, _ = f.fill(frame, None, rng)
        sig, cl, _ = scan(plan, frame, x, powers, rng)
        pilots.append((sig, x))
        clips += cl
    return powers, pilots, clips


def pilot_score(rx, pilots):
    # Cross-fit using three regression pilots plus one spread pilot. The fifth
    # public strip alone is scored. Swap the last two and take the lower score.
    scores = []
    for a, b in [(3, 4), (4, 3)]:
        model = rx.fit(pilots[:3] + [pilots[a]])
        sig, x = pilots[b]
        margins = np.array(rx.margins(sig, model))
        truth = np.array([f.labels(3)[1][x[s]].ravel() for s in rx.frame.slices])
        gmi = 1 - np.mean(np.logaddexp(0.0, margins * (2.0 * truth - 1))) / np.log(2)
        scores.append(gmi)
    return scores


def policy(case, score):
    # Chosen using development pilot scores and the prior packing tests.
    targets = RATE[case]
    reserve = 0.075 if case == "nominal" else 0.11
    return max(
        [0] + [i for i, k in enumerate(targets) if (k + 12) / 765 + reserve <= score]
    )


def timing(task):
    mid, case, seed = task
    plan = setting(mid, case)
    frame = Weave(3)
    bank, pilots, clips = train(plan, frame, seed)
    scores = pilot_score(f.Receiver(frame), pilots)
    return [
        dict(
            mid=mid,
            layer=plan.j,
            case=case,
            seed=seed,
            score1=scores[0],
            score2=scores[1],
            clips=clips,
        )
    ]


def run(name, func, ts, workers):
    ts = list(ts)
    t = time.monotonic()
    with (
        get_context("spawn").Pool(workers) as pool,
        (OUT / (name + ".csv")).open("w") as fp,
    ):
        for i, rows in enumerate(pool.imap(func, ts)):
            if not i:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            fp.flush()
            if (i + 1) % 5 == 0 or i + 1 == len(ts):
                print(i + 1, len(ts), round(time.monotonic() - t, 2), flush=True)


def create(seed, width):
    rng = np.random.default_rng([seed, 7901])
    # Use the same byte prefixes in the three modes. Encode group repair packets too.
    data = [[rng.bytes(656)[:width] for _ in range(118)] for j in range(9)]
    return data, [
        slow_outer.encode(row, parity=2, total=120, width=width) for row in data
    ]


def receive(rx, model, sig, case, expected, mode, radial):
    # Only public layout/profile and expected local packet positions. On the first strip
    # try all four allowed sizes until a decoded ID and CRC identify the chosen mode.
    if mode is None:
        ll = rx.margins(sig, model)
        for i, a in enumerate(ll):
            for j, w in enumerate(RATE[case]):
                u = f.decode(a, 3, w + 4)
                if (
                    u is not None
                    and int.from_bytes(u[:4], "big") == (j << 30) + expected + i
                ):
                    mode = j
                    break
            if mode is not None:
                break
        if mode is None:
            return None, [(None, a) for a in ll]
    size = RATE[case][mode] + 4
    if radial:
        from retry import rescue

        result = rescue(rx, sig, model, size)[1]
    else:
        result = rx.read(sig, model, size)
    return mode, result


def exercise(job):
    mid, case, seed, n, policies, radial, fine = job
    plan = setting(mid, case)
    if fine:
        plan = replace(plan, dx=5, res=16)
    frame = Weave(3)
    rx = f.Receiver(frame)
    bank, pilots, baseclips = train(plan, frame, seed)
    scores = pilot_score(rx, pilots)
    model = rx.fit(pilots)
    predicted = policy(case, min(scores))
    assert 0 < n <= 120
    cache = {}
    rows = []
    for method in policies:
        mode = predicted if method == "adaptive" else int(method)
        if mode not in cache:
            width = RATE[case][mode]
            original, tx = create(seed, width)
            got = [[None] * 120 for _ in range(9)]
            detected = None
            misses = wrong = raw = 0
            clips = baseclips
            for k in range(n):
                rng = np.random.default_rng([seed, k + 5])
                x, _ = f.fill(frame, None, rng)
                pieces = []
                start = plan.j * 1000000 + k * 9
                for lane, sl in enumerate(frame.slices):
                    u = ((mode << 30) + start + lane).to_bytes(4, "big") + tx[lane][k]
                    x[sl], bits = f.encoded(u, 3)
                    pieces.append((u, bits))
                sig, cl, _ = scan(plan, frame, x, bank, rng, radial)
                clips += cl
                detected, result = receive(
                    rx, model, sig, case, start, detected, bool(radial)
                )
                for lane, ((u, bits), (v, margin)) in enumerate(
                    zip(pieces, result, strict=True)
                ):
                    raw += int(np.count_nonzero((margin < 0) != bits))
                    misses += int(v != u)
                    wrong += int(v is not None and v != u)
                    if (
                        v is not None
                        and int.from_bytes(v[:4], "big")
                        == (detected << 30) + start + lane
                    ):
                        got[lane][k] = v[4:]
            ok = -1
            if n == 120:
                repaired = [
                    slow_outer.decode(row, parity=2, total=120, width=width)
                    for row in got
                ]
                ok = sum(
                    row == orig for row, orig in zip(repaired, original, strict=True)
                )
                assert all(
                    row is None or row == orig
                    for row, orig in zip(repaired, original, strict=True)
                )
            gb = frame.gb(replace(plan, size=width + 4), 2) * 118 / 120
            cache[mode] = dict(
                case=case,
                mid=mid,
                layer=plan.j,
                seed=seed,
                fine=int(fine),
                radial=radial,
                pitch=plan.pitch,
                score1=scores[0],
                score2=scores[1],
                predicted=predicted,
                mode=mode,
                detected=detected,
                width=width,
                gb_equiv=gb,
                packets=n * 9,
                exact=n * 9 - misses,
                wrong=wrong,
                ber=raw / (6120 * n * 9),
                clips=clips,
                ok_groups=ok,
                erased=" ".join(str(row[:n].count(None)) for row in got),
            )
        rows.append(dict(policy=method, **cache[mode]))
    return rows


def panel():
    excluded = set(DEV + list(HARD["nominal"]) + list(HARD["stress"]))
    for layer in range(4):
        options = sorted(
            (
                m
                for m in f.MAP.values()
                if m["layer"] == layer and m["id"] not in excluded
            ),
            key=lambda m: m["score"],
        )
        for i in np.linspace(0, len(options) - 1, 6).round().astype(int):
            yield options[i]["id"]


def tasks(name):
    if name == "compare":
        for i, case in enumerate(HARD):
            for mid in DEV:
                yield (
                    mid,
                    case,
                    1720000 + i * 1000 + mid,
                    4,
                    ("adaptive", "0", "3"),
                    0.0,
                    False,
                )
    elif name == "panel":
        for mid in panel():
            for i, case in enumerate(HARD):
                yield (
                    mid,
                    case,
                    1740000 + i * 1000 + mid,
                    5,
                    ("adaptive", "0"),
                    0.0,
                    False,
                )
    elif name == "full":
        for i, case in enumerate(HARD):
            for mid in HARD[case]:
                yield (
                    mid,
                    case,
                    1760000 + i * 1000 + mid,
                    120,
                    ("adaptive",),
                    0.0,
                    False,
                )
    elif name == "fine":
        for i, case in enumerate(HARD):
            for mid in DEV:
                yield mid, case, 1780000 + i * 1000 + mid, 4, ("adaptive",), 0.0, True
    else:
        raise ValueError(name)


if __name__ == "__main__":
    run(sys.argv[1], exercise, tasks(sys.argv[1]), int(sys.argv[2]))
