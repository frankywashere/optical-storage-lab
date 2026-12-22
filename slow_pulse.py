"""Fixed pulse-width and mark-level searches under 2% RMS random write noise.

Run python3 -B slow_pulse.py screen target confirm fine broad outlier to refresh.
Every condition pairs the same file and channel seeds across settings within
a stage. Read and write speeds match in this experiment. The only calibration
regions are the power ladder and training pattern. Neither is payload.
"""

from collections import defaultdict
from dataclasses import replace
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import numpy as np
import balance_study as bs

OUT = Path(__file__).parent / "slow_results" / "pulses.json"
SPEED = 3.845


def setup(d, m, seed, kind):
    if kind == "standard":
        return bs.calibrate(d, m, seed)
    sm = bs.ladder(d, m, seed)
    if kind.startswith("target"):
        gamma = float(kind.split("-")[1])
        # Preserve the reference shade targets but let a shorter actual pulse
        # generate them. Capping the demand avoids clipping multiple shades
        # to the maximum setting when the response is weak. The algebra below
        # scales the ladder instead of dividing each requested level.
        ref = replace(d, width=7.5, gamma=gamma)
        if sm.max() <= 0:
            raise ValueError("No measurable calibration contrast")
        _, target = bs.from_ladder(ref, sm)
        scale = max(1.0, target[-1] / (0.97 * sm.max()))
        p, _ = bs.from_ladder(ref, sm * scale)
    else:
        p, _ = bs.from_ladder(d, sm)
    if kind == "log":
        p[1:] = np.geomspace(p[1], p[-1], 7)
    elif not kind.startswith("target"):
        raise ValueError(kind)
    pattern = np.random.default_rng([seed, 77]).integers(
        0, 8, (bs.NY, bs.NX), dtype="u1"
    )
    s = bs.expose(d, m, p, pattern, seed + 1, 0.0)
    return p, bs.train(d, records=[(s, pattern)])


def run(args):
    m, pitch, speed, width, kind, n, seed, cases, fine = args
    d = replace(
        bs.adjust(bs.design(180, m["layer"]), 64, fine),
        pitch=pitch,
        speed=speed,
        read_speed=speed,
        width=width,
        noise=0.02,
    )
    assert d.pitch - d.width * d.speed >= 22 and d.tracks == 1
    p, rx = setup(d, m, seed, kind)
    rows = []
    for case in cases:
        for i in range(n):
            t = bs.capture(d, m, p, rx, "balanced", bs.B, seed, i, case)
            rows.append([case, i, int(t["ok"]), int(t["wrong"]), t["local_errors"]])
    return dict(
        model=m["id"],
        pitch=pitch,
        speed=speed,
        width=width,
        kind=kind,
        seed=seed,
        fine=fine,
        powers=p.tolist(),
        trials=rows,
    )


def configs(stage):
    if stage == "screen":
        settings = (
            [
                (SPEED, w, k)
                for w in (5.0, 7.5, 9.0, 12.0, 15.0)
                for k in ("standard", "log")
            ]
            + [(SPEED / 2, w, "standard") for w in (7.5, 9.0, 12.0)]
            + [(SPEED * 2, 7.5, "standard")]
        )
        return settings, [150, 160], 3, 94000000, ("minus", "skew"), False
    if stage == "target":
        settings = [
            (SPEED / 2, w, "target-" + str(g))
            for w in (3.0, 3.5, 4.0, 5.0, 7.5)
            for g in (1.0, 1.18, 1.3)
        ] + [(SPEED / 2, 7.5, "standard")]
        return settings, [150, 160], 3, 95000000, ("minus", "skew"), False
    if stage == "confirm":
        settings = [(SPEED / 2, 3.5, "target-1.18"), (SPEED / 2, 7.5, "standard")]
        return settings, [150, 160], 48, 96000000, bs.CONDITIONS, False
    if stage == "fine":
        settings = [(SPEED / 2, 3.5, "target-1.18"), (SPEED / 2, 7.5, "standard")]
        return settings, [150, 160], 6, 97000000, bs.CONDITIONS, True
    if stage == "broad":
        settings = [(SPEED / 2, 3.5, "target-1.18")]
        return settings, [150, 160], 1, 98000000, bs.CONDITIONS, False
    if stage == "outlier":
        settings = [(SPEED / 2, 3.5, "target-1.18")]
        return settings, [150, 155, 160], 48, 99000000, bs.CONDITIONS, False
    raise ValueError(stage)


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["pitch"], r["speed"], r["width"], r["kind"])].extend(r["trials"])
    for k, ts in sorted(groups.items()):
        print(
            k,
            sum(t[2] for t in ts),
            len(ts),
            sum(t[3] for t in ts),
            round(np.mean([t[4] for t in ts]), 1),
            flush=True,
        )


def main(stage):
    settings, pitches, n, seed, cases, fine = configs(stage)
    models = bs.getdata() if stage == "broad" else bs.closest()
    if stage == "outlier":
        models = [m for m in bs.getdata() if m["id"] == 275]
    tasks = [
        (m, pitch, v, w, k, n, seed + m["id"] * 1000, cases, fine)
        for v, w, k in settings
        for pitch in pitches
        for m in models
    ]
    with get_context("spawn").Pool(2) as pool:
        rows = pool.map(run, tasks, chunksize=2)
    OUT.parent.mkdir(exist_ok=True)
    graph = json.loads(OUT.read_text()) if OUT.exists() else {}
    graph["columns"] = ["case", "i", "exact", "accepted_wrong", "local_shade_errors"]
    graph[stage] = rows
    OUT.write_text(json.dumps(graph, separators=(",", ":")) + "\n")
    summarize(rows)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        main(stage)
