"""Staggered land and groove recording on all four layers."""

import csv, sys, time
from multiprocessing import get_context
from thermal import BEST, MAP, OUT
from paired_channel import Plan, evaluate

DEV = BEST + [150, 255]


def chosen(mid, pitch, size, looks, **kw):
    t = MAP[mid]["reaction"]
    c = 0.72 if t >= 8 else 0.8 if t >= 1 else 0.96
    return Plan(mid, pitch, size, "tuned", cap=c, gamma=1.18, looks=looks, **kw)


def trials(name):
    if name == "upper":
        for mid in MAP:
            yield chosen(mid, 165, 665, 32, res=12), 10, 4100000 + mid * 100, False
    if name == "robust":
        for mid in MAP:
            for pitch, size in [(200, 490), (210, 460)]:
                yield (
                    chosen(
                        mid,
                        pitch,
                        size,
                        16,
                        res=12,
                        optics="analytic",
                        noise="stress",
                        land=0.9,
                        phasewalk=3.0,
                        relief=30.0,
                    ),
                    8,
                    1900000 + mid * 100,
                    False,
                )
    if name == "hold":
        for mid in DEV:
            for pitch, size, looks in [
                (180, 640, 4),
                (165, 640, 32),
                (165, 665, 32),
                (160, 625, 32),
            ]:
                yield (
                    chosen(mid, pitch, size, looks, res=16, dx=5, optics="analytic"),
                    120,
                    800000 + mid * 1000,
                    False,
                )
    if name == "stress":
        for mid in DEV:
            for pitch, size, looks in [
                (165, 640, 32),
                (180, 640, 4),
                (180, 640, 32),
                (185, 580, 16),
                (190, 550, 16),
                (190, 520, 16),
                (200, 490, 16),
                (210, 460, 16),
            ]:
                for kw in (
                    {"noise": "stress"},
                    {"land": 0.9, "phasewalk": 3.0, "relief": 30.0},
                    {"noise": "stress", "land": 0.9, "phasewalk": 3.0, "relief": 30.0},
                ):
                    yield (
                        chosen(mid, pitch, size, looks, res=8, optics="analytic", **kw),
                        10,
                        1300000 + mid * 100,
                        False,
                    )
    if name == "challenge":
        for mid in DEV:
            for pitch, size, looks in [(180, 640, 4), (165, 640, 32)]:
                for kw in (
                    {},
                    {"land": 0.95},
                    {"land": 0.9},
                    {"land": 0.8},
                    {"land": 0.0},
                    {"noise": "stress"},
                    {"radial": 5.0},
                    {"radial": 10.0},
                    {"drift": 5.0},
                    {"phasewalk": 3.0},
                    {"adc": 8},
                    {"strip": 0.8},
                    {"strip": 0.0},
                    {"noise": "position"},
                    {"noise": "power"},
                    {"stagger": False},
                ):
                    yield (
                        chosen(
                            mid, pitch, size, looks, optics="analytic", res=12, **kw
                        ),
                        12,
                        1500000 + mid * 100,
                        False,
                    )
    if name == "control":
        for mid in DEV:
            for pitch, size, looks in [(165, 640, 32), (180, 640, 4)]:
                for tracks in (1, 2):
                    for bits, s in [(3, size), (2, 425)]:
                        yield (
                            chosen(
                                mid,
                                pitch,
                                s,
                                looks,
                                res=12,
                                optics="analytic",
                                tracks=tracks,
                                bits=bits,
                            ),
                            16,
                            1600000 + mid * 100,
                            False,
                        )
            for pitch, size in [(136, 660), (150, 730)]:
                for noise in ["base", "ideal"]:
                    yield (
                        chosen(
                            mid,
                            pitch,
                            size,
                            128,
                            res=12,
                            optics="analytic",
                            noise=noise,
                        ),
                        12,
                        1700000 + mid * 100,
                        False,
                    )
    if name == "full":
        for mid in MAP:
            for pitch, size, looks in [(180, 640, 4), (165, 640, 32), (160, 625, 32)]:
                yield (
                    chosen(mid, pitch, size, looks, res=12),
                    10,
                    400000 + mid * 100,
                    False,
                )
    if name == "compare":
        for mid in DEV:
            for pitch, size, looks in [(180, 640, 4), (165, 640, 32), (160, 625, 32)]:
                for kw in (
                    {},
                    {"stagger": False},
                    {"land": 0.95},
                    {"land": 0.90},
                    {"land": 0.8},
                    {"land": 0.0},
                    {"relief": 30.0},
                    {"relief": 60.0},
                    {"noise": "stress"},
                    {"drift": 5.0},
                    {"drift": 10.0},
                ):
                    yield (
                        chosen(mid, pitch, size, looks, res=8, **kw),
                        8,
                        500000 + mid * 100,
                        False,
                    )
                yield (
                    Plan(mid, pitch, size, "old", looks=looks),
                    8,
                    500000 + mid * 100,
                    False,
                )
    if name == "target":
        for mid in DEV:
            for pitch, size in [
                (136, 660),
                (150, 730),
                (150, 620),
                (155, 630),
                (160, 650),
                (165, 665),
                (170, 675),
            ]:
                for looks in (4, 32, 128):
                    yield (
                        chosen(mid, pitch, size, looks, res=12),
                        8,
                        600000 + mid * 100,
                        False,
                    )
    if name == "screen":
        for mid in DEV:
            for pitch, size in [
                (136, 660),
                (150, 730),
                (150, 600),
                (155, 560),
                (160, 520),
                (160, 580),
                (160, 625),
                (165, 580),
                (165, 620),
                (170, 600),
                (170, 635),
                (175, 620),
                (175, 650),
                (180, 600),
                (180, 640),
                (180, 665),
                (185, 645),
                (190, 660),
                (195, 665),
                (200, 675),
                (210, 690),
            ]:
                for looks in (4, 32):
                    yield (
                        Plan(mid, pitch, size, "tuned", looks=looks),
                        5,
                        200000 + mid * 100,
                        False,
                    )
    if name == "palette":
        for mid in DEV + [0, 11, 130]:
            for pitch in (155, 170, 185):
                for scale in (0.72, 0.9, 1.0, 1.16):
                    for gamma in (0.85, 1.0, 1.18):
                        yield (
                            Plan(
                                mid,
                                pitch,
                                610,
                                "tuned",
                                cap=scale,
                                gamma=gamma,
                                looks=16,
                            ),
                            3,
                            300000 + mid * 100,
                            True,
                        )
    if name == "scout":
        for mid in DEV:
            for pitch in (160, 190, 220):
                for rule, caps in [
                    ("old", [1.0]),
                    ("area", [0.25, 0.45, 0.7, 1.0, 1.4, 1.9]),
                ]:
                    for cap in caps:
                        yield (
                            Plan(mid, pitch, rule=rule, cap=cap),
                            3,
                            100000 + mid * 100,
                            True,
                        )


def worker(job):
    return evaluate(*job)


def execute(name, tasks):
    jobs = list(tasks)
    print("jobs", len(jobs), flush=True)
    start = time.perf_counter()
    with get_context("spawn").Pool(5) as pool, (OUT / (name + ".csv")).open("w") as f:
        for k, r in enumerate(pool.imap(worker, jobs, chunksize=2)):
            if not k:
                w = csv.DictWriter(f, fieldnames=list(r))
                w.writeheader()
            w.writerow(r)
            f.flush()
            if k % 50 == 0:
                print(name, k, round(time.perf_counter() - start, 1), flush=True)
    print("elapsed", time.perf_counter() - start)


if __name__ == "__main__":
    execute(sys.argv[1], trials(sys.argv[1]))
