"""End-to-end erasure recovery across physically simulated 48-patch groups."""

from dataclasses import replace
import json
import multiprocessing as mp
import sys
from collections import defaultdict, Counter
import numpy as np
from slow_read import (
    codec,
    settings,
    config,
    burned,
    scans,
    decode,
    metric,
    change,
    OUT,
    SLOW,
)
from balance_medium import models
import slow_outer as outer

LOOKS = (1, 4, 16, 64)


def outcome(args):
    m, pitch, speed, noise, edge, case, start, width, fine, n, parity = args
    seed = start + m["id"] * 1000
    d = replace(config(m, pitch, speed, noise, fine, width), read_speed=speed)
    p, filters, film = settings(d, m, seed, edge, LOOKS, retarget=width != 7.5)
    rng = np.random.default_rng([seed, 214])
    data = [rng.bytes(codec.B) for _ in range(n - parity)]
    batch = outer.encode(data, parity) if n == 48 else data
    outputs = [[] for _ in LOOKS]
    prefix = [[] for _ in LOOKS]
    for i, f in enumerate(batch):
        drift = (
            change(case, i)
            if case != "mixed"
            else change(("steady", "plus", "minus", "skew")[i % 4], i)
        )
        mask = burned(d, film(i + 2), p, codec.write(f), seed + 2 + i, drift)
        best = None
        for j, (rx, s) in enumerate(
            zip(filters, scans(d, mask, seed + 2 + i, LOOKS), strict=True)
        ):
            decoded = decode(d, rx, s)
            outputs[j].append(decoded)
            if best is None:
                best = decoded
            prefix[j].append(best)

    def score(seq):
        full = outer.decode(seq, parity) if n == 48 else None
        return dict(
            good=sum(a == b for a, b in zip(seq, batch)),
            wrong=sum(a is not None and a != b for a, b in zip(seq, batch)),
            rejects=[i for i, a in enumerate(seq) if a is None],
            file=full == data if n == 48 else None,
            wrong_file=full is not None and full != data,
        )

    return dict(
        id=m["id"],
        layer=m["layer"],
        seed=seed,
        pitch=pitch,
        speed=speed,
        noise=noise,
        edge=edge,
        case=case,
        width=width,
        fine=fine,
        n=n,
        parity=parity,
        gb=metric(pitch)["gb"] * (1 - parity / n),
        powers=p.tolist(),
        independent=[score(s) for s in outputs],
        retries=[score(s) for s in prefix],
    )


def jobs(name):
    def series(
        pitches,
        seed,
        group,
        n=48,
        noise=0.02,
        edge=0,
        conditions=("mixed",),
        width=3.5,
        speed=SLOW,
        fine=False,
        parity=4,
    ):
        for pitch in pitches:
            for m in group:
                for case in conditions:
                    yield (
                        m,
                        pitch,
                        speed,
                        noise,
                        edge,
                        case,
                        seed,
                        width,
                        fine,
                        n,
                        parity,
                    )

    if name == "tight":
        yield from series(
            [160, 150, 145, 140, 135, 125], 104000000, models(), 12, parity=0
        )
    elif name == "rough":
        yield from series(
            [180, 170, 160, 150, 140],
            105000000,
            models(),
            8,
            edge=5.0,
            fine=True,
            parity=0,
        )
    elif name == "limit":
        yield from series(
            [metric(160)["gb"] * 160 / 500],
            106000000,
            models(),
            4,
            noise=0.01,
            parity=0,
        )
    elif name == "regions":
        yield from series([150, 155, 160], 107000000, models(), edge=5.0, fine=True)
    elif name == "nominal":
        yield from series(
            [145, 150], 108000000, models(), edge=5.0, fine=True, noise=0.01
        )
    elif name == "regular":
        yield from series(
            [150, 160], 109000000, models(), edge=5.0, fine=True, speed=7.69
        )
    else:
        raise ValueError(name)


def report(rows):
    tab = defaultdict(list)
    for r in rows:
        tab[(r["pitch"], r["noise"], r["edge"], r["gb"])].append(r)
    for key, group in tab.items():
        n = sum(r["n"] for r in group)
        prefix = [sum(r["retries"][i]["good"] for r in group) for i in range(4)]
        fixed = [sum(r["independent"][i]["good"] for r in group) for i in range(4)]
        ok = [sum(bool(r["retries"][i]["file"]) for r in group) for i in range(4)]
        print(
            key,
            n,
            "fixed",
            fixed,
            "retry",
            prefix,
            "file",
            ok,
            "/",
            len(group),
            "lost by model",
            dict(
                Counter(
                    {
                        r["id"]: len(r["retries"][-1]["rejects"])
                        for r in group
                        if r["retries"][-1]["rejects"]
                    }
                )
            ),
        )


def main(name):
    OUT.mkdir(exist_ok=True)
    with mp.get_context("spawn").Pool(5) as pool:
        rows = list(pool.imap(outcome, jobs(name)))
    (OUT / (name + ".json")).write_text(json.dumps(rows, separators=(",", ":")) + "\n")
    report(rows)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
