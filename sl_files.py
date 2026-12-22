"""Conditional data recovery on a model of one 25 GB recording layer."""

from dataclasses import replace
import json
import math
from multiprocessing import get_context
from functools import lru_cache
import numpy as np
from sl_screen import OUT, P, T, V
from tl_trial import CODE, setup, known, contents
from tl_heat import traces, dose_table, pulse
from comp_joint import read_layer, C
from comp_retry import retry

PACK = 42.92
BUDGET = 699.99 / 2
LENGTH = 12219392 // 32 * (2760 + 496 * 1932 + 1104) * T


def cost(p, code=CODE):
    groups = int(0.98 * LENGTH / (198 * 2040 * p))
    gb = groups * code.payload / 1e9
    discs = math.ceil(16000 / gb)
    packs = math.ceil(discs / 50)
    return dict(
        groups=groups,
        gb=gb,
        discs=discs,
        packs=packs,
        spare=50 * packs - discs,
        media_tb=PACK * 20 / gb,
        room=BUDGET - packs * PACK,
    )


def choices():
    models = json.loads((OUT / "br3.json").read_text())["models"]
    allowed = [r for r in models if r["score"] <= 1]
    return [allowed[0], min(allowed, key=lambda r: r["score6"]), allowed[1]] + [
        allowed[i] for i in (4, 14, 24, 34, 44, 58)
    ]


@lru_cache(6)
def profile(i):
    m = dict(choices()[i], media="RITEK-BR3-000")
    h, _ = pulse(V[0], 7.5, 0.25, m["tau"], m["diff"])
    peak = 1.25 * P[1]
    table = dose_table(h, m["gain"] * peak * 1.25, m["reaction"], 0.25)
    area = -np.expm1(-table.astype("f8"))
    area[:, 0] *= 0.5
    return m, peak, table, area.sum((0, 1)) * 32


def section(job):
    i, j, p, seed, parts, noise, ret = job
    d = replace(setup(0, p), speed=V[0], read_speed=4.917, noise=noise)
    # The three regions are on the same layer, with one shared material.
    signals, stats = traces(
        "br3_tuned", d, [known(j), *parts], seed + 1000 * j, profile(i), ret * 0.35
    )
    ll = read_layer(replace(d, noise=0.01), known(j), signals)
    stats["errors"] = int(np.count_nonzero((ll < 0) != C.gray[parts].reshape(ll.shape)))
    return ll, stats


def trial(pool, i, p, seed, noise=0.01, ret=0.18):
    data = contents(seed, CODE)
    parts = np.split(CODE.encode(data, seed), 3)
    result = pool.map(
        section, [(i, j, p, seed, x, noise, ret) for j, x in enumerate(parts)]
    )
    obs = np.concatenate([r[0] for r in result])
    init = CODE.decode(obs)
    final = retry(CODE, obs, init) if init.count(None) > CODE.parity else init
    recovered = CODE.recover(final)
    wrong = sum(
        b is not None and b != (seed, block)
        for b, block in zip(final, CODE.blocks(data), strict=True)
    )
    out = dict(
        profile=i,
        pitch=p,
        seed=seed,
        power_sd=noise,
        reflectance=ret,
        **cost(p),
        bytes=len(data),
        sections=[r[1] for r in result],
        lost=init.count(None),
        final_lost=final.count(None),
        exact=recovered == (seed, data),
        wrong_blocks=wrong,
        wrong_file=recovered not in (None, (seed, data)),
    )
    print(
        i,
        p,
        seed,
        noise,
        ret,
        [r[1]["errors"] for r in result],
        out["final_lost"],
        out["exact"],
        flush=True,
    )
    return out


def run(tag, jobs):
    rows = []
    with get_context("spawn").Pool(3) as pool:
        for job in jobs:
            rows.append(trial(pool, *job))
            (OUT / (tag + ".json")).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    run("initial", [(i, p, 701000000) for p in (194, 258, 162) for i in range(3)])
