"""Test the cost target with the joint reader. No physical device access."""

import json
from dataclasses import replace
from multiprocessing import get_context
import sys

import numpy as np

from comp_joint import Joint, read_layer, C
from comp_retry import retry
from comp_capture import known, contents, geometry
from drive_channel import observe, coefficient
from tl_screen import OUT, VEL, T

LENGTH = 509152 * (2760 + 496 * 1932 + 1104) * T  # nm, per layer
N = 64  # payload patches per layer
COST = 87.99 / 10
TARGET = 699.99 / 16 / 2
CODE = Joint(3400, 2)


def budget(pitch, code=CODE):
    n = int(0.98 * LENGTH / ((N + 2) * 2040 * pitch))
    files = n * code.payload / 1e9
    return dict(
        pitch=pitch,
        groups=n,
        gb=files,
        dollars_tb=1000 * COST / files,
        max_price=files * TARGET / 1000,
    )


def setup(j, pitch):
    return replace(
        geometry(j),
        speed=VEL[0],
        read_speed=VEL[0],
        pitch=float(pitch),
        width=7.5,
        noise=0.01,
    )


def perfect(d, patch):
    # A hypothetical independent, perfectly formed gray rectangle at every
    # site. 0 to 60% return field loss. No pulse, drift, ADC or photon errors.
    s = d.res
    y, x = patch.shape
    mask = np.zeros((y * s, x * s))
    mask[:, :] = np.repeat(np.repeat(patch.astype(float), s, axis=1), s, axis=0)
    mask.reshape(y, s, -1)[:, : s // 4] = 0
    mask.reshape(y, s, -1)[:, 3 * s // 4 :] = 0
    if d.stagger:
        r = mask.reshape(y, s, -1)
        r[1::2] = np.roll(r[1::2], s // 2, axis=2)
    mask = np.roll(mask, (-s // 2, -s // 2), axis=(0, 1))
    # The same coefficient is applied in observe, so it cancels out here.
    return observe(d, mask * (-0.60 / (31 * coefficient(d.layer, 0.0).real)), None)


def read(j, pitch, obs):
    return read_layer(setup(j, pitch), known(j), obs)


def run_layer(task):
    name, j, pitch, seed, data = task
    d = setup(j, pitch)
    patches = [known(j), *data]
    if name == "perfect":
        scans = np.asarray([perfect(d, x) for x in patches])
        ll = read(j, pitch, scans)
        diag = {}
    elif name == "inverse":
        from tl_inverse import decode

        ll, diag = decode(d, patches)
    else:
        from tl_heat import traces

        scans, diag = traces(name, d, patches, seed + 1000 * j)
        ll = read(j, pitch, scans)
    # Hard-bit errors for scoring only.
    bits = C.gray[data].reshape(ll.shape)
    diag["hard_bit_errors"] = int(((ll < 0) != bits).sum())
    return ll, diag


def trial(pool, name, pitch, seed):
    buf = contents(seed, CODE)
    patches = CODE.encode(buf, seed)
    tasks = [(name, j, pitch, seed, b) for j, b in enumerate(np.split(patches, 3))]
    result = pool.map(run_layer, tasks)
    obs = np.concatenate([r[0] for r in result])
    init = CODE.decode(obs)
    final = retry(CODE, obs, init) if init.count(None) > CODE.parity else init
    recovered = CODE.recover(final)
    wrong = sum(
        p is not None and p != (seed, block)
        for p, block in zip(final, CODE.blocks(buf), strict=True)
    )
    row = dict(
        name=name,
        seed=seed,
        **budget(pitch),
        payload=len(buf),
        layers=[r[1] for r in result],
        rejected=init.count(None),
        after_retry=final.count(None),
        wrong_blocks=wrong,
        exact=recovered == (seed, buf),
        wrong_file=recovered not in (None, (seed, buf)),
    )
    print(
        name,
        pitch,
        round(row["gb"], 3),
        seed,
        [r[1]["hard_bit_errors"] for r in result],
        row["rejected"],
        row["after_retry"],
        row["exact"],
        flush=True,
    )
    return row


def main(tag, n, *pitches):
    OUT.mkdir(exist_ok=True)
    rows = []
    with get_context("spawn").Pool(3) as pool:
        for t in range(int(n)):
            for pitch in map(float, pitches):
                rows.append(trial(pool, tag, pitch, 501000000 + t * 1000000))
                (OUT / (tag + ".json")).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
