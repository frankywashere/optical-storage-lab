"""Two alternating rows in the area of one 320 nm track. Optical simulations."""

from dataclasses import replace
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
import json

import numpy as np
from tl_trial import setup, known, perfect, C, contents, budget
from tl_inverse import _loss
from tl_heat import RETURNS, READ_MW
from drive_channel import electrons, REF
from comp_joint import likelihoods
from comp_retry import retry
from soft_rx import soft_train

OUT = Path(__file__).resolve().parent / "zigzag_results"


def geometry(j, pitch=77.0):
    return replace(setup(j, pitch * 2), tracks=2, stagger=True)


def spectrum(d, scans):
    # Align on a 6-by-170 supercell grid. Every cell has one mark from
    # each half-row and four time samples per half-row, already de-skewed.
    loss = _loss(d, scans)
    z = loss.reshape(-1, 6, 2, 170, 4).transpose(0, 1, 3, 2, 4).reshape(-1, 6, 170, 8)
    return np.fft.fft2(z, axes=(1, 2))


@lru_cache(12)
def channel(d):
    x = np.zeros((2, 12, 170))
    x[0, 0, 0] = 31
    x[1, 1, 0] = 31
    return spectrum(d, np.stack([perfect(d, k) for k in x])).transpose(1, 2, 3, 0) / 31


def solve(d, scans, reg=0.0, h=None):
    if h is None:
        h = channel(d)
    spec = spectrum(d, scans)
    gram = h.conj().swapaxes(-2, -1) @ h
    modes = np.linalg.eigvalsh(gram)
    q = np.linalg.pinv(gram + reg * np.eye(2), rcond=1e-12) @ h.conj().swapaxes(-2, -1)
    result = np.einsum("abik,nabk->nabi", q, spec)
    levels = (
        np.fft.ifft2(result, axes=(1, 2))
        .real.transpose(0, 1, 3, 2)
        .reshape(len(spec), -1)
    )
    return levels, dict(
        lost=int((modes < 1e-14 * modes.max()).sum()),
        min_rel=float(np.sqrt(max(0.0, modes.min()) / modes.max())),
    )


def inverse(d, scans, train, h=None, correct=False):
    # Select regularization by a public calibration patch. No data labels.
    z = []
    for reg in [0.0, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]:
        level, _ = solve(d, scans[:1], reg, h)
        z.append((np.std(level - train.ravel()), reg))
    sd, reg = min(z)
    levels, diag = solve(d, scans, reg, h)
    if correct:
        from zigzag_correct import correct_levels

        levels = correct_levels(levels, train)
    rx = soft_train(train, levels[0])
    ll = np.array([likelihoods(row, rx) for row in levels[1:]])
    return ll, dict(diag, sd=float(sd), reg=reg)


def distort(d, scans, seed, looks, ret=None):
    if looks == 0:
        return scans
    n = (
        electrons(d)
        / 4
        / REF[d.layer]
        * (RETURNS[d.layer] * READ_MW[d.layer] if ret is None else ret)
    )
    rng = np.random.default_rng([seed, 811])
    return rng.poisson(scans * n * looks) / (n * looks) + rng.normal(
        0, 0.001 / np.sqrt(looks), scans.shape
    )


def layer(task):
    tag, j, pitch, looks, seed, b = task
    d = geometry(j, pitch)
    patches = [known(j), *b]
    if tag == "rectangle":
        scans = distort(
            d, np.stack([perfect(d, p) for p in patches]), seed + 1000 * j, looks
        )
        ll, diag = inverse(d, scans, patches[0])
    else:
        from zigzag_heat import heat

        ll, diag = heat(d, patches, seed + 1000 * j, looks, tag)
    if not np.isfinite(ll).all():
        raise ValueError("Nonfinite likelihoods")
    diag["bit_errors"] = int(np.count_nonzero((ll < 0) != C.gray[b].reshape(ll.shape)))
    return ll, diag


def trial(pool, tag, pitch, looks, seed, width=3400):
    from comp_joint import Joint

    code = Joint(width, 2)
    data = contents(seed, code)
    states = code.encode(data, seed)
    jobs = [(tag, j, pitch, looks, seed, b) for j, b in enumerate(np.split(states, 3))]
    results = pool.map(layer, jobs)
    obs = np.concatenate([v[0] for v in results])
    init = code.decode(obs)
    final = retry(code, obs, init) if init.count(None) > code.parity else init
    file = code.recover(final)
    wrong = sum(
        b is not None and b != (seed, block)
        for b, block in zip(final, code.blocks(data), strict=True)
    )
    if tag.startswith("sl"):
        from sl_files import cost

        rates = dict(pitch=pitch, **cost(pitch, code))
    else:
        rates = budget(pitch, code)
    row = dict(
        tag=tag,
        width=width,
        seed=seed,
        looks=looks,
        **rates,
        bytes=len(data),
        layers=[v[1] for v in results],
        lost=init.count(None),
        final_lost=final.count(None),
        exact=file == (seed, data),
        wrong_blocks=wrong,
        wrong_file=file not in (None, (seed, data)),
    )
    print(
        tag,
        seed,
        pitch,
        looks,
        [r["bit_errors"] for r in row["layers"]],
        row["final_lost"],
        row["exact"],
        flush=True,
    )
    return row


def run(name, jobs):
    OUT.mkdir(exist_ok=True)
    rows = []
    with get_context("spawn").Pool(3) as pool:
        for job in jobs:
            rows.append(trial(pool, *job))
            (OUT / (name + ".json")).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    run(
        "rectangle",
        [
            ("rectangle", p, n, s)
            for s in (501000000, 502000000, 503000000)
            for p, n in [(77, 0), (77, 16), (77, 256), (58, 0)]
        ],
    )
