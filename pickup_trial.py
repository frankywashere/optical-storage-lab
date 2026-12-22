"""Compare a simulated absolute channel and AC channels across the very same marks.

No optical drive, firmware, or low-level hardware operations. Uses the prior
32-level study's optical model with either continuous or short periodic AC rows.
"""

import json
import multiprocessing as mp
from pathlib import Path
from dataclasses import replace
import sys
from calib_probe import RUNG
import numpy as np
import slow_mac as mac
from slow_read import ladder, powers_for
from shade_codec import Codec, LAYOUT
from balance_medium import gradient, terrain
from drive_channel import observe, electrons, train, estimate, coefficient
from slow_adc import transfer
from calib_files import PIND, deposit, lookup

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "pickup_results"
PITCH = (218.75, 200.0, 205.0, 187.5)
RATE = 7.69
CODE = Codec(32)


def pack_rows(data):
    # Visit the same track in all consecutive patches before the next track.
    n, ny, width = data.shape
    return data.transpose(1, 0, 2).reshape(ny, n * width)


def unpack_rows(data, n):
    return data.reshape(len(data), n, -1).transpose(1, 0, 2)


def ac_response(width, rate, cutoff=20e3):
    f = np.fft.rfftfreq(width, 1 / rate)
    h = 1j * f / (cutoff + 1j * f)
    h[-1] = h[-1].real
    return h


def restore(data, h):
    # Digital equalizer. DC isn't measurable and stays at zero.
    inv = np.zeros_like(h)
    inv[1:] = 1 / h[1:]
    return np.fft.irfft(np.fft.rfft(data) * inv, axis=-1)


def dose_grid(p, layer, bits):
    if bits == 0:
        return p
    # Assumed ideal optical power ladder; actual laser current conversion unknown.
    full = 1.25 * PIND[1, layer]
    steps = 2**bits - 1
    return np.rint(np.clip(p / full, 0, 1) * steps) * full / steps


def signals(d, mask, seed):
    light = observe(d, mask, None)
    rng = np.random.default_rng([seed, 918])
    n = electrons(d) / 4
    raw = rng.poisson(np.maximum(light * n, 0), size=(16, *light.shape)) / n
    return raw + rng.normal(0, 0.001, raw.shape)


def passes_for(labels, n_active):
    # A separate write-enable state can skip a site on any pass.
    if n_active > 31 or np.max(labels) > n_active or np.min(labels) < 0:
        raise ValueError("out-of-range shade number")
    for begin in range(1, n_active + 1, 8):
        yield (labels >= begin) & (labels < begin + 8)


def record(d, m, powers, labels, seed, gain, registration):
    if registration is None:
        return mac.burned(d, m, powers, labels, seed, gain)
    # Independent passes cool completely between revisits. Sum reaction
    # doses, applying saturation once. Absorption and threshold stay fixed.
    h, peak = lookup(d, m)
    ny, nx = labels.shape
    rng = np.random.default_rng(seed)
    x, y = rng.normal(0, d.jitter, (2, ny, nx))
    if (d.pitch + x - np.roll(x, 1, axis=1)).min() < d.width * d.speed:
        raise ValueError("pulse overlap")
    energy = (
        powers[labels] * (m["gain"] * (1.0 + gain)) * rng.normal(1, d.noise, (ny, nx))
    )
    total = np.zeros((ny * d.res, nx * d.res))
    bounds = np.maximum.accumulate(h.max((0, 1))[::-1])[::-1].copy()
    extra = np.random.default_rng([seed, 329])
    for active in passes_for(labels, len(powers) - 1):
        dx, dy = extra.normal(0, registration, (2, ny, 1))
        deposit(
            total,
            h,
            peak,
            energy * active,
            x + dx,
            y + dy,
            d.pitch,
            d.res,
            d.width,
            d.dt,
            d.speed,
            d.stagger,
            d.tracks,
            m["reaction"],
            bounds,
            m.get("threshold"),
        )
    return -np.expm1(-total) * (-m["field"] / coefficient(d.layer, 0.0).real)


def relative_ladder(d, m, seed, bits, registration=None):
    # A 12 x 170 patch. Each row carries 28 probes in one half and blank
    # references in the other. Alternate halves to isolate adjacent tracks.
    rows = np.arange(12)[:, None]
    cols = 2 + 3 * np.arange(28)[None, :] + 85 * (rows % 2)
    blanks = (cols[:, 2:-2] + 85) % 170
    order = (
        np.random.default_rng(seed)
        .permutation(np.repeat(np.arange(21), 16))
        .reshape(12, 28)
    )
    states = np.zeros((12, 170), dtype=int)
    states[rows, cols] = 1 + order
    commands = dose_grid(np.r_[0.0, RUNG] * PIND[1, d.layer], d.layer, bits)
    mask = record(d, m, commands, states, seed + 800, 0, registration)
    raw = signals(d, mask, seed + 800)
    h = transfer(4e9 * d.read_speed / d.pitch, raw.shape[-1])
    ac = np.fft.irfft(np.fft.rfft(raw) * h, axis=-1)
    q = np.clip(np.floor(320 * (ac + 0.4)), 0, 255)
    # Same known gain assumed as for data. Restore phase and in-band
    # amplitude only. Discard the mean and frequencies below 1/4 response.
    inv = np.zeros_like(h)
    keep = np.abs(h) > 0.25
    inv[keep] = 1 / h[keep]
    trace = np.fft.irfft(np.fft.rfft((q.mean(0) + 0.5) / 320 - 0.4) * inv, axis=-1)
    reference = trace[rows, 4 * blanks].mean(axis=1, keepdims=True)
    loss = reference - trace[rows, 4 * cols]
    return np.asarray([loss[order == i].mean() for i in range(21)])


def read_variants(d, raw, all_modes, span=0.5):
    """All observations have the original periodic optical patch boundaries.
    Only the electronic high-pass stage changes its grouping across patches.
    """
    count, looks, ny, width = raw.shape
    rate = 4e9 * d.read_speed / d.pitch
    h = transfer(rate, width)
    lp = h.copy()
    lp[0] = 1
    f = np.fft.rfftfreq(width, 1 / rate)
    lp[1:] *= (1j * f[1:] + 2e4) / (1j * f[1:])
    low = np.fft.irfft(np.fft.rfft(raw) * lp, axis=-1)
    if all_modes:
        absolute = np.clip(np.floor((low - 0.25) * 320), 0, 255)
        yield "absolute", (absolute.mean(axis=1) + 0.5) / 320 + 0.25, 0
        ac = np.fft.irfft(np.fft.rfft(raw) * h, axis=-1)
        level = (ac + 0.25) * 512
        clips = np.count_nonzero((level < 0) | (level >= 256))
        yield (
            "short_ac",
            (np.clip(np.floor(level), 0, 255).mean(axis=1) + 0.5) / 512 - 0.25,
            int(clips),
        )
        del absolute, ac, level
    ht = ac_response(count * width, rate)
    total = np.zeros((ny, count * width))
    clips = 0
    for i in range(looks):
        # Only AC-filtered, quantized samples are available to the decoder.
        q = (np.fft.irfft(np.fft.rfft(pack_rows(low[:, i])) * ht) + span / 2) * (
            256 / span
        )
        clips += int(np.count_nonzero((q < 0) | (q >= 256)))
        total += np.clip(np.floor(q), 0, 255)
    avg = (total / looks + 0.5) * (span / 256) - span / 2
    if all_modes:
        yield "long_ac", unpack_rows(avg, count), clips
    yield "long_ac_equalized", unpack_rows(restore(avg, ht), count), clips


def layer(args):
    m, seed, parts, bits, hard, all_modes, relative, power_noise, registration = args
    j = m["layer"]
    start = seed + 1000 * j
    d8 = replace(
        mac.config(m, PITCH[j], RATE, power_noise, True, 3.5),
        jitter=3.0 if hard else 1.0,
    )
    d = replace(d8, bits=5)
    powers8 = powers_for(d8, ladder(d8, m, start), True)
    scale = (5.0 if hard else 1.0) * gradient(d8, m, powers8[4])

    def film(i):
        return dict(m, threshold=1 + scale * terrain(d8, start + i))

    response = (
        relative_ladder(d8, film(0), start, bits, registration)
        if relative
        else ladder(d8, film(0), start)
    )
    p = powers_for(d, response, True)
    cmd = dose_grid(p, j, bits)
    known = np.random.default_rng([541, j]).integers(
        0, 32, (mac.codec.NY, mac.codec.NX), dtype="u1"
    )
    raw = []
    for i, part in enumerate([None] + parts):
        labels = known if i == 0 else CODE.encode(part)
        gain = (
            mac.change(("steady", "plus", "minus", "skew")[(i - 1) % 4], i - 1)
            if hard and i
            else 0
        )
        mask = record(d, film(i + 1), cmd, labels, start + i + 1, gain, registration)
        raw.append(signals(d, mask, start + i + 1))
    result = {}
    data = np.stack(raw)
    del raw
    for name, observations, clips in read_variants(
        d, data, all_modes, 0.8 if relative else 0.5
    ):
        # No payload labels or simulated coating data in the decoder.
        model = train(d, records=[(observations[0], known)])
        predictions = [estimate(d, model, s) for s in observations[1:]]
        out = [CODE.read(z) for z in predictions]
        result[name] = (out, clips)
        if relative:
            r = estimate(d, model, observations[0]).reshape(known.shape) - known
            offset = (r.mean(axis=1) - r.mean()).repeat(known.shape[1])
            adjusted = [
                v if v is not None else CODE.read(z - offset)
                for v, z in zip(out, predictions)
            ]
            result["training_retry"] = (adjusted, clips)
    return dict(
        layer=j,
        model=m["id"],
        distinct=int(np.unique(cmd).size),
        peak_relative_error_pct=float(100 * np.max(np.abs(cmd[1:] / p[1:] - 1))),
    ), result


def run(pool, source, bits=0, all_modes=True, relative=False, registration=None):
    seed = source["seed"]
    original = np.random.default_rng([seed, 91]).bytes(CODE.payload)
    packets = CODE.group(original, seed)
    films = {m["id"]: m for m in mac.getdata()}
    tasks = [
        (
            films[info["model"]],
            seed,
            [p for p, k in zip(packets, LAYOUT) if k == j],
            bits,
            source["drift"],
            all_modes,
            relative,
            source["noise"],
            registration,
        )
        for j, info in enumerate(source["layers"])
    ]
    results = pool.map(layer, tasks)
    log = {}
    for name in results[0][1]:
        groups = [row[name][0] for _, row in results]
        parts = sum(groups, [])
        decoded = CODE.recover(parts)
        wrong = sum(
            p is not None and p != packets[i]
            for vec, j in zip(groups, range(4))
            for p, i in zip(
                vec, [u for u, k in enumerate(LAYOUT) if k == j], strict=True
            )
        )
        rejects = [v.count(None) for v in groups]
        assert len(parts) == 192 and not wrong and decoded in (None, (seed, original))
        if name == "absolute" and bits == 0:
            assert rejects == source["scans"][-1]["rejected_by_layer"]
        log[name] = dict(
            exact=decoded == (seed, original),
            rejected=rejects,
            total=sum(rejects),
            accepted_wrong=wrong,
            clips=sum(row[name][1] for _, row in results),
        )
    print(seed, bits, registration, {k: v["total"] for k, v in log.items()}, flush=True)
    return dict(
        seed=seed,
        command_bits=bits,
        relative_calibration=relative,
        noise=source["noise"],
        registration_nm=registration,
        drift=source["drift"],
        jitter_nm=source["jitter"],
        nominal_edge_nm=source["nominal_edge_nm"],
        positions_nm=PITCH,
        layers=[a for a, _ in results],
        cases=log,
    )


def main(task):
    OUT.mkdir(exist_ok=True)

    def load(name):
        return json.loads((ROOT / "shade_results" / (name + ".json")).read_text())

    cases = load("rescue")[2:]
    if task == "read":
        jobs = [(s, 0, True) for s in cases + [load("challenge")[-1]]]
    elif task == "grid":
        jobs = [(s, b, False) for b in (10, 8, 5) for s in cases]
    elif task == "relative":
        jobs = [
            (s, 10, False, True)
            for s in cases
            + [dict(s, seed=s["seed"] + 10000000) for s in cases]
            + load("challenge")
        ]
    elif task == "passes":
        new = [dict(s, seed=s["seed"] + 20000000) for s in cases]
        jobs = [(s, 10, False, True, offset) for offset in (0.0, 1.0, 3.0) for s in new]
        jobs += [(dict(s, noise=0.01), 10, False, True, 1.0) for s in new]
    elif task == "fresh":
        jobs = [
            (dict(s, seed=s["seed"] + shift), 10, False, True, 1.0)
            for shift in (30000000, 40000000)
            for s in cases
        ]
    else:
        raise ValueError(task)
    with mp.get_context("spawn").Pool(4) as pool:
        rows = []
        for args in jobs:
            rows.append(run(pool, *args))
            (OUT / (task + ".json")).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    for task in sys.argv[1:]:
        main(task)
