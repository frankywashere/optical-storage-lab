"""Two-row stress tests with the original TL optical-fit hypotheses."""

import numpy as np
from dataclasses import replace
from scipy.ndimage import gaussian_filter
from zigzag import run, spectrum, distort, inverse
from tl_heat import deposit, STEPS, gradient, profile
from drive_channel import observe, coefficient


def heat(d, patches, seed, looks, tag, save=None):
    eq = tag.endswith("_eq")
    tag = tag.removesuffix("_eq")
    ac = tag.endswith("_ac")
    tag = tag.removesuffix("_ac")
    ret = None
    correct = tag.endswith("_correct")
    tag = tag.removesuffix("_correct")
    if tag.startswith("sl"):
        from sl_files import profile as single

        d = replace(d, layer=0, speed=9.834, read_speed=4.917)
        i = int(tag[2])
        m, peak, table, areas = single(i)
        ret = 0.18 * 0.35
        tag = tag[4:]
    else:
        m, peak, table, areas = profile(d.layer)
    area = min(0.95 * areas[int(STEPS / 1.25)], d.pitch * 42.5)
    targets = area * np.linspace(0, 1, 32)
    power = np.interp(targets, areas, np.linspace(0, 1.25, STEPS + 1))
    power[0] = 0.0
    power = np.rint(1023 * np.minimum(1, power)) / 1023
    slope = gradient(replace(d, dt=0.25), m, peak * power[16])

    def record(q, k, noise):
        cmd = power[q] * STEPS / 1.25
        shape = q.shape
        size = (shape[0] * d.res, shape[1] * d.res)
        if noise > 0:
            rng = np.random.default_rng([611, seed + k])
            cmd *= rng.normal(1, noise, shape)
            shifts = rng.normal(0, 3, (2, shape[0], 4))
            groups = np.maximum(q.astype(int) - 1, 0) // 8
            dx, dy = (
                rng.normal(0, 1, (2, *shape))
                + shifts[:, np.arange(shape[0])[:, None], groups]
            )
            tmp = gaussian_filter(
                rng.standard_normal(size),
                20 / np.sqrt(2) * d.res / np.array([160, d.pitch]),
                mode="wrap",
            )
            threshold = 1 + slope * (tmp - tmp.mean()) / tmp.std()
        else:
            dx = dy = np.zeros(shape)
            threshold = np.ones(size)
        change = deposit(
            table, cmd, dx, dy, threshold, d.pitch, d.res, d.stagger, 160.0
        )
        return observe(d, change * (-m["field"] / coefficient(d.layer, 0.0).real), None)

    # Give the decoder perfect knowledge of two average isolated responses.
    refs = np.zeros((2, 12, 170), int)
    refs[0, 0, 0] = 20
    refs[1, 1, 0] = 20
    h = (
        spectrum(d, np.stack([record(q, 0, 0.0) for q in refs])).transpose(1, 2, 3, 0)
        / 20
    )
    noise = {"ideal_heat": 0.0, "half_heat": 0.005, "full_heat": 0.01}[tag]
    scans = np.stack([record(q, i, noise) for i, q in enumerate(patches)])
    if ac:
        from zigzag_adc import acquire

        # Predict only the known pilot from the nominal response, without
        # per-mark errors or any knowledge of the payload.
        captured, clips = acquire(
            d, scans, record(patches[0], 0, 0.0), seed, looks, ret, eq
        )
    else:
        captured, clips = distort(d, scans, seed, looks, ret), None
    if save is not None:
        np.savez_compressed(save, signal=captured.astype("f4"), response=h)
    ll, diag = inverse(d, captured, patches[0], h, correct)
    if ac:
        diag["clips"] = clips
    return ll, dict(diag, power_sd=noise, distinct=int(len(np.unique(power))))


if __name__ == "__main__":
    run(
        "thermal",
        [
            (tag, 77, looks, seed)
            for seed in (501000000, 502000000, 503000000)
            for tag, looks in [
                ("ideal_heat", 0),
                ("ideal_heat", 16),
                ("half_heat", 16),
                ("full_heat", 16),
            ]
        ],
    )
