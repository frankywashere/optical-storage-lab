"""Extra sensitivity to the analog input baseline and a limited digitizer."""

import numpy as np
from drive_channel import electrons, REF
from pickup_trial import read_variants
from zigzag import run


def restore_lowpass(d, ac):
    # The high-pass response has already been equalized. Invert only
    # the 50 MHz analog low-pass transfer left by read_variants.
    from slow_adc import transfer

    rate = 4e9 * d.read_speed / d.pitch
    width = ac.shape[-1]
    f = np.fft.rfftfreq(width, 1 / rate)
    low = transfer(rate, width).copy()
    low[0] = 1
    low[1:] *= (1j * f[1:] + 2e4) / (1j * f[1:])
    inv = np.zeros_like(low)
    keep = np.abs(low) > 0.25
    inv[keep] = 1 / low[keep]
    return np.fft.irfft(np.fft.rfft(ac) * inv, axis=-1)


def acquire(d, scans, nominal_pilot, seed, looks, ret, eq=False):
    n = electrons(d) / 4 * ret / REF[d.layer]
    rng = np.random.default_rng([seed, 811])
    # 16 independent captures of one recording. Same nominal transfer
    # as the prior AC study, with gain for an 0.8-wide normalized span.
    shape = (len(scans), looks, *scans.shape[1:])
    raw = rng.poisson(scans[:, None] * n, size=shape) / n
    raw += rng.normal(0, 0.001, shape)
    _, ac, clips = next(read_variants(d, raw, False, 0.8))
    if eq:
        ac = restore_lowpass(d, ac)
    bias = (nominal_pilot - ac[0]).mean(1, keepdims=True)
    return ac + bias, int(clips)


if __name__ == "__main__":
    run(
        "adc",
        [
            (f"sl{i}_half_heat_correct_ac", p, 16, 870000000 + 1000000 * i, w)
            for p, w in [(77, 2100), (120, 2600)]
            for i in (0, 1, 2)
        ],
    )
