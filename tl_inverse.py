"""An intentionally generous control. Invert known, noiseless rectangle imaging."""

from dataclasses import replace
from functools import lru_cache
import numpy as np
from drive_write import NY, NX


def _loss(d, signal):
    # Undo the aperture + 95 MHz front end before taking the positive field root.
    # 4 samples/site is above the intensity Nyquist rate for the pitches tested.
    freq = np.fft.rfftfreq(NX * 4, d.pitch / (4 * d.read_speed)) * 1000
    h = np.sinc(freq * 0.001 * d.pitch / (4 * d.read_speed)) / np.sqrt(
        1 + (freq / d.bandwidth) ** 4
    )
    y = np.fft.irfft(np.fft.rfft(signal) / h, axis=-1)
    return 1 - np.sqrt(np.maximum(y, 0))


@lru_cache(12)
def _template(d):
    from tl_trial import perfect

    # For this control, tracks have no stagger. One model impulse suffices
    # for all periodic translates, including radial leakage between rows.
    mark = np.zeros((NY, NX))
    mark[0, 0] = 1
    frame = _loss(d, perfect(d, mark))
    return np.fft.fft2(frame.reshape(NY, NX, 4), axes=(0, 1))


def decode(d, patches):
    from tl_trial import perfect

    d = replace(d, stagger=False)
    h = _template(d)
    weight = np.sum(abs(h) ** 2, axis=-1)
    ok = weight > weight.max() * 1e-14
    scans = np.array([perfect(d, p) for p in patches])
    spec = np.fft.fft2(_loss(d, scans).reshape(-1, NY, NX, 4), axes=(1, 2))
    projected = np.einsum("ijkl,jkl->ijk", spec, h.conj())
    projected[:, ~ok] = 0
    projected[:, ok] /= weight[ok]
    levels = np.fft.ifft2(projected, axes=(1, 2)).real.reshape(len(scans), -1)
    known = patches[0].ravel()
    sd = max(0.14, float((levels[0] - known).std()))
    from comp_joint import likelihoods

    rx = (np.arange(32), np.full(32, sd), 0.0)
    return np.array([likelihoods(level, rx) for level in levels[1:]]), dict(
        lost_modes=int((~ok).sum()), calibration_rms=float((levels[0] - known).std())
    )
