"""Independent synthetic timing test. No BDXL file data or precomputed shifts."""

from types import SimpleNamespace
import unittest
import numpy as np
from align_rx import align_estimate, train_align
from drive_channel import train, estimate


def synthetic(seed, sigma_nm):
    """Gaussian reader with an independent shift for each row and writing pass."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 32, size=(12, 170))
    f = np.fft.rfftfreq(680)
    kernel = -0.6 * np.exp(-0.5 * (2 * np.pi * f * 1.95) ** 2)
    signal = np.zeros((12, 680))
    for start in (1, 9, 17, 25):
        selected = (labels >= start) & (labels < start + 8)
        dx = rng.normal(0, sigma_nm, (12, 1))
        impulse = np.zeros_like(signal)
        impulse[:, ::4] = labels * selected / 31
        phase = np.exp(-2j * np.pi * f * dx * 4 / 205)
        signal += np.fft.irfft(np.fft.rfft(impulse) * kernel * phase)
    return labels, signal + rng.normal(0, 1.5e-4, signal.shape)


class AlignTests(unittest.TestCase):
    d = SimpleNamespace(tracks=1, pitch=205.0, size=32, stagger=False)

    def test_along_track(self):
        known, training = synthetic(4, 3)
        labels, signal = synthetic(55, 3)
        old = train(self.d, records=[(training, known)])
        r = estimate(self.d, old, training).reshape(known.shape) - known
        offsets = (r.mean(axis=1) - r.mean()).repeat(known.shape[1])
        ref = estimate(self.d, old, signal) - offsets
        reader = train_align(self.d, known, training)
        z = align_estimate(self.d, reader, signal)
        self.assertEqual(z.shape, (2040,))
        self.assertLess(np.std(z - labels.ravel()), np.std(ref - labels.ravel()))

    def test_no_shift(self):
        known, training = synthetic(7, 0)
        labels, signal = synthetic(56, 0)
        reader = train_align(self.d, known, training)
        z = align_estimate(self.d, reader, signal)
        self.assertLess(np.std(z - labels.ravel()), 0.14)
        np.testing.assert_array_equal(z, align_estimate(self.d, reader, signal))


if __name__ == "__main__":
    unittest.main()
