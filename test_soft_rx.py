"""Small deterministic checks for the calibration-only soft decoder."""

import unittest

import numpy as np

import soft_rx as rx


class TestSoftRead(unittest.TestCase):
    def test_interleave(self):
        scores = np.arange(rx.C.n).reshape(-1, 5)
        np.testing.assert_array_equal(rx._physical(rx._ordered(scores)), scores)

    def test_noisy_read_and_rejection(self):
        rng = np.random.default_rng(120)
        known = rng.integers(0, 32, size=(12, 170))
        shift = rng.normal(0, 0.4, size=(12, 1))
        estimates = known + shift + rng.normal(0, 0.27, size=known.shape)
        model = rx.soft_train(known, estimates.ravel())
        payload = rng.bytes(rx.C.b)
        labels = rx.C.encode(payload)
        z = labels + shift + rng.normal(0, 0.27, size=labels.shape)
        self.assertGreater(np.count_nonzero(np.rint(z) != labels), 0)
        self.assertEqual(rx.soft_read(model, z.ravel()), payload)
        self.assertIsNone(rx.soft_read(model, rng.uniform(0, 31, labels.size)))
        self.assertIsNone(rx.soft_read(model, np.full(labels.size, np.nan)))

    def test_unrepresented_calibration_shades(self):
        x = np.zeros((12, 170))
        center, sd, offset = rx.soft_train(x, x)
        np.testing.assert_array_equal(center, rx.C.l)
        self.assertTrue(np.all(sd > 0))
        self.assertTrue(np.all(offset == 0))


if __name__ == "__main__":
    unittest.main()
