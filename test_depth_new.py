"""Independent numerical checks for depth_test.py."""

import unittest
import numpy as np
import depth_test as d


class TestDepth(unittest.TestCase):
    def test_geometry(self):
        q = d.requirements(2)
        self.assertEqual(q["added_planes"], 36)
        self.assertGreater(q["target_gb"], 1000)
        self.assertLess(q["target_gb"] - q["plane_gb"], 1000)
        z, pitch, intervals = d.place(36)
        self.assertEqual(len(z), 36)
        self.assertEqual(sum(intervals), 39)
        self.assertAlmostEqual(np.diff(np.sort(np.r_[z, d.DEPTHS])).min(), pitch)
        self.assertAlmostEqual(pitch, 1.15)

    def test_blur_against_direct_integral(self):
        # One thin plane, both fields in focus. Its two lateral PSFs
        # convolve to a Gaussian with variance sigma^2 for order 2 and 2.
        K = d.kernel(np.array([60.0]), 2, 2, continuous=False)
        image = np.fft.irfft2(K[:, :, 0, 0], s=d.SHAPE)
        y, x = [np.fft.fftfreq(n) * n for n in d.SHAPE]
        r2 = (x[None, :] * 2 * d.T / 1e3) ** 2 + (y[:, None] * d.PITCH / 1e3) ** 2
        shape = np.exp(-r2 / (2 * d.SIGMA**2))
        np.testing.assert_allclose(image, shape / shape.sum(), atol=4e-6)

    def test_dc(self):
        K = d.kernel(d.place(8)[0], 3, 1)
        np.testing.assert_allclose(K[0, 0].sum(axis=1), 1)

    def test_controls(self):
        self.assertEqual(d.simulate(4, 5, 0)["calibrated"]["exact_files"], 0)
        self.assertEqual(d.simulate(4, 5, 2)["calibrated"]["exact_files"], 4)
