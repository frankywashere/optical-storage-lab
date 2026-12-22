"""Spatial perturbation checks for the enhanced material model."""

from dataclasses import replace
import unittest
import numpy as np
from balance_medium import terrain, models, gradient
from balance_study import design, adjust, calibrate, NX, NY
from calib_files import imprint


class TestMedium(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = models()[0]
        cls.d = replace(adjust(design(180, 0), 64, True), pitch=160.0)
        cls.p, _ = calibrate(cls.d, cls.m, 485)
        cls.pattern = np.random.default_rng(94).integers(0, 8, (NY, NX), dtype="u1")
        cls.g = terrain(cls.d, 123)

    def record(self, m):
        return imprint(self.d, m, self.p, self.pattern, np.random.default_rng(4321))

    def test_surface(self):
        g = self.g
        np.testing.assert_array_equal(terrain(self.d, 123), g)
        self.assertAlmostEqual(g.std(), 1.0)
        self.assertAlmostEqual(g.mean(), 0.0)
        for axis, offset in enumerate((1, 2)):
            rho = np.mean(g * np.roll(g, offset, axis=axis))
            self.assertAlmostEqual(rho, np.exp(-0.5), delta=0.025)
        self.assertGreater(gradient(self.d, self.m, self.p[4]), 0.0)

    def test_uniform_and_direction(self):
        a = self.record(self.m)
        for label in [1.0, 0.96, 1.04]:
            b = self.record(dict(self.m, threshold=np.full(self.g.shape, label)))
            if label == 1.0:
                np.testing.assert_array_equal(a, b)
            else:
                self.assertTrue(np.all((a - b) * np.sign(label - 1) >= -1.0e-12))
                self.assertGreater(np.abs(a - b).mean(), 1.0e-4)

    def test_field(self):
        b = self.record(dict(self.m, threshold=1 + 0.03 * self.g))
        a = self.record(self.m)
        self.assertGreater(np.abs(b - a).mean(), 1.0e-4)
        self.assertTrue(np.all((a - b) * self.g >= -1.0e-12))
        with self.assertRaises(ValueError):
            self.record(dict(self.m, threshold=np.zeros((NY, NX))))


if __name__ == "__main__":
    unittest.main()
