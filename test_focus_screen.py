import math
import unittest
import numpy as np
import focus_screen as m
import slide_cycle as previous
import slide_photons


class FocusTest(unittest.TestCase):
    def test_lattice(self):
        for p in (1, 2):
            self.assertAlmostEqual(
                m.lattice(p, 1.5, 0), slide_photons.read_sum(order=p)
            )
            w = previous.kernel(m.N, p)[:456]
            self.assertAlmostEqual(
                m.lattice(p, 1.5, 1),
                w[0] + 2 * np.sum(w[1:] * np.exp(-p * np.arange(1, 456) / m.Z)),
            )

    def test_visits(self):
        self.assertAlmostEqual(m.visit(gap=0, power=1, count=1)["additional_loss"], 0.5)
        self.assertAlmostEqual(m.visit()["additional_loss"], 0.244438298, places=7)
        self.assertLess(m.visit(order=2)["additional_loss"], 0.0012)

    def test_signal(self):
        for tau in (0.1, 1, 4):
            ref = (
                2
                * slide_photons.photo_fraction(tau / m.Z)
                * m.DWELL
                * m.LAMBDA
                * 1e-6
                / (6.62607015e-34 * 299792458)
            )
            self.assertAlmostEqual(m.signal(1.5, tau) / ref, 1, places=6)

    def test_grid(self):
        data = list(m.screen())
        self.assertEqual(len(data), 23520)
        self.assertFalse(any(r["passes"] for r in data if r["exponent"] == 1))
        self.assertTrue(any(r["passes"] for r in data if r["exponent"] == 2))

    def test_optimum(self):
        k = m.lattice(1, 1.5, 1)
        d, c = m.optimized_gap(k)
        for x in (0.8 * d, 1.2 * d):
            self.assertLess(math.exp(-0.5 * (k - 1) * x) * (-math.expm1(-x)), c)
        self.assertAlmostEqual(m.thermal(), 29.74909, places=4)
