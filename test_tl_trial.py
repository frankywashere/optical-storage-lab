"""Numerical checks for the three-layer price screen."""

import json
import unittest
import numpy as np

from tl_screen import OUT, PIND, TARGET as CALIB
from tl_trial import COST, TARGET, LENGTH, CODE, perfect, setup, budget, known
from tl_inverse import decode
from tl_heat import dose_table, STEPS, deposit


class TripleTest(unittest.TestCase):
    def test_geometry(self):
        geometric_nm = np.pi * (58**2 - 24**2) * 1e12 / 320
        self.assertLess(abs(1 - LENGTH / geometric_nm), 0.0001)
        self.assertEqual(509152 * 65536 * 3, 100103356416)
        self.assertEqual(CODE.payload, 156392)
        self.assertAlmostEqual(COST * 1000 / TARGET, 402.2457463678)
        self.assertLess(budget(77)["dollars_tb"], TARGET)
        self.assertGreater(budget(78)["dollars_tb"], TARGET)
        self.assertAlmostEqual(budget(194)["gb"], 160.593158296)

    def test_profiles(self):
        np.testing.assert_allclose(PIND[0, :3], [13.1, 12.3, 12])
        np.testing.assert_allclose(CALIB[2], [0.45, 0.42, 1.4, 1.55])
        rows = json.loads((OUT / "screen.json").read_text())
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(i["checked"] for i in rows), 432000)
        for k, row in enumerate(rows):
            m = row["models"][0]
            self.assertLessEqual(m["score"], 1.0)
            self.assertEqual(m["layer"], k % 3)
            self.assertEqual(
                row["fine_hits"], sum(x["score"] <= 1 for x in row["models"])
            )

    def test_optical_collision(self):
        a = np.tile([0.0, 31.0], (12, 85))
        for j in range(3):

            def diff(p):
                d = setup(j, p)
                return np.max(abs(perfect(d, a) - perfect(d, 31.0 - a)))

            self.assertLess(diff(77), 1e-12)
            self.assertGreater(diff(194), 0.05)

    def test_inverse(self):
        d = setup(1, 194)
        a, b = known(1), known(2)
        ll, diagnostic = decode(d, [a, b])
        self.assertEqual(diagnostic["lost_modes"], 0)
        self.assertLess(diagnostic["calibration_rms"], 1e-7)
        self.assertEqual(ll.shape, (1, 2040, 5))

    def test_dose(self):
        h = np.random.default_rng(19).random((5, 7, 84))
        lut = dose_table(h, 4.0, 20.0, 0.25)
        for k in [0, 128, 145, 225, 400, 511, 512]:
            v = np.maximum(h * 4 * k / STEPS - 1.0, 0).sum(2) * 0.25 / 20
            np.testing.assert_allclose(lut[:, :, k], v, atol=1e-6)

    def test_single_impulse(self):
        table = np.zeros((191, 77, STEPS + 1), dtype="f4")
        table[95, 0, :] = np.arange(STEPS + 1) / 100
        patch = np.zeros((12, 170))
        patch[3, 1] = 123.5
        z = np.zeros_like(patch)
        threshold = np.ones((12 * 8, 170 * 8))
        x = deposit(table, patch, z, z, threshold, 194.0, 8, True)
        self.assertAlmostEqual(x[24, 12], 1 - np.exp(-1.235), places=6)
        self.assertEqual(np.count_nonzero(x), 1)


if __name__ == "__main__":
    unittest.main()
