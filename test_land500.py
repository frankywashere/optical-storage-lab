import unittest
from dataclasses import replace
import numpy as np

import land500 as L
import land_decode as D


class LandTest(unittest.TestCase):
    def test_capacity(self):
        c = L.Case()
        self.assertEqual(c.dy, 160)
        self.assertAlmostEqual(c.dx, 181.18612, places=4)
        self.assertAlmostEqual(c.rate, 35.119125, places=5)
        self.assertAlmostEqual(c.dx / 2, replace(c, rows=1).dx)
        self.assertAlmostEqual(c.dx * 0.75, replace(c, layers=3).dx)

    def test_gray_streams(self):
        rng = np.random.default_rng(3)
        for k in range(1, 7):
            bits = rng.integers(0, 2, (L.N, k), dtype=np.uint8)
            np.testing.assert_array_equal(L.unpack(L.pack(bits), k), bits)

    def test_flat_response(self):
        for q in [0, 0.68]:
            c = L.Case(stagger=True, read_hole=q, photons=0)
            for value in (0, 0.07, 0.8):
                mask = np.full(
                    (L.SHAPE[0] * c.res, L.SHAPE[1] * c.res), value, dtype=float
                )
                np.testing.assert_allclose(L.read(c, mask, None), value, atol=1e-10)
            gain = L.response(c.dx, c.dy, c.res, c.read_hole)
            self.assertAlmostEqual(gain[0, 0], 1)
            self.assertAlmostEqual(gain[0, -1], 0)

    def test_relief_matches_flat_limit(self):
        c = L.Case(stagger=True, photons=0, write_hole=0.68)
        rng = np.random.default_rng(405)
        x = rng.integers(0, 16, L.SHAPE)
        mask = L.write(c, x, rng)
        np.testing.assert_allclose(
            L.read(c, mask, None),
            L.read(replace(c, relief_deg=1e-9), mask, None),
            atol=1e-8,
        )
        np.testing.assert_allclose(
            L.read(replace(c, relief_deg=60), np.zeros_like(mask), None), 0, atol=1e-12
        )

    def test_blank_and_bright(self):
        c = L.Case(stagger=True, jitter=0, dose=0)
        rng = np.random.default_rng(900)
        for q in [0.0, 0.68]:
            m = replace(c, write_hole=q)
            x = np.zeros(L.SHAPE, int)
            self.assertEqual(L.write(m, x, rng).sum(), 0.0)
            x[1, 1] = 15
            a = L.write(m, x, rng)
            self.assertEqual(np.unravel_index(np.argmax(a), a.shape), (8, 12))
            area = a.sum() * m.dx * m.dy / m.res**2
            self.assertAlmostEqual(area / (np.pi * m.radius**2), 1, delta=0.02)
            self.assertTrue(np.all(np.diff(L.calibration(q, 80.0, 4)) > 0))

    def test_file_and_error(self):
        easy = L.Case(225, 2, stagger=True)
        hard = L.Case(500, 4, stagger=True)
        self.assertTrue(L.trial(easy, L.train(easy), 303005)["exact"])
        self.assertFalse(L.trial(hard, L.train(hard), 303005)["exact"])

    def test_new_decoder(self):
        c = L.Case(500, 4, stagger=True, write_hole=0.68, jitter=0, dose=0, photons=0)
        w = L.train(c)
        local = D.local_model(c, w)
        result = L.trial(c, w, 303007, local)
        self.assertTrue(result["exact"])
        self.assertLess(result["errors"], L.trial(c, w, 303007)["errors"])


if __name__ == "__main__":
    unittest.main()
