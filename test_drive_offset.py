"""Tests for equal-dose, multiple-reading optics."""

import unittest
from dataclasses import replace
import numpy as np
import drive_offset as D
import land500 as L


class OffsetTests(unittest.TestCase):
    def test_origin_matches_original_model(self):
        c = D.configs()["350"]
        rng = np.random.default_rng(77)
        mask = L.write(c, rng.integers(0, 8, L.SHAPE), rng)
        optic = [D.subsample(a, c, (0, 0)) for a in D.parts(c, mask)]
        for phase in (0, 30, 60, 90):
            ref = L.read(replace(c, photons=0, relief_deg=phase), mask, None)
            np.testing.assert_allclose(D.detect(optic, phase, 0, None), ref, atol=1e-12)

    def test_shifted_centres(self):
        c = D.configs()["350"]
        s = c.res
        x = np.arange(s * s * L.N).reshape(s * L.SHAPE[0], s * L.SHAPE[1])
        y = D.subsample(x, c, (-2, -2))
        self.assertEqual(y[0, 0], x[-2, -2])
        self.assertEqual(y[1, 1], x[s - 2, s + s // 2 - 2])

    def test_fourier_roundtrip(self):
        rng = np.random.default_rng(952)
        x = rng.normal(size=(4, *L.SHAPE))
        f = D.freq(x)
        np.testing.assert_allclose(f[1], L.split_fft(x[1]), atol=1e-12)
        np.testing.assert_allclose(D.inverse(f.transpose(1, 2, 0, 3)), x, atol=1e-12)

    def test_no_test_labels_used(self):
        rng = np.random.default_rng(4166)
        x = rng.integers(0, 8, (D.EQ + D.LOCAL + 3, *L.SHAPE))
        y = x + rng.normal(size=x.shape) * 0.03
        z, w = D.equalize([y], x)
        base = D.correct(z, x, 3, True, w)
        altered = x.copy()
        altered[D.EQ + D.LOCAL :] = 0
        other, v = D.equalize([y], altered)
        np.testing.assert_allclose(
            D.correct(other, altered, 3, True, v), base, atol=1e-12
        )
        self.assertEqual(base.shape, (3, *L.SHAPE))


if __name__ == "__main__":
    unittest.main()
