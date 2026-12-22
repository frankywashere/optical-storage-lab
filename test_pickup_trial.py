"""Offline checks for the hardware sensitivity experiments."""

from dataclasses import replace
import unittest
import numpy as np
import pickup_trial as pt


class PickupTest(unittest.TestCase):
    def test_selectors_cover_once(self):
        for levels in (8, 21, 31):
            labels = np.tile(np.arange(levels + 1), (12, 1))
            active = list(pt.passes_for(labels, levels))
            self.assertEqual(len(active), (levels + 7) // 8)
            for use in active:
                self.assertLessEqual(len(np.unique(labels[use])), 8)
            np.testing.assert_array_equal(np.sum(active, axis=0), labels > 0)
        with self.assertRaises(ValueError):
            list(pt.passes_for(np.array([32]), 31))

    def test_one_pass_matches_reference(self):
        m = pt.mac.getdata()[0]
        j = m["layer"]
        d = pt.mac.config(m, pt.PITCH[j], pt.RATE, 0.005, True, 3.5)
        labels = np.random.default_rng(12).integers(0, 8, (12, 170))
        p = np.linspace(0, 1.25 * pt.PIND[1, j], 8)
        old = pt.mac.burned(d, m, p, labels, 521, 0.01)
        new = pt.record(d, m, p, labels, 521, 0.01, 0.0)
        self.assertGreater(np.max(old), 0)
        np.testing.assert_allclose(old, new, rtol=1e-10, atol=1e-11)

    def test_pack_and_highpass_inverse(self):
        x = np.random.default_rng(27).normal(size=(7, 12, 680))
        stream = pt.pack_rows(x)
        np.testing.assert_array_equal(pt.unpack_rows(stream, 7), x)
        h = pt.ac_response(stream.shape[-1], 153.8e6)
        self.assertEqual(h[0], 0)
        y = np.fft.irfft(np.fft.rfft(stream) * h)
        z = pt.restore(y, h)
        np.testing.assert_allclose(
            z, stream - stream.mean(axis=-1, keepdims=True), atol=1e-11
        )

    def test_power_rounding(self):
        for j in range(4):
            top = pt.PIND[1, j] * 1.25
            p = np.linspace(0, top, 4000)
            for bits in [5, 8, 10]:
                q = pt.dose_grid(p, j, bits)
                self.assertEqual(len(np.unique(q)), 2**bits)
                self.assertLessEqual(
                    np.max(abs(q - p)), top / (2 * (2**bits - 1)) + 1e-12
                )

    def test_adc_agrees_with_reference(self):
        m = pt.mac.getdata()[0]
        d = replace(pt.mac.config(m, 205, pt.RATE, 0.005, True, 3.5), bits=5)
        mask = np.random.default_rng(4).uniform(0, 0.45, (12 * d.res, 170 * d.res))
        variants = {
            name: s
            for name, s, _ in pt.read_variants(
                d, pt.signals(d, mask, 5)[None, ...], True
            )
        }
        for key, dc, scale, offset in [
            ("short_ac", False, 512, -0.25),
            ("absolute", True, 320, 0.25),
        ]:
            y = (pt.mac.device(d, mask, 5, dc).mean(axis=0) + 0.5) / scale + offset
            np.testing.assert_array_equal(variants[key][0], y)
        np.testing.assert_allclose(
            variants["long_ac"], variants["short_ac"], atol=1 / 512
        )


if __name__ == "__main__":
    unittest.main()
