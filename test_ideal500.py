"""Checks for the read-only 500 GB thought experiment."""

import unittest
import numpy as np

import ideal500 as m


class IdealTests(unittest.TestCase):
    def test_spacing_and_reference(self):
        row = m.attempt(4, seeds=m.SEEDS[:1])
        ref = m.bench.simulate(
            m.fixture(m.SEEDS[0])[0], row["pitch_nm"] / m.T, 1, m.SEEDS[0]
        )
        self.assertAlmostEqual(ref["attempted_GB"], 500)
        self.assertAlmostEqual(row["pitch_nm"], 127.1337831368)
        self.assertEqual(ref["exact"], row["files"][0]["exact"])
        self.assertEqual(ref["ber_percent"], round(row["raw_BER_pct"], 3))
        self.assertEqual(row["exact"], 1)

    def test_missing_spatial_frequencies(self):
        row = m.attempt(3, slow=True, seeds=m.SEEDS[:1])
        self.assertAlmostEqual(row["pitch_nm"], 95.35033735)
        self.assertAlmostEqual(row["lost_bins_pct"], 19.95287, places=4)
        self.assertAlmostEqual(row["projected_MBps"], 10)
        self.assertEqual(row["exact"], 0)

    def test_annular_transfer(self):
        f = m.bench.CUTOFF * np.linspace(-1.2, 1.2, 121)
        np.testing.assert_allclose(m.transfer(f, 1e-6), m.transfer(f, 0), atol=1e-10)
        h = m.transfer(f, 0.7)
        np.testing.assert_allclose(h, h[::-1], atol=1e-10)
        self.assertAlmostEqual(h[60], 1.0)
        self.assertEqual(h[-1], 0.0)
        self.assertGreaterEqual(h.min(), 0.0)

    def test_readback_phase_arc(self):
        opts = dict(layers=4, seeds=m.SEEDS[:1], slow=True, mode="phase")
        self.assertEqual(m.attempt(**opts, arc=180.0, jitter=0.5)["exact"], 1)
        self.assertEqual(m.attempt(**opts, arc=90.0)["exact"], 0)

    def test_single_variable_mapping(self):
        data = np.unpackbits(np.arange(64, dtype=np.uint8).reshape(-1, 1), axis=1)[
            :, 2:
        ].ravel()
        for mode in ("amplitude", "phase"):
            states, points, labels = m.single_axis(data, mode)
            table = abs(states[-64:, None] - points[None, :]).argmin(axis=1)
            np.testing.assert_array_equal(labels[table].ravel(), data)
            self.assertEqual(len(set(points)), 64)
            self.assertLessEqual(abs(points).max(), 1 + 1e-13)


if __name__ == "__main__":
    unittest.main()
