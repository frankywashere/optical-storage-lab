"""Checks for the two blind recovery retries."""

import json
import unittest
from pathlib import Path
import numpy as np
from review_drift import recenter, run, closest


class DriftTest(unittest.TestCase):
    def test_centers(self):
        for k in [4, 8]:
            x = np.repeat(np.arange(k), 128)
            y = x + 0.20 + 0.02 * x
            np.testing.assert_allclose(recenter(y, k), x, atol=1e-8)
            z = y[:64]
            np.testing.assert_equal(recenter(z, k), z)

    def test_reports(self):
        data = json.loads(
            (Path(__file__).parent / "calib_results/review_drift.json").read_text()
        )
        self.assertEqual(len(data), 40)
        seeds = set()
        for group in data:
            self.assertEqual(group["n"], len(group["records"]))
            for j, (_, baseline, whole, triggered, region) in enumerate(
                group["records"]
            ):
                self.assertTrue(0 <= baseline <= whole <= region <= 1)
                self.assertEqual(triggered, 1 - baseline)
                seed = group["start"] + 2 + j
                self.assertNotIn(seed, seeds)
                seeds.add(seed)
        self.assertEqual(len(seeds), 48 + 192 * 9)
        self.assertEqual(
            sum(t[4] for g in data if g["case"] == "skew" for t in g["records"]), 170
        )

    def test_replay(self):
        groups = json.loads(
            (Path(__file__).parent / "calib_results/review_drift.json").read_text()
        )
        for name, base, layer in [("step", 31_000_000, 1), ("skew", 53_000_000, 2)]:
            data = run((closest()[layer], name, base, 6))
            saved = next(g for g in groups if g["start"] == data["start"])
            self.assertEqual(data["records"], saved["records"][:6])


if __name__ == "__main__":
    unittest.main()
