"""Regression tests for saved designs, reconstruction and the new write model."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from drive_write import OUT, NX, NY, N, write, program
from drive_validate import replay
from drive_refine import best
from drive_confirm import fast
from drive_channel import observe, capture, train, estimate, decode, decide


class TestDrive(unittest.TestCase):
    def test_budget(self):
        for d, target, rows in [(best(1, 180), 180, 1), (fast(225), 225, 2)]:
            length = 4 * np.pi * (58**2 - 24**2) * 1e12 / 320
            per_cell = 211 * d.bits / (12 * 170) * 48 / 50
            self.assertAlmostEqual(d.gb, target)
            self.assertAlmostEqual(d.gb, rows * length / d.pitch * per_cell / 1e9)
            self.assertAlmostEqual(d.rate, 10.5)
            self.assertAlmostEqual(
                d.rate, per_cell * min(d.speed, d.read_speed) * 1000 / d.pitch
            )
            self.assertEqual(d.tracks, rows)
            self.assertEqual(d.check, 32)
            powers, _ = program(d)
            self.assertEqual(powers[0], 0)
            self.assertTrue(np.all(np.diff(powers) > 0))
            self.assertGreater(np.ptp(np.diff(powers)), 0.01)

    def test_footprints(self):
        d = replace(best(1, 180), noise=0.0, jitter=0.0)
        rng = np.random.default_rng(435)
        states = np.zeros((NY, NX), dtype=int)
        blank = write(d, states, rng)
        self.assertEqual(np.count_nonzero(blank), 0)
        np.testing.assert_allclose(observe(d, blank, None), 1.0)
        areas = []
        for i in range(d.size):
            states[1, 20] = i
            mask = write(d, states, rng)
            self.assertTrue(np.all((mask >= 0) & (mask <= 1)))
            areas.append(mask.sum())
        self.assertTrue(np.all(np.diff(areas) > 0))
        same = write(replace(d, stagger=False), states, rng)
        np.testing.assert_allclose(np.roll(same, d.res // 2, axis=1), mask)

    def test_calibrated_read(self):
        for d in [best(1, 180), fast(225)]:
            decoder = train(d, records=[capture(d, i) for i in [9016501, 9016502]])
            signal, _, files, bits = capture(d, 9016503)
            z = estimate(d, decoder, signal)
            self.assertEqual(decide(d, z).shape, (N, d.bits))
            self.assertEqual(bits.shape, (N, d.bits))
            self.assertEqual(decode(d, z), files)

    def test_blind_trace(self):
        with np.load(OUT / "blind.npz", allow_pickle=False) as data:
            self.assertEqual(
                set(data.files),
                {"design", "trace", "means", "mean", "avg", "w", "side", "correction"},
            )
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "recovered"
            replay(OUT / "blind.npz", dst)
            self.assertEqual(len(dst.read_bytes()), 633)
            self.assertEqual(dst.read_bytes(), (OUT / "original.bin").read_bytes())

    def test_fresh_trials(self):
        groups = json.loads((OUT / "holdout.json").read_text())
        self.assertEqual(len(groups), 8)
        self.assertEqual(
            {(round(g["gb"]), g["design"]["layer"]) for g in groups},
            {(gb, i) for gb in [180, 225] for i in range(4)},
        )
        self.assertEqual(len({t["seed"] for g in groups for t in g["tests"]}), 384)
        for g in groups:
            self.assertEqual(g["passed"], 48)
            self.assertTrue(all(t["ok"] for t in g["tests"]))
            self.assertAlmostEqual(
                g["ber"],
                sum(t["errors"] for t in g["tests"]) / (N * 48 * g["design"]["bits"]),
            )
            self.assertEqual(g["data_bytes"], 48 * 211 * g["design"]["bits"])


if __name__ == "__main__":
    unittest.main()
