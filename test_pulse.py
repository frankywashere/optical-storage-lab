"""Sanity and regression tests for the conditional pulse study."""

import unittest
import numpy as np
from pulse_channel import (
    Book,
    Physics,
    PULSES,
    impulses,
    heat,
    changed,
    calibrate,
    profile,
    mesh,
    maps,
    Reader,
)
from pulse_memory import pair_maps, events, Thermal
from pulse_follow import ceiling, SHAPE
from pulse_guard import SAFE, gaps
from pulse_study import FAST, SINGLE
from pulse_replay import recover, summed
from medium import V
from dataclasses import replace


class TestPulses(unittest.TestCase):
    def test_energy(self):
        for name in PULSES:
            t, w = impulses(name, Physics())
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertTrue(np.all(np.diff(t) > 0))

    def test_diffusion(self):
        p = Physics()
        t, _ = impulses("short", p)
        h = heat(0.0, 0.0, p, [("short", 1.0, 0.0)])
        self.assertGreater(h.max(), 0.8)
        self.assertLess(h.max(), 1.0)
        self.assertTrue(np.all(np.diff(h[len(t) - 1 :]) < 0))
        self.assertEqual(float(changed(h, p)), 0.0)
        self.assertGreater(changed(h, p, 2.0), 0.5)

    def test_width_and_energy(self):
        p = Physics()
        a = calibrate("short", 140, p)[0]
        b = calibrate("long", 140, p)[0]
        self.assertGreater(b, a)
        self.assertEqual(profile("long", a, p)["max_conversion"], 0.0)
        for name in ("short", "long", "pair"):
            e = calibrate(name, 140, p)[0]
            self.assertAlmostEqual(profile(name, e, p)["width50_nm"], 140, delta=1.1)

    def test_pair_against_full_history(self):
        # Align time grids so the full independent sum and pair routine see
        # exactly the same ages. 15 ns between write centres.
        b = Book(
            (172,), (-0.5 * (FAST.pitch - 15 * V), 0.5 * (FAST.pitch - 15 * V)), ticks=6
        )
        p = Physics()
        x, y, _ = mesh(b, 24)
        (a, e, z), (d, f, w) = events(b, p)
        prev = (d, f, w - b.pitch)
        direct = changed(heat(x, y, p, [prev, (a, e, z)]), p)
        isolated = changed(heat(x, y, p, [prev]), p) + maps(b, p, p, 24)[0, 0]
        correction = pair_maps(b, p, p, 24)[1, 0].reshape(x.shape)
        self.assertGreater(np.max(abs(correction)), 1e-5)
        np.testing.assert_allclose(isolated + correction, direct, atol=2e-6)

    def test_controlled_area(self):
        p = Physics()
        m = maps(SHAPE, p, p, 32)[0]
        x, y, area = mesh(SHAPE, 32)
        q = m.sum(axis=(1, 2))
        c = (m * x).sum(axis=(1, 2)) / q
        n = len(q) // 2
        np.testing.assert_allclose(q[:n], q[n:], rtol=0.001)
        np.testing.assert_allclose(c[:n], c[n:], atol=0.05)
        self.assertGreater(np.max(abs(m[:n] - m[n:])), 0.1)

    def test_code_labels(self):
        for b in (FAST, SHAPE, SINGLE):
            self.assertEqual(sorted(i for i, *_ in b.rows()), list(range(2**b.bits)))
        with self.assertRaises(ValueError):
            list(replace(FAST, widths=(1, 2, 3)).rows())

    def test_capacity(self):
        self.assertAlmostEqual(FAST.projection()["net_GB"], 161.98, delta=0.01)
        self.assertGreater(min(gaps(SAFE).values()), 2)
        self.assertLess(gaps(FAST)["gap_T"], 1)
        c = ceiling()
        self.assertGreater(c["upper_user_GB"], FAST.projection()["net_GB"])
        self.assertLess(c["upper_user_GB"], 1000.0)
        self.assertAlmostEqual(c["required_net_bits"], 25.54, delta=0.01)

    def test_summed_recovery(self):
        counts, data, _ = Thermal(FAST).write_read(62904, stack=False)
        self.assertEqual(recover(summed(counts)), data)
        with self.assertRaises(ValueError):
            recover(summed(counts)[:-1])

    def test_no_contrast(self):
        rd = Reader(FAST, r=1.0, phase=0.0)
        self.assertEqual(np.ptp(rd.templates, axis=0).max(), 0.0)
        self.assertFalse(rd.trial(62802, stack=False)["all_files"])

    def test_known_prefix_calibration(self):
        from pulse_pilot import estimate, prefix, references

        base, slope = references(FAST)
        self.assertEqual(len(prefix(FAST)), 64)
        for bias in (-0.02, 0.0, 0.02):
            observed = (base + bias * slope) ** 2
            self.assertAlmostEqual(estimate(FAST, observed), bias, places=5)

    def test_realization(self):
        from pulse_pilot import scenario

        r = scenario(FAST, 0.02, 0.01, [77111])
        self.assertEqual(r["corrected"], 1)
        self.assertEqual(r["control"], 0)
        self.assertLess(r["net_GB"], FAST.projection()["net_GB"])
