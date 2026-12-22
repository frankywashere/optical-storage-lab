import unittest
import numpy as np
import slide_cycle as model
import slide_photons as photons


class CycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = model.slab()

    def test_lattice_matches_previous_unattenuated_sum(self):
        for order in (1, 2):
            k = model.kernel(911, order)
            self.assertAlmostEqual(
                k[0] + 2 * k[1:456].sum(), photons.read_sum(order=order)
            )

    def test_same_focal_dose_and_mean_speed(self):
        for f in (0, 0.001, 1):
            for fixed in (True, False):
                ratio, dwell = model.schedule(self.s["focus"], 3, f, fixed)
                local = ratio * self.s["focus"]
                np.testing.assert_allclose(dwell * (f * local + (1 - f) * local**2), 1)
                self.assertAlmostEqual(dwell.mean(), 3)
                if fixed:
                    np.testing.assert_allclose(dwell, 3)
                else:
                    np.testing.assert_allclose(ratio, ratio[0])

    def test_entering_and_exiting_beam(self):
        k = model.kernel(911, 1)
        # A source aimed toward the centre crosses the front and back layers.
        self.assertAlmostEqual(self.s["linear"][0, 455], k[455] * self.s["focus"][0])
        self.assertLess(self.s["linear"][-1, 455], self.s["linear"][0, 455])
        self.assertAlmostEqual(self.s["linear"][0, 1], self.s["linear"][-1, -2])

    def test_prior_signal_and_wear(self):
        a = model.cycle(self.s)
        b = model.cycle(self.s, scans=25)
        self.assertEqual(round(a["weakest_bright_counts_fresh"]), 8143)
        self.assertAlmostEqual(
            a["H_min_mW_for_read_life"], 2 * b["H_min_mW_for_read_life"]
        )
        self.assertAlmostEqual(
            a["min_read_survival_at_write_cap"],
            b["min_read_survival_at_write_cap"] ** 4,
        )
        self.assertFalse(a["wear_and_bright_screen_possible_at_cap"])

    def test_linear_tail_and_fixed_speed(self):
        def at(f):
            return model.cycle(
                self.s, lanes=3, mode="power", linear=f, constant_speed=True
            )

        ideal, trace, linear = map(at, [0, 0.001, 1])
        self.assertAlmostEqual(ideal["slowest_write_MB_s"], 10)
        self.assertAlmostEqual(ideal["slowest_read_MB_s"], 10)
        self.assertGreater(ideal["minimum_postwrite_blank_survival"], 0.94)
        self.assertGreater(ideal["min_read_survival_at_write_cap"], 0.95)
        self.assertLess(trace["min_read_survival_at_write_cap"], 0.41)
        self.assertLess(linear["centre_postwrite_blank_survival"], 1e-35)

    def test_quarter_yield_changes_counts_only(self):
        a = model.cycle(self.s, lanes=3)
        b = model.cycle(self.s, lanes=3, yield_fraction=0.25)
        self.assertAlmostEqual(
            a["weakest_bright_counts_fresh"], 4 * b["weakest_bright_counts_fresh"]
        )
        self.assertAlmostEqual(
            a["min_peak_write_mW_per_lane"], b["min_peak_write_mW_per_lane"]
        )
        self.assertTrue(a["wear_and_bright_screen_possible_at_cap"])
        self.assertFalse(b["wear_and_bright_screen_possible_at_cap"])


if __name__ == "__main__":
    unittest.main()
