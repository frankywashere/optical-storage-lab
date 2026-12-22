import unittest
import math
import numpy as np
from scipy.integrate import quad
import slide_lab as m
import slide_photons as p
import slide_measure as a


class Slide(unittest.TestCase):
    def test_uniform_log_dose(self):
        self.assertEqual(m.loss(gap=1)["remaining"], m.loss(gap=50)["remaining"])
        self.assertGreater(
            m.loss(gap=50, order=2)["remaining"], m.loss(gap=1, order=2)["remaining"]
        )
        peak = m.loss()["max_contrast_dose"]
        self.assertGreater(
            m.loss(dose=peak)["focal_difference"],
            m.loss(dose=peak + 0.1)["focal_difference"],
        )

    def test_geometry(self):
        g = m.geometry()
        self.assertEqual(g["planes_for_tb"], 911)
        self.assertAlmostEqual(g["net_gb"], 54.931640625)
        self.assertAlmostEqual(g["site_ns_at_10MBs"], 9.375)

    def test_blank_and_translation(self):
        bits = np.zeros((3, *m.SHAPE))
        np.testing.assert_allclose(m.read_image(bits, steps=10), 1, atol=1e-9)
        bits[1, 10, 12] = 1
        a = m.read_image(bits, steps=30)
        b = m.read_image(np.roll(bits, 5, axis=2), steps=30)
        self.assertEqual(np.unravel_index(a.argmin(), m.SHAPE), (10, 12))
        np.testing.assert_allclose(b, np.roll(a, 5, axis=1), atol=1.0e-9)

    def test_payload(self):
        a, _ = m.pages_for(1, m.SEEDS[0])
        b, _ = m.pages_for(23, m.SEEDS[0])
        np.testing.assert_array_equal(a[0], b[11])
        q = m.trial(1, 20, 1, m.D, m.SEEDS[0])
        self.assertTrue(q["readings"][-1]["exact"])

    def test_light(self):
        mu = 0.003
        factor = (1 - math.sqrt(1 - (m.NA / m.INDEX) ** 2)) / 4
        expected = quad(
            lambda z: mu * math.exp(-mu * z) / (1 + ((z - 455.5) / m.ZR) ** 2),
            0,
            911,
            points=[455.5],
        )[0]
        self.assertAlmostEqual(p.photo_fraction(mu), expected * factor, places=10)
        self.assertAlmostEqual(p.budget()["read_ns"], 9.375)
        self.assertGreater(p.read_sum(), 1.0)

    def test_measurement(self):
        def example(power, order):
            return dict(
                pair="x",
                power_mW=power,
                dwell_us=1 / power,
                dark_before=1,
                dark_after=1,
                target_before=101,
                target_after=1 + 90 * math.exp(-0.05 * power ** (order - 1)),
                control_before=101,
                control_after=91,
                neighbor_before=101,
                neighbor_after=91,
            )

        for pwr in (1.0, 1.5, 2.0):
            result = next(a.analyze([example(1, pwr), example(4, pwr)]))
            self.assertAlmostEqual(result["apparent_order"], pwr)
            self.assertEqual(result["neighbor_loss_high"], 0.0)
            self.assertEqual(result["energy_ratio"], 1.0)
