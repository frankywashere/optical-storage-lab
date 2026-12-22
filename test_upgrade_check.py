"""Numerical checks for the optics and material screening calculations."""

import json
import unittest
from unittest.mock import patch
import upgrade_check as u


class UpgradeTests(unittest.TestCase):
    def test_nominal_tb(self):
        previous = u.bench.CUTOFF
        result = u.optical_case(405, 0.85, u.target_ticks())
        self.assertAlmostEqual(result["net_GB"], 1000)
        self.assertAlmostEqual(result["cutoff_per_micron"], 2 * 0.85 / 0.405)
        self.assertEqual(result["tested"], 3)
        self.assertEqual(result["exact"], 0)
        self.assertEqual(u.bench.CUTOFF, previous)

    def test_restores_on_error(self):
        previous = u.bench.CUTOFF
        with patch.object(u.bench, "simulate", side_effect=ValueError):
            with self.assertRaises(ValueError):
                u.optical_case(266, 1.25, 1)
        self.assertEqual(u.bench.CUTOFF, previous)

    def test_slab(self):
        x = u.slab(100, 100, 6)
        self.assertEqual(x["hypothetical_layers"], 300)
        self.assertAlmostEqual(x["six_layer_net_GB"] * 50, x["full_depth_net_GB"])
        self.assertAlmostEqual(x["full_depth_net_GB"], 15.21, places=2)
        self.assertEqual(u.film(1)["layers_for_TB"], 1067)
        self.assertEqual(u.film(0.38)["layers_for_TB"], 155)

    def test_ring_records(self):
        def get(name):
            return json.loads((u.OUT / (name + ".json")).read_text())

        base = get("ring_read")
        self.assertEqual(len(base), 24)
        for seed in {r["seed"] for r in base}:
            pairs = [r for r in base if r["seed"] == seed and r["base"] == "fast32"]
            self.assertEqual(len(pairs), 4)
            self.assertEqual([r["read_NA"] for r in pairs if r["exact"]], [1.25])
        stronger = get("ring_margin")
        self.assertEqual(sum(x["exact"] for x in stronger), 8)
        self.assertEqual(len({x["seed"] for x in stronger}), 3)
        self.assertEqual(sum(x["exact"] for x in get("ring_stress")), 3)
