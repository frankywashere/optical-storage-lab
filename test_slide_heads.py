import unittest
import numpy as np
import slide_heads as h


class HeadTests(unittest.TestCase):
    def test_budget(self):
        b = h.photons.budget()
        x = h.profile(b)
        self.assertEqual(len(x), 911)
        self.assertAlmostEqual(x[455], b["ideal_bright_counts"])
        a = h.scenario(x, "one_face", nearest=False)
        c = h.scenario(x, "nearest")
        self.assertAlmostEqual(a["centre_bright_counts"], c["centre_bright_counts"])
        self.assertGreater(
            c["worst_plane_bright_counts"], a["worst_plane_bright_counts"]
        )

    def test_parallel_power(self):
        x = np.array([8.0, 4.0, 2.0])
        ref = h.scenario(x, "a", 1, 2)
        shared = h.scenario(x, "b", 3, 2, shared=True)
        parallel = h.scenario(x, "c", 3, 2)
        self.assertAlmostEqual(
            ref["centre_bright_counts"], shared["centre_bright_counts"]
        )
        self.assertAlmostEqual(
            parallel["centre_bright_counts"], 3 * shared["centre_bright_counts"]
        )
        self.assertAlmostEqual(
            shared["centre_background"], 3 * ref["centre_background"]
        )

    def test_equalization(self):
        x = np.array([800.0, 400.0, 200.0])
        a = h.scenario(x, "near", 2, 2, adaptive=True)
        self.assertAlmostEqual(a["worst_plane_bright_counts"], 4 * 600)
        self.assertAlmostEqual(a["centre_bright_counts"], 4 * 600)
        self.assertAlmostEqual(
            (1 / a["centre_aggregate_MB_s"] + 2 / a["peak_aggregate_MB_s"]) / 3, 1 / 10
        )
