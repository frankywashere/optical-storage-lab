import unittest
import numpy as np
import packet
import slide_after as model
import slide_lab as lab


class AfterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = model.cases()
        cls.sample = np.array([[0.7, 0.8], [0.9, 1.0]])
        cls.six = next(
            r
            for r in cls.rows
            if r["lanes"] == 6
            and r["timing"] == "after"
            and r["contrast_fraction"] == 1
        )

    def test_independent_payloads(self):
        self.assertFalse(set(model.SEEDS) & set(lab.SEEDS))
        self.assertEqual(len(set(model.SEEDS)), 12)
        self.assertEqual(packet.encoded_bits(lab.SIZE), np.prod(lab.SHAPE))

    def test_cycle_link(self):
        self.assertEqual(round(self.six["bright_counts"]), 8094)
        self.assertEqual(self.six["background"], 600)
        self.assertEqual(self.six["relative_blank_factor"], 1)
        self.assertTrue(self.six["retains_90_percent"])

    def test_contrast_only_changes_deviations(self):
        before = model.expected(self.sample, self.six)
        reduced = model.expected(self.sample, dict(self.six, contrast_fraction=0.8))
        self.assertAlmostEqual(before.mean(), reduced.mean())
        self.assertAlmostEqual(0.8 * before.std(), reduced.std())

    def test_counting_and_repeatability(self):
        orig = np.random.default_rng(904).bytes(lab.SIZE)
        bits = packet.encode(orig).reshape(lab.SHAPE)
        image = 1 - 0.4 * bits

        def trial():
            return model.evaluate(bits, orig, image, self.six, 910, 0, draws=5)

        a = trial()
        self.assertEqual(a, trial())
        self.assertTrue(a["first_exact"])
        self.assertEqual(a["exact_including_first"], 5)
        self.assertEqual(a["total_raw_errors"], 0)
        mismatch = model.evaluate(
            bits, bytes(lab.SIZE), image, self.six, 910, 0, draws=5
        )
        self.assertEqual(mismatch["exact_including_first"], 0)

    def test_end_to_end(self):
        rows = model.study(seeds=model.SEEDS[:1], draws=2)["rows"]
        six = next(
            r
            for r in rows
            if r["lanes"] == 6
            and r["timing"] == "after"
            and r["contrast_fraction"] == 1
        )
        weak = next(
            r
            for r in rows
            if r["lanes"] == 3
            and r["timing"] == "after"
            and r["yield_fraction"] == 0.25
        )
        self.assertTrue(six["first_exact_files"])
        self.assertEqual(six["exact_noise_draws"], 2)
        self.assertEqual(weak["exact_noise_draws"], 0)


if __name__ == "__main__":
    unittest.main()
