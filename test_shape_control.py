import unittest
from itertools import groupby, product

import shape_control as m


class ShapeControlTests(unittest.TestCase):
    def test_against_exhaustive_binary_words(self):
        for n in range(1, 14):
            strings = ("1" + "".join(tail) for tail in product("01", repeat=n - 1))
            legal = [
                seq
                for seq in strings
                if all(len(list(group)) in m.RUNS for _, group in groupby(seq))
            ]
            self.assertEqual(m.words(n), len(legal))
            self.assertEqual(
                m.words(n, paired=True), sum(x.endswith("0") for x in legal)
            )

    def test_shape_applies_to_marks_only(self):
        # 8T can be split 2+6 through 6+2, or 2+2+2+2.
        self.assertEqual(m.words(8, 3, paired=True), 5 * 3 + 3**2)
        self.assertEqual(m.words(24), 23822)

    def test_projection(self):
        self.assertAlmostEqual(m.rate(1), 0.67928626375)
        self.assertAlmostEqual(m.FRAMED_GB * m.rate(16), 263.61949636)
        k = m.report()["minimum_states_for_500GB"]
        self.assertLess(m.FRAMED_GB * m.rate(k - 1), 500)
        self.assertGreaterEqual(m.FRAMED_GB * m.rate(k), 500)
