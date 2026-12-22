import unittest
from math import factorial
import numpy as np
from review_balance import blocks, insert, labels


class BalancedTest(unittest.TestCase):
    def test_roundtrip(self):
        rng = np.random.default_rng(418)
        rows = np.stack(
            [rng.permutation(np.repeat(np.arange(8), 32)) for _ in range(6)]
        )
        data = np.full((12, 170), -1)
        insert(data, rows)
        np.testing.assert_array_equal(blocks(data), rows)
        self.assertTrue((data[:, 128:] == -1).all())
        np.testing.assert_array_equal(labels(blocks(data) * 0.82 + 1.17), rows)

    def test_swap(self):
        a = np.arange(256).reshape(1, -1) / 32
        b = a.copy()
        b[0, 31], b[0, 32] = a[0, 32], a[0, 31]
        self.assertEqual(np.count_nonzero(labels(a) != labels(b)), 2)

    def test_limit(self):
        n = factorial(256) // factorial(32) ** 8
        self.assertTrue(2**742 <= n < 2**743)


if __name__ == "__main__":
    unittest.main()
