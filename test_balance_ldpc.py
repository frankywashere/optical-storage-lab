"""Deterministic tests for the experimental optical channel's LDPC code."""

import unittest

import numpy as np

from balance_ldpc import _graph, decode, encode


class BalanceLDPC(unittest.TestCase):
    def test_systematic_and_checks(self):
        rng = np.random.default_rng(23)
        for k, n in [
            (3, 4),
            (10, 14),
            (256, 320),
            (4096, 6120),
            (4452, 6100),
            (5400, 6120),
        ]:
            with self.subTest(k=k, n=n):
                src = rng.integers(0, 2, k, dtype=np.uint8)
                code = encode(src, n)
                self.assertEqual(code.shape, (n,))
                self.assertEqual(code.dtype, np.uint8)
                np.testing.assert_array_equal(code[:k], src)
                starts, cols = _graph(k, n)
                syndrome = np.add.reduceat(code[cols], starts[:-1]) % 2
                self.assertEqual(len(syndrome), n - k)
                self.assertFalse(np.any(syndrome))
                decoded = decode(1.0 - 2.0 * code, k, iterations=0)
                self.assertEqual(decoded.dtype, np.uint8)
                np.testing.assert_array_equal(decoded, src)

    def test_reproducible_reference(self):
        src = np.arange(20, dtype=np.uint8) % 2
        reference = np.fromiter(map(int, "00001111011001110100"), dtype=np.uint8)
        np.testing.assert_array_equal(encode(src, 40)[20:], reference)

    def test_low_confidence_errors_and_erasures(self):
        rng = np.random.default_rng(1)
        src = rng.integers(0, 2, 4452, dtype=np.uint8)
        soft = 1.0 - 2.0 * encode(src, 6100)
        soft[::53] *= -0.04
        soft[1::53] = 0.0
        original = soft.copy()
        self.assertIsNone(decode(soft, len(src), iterations=0))
        np.testing.assert_array_equal(decode(soft, len(src)), src)
        np.testing.assert_array_equal(soft, original)

    def test_awgn(self):
        rng = np.random.default_rng(817)
        for k, n, sigma in [(4096, 6120, 0.6), (4452, 6100, 0.55), (5400, 6120, 0.4)]:
            with self.subTest(k=k, n=n, sigma=sigma):
                for _ in range(8):
                    src = rng.integers(0, 2, k, dtype=np.uint8)
                    code = encode(src, n)
                    obs = 1.0 - 2.0 * code + sigma * rng.standard_normal(n)
                    self.assertGreater(np.count_nonzero((obs < 0) != code), 0)
                    np.testing.assert_array_equal(decode(obs * 2 / sigma**2, k), src)

    def test_erased_and_bad_inputs(self):
        self.assertIsNone(decode(np.zeros(6120), 4096))
        for bad in ([], [1, 2], [[1, 0]], [0] * 4):
            with self.assertRaises(ValueError):
                encode(bad, 4)
        with self.assertRaises(ValueError):
            decode([1, np.nan, 0], 2)
        with self.assertRaises(ValueError):
            decode([1, 1, 1], 2, -1)


if __name__ == "__main__":
    unittest.main()
