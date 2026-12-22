"""Run with python3 -B -m unittest test_balance_map.

For a larger swap experiment, call swap_stats(levels, trials, seed).
"""

from math import factorial, prod
import unittest

import numpy as np

from balance_map import capacity, decode, encode


def reference_rank(symbols, levels):
    """Slow independent check by counting suffixes from scratch."""
    counts = [256 // levels] * levels
    rank = 0
    for i, s in enumerate(symbols.tolist()):
        for smaller in range(s):
            if counts[smaller]:
                counts[smaller] -= 1
                rank += factorial(255 - i) // prod(map(factorial, counts))
                counts[smaller] += 1
        counts[s] -= 1
    return rank


def swap_stats(levels=8, trials=1000, seed=20261220):
    """Swap two sites of adjacent shades, preserving the entire histogram.

    Choose a shade pair uniformly, then one random site of each shade.
    The two sites need not be physical neighbors. Count rejected words
    separately from bit errors in words that remain in the codebook.
    """
    rng = np.random.default_rng(seed)
    errors = []
    for _ in range(trials):
        bits = rng.integers(2, size=capacity(levels), dtype=np.uint8)
        word = encode(bits, levels)
        lower = rng.integers(levels - 1)
        i = rng.choice(np.flatnonzero(word == lower))
        j = rng.choice(np.flatnonzero(word == lower + 1))
        word[i], word[j] = word[j], word[i]
        try:
            recovered = decode(word, levels)
        except ValueError:
            # An in-range, still-balanced word can only fail the rank test.
            continue
        errors.append(np.count_nonzero(bits != recovered))
    return {
        "levels": levels,
        "trials": trials,
        "rejected": trials - len(errors),
        "silent_corruptions": sum(e > 0 for e in errors),
        "mean_bad_bits_if_accepted": float(np.mean(errors)) if errors else None,
        "median_bad_bits_if_accepted": float(np.median(errors)) if errors else None,
    }


class BalanceMapTests(unittest.TestCase):
    def test_capacity_and_rank_boundaries(self):
        self.assertEqual(capacity(), 742)
        for levels, k in [(4, 500), (8, 742), (16, 975), (32, 1194)]:
            self.assertEqual(capacity(levels), k)
            first = np.repeat(np.arange(levels), 256 // levels)
            np.testing.assert_array_equal(encode(np.zeros(k, np.uint8), levels), first)
            second = first.copy()
            j = 256 - 256 // levels
            second[j - 1], second[j] = second[j], second[j - 1]
            one = np.zeros(k, np.uint8)
            one[-1] = 1
            np.testing.assert_array_equal(encode(one, levels), second)
            np.testing.assert_array_equal(decode(second, levels), one)
            last = np.ones(k, np.uint8)
            word = encode(last, levels)
            self.assertEqual(reference_rank(word, levels), (1 << k) - 1)
            np.testing.assert_array_equal(decode(word, levels), last)
            # The lexicographic successor has rank exactly 2**k.
            successor = word.copy()
            i = int(np.flatnonzero(word[:-1] < word[1:])[-1])
            j = int(np.flatnonzero(word > word[i])[-1])
            successor[i], successor[j] = successor[j], successor[i]
            successor[i + 1 :] = successor[i + 1 :][::-1]
            self.assertEqual(reference_rank(successor, levels), 1 << k)
            with self.assertRaisesRegex(ValueError, "outside"):
                decode(successor, levels)

    def test_roundtrip(self):
        rng = np.random.default_rng(123)
        for levels in [4, 8, 16, 32]:
            k = capacity(levels)
            for trial in range(128):
                bits = rng.integers(2, size=k, dtype=np.uint8)
                word = encode(bits, levels)
                recovered = decode(word, levels)
                self.assertEqual(word.shape, (256,))
                self.assertEqual(word.dtype, np.uint8)
                self.assertEqual(recovered.dtype, np.uint8)
                np.testing.assert_array_equal(
                    np.bincount(word), [256 // levels] * levels
                )
                np.testing.assert_array_equal(recovered, bits)
                if trial == 0:
                    expected = int("".join(str(b) for b in bits), 2)
                    self.assertEqual(reference_rank(word, levels), expected)

    def test_invalid_inputs(self):
        for levels in [3, 12, 64, 8.5, "4", None]:
            with self.assertRaises(ValueError):
                capacity(levels)
        for levels in [4, 8, 16, 32]:
            for function, length, limit in [
                (encode, capacity(levels), 2),
                (decode, 256, levels),
            ]:
                for invalid in [
                    np.zeros((length, 1), int),
                    np.zeros(length),
                    np.zeros(length - 1, int),
                    np.zeros(length + 1, int),
                    np.full(length, -1),
                    np.full(length, limit),
                    np.full(length, 256),
                ]:
                    with self.assertRaises(ValueError):
                        function(invalid, levels)
            with self.assertRaisesRegex(ValueError, "unequal"):
                decode(np.zeros(256, np.uint8), levels)

    def test_swap_damage(self):
        for levels in (4, 8):
            data = swap_stats(levels, trials=64)
            self.assertEqual(data["rejected"] + data["silent_corruptions"], 64)
            self.assertGreater(data["mean_bad_bits_if_accepted"], 100)


if __name__ == "__main__":
    unittest.main()
