"""Erasure recovery on already decoded, correctly ordered optical patches."""

from itertools import combinations, islice
import unittest

import numpy as np

import slow_outer as outer


def erase(word, positions):
    pieces = word.copy()
    for i in positions:
        pieces[i] = None
    return pieces


class OuterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(20847)
        cls.data = [rng.bytes(544) for _ in range(44)]
        cls.word = outer.encode(cls.data)

    def test_systematic(self):
        self.assertEqual(len(self.word), 48)
        self.assertTrue(all(len(row) == 544 for row in self.word))
        self.assertEqual(self.word[:44], self.data)
        self.assertEqual(outer.decode(self.word), self.data)
        self.assertEqual(outer.decode(erase(self.word, range(44, 48))), self.data)

    def test_single_and_burst(self):
        for i in range(48):
            for n in range(1, 5):
                positions = [(i + j) % 48 for j in range(n)]
                with self.subTest(positions=positions):
                    pieces = erase(self.word, positions)
                    self.assertEqual(outer.decode(pieces), self.data)
                    self.assertTrue(all(pieces[j] is None for j in positions))

    def test_mixed_positions(self):
        rng = np.random.default_rng(405)
        for n in range(1, 5):
            for _ in range(80):
                positions = rng.choice(48, n, replace=False)
                self.assertEqual(outer.decode(erase(self.word, positions)), self.data)

    def test_all_four_erasure_patterns_have_full_rank(self):
        # Every erased subset of four columns in [P I] must be invertible.
        eye = np.eye(4, dtype="u1")
        h = np.column_stack((outer._matrix(4), eye))
        groups = combinations(range(48), 4)
        tested = 0
        while group := list(islice(groups, 4096)):
            a = h[:, np.asarray(group)].transpose(1, 0, 2).copy()
            idx = np.arange(len(a))
            for j in range(4):
                pivot = j + np.argmax(a[:, j:, j] != 0, axis=1)
                self.assertTrue(np.all(a[idx, pivot, j] != 0))
                a[idx, j], a[idx, pivot] = a[idx, pivot].copy(), a[idx, j].copy()
                a[:, j] = outer._MUL[outer._INV[a[:, j, j]][:, None], a[:, j]]
                factors = a[:, :, j].copy()
                factors[:, j] = 0
                a ^= outer._MUL[factors[:, :, None], a[:, j, None, :]]
            self.assertTrue(np.all(a == eye))
            tested += len(a)
        self.assertEqual(tested, 194580)

    def test_too_many_rejects(self):
        for holes in ([0, 1, 2, 3, 4], [3, 44, 45, 46, 47], range(48)):
            self.assertIsNone(outer.decode(erase(self.word, holes)))

    def test_extra_check_disagrees(self):
        for holes in ([], [0], [0, 45, 46]):
            pieces = erase(self.word, holes)
            pieces[47] = bytes(544)
            self.assertIsNone(outer.decode(pieces))

    def test_alternative_parity(self):
        rng = np.random.default_rng(320)
        for parity in (0, 1, 2, 8, 24, 47):
            data = [rng.bytes(544) for _ in range(48 - parity)]
            encoded = outer.encode(data, parity)
            erased = rng.permutation(48)
            self.assertEqual(
                outer.decode(erase(encoded, erased[:parity]), parity), data
            )
            self.assertIsNone(
                outer.decode(erase(encoded, erased[: parity + 1]), parity)
            )

    def test_bad_input(self):
        for count in (-1, 48):
            with self.assertRaises(ValueError):
                outer.encode(self.data, parity=count)
        for data in (self.data[1:], self.data[:-1] + [b""]):
            with self.assertRaises(ValueError):
                outer.encode(data)
        self.assertIsNone(outer.decode(self.word[1:]))
        self.assertIsNone(outer.decode(self.word[:-1] + [b""]))


if __name__ == "__main__":
    unittest.main()
