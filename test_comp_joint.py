"""Check the new coding format, accounting, cross-layer mapping and retry."""

import unittest
import numpy as np
import balance_ldpc as ecc
from comp_joint_trials import Joint, capacity, contents
from comp_joint import C, N, TOTAL
from comp_retry import retry, _sum_product
from comp_capture import geometry
from shade_codec import COUNTS


class CodeTests(unittest.TestCase):
    def test_accounting(self):
        codec = Joint(3400, 2)
        self.assertEqual(codec.payload, 156392)
        self.assertAlmostEqual(capacity(codec), 204.7166492834229)
        self.assertAlmostEqual(capacity(Joint()), 201.58552860534508)
        for i, n in enumerate(COUNTS):
            self.assertGreater(geometry(i).pitch, 0)
            self.assertEqual((n * 2040) % TOTAL, 0)
        for w, p in [(0, 1), (3500, 0), (100, 48), (9999, 2)]:
            with self.assertRaises(ValueError):
                Joint(w, p)

    def test_recover(self):
        codec = Joint(3400, 2)
        payload = contents(37, codec)
        states = codec.encode(payload, 37)
        self.assertEqual(states.shape, (192, 12, 170))
        llr = 6.0 - 12.0 * C.gray[states]
        good = codec.decode(llr)
        self.assertEqual(codec.recover(good), (37, payload))
        self.assertEqual(codec.recover([None, None] + good[2:]), (37, payload))
        self.assertIsNone(codec.recover([None] * 3 + good[3:]))
        self.assertIsNone(codec.recover([(41, good[0][1])] + good[1:]))
        self.assertIsNone(codec.recover([(37, bytes(codec.width))] + good[1:]))
        retry_words = [None] * 3 + good[3:]
        self.assertEqual(retry(codec, llr, retry_words), good)
        self.assertEqual(retry(codec, np.zeros_like(llr), retry_words), retry_words)
        with self.assertRaises(ValueError):
            codec.encode(payload[:-1], 37)

    def test_word_reordering(self):
        codec = Joint(3400, 2)
        payload = contents(4096, codec)
        labels = codec.encode(payload, 4096)
        words = labels.ravel().reshape(-1, 48).T
        indices = [0, 23, 47]
        for index in indices:
            bits = C.gray[words[index]].ravel()[codec.inv]
            self.assertEqual(len(bits), N)
            self.assertIsNone(codec.unframe((index + 1) % 48, bits[: codec.k]))
            changed = bits[: codec.k].copy()
            changed[130] ^= 1
            self.assertIsNone(codec.unframe(index, changed))
            self.assertEqual(
                codec.unframe(index, bits[: codec.k]),
                (4096, codec.blocks(payload)[index]),
            )

    def test_soft_retry(self):
        rng = np.random.default_rng(1084)
        k = 800
        bits = rng.integers(2, size=k, dtype="u1")
        word = ecc.encode(bits, 1400)
        v = 8.0 - 16.0 * word
        v[::21] *= -0.3
        self.assertTrue(_sum_product(v, *ecc._graph(k, len(v)), 80))
        np.testing.assert_array_equal(v < 0, word)


if __name__ == "__main__":
    unittest.main()
