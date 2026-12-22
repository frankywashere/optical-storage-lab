"""File-level tests for the 12 by 170 site optical patch, without a disc model."""

import unittest
from unittest.mock import patch

import numpy as np

import balance_codec as codec


class BalanceCodecTests(unittest.TestCase):
    def test_binary_files_both_modes(self):
        rng = np.random.default_rng(1207)
        files = [b"", b"\0", b"\xff\0ab\0", bytes(range(256)), bytes(544)]
        files.extend(rng.bytes(n) for n in [92, 93, 94, 543, 544])
        for mode in ("balanced", "plain"):
            for data in files:
                with self.subTest(mode=mode, size=len(data)):
                    shades = codec.write(data, mode)
                    self.assertEqual(shades.shape, (12, 170))
                    self.assertEqual(shades.dtype, np.uint8)
                    self.assertLess(shades.max(), 8)
                    self.assertEqual(codec.read(shades, mode)[0], data)
                    if mode == "balanced":
                        self.assertEqual(codec.sorted_only(shades.ravel()), data)

    def test_format_limits(self):
        for mode in ("balanced", "plain"):
            with self.assertRaises(ValueError):
                codec.write(bytes(545), mode)
        with self.assertRaises(ValueError):
            codec.write(b"", "balanced", budget=543)
        with self.assertRaises(ValueError):
            codec.write(b"", "unknown")
        data = bytes(range(200))
        shades = codec.write(data, "plain", budget=200)
        self.assertEqual(codec.read(shades, "plain", budget=200)[0], data)
        self.assertIsNone(codec.read(shades, "plain", budget=544)[0])

    def test_interleavers_cover_the_patch(self):
        np.testing.assert_array_equal(np.sort(codec.ORDER), np.arange(2040))
        np.testing.assert_array_equal(codec.PERM[codec.INV], np.arange(4608))
        np.testing.assert_array_equal(
            np.sort(codec.unbalanced_order(544)), np.arange(6120)
        )
        shades = codec.write(bytes(range(256))).ravel()
        for i, dots in enumerate(codec.DATA):
            row, col = np.divmod(dots, 170)
            self.assertTrue(np.all(row // 4 == i // 2))
            self.assertTrue(np.all(col // 85 == i % 2))
            np.testing.assert_array_equal(np.bincount(row % 4), [64] * 4)
            np.testing.assert_array_equal(np.bincount(shades[dots]), [32] * 8)
            self.assertEqual(np.intersect1d(codec.TILE[i], codec.PAR).size, 84)

    def test_equal_payload_different_parity_budgets(self):
        data = np.random.default_rng(72).bytes(544)
        plain = codec.write(data, "plain").ravel()
        balanced = codec.write(data, "balanced").ravel()

        # Convert observed shades to reflected Gray bits in low-bit-first order.
        def gray(shades):
            return ((shades ^ (shades >> 1))[:, None] >> np.arange(3) & 1).ravel()

        plain_word = gray(plain)[codec.unbalanced_order(544)]
        balanced_word = np.r_[
            gray(balanced[codec.DATA.ravel()])[codec.PERM], gray(balanced[codec.PAR])
        ]
        frame = codec.frame(data, 544)
        self.assertEqual(frame.size, 4448)
        np.testing.assert_array_equal(plain_word, codec.ecc.encode(frame, 6120))
        np.testing.assert_array_equal(
            balanced_word, codec.ecc.encode(balanced_word[:4608], 6120)
        )
        self.assertEqual(plain_word.size - frame.size, 1672)
        self.assertEqual(balanced_word.size - codec.K, 1512)

    def test_tile_drift_preserves_order(self):
        data = b"uneven gain across the disc"
        z = codec.write(data).ravel().astype(float)
        for i, tile in enumerate(codec.TILE):
            z[tile] = z[tile] * (0.7 + i / 10) + (i - 2.5) * 0.8
        self.assertEqual(codec.sorted_only(z), data)
        self.assertEqual(codec.read(z), (data, "local"))

    def test_parity_repairs_rank_crossing(self):
        data = np.random.default_rng(916).bytes(544)
        z = codec.write(data).ravel().astype(float)
        for dots in codec.DATA:
            low = dots[z[dots] == 3][0]
            high = dots[z[dots] == 4][0]
            z[low], z[high] = 3.54, 3.46
        # Every block still has the right histogram, but two ranks have crossed.
        self.assertIsNone(codec.sorted_only(z))
        self.assertIsNone(codec.restore(z, "balanced", 544, correct=False))
        self.assertEqual(codec.restore(z, "balanced", 544), data)
        self.assertEqual(codec.read(z)[0], data)

    def test_valid_parity_cannot_mask_invalid_file(self):
        data = b"CRC and zero padding"
        for mode in ("balanced", "plain"):
            for bit in [0, 64, 96, -1]:
                with self.subTest(mode=mode, bit=bit):
                    # Damage length, CRC, payload or padding BEFORE computing parity.
                    damaged = codec.frame(data, 544)
                    damaged[bit] ^= 1
                    with patch.object(codec, "frame", return_value=damaged):
                        shades = codec.write(data, mode)
                    self.assertEqual(codec.read(shades, mode), (None, "failed"))

    def test_invalid_counts_and_reserved_tail(self):
        data = b"four unused bits"
        labels = codec.write(data).ravel()[codec.DATA]
        labels[0, 0] ^= 1
        self.assertIsNone(codec.unrank(labels))
        bits = np.pad(codec.frame(data, 544), (0, 4))
        bits[-1] = 1
        labels = np.stack([codec.mapper.encode(b) for b in bits.reshape(6, 742)])
        self.assertIsNone(codec.unrank(labels))

    def test_unreadable_patch(self):
        for mode in ("balanced", "plain"):
            for value in [0, np.nan, np.inf, -np.inf]:
                z = np.full(2040, value)
                self.assertEqual(codec.read(z, mode), (None, "failed"))


if __name__ == "__main__":
    unittest.main()
