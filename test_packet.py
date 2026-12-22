"""Run with python3 -m unittest test_packet."""

import unittest

import numpy as np

import packet


class PacketTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(705)

    def test_boundaries(self):
        for n, rows in [
            (0, 1),
            (1, 1),
            (211, 1),
            (212, 2),
            (434, 2),
            (435, 3),
            (4096, 19),
        ]:
            with self.subTest(length=n):
                original = self.rng.bytes(n)
                bits = packet.encode(original)
                self.assertEqual(bits.dtype, np.uint8)
                self.assertEqual(bits.shape, (2040 * rows,))
                self.assertEqual(bits.size, packet.encoded_bits(n))
                self.assertEqual(packet.decode(bits), original)

    def test_whitening(self):
        bits = packet.encode(bytes(4096))
        self.assertTrue(0.47 < bits.mean() < 0.53)
        np.testing.assert_array_equal(bits, packet.encode(bytes(4096)))

    def test_damage_in_header_data_and_parity(self):
        message = bytes(range(211))
        wire = np.packbits(packet.encode(message))
        # Equal errors cancel in syndrome zero, exercising locator updates.
        wire[[0, 1, 12, 200, 222, 223, 253, 254]] ^= 255
        self.assertEqual(packet.decode(np.unpackbits(wire)), message)

    def test_random_corruption(self):
        for damaged in (1, 2, 7, 15, 16):
            original = self.rng.bytes(8192)
            wire = np.packbits(packet.encode(original)).reshape(255, -1)
            for row in wire.T:
                idx = self.rng.choice(255, damaged, replace=False)
                row[idx] ^= self.rng.integers(1, 256, damaged, dtype=np.uint8)
            self.assertEqual(packet.decode(np.unpackbits(wire)), original)

    def test_interleaved_burst(self):
        original = self.rng.bytes(4096)
        bits = packet.encode(original)
        words = bits.size // 2040
        bits[24 : 24 + 16 * words * 8] ^= 1
        self.assertEqual(packet.decode(bits), original)

    def test_uncorrectable_damage(self):
        bits = packet.encode(b"17 distinct damaged bytes")
        bits[: 17 * 8 : 8] ^= 1
        with self.assertRaises(ValueError):
            packet.decode(bits)

    def test_checksum_after_valid_codeword_substitution(self):
        first = np.packbits(packet.encode(bytes(434))).reshape(255, 2)
        second = np.packbits(packet.encode(b"z" * 434)).reshape(255, 2)
        first[:, 1] = second[:, 1]
        with self.assertRaisesRegex(ValueError, "checksum"):
            packet.decode(np.unpackbits(first))

    def test_malformed(self):
        bits = packet.encode(bytes(212))
        for bad in [
            bits[0:0],
            bits[:-1],
            bits[:2040],
            bits.reshape(2, -1),
            bits * 2,
            bits + 0.1,
        ]:
            with self.assertRaises(ValueError):
                packet.decode(bad)


if __name__ == "__main__":
    unittest.main()
