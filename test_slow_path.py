"""Verify the new region framing and detector path independently of the channel trials."""

import unittest
from zlib import crc32
import numpy as np
import slow_group as g
import slow_mac as mac
import slow_read as sr


class TestRegion(unittest.TestCase):
    def test_addresses_and_redundancy(self):
        rng = np.random.default_rng(34721)
        for size in (0, 1, 1234, g.PAYLOAD):
            data = rng.bytes(size)
            pieces = g.encode(data, 618)
            self.assertEqual(len(pieces), 192)
            for _ in range(3):
                order = rng.permutation(192)
                self.assertEqual(
                    g.recover([pieces[i] for i in order[16:]]), (618, data)
                )
                self.assertIsNone(g.recover([pieces[i] for i in order[17:]]))
        with self.assertRaises(ValueError):
            g.encode(bytes(g.PAYLOAD + 1), 1)

    def test_integrity_and_order(self):
        pieces = g.encode(bytes(g.PAYLOAD), 0)
        self.assertIsNone(g.recover(pieces[:-1] + pieces[1:2]))
        self.assertIsNone(g.recover(pieces[1:] + g.encode(b"different", 1)[:1]))
        bits = bytearray(pieces[0])
        bits[104] ^= 1
        self.assertIsNone(g.recover([bytes(bits)] + pieces[1:176]))
        self.assertIsNone(g.recover([]))

    def test_layout(self):
        self.assertAlmostEqual(mac.capacity(160), g.net(160))
        self.assertAlmostEqual(mac.capacity((175, 160, 160, 150)), 156.2493, places=4)
        with self.assertRaises(ValueError):
            mac.geometry((110, 110, 110, 110))
        with self.assertRaises(ValueError):
            mac.from_samples(b"", 160, 7.69, 1)
        with self.assertRaises(ValueError):
            mac.from_samples(b"", 160, 7.69, 5, stored=4)

    def test_commands(self):
        labels = np.arange(2040, dtype="u1") % 8
        raw = np.packbits((labels[:, None] >> [2, 1, 0]) & 1).tobytes()
        frame = mac.HEADER.pack(b"SBD1", 3, len(raw), crc32(raw)) + raw
        np.testing.assert_array_equal(mac.parse_command(frame, 3).ravel(), labels)
        for wrong in [frame[:-1], frame[:-1] + bytes([frame[-1] ^ 1]), frame[1:]]:
            with self.assertRaises(ValueError):
                mac.parse_command(wrong, 3)
        with self.assertRaises(ValueError):
            mac.parse_command(frame, 4)
        with self.assertRaises(ValueError):
            mac.reply(b"123", 0)

    def test_rereads_keep_recording_fixed(self):
        d = sr.config(sr.closest()[0], 160, 7.69, 0.02)
        mask = np.zeros((sr.NY * d.res, sr.NX * d.res))
        samples = list(sr.scans(d, mask, 770))
        self.assertEqual(len(samples), 4)
        self.assertTrue(np.all(mask == 0))
        self.assertLess(samples[-1].std(), samples[0].std() / 6)
        self.assertGreater(samples[-1].std(), samples[0].std() / 10)
        self.assertAlmostEqual(g.net(175), 144.64, delta=0.03)
        with self.assertRaises(ValueError):
            sr.config(sr.closest()[0], 56, 7.69, 0.01)


if __name__ == "__main__":
    unittest.main()
