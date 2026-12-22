"""Regression tests for the variable-level encoder and small-file recovery."""

import unittest
import numpy as np
import balance_codec as reference
import slow_group
from shade_codec import Codec, COUNTS, LAYOUT


class TestShadeCodec(unittest.TestCase):
    def test_compatibility(self):
        rng = np.random.default_rng(612)
        c = Codec(8)
        self.assertEqual(c.payload, slow_group.PAYLOAD)
        buf = rng.bytes(c.payload)
        parts = c.group(buf, 109)
        self.assertEqual(parts, slow_group.encode(buf, 109))
        np.testing.assert_array_equal(c.encode(parts[7]), reference.write(parts[7]))
        self.assertEqual(c.recover(parts), slow_group.recover(parts))
        np.testing.assert_array_equal(np.bincount(LAYOUT), COUNTS)
        self.assertEqual(LAYOUT[-16:], [0, 1, 2, 3] * 4)

    def test_shade_packets(self):
        rng = np.random.default_rng(320)
        for levels, length, payload in [
            (8, 544, 94328),
            (16, 719, 125128),
            (32, 883, 153992),
        ]:
            c = Codec(levels)
            self.assertEqual((c.b, c.payload), (length, payload))
            for data in (bytes(length), rng.bytes(length), b"\xff" * length):
                labels = c.encode(data)
                for tile in reference.DATA:
                    np.testing.assert_array_equal(
                        np.bincount(labels.flat[tile]), [256 // levels] * levels
                    )
                self.assertEqual(c.read(labels.ravel().astype(float)), data)
                self.assertEqual(c.read(2.6 * labels.ravel() + 28), data)
            self.assertIsNone(c.read(rng.uniform(0, levels - 1, reference.N)))
            with self.assertRaises(ValueError):
                c.encode(b"")
        with self.assertRaises(ValueError):
            Codec(64)

    def test_full_file_and_erasure_limit(self):
        rng = np.random.default_rng(223)
        for levels in (8, 16, 32):
            c = Codec(levels)
            data = rng.bytes(c.payload)
            parts = c.group(data, 310)
            # Round trip all patches through both codes before losing any.
            out = [c.read(c.encode(p).ravel().astype(float)) for p in parts]
            self.assertEqual(out, parts)
            rng.shuffle(out)
            self.assertEqual(c.recover([None] * 16 + out[16:]), (310, data))
            self.assertIsNone(c.recover([None] * 17 + out[17:]))
            self.assertIsNone(c.recover([parts[1]] + parts[1:]))
            self.assertIsNone(c.recover([parts[0][:2]] + parts[1:]))
            self.assertIsNone(c.recover([bytes([1]) + parts[0][1:]] + parts[1:]))
            damaged = parts[1][:-1] + bytes([parts[1][-1] ^ 1])
            self.assertIsNone(c.recover([parts[0], damaged] + parts[2:]))
            with self.assertRaises(ValueError):
                c.group(data[1:], 310)


if __name__ == "__main__":
    unittest.main()
