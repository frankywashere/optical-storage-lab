import unittest
import numpy as np
import pit_levels as p
import two_files as t


class PitTests(unittest.TestCase):
    def test_blank_and_polarity(self):
        q = np.zeros(80, complex)
        np.testing.assert_allclose(p.reflected(q), 0.5, atol=1e-12)
        q[31:36] = p.mark(t.SCALE * 1.88)
        x = p.reflected(q)
        q[31:36] = p.mark(t.SCALE * 2.12)
        y = p.reflected(q)
        np.testing.assert_allclose(x[:, ::-1], y, atol=1e-12)
        self.assertGreater(abs(x[31, 0] - x[31, 1]), 0.001)

    def test_files(self):
        self.assertEqual(len(p.packet.encode(bytes(880))), t.PITS * 4)
        self.assertEqual(len(p.packet.encode(bytes(211))), t.PITS)
        x = t.trial(10600, 0.12, 1.0, False, 8, 14)
        self.assertTrue(x["depth_file_ok"] and x["length_file_ok"])
        y = t.trial(10600, 0.12, 0.0, True, 8, 14)
        self.assertTrue(y["length_file_ok"])
        self.assertFalse(y["depth_file_ok"])

    def test_no_depth_source(self):
        self.assertFalse(p.trial(2257, flat=True)["exact"])
        self.assertTrue(p.trial(2257)["exact"])
