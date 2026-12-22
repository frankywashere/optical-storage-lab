from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from mixed_marks import (
    Run,
    Optics,
    intensity,
    scale,
    rotate_bits,
    parameters,
    reduce_counts,
)
from combo_study import FIVE, CHECK, SEVEN
from mixed_replay import replay
import pupil_zones


class ComboTests(unittest.TestCase):
    def test_blank(self):
        for order in (4, 7):
            b = np.ones((1, 1, len(pupil_zones.nodes(order)[0])), complex)
            a = intensity(b, b, order)
            self.assertEqual(a.shape, (1, 1, 4, 4))
            np.testing.assert_allclose(a, 1 / 16, atol=1e-11)
            for sector in ("sum", "rings", "quad", "split"):
                self.assertAlmostEqual(reduce_counts(a, sector).sum(), 1.0)

    def test_direction(self):
        sy = Optics(128, FIVE, Run(neighbors=False))
        # With zero side field, mirror symmetry puts the energy of isolated
        # opposite offsets in reflected detector sectors, with equal ring sums.
        core = sy.table[0][:, 2]
        v = sy.ideal[:, None, None]
        a = intensity(1 + core * v, 1 + core.conj() * v, sy.run.order)
        np.testing.assert_allclose(a[0], a[4][:, :, [2, 3, 0, 1]], atol=1e-6)
        self.assertGreater(np.max(abs(a[0] - a[4])), 0.001)

    def test_positions(self):
        for f in (FIVE, CHECK, SEVEN):
            length, w, shift, angle, amp, x = parameters(f)
            self.assertGreaterEqual(
                round(f.ticks - max(length / 2 + x) - max(length / 2 - x), 6), 2
            )
            self.assertTrue(np.all(w / 2 + abs(shift) <= 160))
            self.assertEqual(
                len(np.unique(np.array([length, w, shift, angle, amp, x]).T, axis=0)),
                len(w),
            )
        self.assertAlmostEqual(scale(25, FIVE)["net_gb"] * 2, scale(50, FIVE)["net_gb"])
        self.assertFalse(
            np.isclose(4 * scale(25, CHECK)["net_gb"], scale(128, CHECK)["net_gb"])
        )
        self.assertAlmostEqual(scale(128, CHECK)["net_gb"], 233.24680781158)
        with self.assertRaises(ValueError):
            Optics(128, replace(SEVEN, ticks=4), Run())

    def test_permutation(self):
        m = np.arange(312).reshape(52, 6)
        np.testing.assert_array_equal(m, rotate_bits(rotate_bits(m), True))

    def test_measurements(self):
        folder = Path(__file__).parent / "combo_results"
        with np.load(folder / "receiver.npz", allow_pickle=False) as f:
            self.assertEqual(set(f.files), {"left", "centre", "right"})
        self.assertEqual(
            b"".join(replay(folder / "receiver.npz")),
            (folder / "original.bin").read_bytes(),
        )
