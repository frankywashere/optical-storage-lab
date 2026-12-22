import unittest
import json
import numpy as np
from comp_joint import Joint
from tl_trial import perfect, setup, known, budget
from zigzag import geometry, solve
from sl_screen import P, MOD, KAPPA, edges, OUT
from sl_files import cost, choices, LENGTH
from zigzag_correct import correct_levels


class Study(unittest.TestCase):
    def test_discref(self):
        np.testing.assert_allclose(P, [5, 8.05, 8.85])
        np.testing.assert_allclose(MOD, [0.55, 0.58, 0.54])
        np.testing.assert_allclose(KAPPA, [1.30, 1.40, 1.35])
        np.testing.assert_allclose(edges(0), [0.625, 1.875, 6.875, 7.4375, 9.25])
        np.testing.assert_allclose(edges(1), [0.6875, 1.6875, 6.8125, 7.5625, 9])
        np.testing.assert_allclose(edges(2), [0.625, 1.75, 6.5, 7.4375, 9.25])

    def test_fit(self):
        r = json.loads((OUT / "br3.json").read_text())
        self.assertEqual(
            [r[k] for k in ("checked", "coarse_hits", "fine_hits", "all_three")],
            [72000, 69, 64, 0],
        )
        for f in choices():
            self.assertLessEqual(f["score"], 1)
            self.assertGreater(f["score6"], 1)
        self.assertAlmostEqual(
            min(i["score6"] for i in r["models"] if i["score"] <= 1),
            choices()[1]["score6"],
        )

    def test_budget(self):
        self.assertAlmostEqual(LENGTH / 1e9, 27371.106639, places=2)
        self.assertEqual(6 * 170 * 2, 12 * 170)
        self.assertEqual(2 * 77 * 160, 77 * 320)
        self.assertGreater(4 * 87.99, 699.99 / 2)
        for p, width, n, packs in [
            (184, 3400, 284, 6),
            (120, 2600, 242, 5),
            (77, 2100, 193, 4),
        ]:
            code = Joint(width, 2)
            row = cost(p, code)
            self.assertEqual(row["discs"], n)
            self.assertEqual(row["packs"], packs)
            self.assertEqual(code.payload, width * 46 - 8)
            self.assertLess((n - 1) * row["gb"], 16000)
            self.assertGreaterEqual(n * row["gb"], 16000)
        self.assertAlmostEqual(cost(77, Joint(2100))["room"], 178.315)

    def test_pair(self):
        a = np.tile([0, 31], (12, 85))
        b = np.tile(np.array([[0], [31]]), (6, 170))
        v = setup(0, 77)
        q = geometry(0)
        self.assertLess(np.max(abs(perfect(v, a) - perfect(v, 31 - a))), 1e-12)
        self.assertAlmostEqual(
            np.max(abs(perfect(q, b) - perfect(q, 31 - b))),
            0.13229440716807606,
            places=7,
        )
        self.assertGreater(budget(77)["gb"], 404)

    def test_inverse(self):
        q = geometry(0)
        a = np.stack([known(1), known(2)])
        levels, d = solve(q, np.stack([perfect(q, x) for x in a]))
        self.assertEqual(d["lost"], 0)
        np.testing.assert_allclose(a, levels.reshape(a.shape), atol=1e-7)
        low = geometry(0, 58)
        _, diag = solve(low, perfect(low, a[0])[None, :, :])
        self.assertGreater(diag["lost"], 0)

    def test_lowpass(self):
        from slow_adc import transfer
        from zigzag_adc import restore_lowpass

        d = geometry(0)
        size = 680
        rate = 4e9 * d.read_speed / d.pitch
        f = np.fft.rfftfreq(size, 1 / rate)
        h = transfer(rate, size).copy()
        h[0] = 1
        h[1:] *= (1j * f[1:] + 2e4) / (1j * f[1:])
        x = np.sin(2 * np.pi * np.arange(size) * 25 / size)[None, :]
        y = np.fft.irfft(np.fft.rfft(x) * h, axis=-1)
        np.testing.assert_allclose(restore_lowpass(d, y), x, atol=1e-10)

    def test_correct_independent(self):
        # Changing other payload patches must not change a patch's estimate.
        a = np.stack([known(i).ravel().astype(float) for i in range(3)])
        a[0] += np.sin(np.arange(a.shape[1]))
        c = correct_levels(a, known(0))
        a[2] = 0
        other = correct_levels(a, known(0))
        np.testing.assert_allclose(c[:2], other[:2])
        self.assertTrue(np.isfinite(c).all())
