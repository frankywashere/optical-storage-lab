"""Direct model checks and signal-only regression for the calibration experiment."""

import unittest
import tempfile
from pathlib import Path
import json
import numpy as np
import packet
import calib_n1
import calib_castle
from calib_screen import T, SIGMA, TARGET, OUT, kernel, wave, history, integrate, grid
from calib_files import getdata, design
from calib_probe import from_ladder
from calib_confirm import closest, adjust, redundancy, task
from calib_audit import replay


class CalibTest(unittest.TestCase):
    def test_waveforms(self):
        self.assertEqual(TARGET[2].tolist(), [0.37, 0.375, 1.4, 1.45])
        for layer in range(4):
            edges = calib_castle.edges(layer)
            self.assertTrue(np.all(np.diff(edges) > 0))
            t = np.arange(0, 16, 1 / 128)
            v = calib_n1.waveform(layer, t)
            self.assertEqual(int(np.sum(np.diff(v == 1).astype(int))), 14)
            for wf, at in [
                (calib_n1.waveform, 7.8),
                (calib_castle.waveform, edges[-1] - 0.1),
            ]:
                self.assertAlmostEqual(
                    float(wf(layer, at, 0.9)), float(wf(layer, at, 1.1))
                )
                self.assertAlmostEqual(
                    float(wf(layer, 12, 1.1)) / float(wf(layer, 12, 0.9)), 1.1 / 0.9
                )

    def test_history_against_direct_integration(self):
        for speed, tau in [(0, 1.5), (1, 16.0)]:
            a = kernel(speed, tau, 600.0)
            _, gather, dt, steps = a
            signal = wave(speed, 3, steps, 1.0)
            h = history(a, speed, 3, 1.0)
            age = (np.arange(np.ceil(8 * tau / dt)) + 0.5) * dt
            var = SIGMA**2 + 2 * 600 * age
            for y, x, pos in [
                (0, 0, 6 * steps),
                (1, 19, 5 * steps),
                (6, 43, 8 * steps),
            ]:
                u = (pos - 6 * steps) * dt
                dx = (u - age) * T / (steps * dt)
                q = (
                    x * (steps // 4) + pos - 6 * steps - 1 - np.arange(len(age))
                ) % len(signal)
                direct = np.sum(
                    signal[q]
                    * SIGMA**2
                    / var
                    * np.exp(-age / tau - (dx**2 + (y * 16) ** 2) / (2 * var))
                    * dt
                )
                self.assertAlmostEqual(h[y, x, pos], direct, delta=5e-6)

    def test_dose_against_direct_sum(self):
        rng = np.random.default_rng(8222)
        h = rng.uniform(0.0, 1.0, (5, 6, 60)).astype("f")
        base = h * 0.01
        gains = np.array([0.2, 0.7, 1.5, 1.8, 2.1])
        w = rng.uniform(0, 0.05, (2, 5, 6))
        rx = np.array([0.1, 1.0, 3.0])
        ratios = np.linspace(0.9, 1.1, 5)
        fast = integrate(h, base, gains, 0.125, w, rx, ratios)
        for j, r in enumerate(ratios):
            for i, g in enumerate(gains):
                dose = np.maximum(0, ((h - base) * r + base) * g - 1).sum(2) * 0.125
                vals = -np.expm1(-dose[None] / rx[:, None, None])
                np.testing.assert_allclose(
                    fast[:, i, j, :], np.einsum("abc,dbc->ad", vals, w), atol=1e-7
                )

    def test_recompute_fine_candidate(self):
        m = closest()[2]
        result = grid((m["tau"], m["diff"]), fine=2, custom=m)[0]
        np.testing.assert_allclose(
            result[6:10], [m[v] for v in ["m2", "m4", "k2", "k4"]], atol=5e-6
        )

    def test_coverage(self):
        data = getdata()
        self.assertEqual(len(data), 257)
        for name in ("probe", "trials", "population"):
            out = json.loads((OUT / (name + ".json")).read_text())
            self.assertEqual(
                {(r["id"], r.get("base", r["gb"])) for r in out},
                {(m["id"], gb) for m in data for gb in (180, 225)},
            )
            self.assertEqual(len(out), 2 * len(data))

    def test_probe(self):
        for base in (180, 225):
            d = adjust(design(base, 0), 64, False)
            p, g = from_ladder(d, np.linspace(0.01, 0.55, 21))
            self.assertTrue(np.all(np.diff(p) > 0))
            self.assertEqual(p[0], 0)
            self.assertAlmostEqual(d.gb, base * 179 / 211)
            self.assertGreater(d.rate, 10)
        with redundancy(64):
            self.assertEqual(packet.R, 64)
        self.assertEqual(packet.R, 32)

    def test_independent_redo(self):
        m = closest()[2]
        r = task((m, 180, 15218000, 3, 64, False, 0.01))
        rows = json.loads((OUT / "repeat.json").read_text())
        other = next(
            a
            for a in rows
            if a["base"] == 180 and a["checks"] == 64 and a["layer"] == 2
        )
        self.assertEqual(r["trials"], other["trials"][:3])

    def test_trace(self):
        src = OUT / "signal.npz"
        with np.load(src, allow_pickle=False) as z:
            self.assertEqual(
                set(z.files),
                {"design", "signal", "means", "mean", "avg", "w", "side", "correction"},
            )
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "file.bin"
            self.assertEqual(replay(src, dest), [0, 4, 0])
            self.assertEqual(len(dest.read_bytes()), 537)
            self.assertEqual(dest.read_bytes(), (OUT / "source.bin").read_bytes())


if __name__ == "__main__":
    unittest.main()
