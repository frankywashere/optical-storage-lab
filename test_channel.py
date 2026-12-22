"""Checks of units, optics, thermal behaviour, controls and end-to-end recovery."""

import unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from medium import (
    FORMATS,
    T,
    basis,
    grid,
    medium_for,
    patterns,
    peaks,
    projected_tiles,
    tile_ids,
    Medium,
)
from optics import Read, observe, power, transfer, pupil
import packet
import confidence
import run
import challenge
from channel import recover, send


class ModelTests(unittest.TestCase):
    def test_mapping(self):
        for f in FORMATS.values():
            self.assertEqual(f.count, 2**f.bits)
            self.assertTrue(
                np.array_equal(f.pack(f.bit_table().ravel()), np.arange(f.count))
            )

    def test_normalization(self):
        r = Read()
        self.assertAlmostEqual(pupil(r.order)[2].sum(), 0.25)
        blank = power(np.zeros(2 * r.order**2, dtype=complex), r)
        np.testing.assert_allclose(blank, [0.25] * 4)
        self.assertAlmostEqual(r.electrons, 57923, delta=1)
        self.assertAlmostEqual(
            run.bounds()["net_bits_per_five_tick_cell"], 21.285, delta=0.001
        )

    def test_hotter_grows(self):
        f = FORMATS["size8"]
        m = medium_for(f)
        idx = np.arange(f.count) * (1 + f.count + f.count**2)
        a = patterns(f, m)[idx].sum(axis=1)
        self.assertTrue(np.all(np.diff(a) > 0))

    def test_slants_are_mirrors(self):
        f = FORMATS["slant"]
        profiles = patterns(f, Medium())[[0, -1]].reshape(2, -1, 4 * f.ticks)
        np.testing.assert_allclose(profiles[0], profiles[1, ::-1], atol=1e-9)
        self.assertGreater(np.max(abs(profiles[0] - profiles[1])), 0.8)
        flat = patterns(f, Medium(separation=0))
        np.testing.assert_allclose(flat[0], flat[-1], atol=1e-10)

    def test_slope_requires_split_detector(self):
        f = FORMATS["slant"]
        read = Read(
            shot=False,
            sides=False,
            threshold_rms=0,
            track_rms=0,
            timing_rms=0,
            read_noise=0,
        )
        left = observe(f, Medium(), read, np.zeros(16, int), 13)
        right = observe(f, Medium(), read, np.ones(16, int), 13)
        np.testing.assert_allclose(left.sum(axis=2), right.sum(axis=2), atol=1e-6)
        self.assertGreater(np.max(abs(left - right)), 0.001)

    def test_field_matches_direct_space_integration(self):
        f = FORMATS["adaptive16"]
        m = medium_for(f)
        r = Read(
            shot=False,
            sides=False,
            threshold_rms=0,
            track_rms=0,
            timing_rms=0,
            read_noise=0,
        )
        seq = np.arange(32) % f.count
        measured = observe(f, m, r, seq, 122)
        i = 12
        x, y, a = grid(f, m)
        ids = tile_ids(seq, f.count)
        masks = patterns(f, m)
        powers = []
        for s in range(r.samples):
            xpos = ((s + 0.5) / r.samples - f.ticks / 2) * T
            F = 0.0
            for j in range(-r.reach, r.reach + 1):
                kernel = transfer(x + j * f.width - xpos, y, a, r.order)
                F = F + np.einsum("ij,i->j", kernel, masks[ids[i + j]])
            powers.append(power(F, r))
        np.testing.assert_allclose(measured[i, 0], np.mean(powers, axis=0), atol=3e-6)

    def test_time_grid_convergence(self):
        f = FORMATS["size8"]
        m = medium_for(f)
        p = peaks(f, m)
        hi = peaks(f, replace(m, slices=12))
        self.assertLess(np.max(abs(p - hi)), 0.004)

    def test_projection_threshold_noise(self):
        f = FORMATS["adaptive16"]
        m = medium_for(f)
        rng = np.random.default_rng(404)
        seq = rng.integers(f.count, size=250)
        delta = rng.uniform(-0.025, 0.025, len(seq))
        B, _, _ = basis(f, m)
        tiles = np.einsum("ij,jk->ik", projected_tiles(seq, f, m, delta), B)
        exact = 1 / (
            1
            + np.exp(
                -(peaks(f, m)[tile_ids(seq, f.count)] - 1 - delta[:, None])
                / m.transition
            )
        )
        self.assertLess(np.sqrt(np.mean((tiles - exact) ** 2)), 0.0001)

    def test_inner_code(self):
        d = np.random.default_rng(720).bytes(2200)
        b = packet.encode(d)
        wire = confidence.protect(b)
        llr = 16.0 - 32.0 * wire
        llr[::101] *= -0.15
        fixed = confidence.repair(llr)[: len(b)]
        np.testing.assert_array_equal(fixed, b)

    def test_end_to_end(self):
        f = FORMATS["size8"]
        d = np.random.default_rng(98893).bytes(2000)
        y = send(d, f, seed=577644)
        self.assertEqual(recover(y, f)[1], d)
        self.assertIsNone(recover(np.zeros_like(y), f)[1])

    def test_saved_observations(self):
        root = Path(__file__).parent / "results"
        if not (root / "soft_readback.npz").exists():
            self.skipTest("Missing saved observations")
        for prefix, decoder in [("", run.replay), ("soft_", challenge.replay)]:
            path = root / (prefix + "readback.npz")
            with np.load(path, allow_pickle=False) as f:
                self.assertLessEqual(
                    set(f.files), {"name", "samples", "training", "outer_bits"}
                )
            actual = decoder(path)
            self.assertEqual(actual, (root / (prefix + "original.bin")).read_bytes())
            self.assertEqual(actual, (root / (prefix + "recovered.bin")).read_bytes())


if __name__ == "__main__":
    unittest.main()
