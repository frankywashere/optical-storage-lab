import unittest
import numpy as np
from pathlib import Path
import denser_code
from next_lab import replay
from optical_trials import (
    Layout,
    Settings,
    Recorded,
    readout,
    integrals,
    CASES,
    TRAIN,
    Read,
    pupil_zones,
    pupil,
    track_coeffs,
    spatial,
    medium_for,
)
from density_challenge import CUTOFF, transfer, write, simulate


class ExtraTests(unittest.TestCase):
    def test_quadrant_and_ring_blank_power(self):
        for order in (4, 7):
            for ring in (False, True):
                u, v, w = (pupil_zones.nodes if ring else pupil)(order)
                self.assertTrue(np.all(u**2 + v**2 <= 1))
                z = np.zeros((2, len(u)), complex)
                a = integrals(z, None, Settings(rings=ring), w)
                np.testing.assert_allclose(a, 0.25, atol=1e-9)

    def test_constant_phase_invariant_power(self):
        for ring in (False, True):
            u, _, w = (pupil_zones.nodes if ring else pupil)(4)
            f = np.ones((3, len(u)), complex)
            for phase in (0, 0.8, -0.6):
                a = integrals(f, f, Settings(rings=ring, angle=phase), w)
                np.testing.assert_allclose(a, 0.25 * 0.5**2, atol=1e-9)

    def test_material_cannot_store_incident_global_phase(self):
        L = Layout("size8", True)
        med = medium_for(L.fmt)
        B = spatial(L.fmt, med, True)
        i, j = L.split(np.arange(32) % 16)
        ib, jb = L.split((np.arange(32) % 16) ^ 1)
        np.testing.assert_array_equal(i, ib)
        np.testing.assert_array_equal(j, -jb)
        d = track_coeffs(L, med, i, np.zeros(32), B, j)
        e = track_coeffs(L, med, ib, np.zeros(32), B, jb)
        np.testing.assert_array_equal(d[0], e[0])
        np.testing.assert_allclose(d[1], -e[1])
        z = np.arange(32, dtype=float)[None, :] / 32
        w = pupil(4)[2]
        np.testing.assert_array_equal(
            integrals(z, z, Settings(reference=True), w),
            integrals(z, -z, Settings(reference=True), w),
        )

    def test_repeated_noiseless_reads(self):
        d = Recorded(
            bytes(100),
            Layout("size8"),
            442,
            Read(shot=False, track_rms=0, timing_rms=0, read_noise=0, order=3),
        )
        r = readout(d, Settings(scans=((0, 0), (0, 0))))
        a, b = np.split(r, 2, axis=1)
        np.testing.assert_array_equal(a, b)

    def test_pupil_cutoff(self):
        out = transfer(np.array([0, CUTOFF, 2 * CUTOFF]))
        np.testing.assert_allclose(out, [1, 0, 0])

    def test_code_rates(self):
        x = np.random.default_rng(38).integers(0, 2, 297000, dtype=np.uint8)
        for deg in (34, 42, 51):
            y = denser_code.protect(x, deg)
            llr = 15.0 - 30.0 * y
            llr[::501] *= -0.1
            np.testing.assert_array_equal(denser_code.repair(llr, deg)[: len(x)], x)

    def test_64_symbol_readout(self):
        syms = write(
            np.unpackbits(np.arange(64, dtype=np.uint8)[:, None], axis=1)[:, 2:].ravel()
        )
        self.assertEqual(len(np.unique(syms)), 64)
        self.assertTrue(simulate(bytes(range(200)), 1, 1, 333, True)["exact"])

    def test_replay(self):
        for tag in ("ring_51", "ring_34", "conditional_phase"):
            root = Path(__file__).parent / "next_results"
            with np.load(root / (tag + ".npz"), allow_pickle=False) as z:
                self.assertEqual(
                    set(z.files),
                    {"format", "degree", "phase_bit", "pilot", "outer_bits", "samples"},
                )
                self.assertEqual(int(z["pilot"]), TRAIN)
            self.assertEqual(
                (root / (tag + "_original.bin")).read_bytes(),
                replay(root / (tag + ".npz")),
            )

    def test_label_mapping(self):
        for base in CASES:
            if CASES[base].levels[1] != 1:
                continue
            layout = Layout(base, True)
            syms = layout.labels.pack(layout.labels.bit_table().ravel())
            index, sign = layout.split(syms)
            np.testing.assert_allclose(
                layout.fmt.attributes()[index][:, [0, 2]],
                layout.labels.attributes()[:, [0, 2]],
            )
            np.testing.assert_array_equal(sign, layout.labels.attributes()[:, 1])


if __name__ == "__main__":
    unittest.main()
