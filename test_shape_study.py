import unittest
import numpy as np
from shape_atlas import PHYS, T, D, OUT
from shape_channel import book, find, pc, thermal, surfaces, memory, schedule
from shape_rank import rows, placements
from shape_verify import erased
import packet


class TestShapes(unittest.TestCase):
    def test_candidate_count_and_duplicate(self):
        atlas = np.load(OUT / "atlas.npz")
        self.assertEqual(int(atlas["total"]), 21288)
        self.assertEqual(len(atlas["rows"]), 15541)
        maps = atlas["masks"]
        self.assertFalse(
            np.array_equal(atlas["rows"][1237, 1:8], atlas["rows"][1769, 1:8])
        )
        np.testing.assert_array_equal(maps[1237], maps[1769])

    def test_all_placements(self):
        for ticks, g in [(5, 2), (6, 2), (7, 2), (8, 2), (4, 1), (5, 1), (6, 1)]:
            q, u = placements(ticks, g, "all")
            a = rows()[q]
            self.assertGreaterEqual(np.min(a[:, 9] - a[:, 8]), g * T - 1e-7)
            self.assertGreaterEqual(
                ticks * T + np.min(a[:, 8] + u) - np.max(a[:, 9] + u), g * T - 1e-7
            )
            start = ticks * 8 + u / D - 0.5 * a[:, 1:4].sum(1)
            np.testing.assert_allclose(start, np.rint(start), atol=1e-7)
            self.assertGreaterEqual(
                ticks * 16 + start.min() - (start + a[:, 1:4].sum(1)).max(), 8.99999
            )

    def test_direct_thermal_reference(self):
        b = book(find(6, 4))
        start, w, _ = schedule(b)
        for previous in [False, True]:
            fields = thermal(b, 12, PHYS, previous)
            self.assertEqual(fields.shape[0], 16)
            x, y, _ = pc.mesh(b, 12)
            for i, name, energy, pos in list(b.rows())[::3]:
                ref = pc.heat(x, y, PHYS, [(name, energy, pos - previous * b.pitch)])
                s = 2 * start[i]
                view = fields[i, s : s + 10]
                np.testing.assert_allclose(
                    view, ref[:10].reshape(view.shape), atol=2e-5
                )
                expected = pc.changed(ref, PHYS)
                observed = pc.changed(fields[i], PHYS).reshape(expected.shape)
                np.testing.assert_allclose(observed, expected, atol=2e-5)

    def test_previous_mark_with_heat(self):
        b = book(find(5, 4, 1))
        x, y, _ = pc.mesh(b, 18)
        change = memory(b, 18, PHYS).reshape(16, 16, 18, 18)
        i, j = np.unravel_index(np.abs(change).sum(axis=(2, 3)).argmax(), (16, 16))
        event = list(b.rows())
        _, n, e, p = event[i]
        prev = n, e, p - b.pitch
        curr = event[j][1:]

        def spot(events):
            return pc.changed(pc.heat(x, y, PHYS, events), PHYS)

        # Ten nanoseconds of residual heat are explicitly retained.
        approx = change[i, j] + spot([prev]) + spot([curr])
        self.assertLess(np.abs(approx - spot([prev, curr])).max(), 0.01)

    def test_crc_and_errors_and_erasures(self):
        rng = np.random.default_rng(237)
        for k in [4, 12, 22, 30, 32]:
            data = rng.bytes(211)
            wire = np.packbits(packet.encode(data))
            pos = rng.permutation(255)[: k + (32 - k) // 2]
            wire[pos] ^= rng.integers(1, 256, len(pos), dtype=np.uint8)
            self.assertEqual(erased(np.unpackbits(wire), pos[:k]), data)

    def test_projection(self):
        b = book(find(8, 6))
        self.assertAlmostEqual(b.projection()["net_GB"], 145.779, places=2)
        self.assertEqual(surfaces(b, 14, PHYS).shape, (4, 64, 14, 14))


class TestShapeFiles(unittest.TestCase):
    def test_stronger_parity_and_restore(self):
        from shape_parity import protection

        rng = np.random.default_rng(19494)
        for k in [40, 48, 56]:
            with protection(k):
                data = rng.bytes(255 - k - 12)
                wire = np.packbits(packet.encode(data))
                pos = rng.permutation(255)[: k // 2]
                wire[pos] ^= 233
                self.assertEqual(packet.decode(np.unpackbits(wire)), data)
        self.assertEqual(packet.R, 32)
        self.assertEqual(pc.BYTES, 211)

    def test_blind_capture(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from shape_stress import replay

        with TemporaryDirectory() as td:
            f = Path(td) / "out.bin"
            replay(OUT / "capture.npz", f)
            self.assertEqual(f.read_bytes(), (OUT / "original.bin").read_bytes())


if __name__ == "__main__":
    unittest.main()
