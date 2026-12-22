"""Cross-check the local Swift framing filter against NumPy and zlib."""

from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest
import zlib

import numpy as np


def frame(magic, sequence, payload):
    return (
        struct.pack(">4sIII", magic, sequence, len(payload), zlib.crc32(payload))
        + payload
    )


@unittest.skipUnless(shutil.which("swiftc"), "Swift compiler unavailable")
class HostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.binary = Path(tmp.name) / "SlowHost"
        source = Path(__file__).with_name("SlowHost.swift")
        subprocess.run(["swiftc", source, "-o", cls.binary], check=True, timeout=120)

    def invoke(self, mode, data, success=True):
        result = subprocess.run(
            [self.binary, mode], input=data, capture_output=True, timeout=15
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, b"")
        else:
            self.assertEqual(result.returncode, 1)
            self.assertTrue(result.stderr.startswith(b"SlowHost: "))
        return result.stdout

    def test_pack_matches_numpy(self):
        shades = np.random.default_rng(123).integers(0, 8, (48, 2040), dtype=np.uint8)
        shades[0] = np.arange(2040) % 8
        shades[1] = 0
        shades[2] = 7
        bits = (shades[:, :, None] >> np.array([2, 1, 0])) & 1
        packed = np.packbits(bits.reshape(48, -1), axis=1, bitorder="big")
        self.assertEqual(packed.shape, (48, 765))
        expected = b"".join(
            frame(b"SBD1", i, row.tobytes()) for i, row in enumerate(packed)
        )
        self.assertEqual(self.invoke("pack", shades.tobytes()), expected)

    def test_receive_full_region(self):
        rng = np.random.default_rng(160)
        samples = [rng.bytes(8160) for _ in range(48)]
        records = b"".join(frame(b"SBR1", i, row) for i, row in enumerate(samples))
        self.assertEqual(self.invoke("receive", records), b"".join(samples))

    def test_pack_rejects_bad_shades_and_truncation(self):
        for data in (b"", bytes(2039), bytes(2039) + b"\x08", b"\xff" + bytes(2039)):
            self.assertEqual(self.invoke("pack", data, False), b"")
        first = frame(b"SBD1", 0, bytes(765))
        self.assertEqual(self.invoke("pack", bytes(2041), False), first)

    def test_receive_rejects_bad_records(self):
        payload = bytes(8160)
        valid = frame(b"SBR1", 0, payload)
        cases = {
            "empty": b"",
            "short header": valid[:15],
            "missing payload": valid[:16],
            "short payload": valid[:-1],
            "wrong magic": frame(b"SBD1", 0, payload),
            "wrong sequence": frame(b"SBR1", 1, payload),
            "wrong length": frame(b"SBR1", 0, payload[:-1]),
            "oversized length": valid[:8] + bytes([255] * 4) + valid[12:],
            "bad checksum": valid[:-1] + b"\x01",
        }
        for name, record in cases.items():
            with self.subTest(name=name):
                self.assertEqual(self.invoke("receive", record, False), b"")

    def test_receive_stops_before_invalid_second_record(self):
        payload = bytes(8160)
        first = frame(b"SBR1", 0, payload)
        second = frame(b"SBR1", 1, payload)
        for bad in (first, frame(b"SBR1", 2, payload), second[:2], second[:-1]):
            self.assertEqual(self.invoke("receive", first + bad, False), payload)

    def test_usage(self):
        self.assertEqual(self.invoke("other", b"", False), b"")


if __name__ == "__main__":
    unittest.main()
