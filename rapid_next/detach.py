"""Re-decode with only the passed-in sensor traces. Score outside the decoder process."""

from pathlib import Path
import tempfile, sys, subprocess, shutil

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    for name in sys.argv[2:]:
        folder = HERE / "results" / name
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            signals = root / "readings"
            signals.mkdir()
            for L in range(4):
                shutil.copyfile(folder / f"passes{L}.npz", signals / f"passes{L}.npz")
            product = root / "out.bin"
            log = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(HERE / "replay.py"),
                    name,
                    str(signals),
                    str(product),
                    sys.argv[1],
                ],
                text=True,
                cwd=root,
            )
            actual = product.read_bytes()
            assert len(actual) == 484980
            assert actual == b"".join(
                (folder / f"file{L}.bin").read_bytes() for L in range(4)
            )
            log += "The four inputs contained public pilots and averaged optical recordings. Verified all 484980 bytes after decoding.\n"
            (folder / "replay.txt").write_text(log)
            print(name, log[-170:], flush=True)
